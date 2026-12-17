"""Transcribe audio with a converted Core ML model directory (``convert.py``'s output).

    uv run --group ondevice python -m ondevice.coreml.run MODEL_DIR audio.wav \\
        [--mode intended] [--speaker voiceprint.f32 | --enroll speaker.wav] \\
        [--compute-units all]

The full pipeline with Core ML's Python API (macOS): the NumPy frontend, the encoder on
the requested compute units, greedy TDT decoding with ``decoder.bin`` in NumPy, and
SentencePiece detokenisation (``ondevice.common``). It is for checking the converted
models; the Swift package in ``swift/`` is the on-device runtime.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ondevice.common.decoder import NativeDecoderSession, NativeDecoderWeights
from ondevice.common.runtime import (
    CHUNK_MARGIN_SECONDS,
    FORMAT_VERSION,
    QUIET_WINDOW_SECONDS,
    SEARCH_SECONDS,
    MelConfig,
    MelFrontend,
    Tokenizer,
    check_voiceprint,
    split_at_quiet_points,
)

COMPUTE_UNITS = {
    "all": "ALL",
    "cpuAndNeuralEngine": "CPU_AND_NE",
    "cpuAndGPU": "CPU_AND_GPU",
    "cpuOnly": "CPU_ONLY",
}


class Transcriber:
    def __init__(self, model_dir: str | Path, compute_units: str = "all"):
        import coremltools as ct

        self._ct = ct
        self.dir = Path(model_dir)
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        if self.config.get("format") != FORMAT_VERSION:
            raise ValueError(f"unsupported model format {self.config.get('format')}")
        self.frontend = MelFrontend(self.dir, MelConfig(**self.config["mel"]))
        self.tokenizer = Tokenizer(self.dir, self.config["punctuation"])
        self.decoder_weights = NativeDecoderWeights(self.dir / "decoder.bin")
        self.units = getattr(ct.ComputeUnit, COMPUTE_UNITS[compute_units])
        # Core ML may release a prediction's NumPy inputs later on a background thread,
        # which can crash Python if that frees them. So the encoder's inputs are arrays
        # kept as long as the models and refilled for every prediction (one prediction
        # at a time per Transcriber).
        self._encoders: dict[int, object] = {}
        self._encoder_inputs: dict[int, dict[str, np.ndarray]] = {}
        self._speaker_model = None

    # ------------------------------------------------------------------ speaker
    def voiceprint(self, audio: np.ndarray) -> np.ndarray:
        """The unit-length voiceprint [dim] of an enrollment (mono float32 audio of one
        speaker alone), from the directory's speaker network, on the CPU (``speaker.py``).
        To combine several enrollments of one speaker, average their voiceprints and
        normalise the average to unit length."""
        bounds = self.config.get("enrollment_seconds")
        if bounds is None:
            raise ValueError("this model directory has no speaker network")
        seconds = len(audio) / self.config["sample_rate"]
        if not bounds[0] <= seconds <= bounds[1]:
            raise ValueError(f"an enrollment takes {bounds[0]} to {bounds[1]} s, got {seconds:.2f}")
        if self._speaker_model is None:
            self._speaker_model = self._ct.models.MLModel(
                str(self.dir / "speaker.mlpackage"), compute_units=self._ct.ComputeUnit.CPU_ONLY
            )
        feed = {"audio": np.asarray(audio, np.float32).reshape(1, -1)}
        return self._speaker_model.predict(feed)["voiceprint"][0]

    # ------------------------------------------------------------------ encoder
    def encoder(self, frames: int):
        """The encoder function of the smallest window holding `frames` mel frames."""
        window = next((w for w in self.config["windows"] if w >= frames), None)
        if window is None:
            raise ValueError(f"{frames} frames exceed the longest window; split the audio")
        if window not in self._encoders:
            self._encoders[window] = self._ct.models.MLModel(
                str(self.dir / "encoder.mlpackage"),
                compute_units=self.units,
                function_name=f"window_{window}",
            )
            n_mels = self.config["mel"]["n_mels"]
            inputs = {
                "mel": np.zeros((1, n_mels, window), np.float32),
                "length": np.zeros(1, np.int32),
            }
            dim = self.config["speaker_embedding_dim"]
            if dim is not None:
                inputs["speaker_embedding"] = np.zeros((1, dim), np.float32)
                inputs["speaker_weight"] = np.zeros(1, np.float32)
            self._encoder_inputs[window] = inputs
            # Compilation for the Neural Engine happens at the first prediction: warm up.
            self._encode(window, np.zeros((n_mels, 1), np.float32), None)
        return self._encoders[window], window

    def _encode(self, window: int, mel: np.ndarray, speaker) -> np.ndarray:
        inputs = self._encoder_inputs[window]
        inputs["mel"].fill(0.0)
        inputs["mel"][0, :, : mel.shape[1]] = mel
        inputs["length"][0] = mel.shape[1]
        if "speaker_embedding" in inputs:
            inputs["speaker_embedding"][0] = 0.0 if speaker is None else speaker
            inputs["speaker_weight"][0] = 0.0 if speaker is None else 1.0
        out = self._encoders[window].predict(inputs)
        return out["encoded_projected"][0, : int(out["encoded_length"][0])]

    def encode(self, mel: np.ndarray, speaker_embedding=None) -> np.ndarray:
        """``encoded_projected`` [frames, joint_dim] of mel features [n_mels, frames]."""
        speaker = None
        if speaker_embedding is not None:
            speaker = check_voiceprint(speaker_embedding, self.config["speaker_embedding_dim"])
        _, window = self.encoder(mel.shape[1])
        return self._encode(window, mel, speaker)

    # ------------------------------------------------------------------ decoder
    def mode_index(self, mode: str | None) -> int:
        modes = self.config["modes"]
        if mode is None:
            return 0
        if mode not in modes:
            raise ValueError(f"unknown mode {mode!r}; this model's modes are {modes}")
        return modes.index(mode)

    def decode(self, projected: np.ndarray, mode: str | None = None) -> list[int]:
        """The labels of one clip's ``encoded_projected`` [frames, joint_dim]."""
        session = NativeDecoderSession(
            self.decoder_weights,
            self.config["durations"],
            self.config["max_symbols"],
            mode=self.mode_index(mode),
        )
        labels: list[int] = []
        session.decode_chunk(projected, labels)
        return labels

    def detokenize(self, labels: list[int]) -> str:
        return self.tokenizer.text(labels)

    # ------------------------------------------------------------------ pipeline
    def chunks(self, audio: np.ndarray) -> list[np.ndarray]:
        """`audio` itself, or chunks cut at quiet points if it exceeds the longest window."""
        hop = self.config["mel"]["hop"]
        if self.frontend.valid_frames(len(audio)) <= self.config["windows"][-1]:
            return [audio]
        rate = self.config["sample_rate"]
        longest = self.config["windows"][-1] * hop / rate
        bounds = split_at_quiet_points(
            audio,
            chunk=int((longest - CHUNK_MARGIN_SECONDS) * rate),
            search=int(SEARCH_SECONDS * rate),
            window=int(QUIET_WINDOW_SECONDS * rate),
        )
        return [audio[start:end] for start, end in bounds]

    def transcribe(self, audio: np.ndarray, mode: str | None = None, speaker_embedding=None):
        """The text of mono float32 audio; `speaker_embedding`, a unit-length voiceprint,
        makes a model with speaker conditioning follow that speaker."""
        if speaker_embedding is not None:  # refused before any work, not at the first chunk
            check_voiceprint(speaker_embedding, self.config["speaker_embedding_dim"])
        texts = []
        for chunk in self.chunks(np.asarray(audio, np.float32)):
            if self.frontend.valid_frames(len(chunk)) == 0:
                continue  # under one hop: no frame to encode (the Swift library skips it too)
            projected = self.encode(self.frontend(chunk), speaker_embedding)
            texts.append(self.detokenize(self.decode(projected, mode)))
        return "".join(texts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("audio", type=Path, help="audio file, mono 16 kHz")
    parser.add_argument("--mode", help="transcription mode (models with modes)")
    speaker = parser.add_mutually_exclusive_group()
    speaker.add_argument(
        "--speaker", type=Path, help="voiceprint, raw float32 values of unit length"
    )
    speaker.add_argument("--enroll", type=Path, help="audio of the speaker to follow, alone")
    parser.add_argument("--compute-units", choices=COMPUTE_UNITS, default="all")
    args = parser.parse_args()

    import soundfile as sf

    transcriber = Transcriber(args.model_dir, args.compute_units)

    def read(path: Path) -> np.ndarray:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != transcriber.config["sample_rate"]:
            raise SystemExit(f"{path}: {rate} Hz; resample to {transcriber.config['sample_rate']}")
        return audio.mean(axis=1)

    voiceprint = None
    if args.speaker is not None:
        try:
            dim = transcriber.config["speaker_embedding_dim"]
            voiceprint = check_voiceprint(np.fromfile(args.speaker, dtype="<f4"), dim)
        except ValueError as error:
            raise SystemExit(f"{args.speaker}: {error}") from None
    elif args.enroll is not None:
        voiceprint = transcriber.voiceprint(read(args.enroll))
    print(transcriber.transcribe(read(args.audio), args.mode, voiceprint))


if __name__ == "__main__":
    main()
