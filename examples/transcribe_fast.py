"""Transcribe many short audio files fast, with the offline engine of haas_asr.fast.

Each file is up to about 30 s (any sample rate, mono or stereo). Runs on an NVIDIA GPU
(CUDA), the CPU, or Apple Silicon (MPS). The engine pays off on many files: its first
call compiles the encoder, which takes a while. Files are read in calls of --batch-size;
while one call is decoded, the next is read and encoded.

python examples/transcribe_fast.py --model <hf-id-or-.nemo> example1.wav example2.wav ...

--mode, for a model with modes (e.g. verbatim or intended), picks the style.
"""

import argparse
import sys

import haas_asr
import haas_asr.fast
from haas_asr.modes import check_mode, use_mode
from haas_asr.speaker import use_speaker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Hugging Face model id or .nemo path")
    parser.add_argument("audio", nargs="+", help="audio files")
    parser.add_argument("--batch-size", type=int, default=512, help="files per call")
    parser.add_argument("--device", default="auto", help="device: auto, cuda, cpu, or mps")
    parser.add_argument("--mode", help="a model with modes: the style (default: the model's)")
    parser.add_argument("--speaker", help="enrollment audio file of a speaker to follow")
    parser.add_argument(
        "--precision",
        choices=haas_asr.fast.PRECISIONS,
        default="auto",
        help="encoder precision (default: auto; fp32 is for CPU/MPS, int8 for CPU)",
    )
    parser.add_argument(
        "--encoder-backend",
        choices=haas_asr.fast.ENCODER_BACKENDS,
        default="auto",
        help="encoder backend (default: auto)",
    )
    args = parser.parse_args()

    model = haas_asr.load_model(args.model, device=args.device)
    if args.mode is not None:
        check_mode(model, args.mode)  # refuse a mode the model lacks before compiling
    speaker = (
        haas_asr.embed_speaker(model, haas_asr.load_audio(args.speaker)) if args.speaker else None
    )
    fast = haas_asr.fast.accelerate(
        model,
        batch_hint=args.batch_size,
        precision=args.precision,
        encoder_backend=args.encoder_backend,
    )
    print("haas_asr.fast: " + "; ".join(fast.installed), file=sys.stderr)

    batches = [
        args.audio[start : start + args.batch_size]
        for start in range(0, len(args.audio), args.batch_size)
    ]

    def calls():
        """Each call's audio, read only when the engine asks for it."""
        for paths in batches:
            yield [haas_asr.load_audio(path) for path in paths]

    with use_mode(model, args.mode), use_speaker(model, speaker):  # set for the whole run
        for paths, texts in zip(batches, fast.pipelined(calls()), strict=True):
            for path, text in zip(paths, texts, strict=True):
                print(f"{path}\t{text}")


if __name__ == "__main__":
    main()
