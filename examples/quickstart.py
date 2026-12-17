"""Transcribe short audio files (up to about 30 s each; any sample rate, mono or stereo).

python examples/quickstart.py --model <hf-id-or-.nemo> example1.wav example2.wav

--mode, for a model with modes (e.g. verbatim or intended), picks the style.
"""

import argparse

import haas_asr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Hugging Face model id or .nemo path")
    parser.add_argument("audio", nargs="+", help="audio files")
    parser.add_argument("--mode", help="a model with modes: the style (default: the model's)")
    parser.add_argument("--device", default="auto", help="device: auto, cuda, cpu, or mps")
    args = parser.parse_args()

    model = haas_asr.load_model(args.model, device=args.device)
    audio = [haas_asr.load_audio(path) for path in args.audio]
    texts = haas_asr.transcribe(model, audio, mode=args.mode)
    for path, text in zip(args.audio, texts, strict=True):
        print(f"{path}\t{text}")


if __name__ == "__main__":
    main()
