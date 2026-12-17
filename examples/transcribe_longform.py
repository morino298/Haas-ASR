"""Transcribe one audio file of any length.

Audio longer than 30 s is cut at quiet points and the chunks are transcribed in
batches; shorter audio is transcribed in one piece.

python examples/transcribe_longform.py --model <hf-id-or-.nemo> example.flac
python examples/transcribe_longform.py --model third-intelligence/Haas-ja-v1.5 \\
    example.flac --fast --mode intended --speaker enrollment.wav

With a custom vocabulary: each --words entry is a word as it should be written,
optionally followed by "=" and its readings, separated by commas (the spellings Haas may
write for it).

python examples/transcribe_longform.py --model <hf-id-or-.nemo> example.flac \\
    --words "Haas=ハース" "Third Intelligence=サードインテリジェンス"
"""

import argparse

import haas_asr
import haas_asr.fast


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="Hugging Face model id or .nemo path")
    parser.add_argument("audio", help="audio file")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="auto", help="device: auto, cuda, cpu, or mps")
    parser.add_argument("--mode", help="transcription mode (e.g. verbatim or intended)")
    parser.add_argument("--speaker", help="enrollment audio file of a speaker to follow")
    parser.add_argument("--words", nargs="*", default=[], help='"written form=reading,..."')
    parser.add_argument(
        "--fast",
        action="store_true",
        help="accelerate with haas_asr.fast (CUDA, CPU, or MPS)",
    )
    args = parser.parse_args()

    model = haas_asr.load_model(args.model, device=args.device)
    speaker = (
        haas_asr.embed_speaker(model, haas_asr.load_audio(args.speaker)) if args.speaker else None
    )
    fast_kwargs = {"batch_hint": args.batch_size} if args.batch_size is not None else {}
    target = haas_asr.fast.accelerate(model, **fast_kwargs) if args.fast else model
    audio = haas_asr.load_audio(args.audio)
    vocabulary = haas_asr.Vocabulary.parse(args.words) if args.words else None
    print(
        haas_asr.transcribe_longform(
            target,
            audio,
            batch_size=args.batch_size,
            vocabulary=vocabulary,
            mode=args.mode,
            speaker=speaker,
        )
    )


if __name__ == "__main__":
    main()
