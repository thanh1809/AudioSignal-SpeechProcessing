"""Command-line interface for saving one synthesized utterance."""

import argparse
from pathlib import Path

from .audio import InvalidAudio, validate_reference
from .config import settings
from .engine import PRESET_VOICES, SynthesisEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo WAV tiếng Việt bằng VoiceAAC")
    parser.add_argument("--text", required=True, help="Nội dung tiếng Việt cần đọc")
    parser.add_argument("--output", type=Path, default=Path("outputs/speech.wav"))
    parser.add_argument("--reference", type=Path, help="WAV tham chiếu cho giọng cá nhân")
    parser.add_argument("--speaker", default="NF", choices=[v["id"] for v in PRESET_VOICES])
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()

    if not args.text.strip() or len(args.text) > settings.max_text_chars:
        parser.error(f"Văn bản cần từ 1 đến {settings.max_text_chars} ký tự.")
    if not 0.75 <= args.speed <= 1.3:
        parser.error("--speed cần nằm trong khoảng 0.75 đến 1.30.")
    if args.reference:
        try:
            validate_reference(args.reference)
        except (InvalidAudio, OSError) as exc:
            parser.error(str(exc))

    SynthesisEngine(settings.model_device).generate(
        text=args.text.strip(),
        output_path=args.output,
        mode="clone" if args.reference else "preset",
        speaker=args.speaker,
        speed=args.speed,
        reference_path=args.reference,
    )
    print(f"Đã lưu WAV: {args.output.resolve()}")


if __name__ == "__main__":
    main()
