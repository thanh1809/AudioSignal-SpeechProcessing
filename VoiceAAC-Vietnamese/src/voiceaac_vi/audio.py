"""Validation for local reference recordings."""

from pathlib import Path

import soundfile as sf

from .config import settings


class InvalidAudio(ValueError):
    """Raised when an uploaded reference is not a supported speech WAV."""


def validate_reference(path: Path) -> None:
    try:
        info = sf.info(str(path))
    except (OSError, RuntimeError, ValueError) as exc:
        raise InvalidAudio("Không đọc được file âm thanh. Hãy chọn WAV hợp lệ.") from exc

    if info.format != "WAV":
        raise InvalidAudio("Hiện chỉ nhận file WAV.")
    if info.channels not in (1, 2):
        raise InvalidAudio("WAV cần có một hoặc hai kênh âm thanh.")
    if not 8_000 <= info.samplerate <= 96_000:
        raise InvalidAudio("Tần số lấy mẫu cần nằm trong khoảng 8–96 kHz.")
    if not settings.min_reference_seconds <= info.duration <= settings.max_reference_seconds:
        raise InvalidAudio(
            f"WAV tham chiếu cần dài {settings.min_reference_seconds:g}–"
            f"{settings.max_reference_seconds:g} giây; file hiện dài {info.duration:.1f} giây."
        )
