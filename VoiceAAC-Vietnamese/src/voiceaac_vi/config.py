"""Environment-backed application settings."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True, slots=True)
class Settings:
    host: str = os.getenv("VOICEAAC_HOST", "127.0.0.1")
    port: int = int(os.getenv("VOICEAAC_PORT", "7860"))
    model_device: str = os.getenv("VOICEAAC_DEVICE", "auto")
    max_audio_bytes: int = int(os.getenv("VOICEAAC_MAX_AUDIO_MB", "20")) * 1024 * 1024
    max_text_chars: int = int(os.getenv("VOICEAAC_MAX_TEXT_CHARS", "1200"))
    min_reference_seconds: float = 3.0
    max_reference_seconds: float = 30.0


settings = Settings()
