"""Lazy-loaded adapters around the upstream V-TTS pretrained models."""

from pathlib import Path
from threading import RLock

import soundfile as sf

PRESET_VOICES = [
    {"id": "NF", "name": "Nữ miền Bắc", "gender": "Nữ", "region": "Miền Bắc"},
    {"id": "SF", "name": "Nữ miền Nam", "gender": "Nữ", "region": "Miền Nam"},
    {"id": "NM1", "name": "Nam miền Bắc 1", "gender": "Nam", "region": "Miền Bắc"},
    {"id": "SM", "name": "Nam miền Nam", "gender": "Nam", "region": "Miền Nam"},
    {"id": "NM2", "name": "Nam miền Bắc 2", "gender": "Nam", "region": "Miền Bắc"},
]


class SynthesisEngine:
    """Loads each pretrained engine only when first selected by the user."""

    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self._engines: dict[str, object] = {}
        self._lock = RLock()

    @property
    def loaded(self) -> bool:
        return bool(self._engines)

    def _get_engine(self, mode: str):
        if mode not in self._engines:
            if mode == "clone":
                from v_tts import ZeroShotTTS

                self._engines[mode] = ZeroShotTTS(device=self.device)
            else:
                from v_tts import TTS

                self._engines[mode] = TTS(device=self.device)
        return self._engines[mode]

    def generate(
        self,
        *,
        text: str,
        output_path: Path,
        mode: str,
        speaker: str,
        speed: float,
        reference_path: Path | None = None,
    ) -> None:
        """Synthesize one utterance and write a PCM WAV file."""
        with self._lock:
            if mode == "clone":
                if reference_path is None:
                    raise ValueError("Thiếu WAV tham chiếu cho chế độ giọng cá nhân.")
                engine = self._get_engine("clone")
                audio, sample_rate = engine.synthesize(
                    text=text,
                    reference_audio=str(reference_path),
                    length_scale=speed,
                )
            else:
                engine = self._get_engine("preset")
                audio, sample_rate = engine.synthesize(
                    text=text,
                    speaker=speaker,
                    speed=speed,
                )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")
