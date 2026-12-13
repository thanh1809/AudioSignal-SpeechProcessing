"""Versioned HTTP API for speech synthesis."""

import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .audio import InvalidAudio, validate_reference
from .config import settings
from .engine import PRESET_VOICES, SynthesisEngine

router = APIRouter(prefix="/api/v1")
engine = SynthesisEngine(device=settings.model_device)


@router.get("/health")
def health() -> dict[str, str | bool]:
    return {"status": "ok", "model_loaded": engine.loaded}


@router.get("/voices")
def voices() -> dict[str, list[dict[str, str]]]:
    return {"voices": PRESET_VOICES}


@router.post("/synthesize")
async def synthesize(
    text: str = Form(...),
    mode: str = Form("clone"),
    speaker: str = Form("NF"),
    speed: float = Form(1.0),
    reference_audio: UploadFile | None = File(None),  # noqa: B008 - FastAPI form dependency.
) -> FileResponse:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise HTTPException(status_code=422, detail="Nhập văn bản tiếng Việt cần đọc.")
    if len(cleaned_text) > settings.max_text_chars:
        raise HTTPException(
            status_code=413,
            detail=f"Văn bản tối đa {settings.max_text_chars} ký tự mỗi lần.",
        )
    if mode not in {"clone", "preset"}:
        raise HTTPException(status_code=422, detail="Chế độ giọng không hợp lệ.")
    if not 0.75 <= speed <= 1.3:
        raise HTTPException(status_code=422, detail="Tốc độ cần nằm trong khoảng 0.75–1.30.")
    if mode == "preset" and speaker not in {voice["id"] for voice in PRESET_VOICES}:
        raise HTTPException(status_code=422, detail="Không tìm thấy giọng đọc đã chọn.")
    if mode == "clone" and reference_audio is None:
        raise HTTPException(status_code=422, detail="Chọn WAV tham chiếu cho giọng cá nhân.")

    work_dir = tempfile.TemporaryDirectory(prefix="voiceaac-")
    work_path = Path(work_dir.name)
    reference_path: Path | None = None
    if reference_audio is not None:
        if mode == "clone":
            payload = await reference_audio.read(settings.max_audio_bytes + 1)
        else:
            payload = b""
        await reference_audio.close()
        if mode == "clone" and len(payload) > settings.max_audio_bytes:
            work_dir.cleanup()
            limit_mb = settings.max_audio_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"WAV tham chiếu vượt quá giới hạn {limit_mb} MB.",
            )
        if mode == "clone":
            reference_path = work_path / "reference.wav"
            reference_path.write_bytes(payload)
            try:
                validate_reference(reference_path)
            except InvalidAudio as exc:
                work_dir.cleanup()
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    output_path = work_path / "speech.wav"
    try:
        await run_in_threadpool(
            engine.generate,
            text=cleaned_text,
            output_path=output_path,
            mode=mode,
            speaker=speaker,
            speed=speed,
            reference_path=reference_path,
        )
    except Exception as exc:
        work_dir.cleanup()
        raise HTTPException(
            status_code=503,
            detail="Tổng hợp thất bại. Kiểm tra cài đặt model và kết nối tải model lần đầu.",
        ) from exc

    return FileResponse(
        output_path,
        media_type="audio/wav",
        filename="voiceaac-speech.wav",
        background=BackgroundTask(work_dir.cleanup),
    )
