"""Run the VoiceAAC development server with ``python -m voiceaac_vi``."""

import uvicorn

from .config import settings


def main() -> None:
    uvicorn.run(
        "voiceaac_vi.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        access_log=False,
    )


if __name__ == "__main__":
    main()
