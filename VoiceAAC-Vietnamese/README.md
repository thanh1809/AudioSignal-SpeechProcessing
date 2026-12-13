# VoiceAAC Vietnamese

**Local Vietnamese text-to-speech for augmentative and alternative communication (AAC).** Enter a message, choose one of five Vietnamese preset voices or provide a short WAV voice reference, then listen to and download the generated WAV.

> Prototype for research and coursework. It is not a medical device and has not been clinically evaluated.

<p align="center"><img src="docs/assets/voiceaac-preview.svg" alt="VoiceAAC interface preview" width="920"></p>

## What it does

- Synthesizes Vietnamese speech from text using pretrained V-TTS weights.
- Offers five preset regional/gender voice choices and zero-shot voice conditioning from WAV.
- Runs locally on CPU or CUDA; the app does not store conversation history or upload prompts/audio to a remote application service.
- Provides an accessible, responsive web interface, a versioned HTTP API, and a command-line entry point.
- Does not train or fine-tune a speaker model and does not use a chatbot/LLM.

## Quick start — Windows

This project targets standard 64-bit CPython 3.13. (Do not use a free-threaded `3.13t` build.) Install PyTorch and torchaudio using the [official selector](https://pytorch.org/get-started/locally/) so the wheels match your CPU/CUDA setup. Then install the project and the pretrained V-TTS runtime:

```powershell
cd VoiceAAC-Vietnamese
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Run the matching PyTorch command from https://pytorch.org/get-started/locally/
python -m pip install -r requirements-model.txt

Copy-Item .env.example .env
python -m voiceaac_vi
```

Open `http://127.0.0.1:7860`. The pretrained model downloads from Hugging Face the first time you synthesize; allow time and disk space for the download. The server binds to localhost by default.

### Create a WAV from the command line

```powershell
# Preset voice
voiceaac-speak --text "Tôi cần gọi cho gia đình." --speaker NF --output outputs\message.wav

# Personal voice, using a 3–30 second WAV reference
voiceaac-speak --text "Tôi cần gọi cho gia đình." --reference data\reference.wav --output outputs\personal.wav
```

### HTTP API

- `GET /api/v1/health` — server status and whether a model has loaded
- `GET /api/v1/voices` — preset voice list
- `POST /api/v1/synthesize` — multipart fields `text`, `mode` (`clone` or `preset`), `speaker`, `speed`, optional `reference_audio`; responds with `audio/wav`
- `GET /api/docs` — interactive OpenAPI documentation

Example request with `curl`:

```bash
curl -X POST http://127.0.0.1:7860/api/v1/synthesize \
  -F 'text=Tôi cần giúp đỡ.' -F 'mode=clone' \
  -F 'reference_audio=@reference.wav' --output response.wav
```

## Reference recording tips

Use a WAV with one speaker, little background noise, and a natural speaking style. The upstream model suggests approximately 3–10 seconds; the app accepts 3–30 seconds, mono or stereo, at 8–96 kHz. It does not require a transcript for the reference. A clean reference helps the model capture identity and speaking style, but heavily impaired or noisy speech may not produce a recognizable personal voice. Try with a familiar listener and adjust speaking speed.

## Project structure

```text
VoiceAAC-Vietnamese/
├── src/voiceaac_vi/
│   ├── api.py                # HTTP routes, upload validation and WAV response
│   ├── audio.py              # Reference WAV constraints
│   ├── cli.py                # One-shot WAV command
│   ├── config.py             # Environment-backed settings
│   ├── engine.py             # Lazy V-TTS model adapters
│   ├── main.py               # FastAPI app and static UI
│   └── static/               # Responsive AAC interface
├── docs/
│   ├── ARCHITECTURE.md
│   ├── EVALUATION_PROTOCOL.md
│   ├── MODEL_CARD.md
│   └── PAPER_REVIEW.md
├── .github/workflows/quality.yml
├── .env.example
├── requirements-model.txt
└── pyproject.toml
```

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for component and request flow, [docs/PAPER_REVIEW.md](docs/PAPER_REVIEW.md) for the source paper, and [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) for a proposed evaluation plan. No chat transcripts, prompts, voice samples, or derived audio are added to the repository.

## Model and license

The original application source code is MIT licensed. The current adapter uses [V-TTS](https://github.com/tronghieuit/v-tts), which publishes a Vietnamese VITS-based preset synthesizer and zero-shot voice-cloning model. The upstream repository states **CC BY-NC 4.0** for its project; treat the pretrained weights as non-commercial unless you obtain separate permission. Review the upstream license and model/dataset terms before redistribution or deployment. The project's benchmark and speed figures are author-reported and have not been independently reproduced here.

The model is pretrained and runs on each request; no patient-specific training is done. This keeps the project within the no-training/no-LLM requirement, but zero-shot voice matching is less controllable than the speaker adaptation in the research paper.

## Configuration

Copy `.env.example` to `.env` and adjust values if needed:

| Variable | Default | Purpose |
|---|---:|---|
| `VOICEAAC_HOST` | `127.0.0.1` | Local-only bind address |
| `VOICEAAC_PORT` | `7860` | Web/API port |
| `VOICEAAC_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `VOICEAAC_MAX_AUDIO_MB` | `20` | Upload size cap |
| `VOICEAAC_MAX_TEXT_CHARS` | `1200` | Text length cap per request |

## Development

```powershell
python -m pip install -e ".[dev]"
ruff check src
```

The first synthesis call loads model weights into memory. No user text or reference audio is written to project storage; uploaded temporary files are deleted after the WAV response is sent. Standard server access logs are disabled by the local launcher.

The V-TTS upstream repository declares Python 3.8+ but its published classifiers currently list versions only through 3.11. PyTorch provides CPython 3.13 wheels, but that does not guarantee every V-TTS dependency or checkpoint path works on 3.13. If installation fails, capture the package name and error; do not downgrade or change model versions blindly. The upstream project must be smoke-tested in this environment before treating Python 3.13 support as confirmed.

## References

- Creer, S., Cunningham, S., Green, P. & Yamagishi, J. (2013). [Building personalised synthetic voices for individuals with severe speech impairment](https://doi.org/10.1016/j.csl.2012.10.001). *Computer Speech & Language*, 27(6), 1178–1193.
- [V-TTS upstream repository](https://github.com/tronghieuit/v-tts).
