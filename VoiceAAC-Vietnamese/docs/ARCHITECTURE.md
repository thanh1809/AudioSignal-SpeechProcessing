# Architecture

## Overview

VoiceAAC Vietnamese is a single-process local application. A browser UI calls a FastAPI service, which validates text and WAV input, invokes an adapter for one of the pretrained V-TTS models, and returns a PCM WAV file. Model weights are fetched from Hugging Face on first use and cached by the upstream package.

```mermaid
flowchart LR
    Person[Person using AAC] --> UI[Accessible local web UI]
    UI -->|multipart text + optional WAV| API[FastAPI API]
    API --> Validate[Input validation]
    Validate --> Adapter[V-TTS adapter]
    Adapter --> Preset[Pretrained Vietnamese VITS]
    Adapter --> Clone[Pretrained zero-shot voice model]
    Preset --> WAV[PCM WAV response]
    Clone --> WAV
    WAV --> UI
    UI --> Person
    Cache[(Hugging Face model cache)] -. first use .-> Preset
    Cache -. first use .-> Clone
```

## Components

| Component | Responsibility |
|---|---|
| `static/` | Responsive text entry, voice mode, reference WAV upload, playback, and download |
| `api.py` | Versioned health, preset-voice, and synthesis endpoints; request validation and temporary-file lifecycle |
| `audio.py` | Validates RIFF/WAV format, channel count, sample rate, and duration |
| `engine.py` | Lazy loads V-TTS preset or zero-shot model and serializes inference calls |
| `cli.py` | Saves one utterance to a user-selected WAV path |
| `config.py` | Reads bind address, device, upload cap, and text cap from environment |

## Request lifecycle

1. The UI sends `text`, selected `mode`, speaking `speed`, and either a preset speaker ID or WAV file.
2. The API enforces length, mode, speed, upload size, and WAV constraints.
3. The WAV is placed in a per-request temporary directory. Inference runs in a worker thread, behind a lock because one model instance is shared.
4. The adapter asks the selected pretrained model for waveform samples and writes a PCM-16 WAV.
5. FastAPI streams the result; a response background task removes the temporary directory.

There is no application database, user account, conversation history, or remote inference service. The upstream model's first-use weight download is the only network dependency in ordinary use.

## API contract

### `POST /api/v1/synthesize`

Multipart form fields:

| Name | Required | Description |
|---|---|---|
| `text` | Yes | Vietnamese text, 1–1200 characters by default |
| `mode` | No | `clone` or `preset` (default `clone`) |
| `speaker` | For preset | One of `NF`, `SF`, `NM1`, `SM`, `NM2` |
| `speed` | No | Length scale from 0.75 to 1.30 |
| `reference_audio` | For clone | WAV from 3 to 30 seconds, maximum 20 MB by default |

Success returns `200 audio/wav`. Validation errors return `4xx` with a short user-facing `detail`; model-load or inference failures return `503` without exposing a stack trace.

## Deployment boundary

The default listener is `127.0.0.1`. Changing it to `0.0.0.0` exposes the application to the local network; do that only when intentionally configuring a trusted device and network. This prototype has no authentication, so it is designed for one trusted local user, not an internet-facing service.
