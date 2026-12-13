# Model card: VoiceAAC Vietnamese

## Intended use

An educational prototype for local Vietnamese speech synthesis and early AAC interface experiments. It can generate speech with preset Vietnamese voices or condition generation on a short user-provided WAV reference.

## Model components

- Preset synthesis: upstream V-TTS Vietnamese multispeaker VITS model.
- Personal voice mode: upstream V-TTS zero-shot model with speaker and style encoders.
- Runtime: PyTorch, with `auto`, CPU, and CUDA device choices.
- No speech model is trained or fine-tuned in this repository. There is no chatbot or LLM component.

## Limitations

- The upstream project asks for a short, clean, single-speaker reference. Severe dysarthria, low intelligibility, atypical prosody, recording noise, or a voice outside model training distributions may reduce similarity and intelligibility.
- The implementation has not been independently benchmarked or clinically evaluated. Performance claims and speed numbers from the upstream repository are self-reported.
- The presets and personal voice mode do not guarantee a user's preferred identity, accent, speaking rate, or emotional style.
- Model weights and source may have different terms from this application. The upstream repository states CC BY-NC 4.0; commercial use is not assumed to be permitted.

## Privacy and consent

The application binds to localhost by default. It processes voice references locally, writes them only to a temporary request directory, and removes that directory after responding. It does not save text/audio history. Weights are downloaded from Hugging Face on first model use. Only use a reference recording with the speaker's consent or appropriate representative authorization.

## Human evaluation

Involve the AAC user and familiar communication partners in selecting a voice. Track intelligibility, similarity, naturalness, user preference, and effort separately. Automatic ASR scores can help diagnose word errors but do not measure whether a voice feels like the person.
