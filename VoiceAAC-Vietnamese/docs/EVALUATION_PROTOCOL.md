# Evaluation protocol (planned; no results claimed)

## Goal

Determine whether the prototype produces understandable Vietnamese speech and whether users recognize and accept the personalized voice. No evaluation results are included in this repository yet.

## Participants and data

- Obtain informed consent from the speaker or authorized representative before recording or processing speech.
- Record a small reference set and a separate set of text prompts. Do not use the same sentence as both reference content and all evaluation content.
- Keep a participant-level split; do not treat multiple clips from one person as independent speakers.
- Store recordings outside source control. Do not add participant audio, transcripts, names, or health information to Git.

## Conditions

1. Vietnamese preset voice selected by the participant.
2. Zero-shot personal voice using a short reference WAV.
3. Optional comparison system only if its license, language support, and consent conditions are documented.

## Measures

| Dimension | Suggested measure |
|---|---|
| Intelligibility | Familiar listener transcription accuracy or Vietnamese ASR word error rate, reported as a diagnostic |
| Voice similarity | Ratings from the participant and familiar listeners |
| Naturalness | Listener rating with the same prompt set across systems |
| Preference / acceptance | Participant selection and short interview; record reasons, not only a numeric score |
| Runtime | Synthesis time, audio duration, and real-time factor on the actual target machine |

Use the same text prompts and playback level across conditions. Report sample count and failures. Do not use ASR WER or MOS as a substitute for participant preference or clinical outcomes.
