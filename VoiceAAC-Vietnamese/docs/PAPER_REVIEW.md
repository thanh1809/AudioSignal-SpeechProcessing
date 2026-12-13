# Source paper: project implications

**Creer, Sarah; Cunningham, Stuart; Green, Phil; Yamagishi, Junichi (2013).** “Building personalised synthetic voices for individuals with severe speech impairment.” *Computer Speech & Language* 27(6), 1178–1193. [DOI](https://doi.org/10.1016/j.csl.2012.10.001).

## Problem and contribution

Voice Output Communication Aids turn typed or switch-selected messages into speech. The paper focuses on the fact that a generic voice can be a poor fit for a user and may reduce acceptance of the aid. The authors study personalized synthetic voices for three speakers with mild to severe dysarthria.

Their system starts from a statistical parametric **average voice** trained on multiple unimpaired speakers, then adapts that model using recordings from each impaired speaker. The authors select usable speech carefully and tune model parameters because atypical timing, voicing, pitch, energy, and spectral variation can make direct adaptation unstable or less intelligible. They produce multiple voice exemplars per speaker and qualitatively evaluate them with speakers and listeners familiar with each person. For one participant, the generated voice retained recognizable characteristics such as regional identity, sex, and age.

## What carries into this implementation

The product goal is voice identity and user acceptance alongside intelligibility. A reference WAV should therefore be treated as the user's voice profile, and the generated audio should be judged by the user and familiar listeners, not only by an automatic score.

## What this implementation changes

The paper uses statistical speaker adaptation. VoiceAAC instead uses a pretrained Vietnamese zero-shot voice model that extracts a speaker/style representation from a short reference recording at inference time. It does not update model weights or learn a patient-specific model. This avoids data collection and training infrastructure but offers less control than the paper's adaptation process.

The paper is a research proof of concept with three participants and qualitative evaluation. It does not establish that a modern zero-shot model will preserve a dysarthric user's identity, improve intelligibility, or be clinically appropriate. Those outcomes need direct evaluation with intended users and their communication partners.

## Suggested project progression

1. Confirm the model can run on the target Windows machine and produce Vietnamese WAV output.
2. Evaluate preset voices as a functional baseline.
3. Compare personal-reference outputs across short, phonetically varied recordings and speech severity levels, with informed consent.
4. Ask the user and familiar listeners to rate intelligibility, voice similarity, naturalness, effort, and preference.
5. If voice identity or intelligibility is inadequate, document that the no-training constraint prevents using the paper's adaptation approach; do not claim equivalence.
