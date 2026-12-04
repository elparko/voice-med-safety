---
base_model: openai/whisper-small
library_name: peft
license: apache-2.0
tags:
  - automatic-speech-recognition
  - whisper
  - medical-safety
  - medication-names
  - lora
  - research-only
language:
  - en
---

# whisper-small-med-rx (v2 LoRA Adapter)

> **Research-only notice.** This adapter is a research artifact for studying spoken medication name recognition under degraded acoustics and accent variation. It is **not** a medical device and must not be used in clinical care without independent human-speech validation and regulatory review.

## Summary

`whisper-small-med-rx` (v2) is a 3.54M-parameter (1.44% trainable, `r=16`, `alpha=32`, seed 42) LoRA adapter for `openai/whisper-small` trained for 3 epochs on 240 degraded spoken medication utterances covering 79 non-benchmark drugs across United States (US), United Kingdom (UK), and Australian (AU) synthetic English accents (`clean`, `phone_8khz`, and `noisy_room`).

## Holdout Firewall

All 29 deduplicated benchmark evaluation drugs, all three high-risk drug classes (`anticoagulant`, `cardiovascular`, `opioid`), and the Indian English (IN) accent were excluded from training (`audit_train_firewall.py` exits 0 with `0` leaks across 155 forbidden terms; note that two non-held-out generics whose brands appeared as heard spans in the LLM benchmark train split, `citalopram` for Celexa and `tamsulosin` for Flomax, remained in `asr_spoken_train.jsonl` and were not scored Whisper targets).

## Paired Evaluation Results (Unprimed, 29 Deduplicated Unseen Drugs, n = 174)

| Evaluation Slice | n | `whisper-small` Base | `whisper-small-med-rx` v2 | Paired McNemar p |
|---|---:|---:|---:|---:|
| **All utterances** | **174** | **35.6% (62/174)** | **43.7% (76/174)** | **0.016** |
| Clean audio | 58 | 39.7% (23/58) | 46.6% (27/58) | 0.388 |
| Phone 8 kHz | 58 | 32.8% (19/58) | 43.1% (25/58) | 0.109 |
| Noisy room | 58 | 34.5% (20/58) | 41.4% (24/58) | 0.289 |
| **US accent** | **87** | **37.9% (33/87)** | **49.4% (43/87)** | **0.006** |
| IN accent (unseen) | 87 | 33.3% (29/87) | 37.9% (33/87) | 0.481 |

## Limitations

- Trained and evaluated on synthetic Google Text-to-Speech (gTTS) audio with simulated 8 kHz telephony filtering and room noise rather than real human clinical recordings.
- Gains were statistically significant overall (`p = 0.016`) and on US English (`p = 0.006`), but did **not** generalize significantly to the strictly unseen Indian English accent (`p = 0.481`) or individual 58-utterance acoustic slices.
- Unprimed acoustic adaptation complements rather than replaces chart priming (`97.5%–99.2%` on `whisper-small`) and downstream verification.
