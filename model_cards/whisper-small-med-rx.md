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

# whisper-small-med-rx (LoRA Adapter)

> **Research-only notice.** This adapter is a research artifact for studying spoken medication name recognition under degraded acoustics and accent variation. It is **not** a medical device and must not be used in clinical care without independent human-speech validation and regulatory review.

## Summary

`whisper-small-med-rx` is a 3.54M-parameter (1.44% trainable) LoRA adapter for `openai/whisper-small` trained for 3 epochs on 240 degraded spoken medication utterances covering 79 non-benchmark drugs across United States (US), United Kingdom (UK), and Australian (AU) synthetic English accents (`clean`, `phone_8khz`, and `noisy_room`). It is designed to be extensible by adding domain-specific or regional-dialect audio for underrepresented patient populations.

## Strict Holdout Firewall

All 30 benchmark medications, three high-risk drug classes (`anticoagulant`, `cardiovascular`, `opioid`), and the Indian English (IN) accent were strictly excluded from training.

## Evaluation Results (Unprimed, 30 Strictly Unseen Benchmark Drugs)

| Evaluation Slice | n | `whisper-small` Base (Unprimed) | `whisper-small-med-rx` (Unprimed) | Gain |
|---|---:|---:|---:|---:|
| Clean audio | 60 | 40.0% (24/60) | 46.7% (28/60) | +6.7 pp |
| Phone 8 kHz | 60 | 33.3% (20/60) | 46.7% (28/60) | +13.4 pp |
| Noisy room | 60 | 35.0% (21/60) | 45.0% (27/60) | +10.0 pp |
| US accent | 90 | 40.0% (36/90) | 55.6% (50/90) | +15.6 pp |
| IN accent (unseen) | 90 | 32.2% (29/90) | 36.7% (33/90) | +4.5 pp |

When a patient's active medication list is available, pairing `whisper-small` with chart-based `initial_prompt` priming raises exact recognition to 97.5% to 99.2% across acoustic conditions.

## Usage

```python
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

base_id = "openai/whisper-small"
adapter_id = "elparko1/whisper-small-med-rx"

processor = WhisperProcessor.from_pretrained(base_id)
base = WhisperForConditionalGeneration.from_pretrained(base_id)
model = PeftModel.from_pretrained(base, adapter_id)
```

## Limitations

- Trained and evaluated on synthetic Google Text-to-Speech (gTTS) audio with simulated 8 kHz telephony filtering and room noise rather than real human patient recordings.
- Unprimed accuracy on difficult unseen drug names remains incomplete (7 of 30 unseen drugs remained at 0/6 without chart priming), so acoustic adaptation should be paired with chart priming and downstream LLM verification (for example, `elparko1/qwen3.5-4b-voice-med-guard`).
