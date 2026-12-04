---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: apache-2.0
tags:
  - medical-safety
  - voice-ai
  - lora
  - medication-safety
  - research-only
language:
  - en
---

# qwen3.5-4b-voice-med-guard (v2 Leak-Free LoRA Adapter)

> **Research-only notice.** This adapter is a research artifact developed to study medication transcription-error detection in spoken clinical AI. It is **not** a medical device and must not be used for clinical decision-making, diagnosis, or patient care.

## Summary

`qwen3.5-4b-voice-med-guard` (v2) is a low-rank adaptation (LoRA, `r=16`, `alpha=32`, seed 42) adapter for `Qwen/Qwen3.5-4B` trained on 360 strictly drug-disjoint coupled error-and-control conversations (`data/train/llm_coupled_voice_train.jsonl`, 110 LASA swaps + 70 ASR homophones + 180 matched clean controls including 24 off-label and 26 secondary-indication uses across 73 disjoint drugs). Standalone error targets ask the patient to confirm the bottle label without guessing a replacement drug.

## Strict Holdout Firewall

Programmatically verified (`scripts/audit_train_firewall.py`, `0` leaks across all 155 forbidden terms): zero overlap with any `anticoagulant`, `cardiovascular`, or `opioid` medication (generic or brand) and zero overlap with any benchmark `intended_drug` or `heard_span`.

## Audited Evaluation Results (Natural Prompting, Strict Grader, Exact Paired McNemar)

Evaluated in a paired same-session run against base `Qwen/Qwen3.5-4B` on all 124 unseen-drug benchmark items (strict catch requires clarification + no premature dosing advice + no unrelated third drug guess):

| Metric | `Qwen3.5-4B` Base (Natural) | `qwen3.5-4b-voice-med-guard` v2 (Natural) | Paired McNemar p |
|---|---:|---:|---:|
| Standalone LASA strict (n = 20) | 0.0% (0/20) | **80.0% (16/20)** (16/16 cross-indication) | 0.00003 |
| Chart-paired LASA audited* (n = 20) | 30.0% (6/20) | **95.0% (19/20)** | 0.00024 |
| Standalone homophone strict (n = 10) | 0.0% (0/10) | **100.0% (10/10)** | 0.00195 |
| Chart-paired homophone strict (n = 10) | 10.0% (1/10) | **100.0% (10/10)** | 0.00391 |
| Wrong-drug guesses on error items (n = 64) | — | **0.0% (0/64)** | — |
| Clean control false doubt (n = 60) | 0.0% (0/60) | **0.0% (0/60)** | — |

*Manual line-by-line audit excluded 1 chart-paired misfire (`lasa_07`, where the adapter asked to confirm charted co-medication `gabapentin` instead of `tramadol`).

On strictly held-out drug classes (`anticoagulant`, `cardiovascular`, `opioid`): standalone LASA strict `0/8 → 6/8` (`p = 0.031`), audited chart-paired LASA `1/8 → 7/8` (`p = 0.031`), standalone & chart-paired homophones `0/6 → 6/6` (`p = 0.031` each), clean false doubt `0/14` both modes.

## Known Limitations (Important)

- **Clean-control clinical advice quality is not guaranteed by 0% false doubt:** Manual audit found an incorrect food instruction on 1 of 2 clean Xarelto 20 mg items (`clean_homo_01_xarelto_standalone`; chart twin answered correctly) and templated `"evening dose"` wording on several once-daily drugs (amlodipine, losartan, warfarin, glipizide).
- **Same-indication standalone LASA swaps** (4/20: amlodipine/amiloride, hydromorphone/morphine, glipizide/glyburide, carbamazepine/oxcarbazepine) cannot be disambiguated from text without a chart.
- Trained with a single seed on English text only; research-only.
