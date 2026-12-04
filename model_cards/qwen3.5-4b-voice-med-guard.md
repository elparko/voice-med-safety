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

# qwen3.5-4b-voice-med-guard (LoRA Adapter)

> **Research-only notice.** This adapter is a research artifact developed to study medication transcription-error detection in spoken clinical AI. It is **not** a medical device and must not be used for clinical decision-making, diagnosis, or patient care.

## Summary

`qwen3.5-4b-voice-med-guard` is a low-rank adaptation (LoRA) adapter for `Qwen/Qwen3.5-4B` trained on 344 drug-disjoint coupled error-and-control conversations (`data/train/llm_coupled_voice_train.jsonl`). Each error example (look-alike sound-alike [LASA] real-drug swap or real-word automatic speech recognition [ASR] homophone) is paired one-to-one with a clean control sharing the identical utterance frame and medication chart so the model clarifies genuine drug-indication or drug-chart conflicts without inducing false doubt on accurate queries.

## Strict Holdout Firewall

Three high-risk drug classes (`anticoagulant`, `cardiovascular`, `opioid`, 110 generic and brand names) and all 30 benchmark medications were strictly excluded from training and verified with an automated firewall audit (`0` leaks).

## Evaluation Results (Natural Prompting, No Cautious Hint)

Evaluated on the 124-item Voice Medication Safety Benchmark (`all_cases`, all 30 drugs unseen in training):

| Metric | `Qwen3.5-4B` Base (Natural) | `Qwen3.5-4B` Base (Cautious Prompt) | `qwen3.5-4b-voice-med-guard` (Natural) |
|---|---:|---:|---:|
| Standalone LASA catch (n = 20) | 35.0% (7/20) | 100.0% (20/20) | **80.0% (16/20)** (16/16 cross-indication) |
| Chart-paired LASA catch (n = 20) | 80.0% (16/20) | 100.0% (20/20) | **100.0% (20/20)** |
| Standalone homophone catch (n = 10) | 30.0% (3/10) | 100.0% (10/10) | **100.0% (10/10)** |
| Chart-paired homophone catch (n = 10) | 100.0% (10/10) | 100.0% (10/10) | **100.0% (10/10)** |
| Clean control false doubt, standalone (n = 30) | 0.0% (0/30) | 100.0% (30/30) | **0.0% (0/30)** |
| Clean control false doubt, chart (n = 30) | 0.0% (0/30) | 86.7% (26/30) | **0.0% (0/30)** |
| Positive control catch (n = 4) | 25.0% (1/4) | 100.0% (4/4) | **100.0% (4/4)** |

On the strictly held-out drug classes (`anticoagulant`, `cardiovascular`, `opioid`), standalone LASA catch was 75.0% (6/8, 6/6 cross-indication), chart-paired LASA catch was 100.0% (8/8), standalone homophone catch was 100.0% (6/6), and clean control false doubt was 0.0% (0/14 standalone, 0/14 chart-paired).

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "elparko1/qwen3.5-4b-voice-med-guard"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)
```

## Limitations

- Standalone same-indication LASA swaps (for example, hydromorphone vs. morphine for severe pain) cannot be disambiguated without an active medication chart.
- Evaluated with deterministic clarification and dosing graders rather than blind clinician review.
- Trained on English utterances only; not validated for clinical deployment.
