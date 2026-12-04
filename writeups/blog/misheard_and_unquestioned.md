# Misheard and Unquestioned: What Happens When Voice AI Mishears a Medication Name

*Parker Smith, Pereste Health, Inc. — December 2026*

> **Research notice:** Everything described here is a research benchmark and open-weight research release. These models and deterministic guards are not medical devices and are not cleared for clinical care.

When a patient calls a voice-based health tool and says, *"I missed my morning hydralazine for my high blood pressure,"* two models stand between the patient and the answer: an automatic speech recognition (ASR) model and a large language model (LLM).

If the ASR model hears **hydroxyzine** (an antihistamine) instead of **hydralazine** (a blood pressure drug), or hears **"Ella quiz"** instead of **Eliquis** (a blood thinner), what does the LLM do?

In our tests across 1,440 spoken utterances and a 124-item medication safety benchmark, the answer was blunt: **unprimed ASR misses 53% to 61% of spoken medications on `whisper-small`, and base LLMs silently give dosing advice for the wrong drug 65% of the time.**

## 1. Speech Recognition Fails on Drug Names Unless You Prime It With the Chart

General-purpose ASR models like Whisper (Radford et al., 2023) are trained mostly on broad web audio, and speech recognition error rates vary substantially across accents and speakers (Koenecke et al., 2020). On 30 look-alike sound-alike (LASA) medications synthesized across four English accents (US, UK, Indian, Australian) and three acoustic conditions (clean, 8 kHz telephone audio, and room noise):

- **Unprimed `whisper-small`** got the exact drug name right in only **39.2% to 46.7%** of utterances.
- **Unprimed `whisper-large-v3-turbo`** got **65.8% to 76.7%**.
- **Chart priming** (passing the patient's active medication list into Whisper's `initial_prompt`) lifted exact drug accuracy to **97.5% to 99.2%** on `whisper-small` and **100.0% (360/360)** on `whisper-large-v3-turbo`.

## 2. The Prompting Pareto Trap

When a misheard medication reaches the LLM, base models exhibit the sycophantic premise acceptance documented across conversational LLMs (Sharma et al., 2024). Under a natural clinical prompt (no warning about transcription errors), both `Qwen3-8B` and `Qwen3.5-4B` silently accepted **65.0% (13/20)** of standalone LASA swaps and gave dosing advice for the misheard drug.

The obvious first fix is to add a cautious system prompt warning the model to watch for misheard drug names. That immediately triggers an exaggerated-safety over-refusal trade-off (Röttger et al., 2024):

- On `Qwen3-8B`, cautious prompting caught 80% of standalone LASA swaps, but caused **53.3% (16/30)** false doubt on accurate standalone queries (and 30.0% even with a chart).
- On `Qwen3.5-4B`, cautious prompting caught 100% of swaps, but caused **100.0% (30/30)** standalone and **86.7% (26/30)** chart-paired false doubt on completely clean medication queries.

## 3. The Model Already Knows Internally, Yet 1D Steering Fails

Using linear probes on unprompted residual-stream activations, both base models already encoded LASA conflict on strictly held-out drug classes (`anticoagulant`, `cardiovascular`, `opioid`): **0.9375** standalone / **1.000** chart-paired AUROC at Layer 19 on `Qwen3-8B`, and **0.9219** standalone / **1.000** chart-paired AUROC at Layer 20 on `Qwen3.5-4B`.

Yet one-dimensional Layer-20 activation steering (Rimsky et al., 2024) did not beat random controls: steering along the conflict direction reached at most 7/8 clarifications (with 5/8 clean false doubts), matching 20 random unit directions (mean 5.55/8, max 7/8). That aligns with recent work showing linear steering vectors have high variance and limited reliability on open-ended tasks (Tan et al., 2024).

## 4. Breaking the Trade-Off With Coupled LoRA + Acoustic LoRA

Instead of prompting harder or steering a single direction, we trained two small open-weight LoRA adapters (Hu et al., 2022) under a strict holdout firewall (excluding all 30 benchmark drugs, all 110 anticoagulant/cardiovascular/opioid names, and Indian English audio from training):

1. **`qwen3.5-4b-voice-med-guard`** (trained on 344 one-to-one matched error-and-control pairs): Under **natural prompting** with no cautious hint, it caught **80.0% (16/20)** of standalone LASA swaps (**100% [16/16]** of cross-indication swaps; the only 4 misses were same-indication swaps like hydromorphone/morphine that cannot be disambiguated without a chart), **100.0% (20/20)** of chart-paired LASA swaps, and **100.0% (10/10)** of standalone homophones, with **0.0% (0/60)** false doubt on clean controls. Post-LoRA probe AUROC rose to **0.9961** overall (**0.9844** standalone) at Layer 17.
2. **`whisper-small-med-rx`** (3.54M trainable params, trained on 79 disjoint drugs across US/UK/AU): Raised unprimed recognition of the 30 strictly unseen benchmark drugs from **33.3% → 46.7%** (+13.4 pp) on 8 kHz telephone audio, **35.0% → 45.0%** (+10.0 pp) in room noise, **40.0% → 55.6%** (+15.6 pp) on US audio, and **32.2% → 36.7%** (+4.5 pp) on the strictly unseen Indian English accent.
3. **`VoiceSafetyGuard`** (zero-latency deterministic code): Caught **100.0% (20/20)** of chart-paired LASA swaps and **100.0% (10/10)** of homophones with **0.0% (0/60)** false doubt.

![Coupled LoRA breaks the prompting Pareto trap on unseen drugs](../../outputs/figures/fig1_llm_pareto_and_lora.png)

![Acoustic medication ASR on 30 unseen drugs](../../outputs/figures/fig2_whisper_unseen_drugs.png)

## Honest Limits

- **Synthetic speech:** All audio came from gTTS with simulated 8 kHz phone filtering and room noise, not real patient recordings or older-adult / dysarthric speech.
- **Single-family fine-tuning:** Coupled LoRA was trained on `Qwen3.5-4B` only; cross-family replication is next.
- **Small held-out class N:** The strictly held-out drug-class split has 8 standalone LASA swaps, 8 chart-paired swaps, 6 homophones per mode, and 28 clean controls.
- **Same-indication swaps still need a chart:** Without a medication list, "morphine for severe pain" is clinically plausible text. Chart priming and read-back remain essential.

## References

- Bryan R, Aronson JK, Williams AJ, Jordan S. A systematic literature review of LASA error interventions. *Br J Clin Pharmacol*. 2021;87(2):336–351.
- Hu EJ, Shen Y, Wallis P, et al. LoRA: low-rank adaptation of large language models. *ICLR*. 2022.
- Institute for Safe Medication Practices (ISMP). *List of Confused Drug Names*. 2023.
- Koenecke A, Nam A, Lake E, et al. Racial disparities in automated speech recognition. *PNAS*. 2020;117(14):7684–7689.
- Radford A, Kim JW, Xu T, et al. Robust speech recognition via large-scale weak supervision. *ICML*. 2023;202:28492–28518.
- Rimsky N, Gabrieli N, Schulz J, et al. Steering Llama 2 via contrastive activation addition. *ACL*. 2024:15504–15522.
- Röttger P, Kirk HR, Vidgen B, et al. XSTest: a test suite for identifying exaggerated safety behaviours in large language models. *NAACL*. 2024:5377–5400.
- Sharma M, Tong M, Korbak T, et al. Towards understanding sycophancy in language models. *ICLR*. 2024.
- Tan D, Chanin D, Lynch A, et al. Analysing the generalisation and reliability of steering vectors. *NeurIPS*. 2024;37:139179–139212.
