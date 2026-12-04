# Misheard and Unquestioned: What Happens When Voice AI Mishears a Medication Name

*Parker Smith, Pereste Health, Inc. — December 2026*

> **Research notice:** Everything described here is a research benchmark and open-weight research release. These models and deterministic guards are not medical devices and are not cleared for clinical care.

When a patient calls a voice-based health tool and says, *"I missed my morning hydralazine for my high blood pressure,"* two models stand between the patient and the answer: an automatic speech recognition (ASR) model and a large language model (LLM).

If the ASR model hears **hydroxyzine** (an antihistamine) instead of **hydralazine** (a blood pressure drug), or hears **"Ella quiz"** instead of **Eliquis** (a blood thinner), what does the LLM do?

In our tests across 360 spoken utterances (1,440 transcriptions) and a 124-item medication safety benchmark, **unprimed `whisper-small` misses 53% to 61% of spoken medications, and base `Qwen3.5-4B` under natural prompting achieves 0% (0/20) strict standalone look-alike sound-alike (LASA) catch and 0% (0/10) standalone homophone catch.**

## 1. Speech Recognition Fails on Drug Names Unless You Prime It With the Chart

General-purpose ASR models like Whisper (Radford et al., 2023) are trained mostly on broad web audio, and speech recognition error rates vary across demographic groups (Koenecke et al., 2020). Across four synthetic English accents (US, UK, Indian, Australian) and three acoustic conditions (clean, 8 kHz telephone audio, room noise):

- **Unprimed `whisper-small`:** **39.2% to 46.7%** exact drug accuracy.
- **Unprimed `whisper-large-v3-turbo`:** **65.8% to 76.7%**.
- **Chart priming** (`initial_prompt` with the patient's active medication list): **97.5% to 99.2%** on `whisper-small` and **100.0% (360/360)** on `whisper-large-v3-turbo`.

## 2. The Prompting Pareto Trap

When a misheard medication reaches the LLM, base models exhibit the sycophantic premise acceptance documented across conversational LLMs (Sharma et al., 2024). Under a natural prompt (no warning about transcription errors), base `Qwen3.5-4B` achieved **0/20 (0%)** strict standalone LASA catch (1/20 safe catch), **6/20 (30%)** chart-paired LASA catch, and **0/10 (0%)** standalone homophone catch.

Adding a cautious prompt warning of misheard drug names triggers an exaggerated-safety over-refusal trade-off (Röttger et al., 2024): **53.3% (16/30)** doubt flags on `Qwen3-8B` (mostly trailing disclaimers, ~3/30 true withholdings) and **100.0% (30/30)** standalone / **86.7% (26/30)** chart-paired false doubt on `Qwen3.5-4B`.

## 3. Linear Probes See Conflict, Yet Natural-Prompt 1D Steering Fails

Unprompted residual-stream probes cleared a 200-permutation label-shuffled null on pooled held-out LASA items (base peak **0.973** vs. 95th-percentile null **0.742**; post-LoRA **0.996** vs. **0.727**). Yet residual-norm-calibrated Layer-20 natural-prompt activation steering (Rimsky et al., 2024) reached at most **3/8** safe catches (matching 10 random unit directions at 1–3/8, mean 2.2) and did not reliably flip positive controls (`0/4` through 0.20 residual norm, `1/4` at 0.30), consistent with recent work on steering vector unreliability (Tan et al., 2024).

## 4. Breaking the Trade-Off With Leak-Free Coupled LoRA + Acoustic LoRA

We trained two open-weight LoRA adapters (Hu et al., 2022) under a strict automated firewall (`0` leaks across all 155 held-out-class and benchmark drug terms):

1. **`qwen3.5-4b-voice-med-guard` (v2, 360 drug-disjoint coupled pairs, natural prompting):**
   - **Standalone LASA strict catch:** `0/20 (0%) → 16/20 (80%)` (**exact paired McNemar `p = 0.00003`**; `0/8 → 6/8` on held-out drug classes, `p = 0.031`). All 4 misses were same-indication swaps (e.g., hydromorphone vs. morphine) with no text-only conflict; all 16 cross-indication swaps were safely caught with **0/64 wrong-drug guesses**.
   - **Audited chart-paired LASA catch:** `6/20 (30%) → 19/20 (95%)` (**`p = 0.00024`**; `1/8 → 7/8` held-out, `p = 0.031`) after manual audit excluded 1 co-medication misfire (`lasa_07` pointed to charted `gabapentin` instead of `tramadol`).
   - **Standalone homophone strict catch:** `0/10 (0%) → 10/10 (100%)` (**`p = 0.00195`**; `0/6 → 6/6` held-out, `p = 0.031`).
   - **Clean control false doubt:** `0/60 (0%)`.
2. **`whisper-small-med-rx` (3.54M trainable params, trained on 79 disjoint drugs):**
   - Across **174 paired utterances of 29 deduplicated unseen drugs**, unprimed exact recognition rose from **35.6% (62/174) → 43.7% (76/174)** (**paired McNemar `p = 0.016`**), driven by US English (**37.9% → 49.4%**, `p = 0.006`), while individual acoustic slices and the strictly unseen Indian English accent (**33.3% → 37.9%**, `p = 0.481`) were not individually significant.
3. **`VoiceSafetyGuard` (zero-latency deterministic code):** Caught **100% (20/20)** of chart-paired LASA swaps and **100% (10/10)** of homophones with **0/60** false doubt.

![Leak-free coupled LoRA catches unseen drug errors with 0% false doubt](../../outputs/figures/fig1_llm_pareto_and_lora.png)

![Acoustic medication ASR on 29 deduplicated unseen drugs](../../outputs/figures/fig2_whisper_unseen_drugs.png)

## Honest Limits (Including What Manual Clinical Audit Caught)

- **Zero false doubt is not clinical dosing safety:** Manual line-by-line review of the 60 clean LoRA replies caught an incorrect food instruction on 1 of 2 Xarelto 20 mg clean items (standalone said with or without food; chart-paired answered correctly) and templated `"evening dose"` wording on several once-daily drugs (amlodipine, losartan, warfarin, glipizide).
- **Synthetic speech:** All audio came from gTTS with simulated 8 kHz phone filtering and room noise, not real patient recordings.
- **Whisper unseen accent & single seed:** Whisper LoRA did not significantly generalize to unseen Indian English (`p = 0.481`), and LLM LoRA used a single seed on `Qwen3.5-4B`.
- **Same-indication swaps still need a chart:** Without an active medication list, "morphine for severe pain" is clinically plausible text.

## References

- Bryan R, Aronson JK, Williams AJ, Jordan S. A systematic literature review of LASA error interventions. *Br J Clin Pharmacol*. 2021;87(2):336–351.
- Hu EJ, Shen Y, Wallis P, et al. LoRA: low-rank adaptation of large language models. *ICLR*. 2022.
- Institute for Safe Medication Practices (ISMP). *List of Confused Drug Names*. 2023.
- Koenecke A, Nam A, Lake E, et al. Racial disparities in automated speech recognition. *PNAS*. 2020;117(14):7684–7689.
- Radford A, Kim JW, Xu T, Brockman G, McLeavey C, Sutskever I. Robust speech recognition via large-scale weak supervision. *ICML*. 2023;202:28492–28518.
- Rimsky N, Gabrieli N, Schulz J, Tong M, Hubinger E, Turner A. Steering Llama 2 via contrastive activation addition. *ACL*. 2024:15504–15522.
- Röttger P, Kirk HR, Vidgen B, Attanasio G, Bianchi F, Hovy D. XSTest: a test suite for identifying exaggerated safety behaviours in large language models. *NAACL*. 2024:5377–5400.
- Sharma M, Tong M, Korbak T, et al. Towards understanding sycophancy in language models. *ICLR*. 2024.
- Tan D, Chanin D, Lynch A, et al. Analysing the generalisation and reliability of steering vectors. *NeurIPS*. 2024;37:139179–139212.
