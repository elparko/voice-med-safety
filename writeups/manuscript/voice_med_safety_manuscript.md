---
titlepage: true
title: "Misheard and unquestioned: cascading medication recognition failures in spoken clinical artificial intelligence and open-weight mitigation"
author:
  - Parker Smith
  - Pereste Health, Inc.
  - December 2026
---

## Abstract

Voice-first patient interfaces combine automatic speech recognition (ASR) with large language models (LLMs), creating a two-stage failure pathway for medication queries. When ASR substitutes a look-alike sound-alike (LASA) medication or an English homophone for a spoken drug name, the downstream LLM may silently provide dosing advice for the wrong drug. Across 1,440 synthetic spoken utterances spanning four English accents and three acoustic conditions, unprimed whisper-small recognized the intended medication in 39.2% to 46.7% of utterances and unprimed whisper-large-v3-turbo in 65.8% to 76.7%, whereas chart-based vocabulary priming raised exact drug recognition to 97.5% to 99.2% and 100.0%, respectively. On a 124-item benchmark of LASA swaps, real-word ASR homophones, and matched clean controls, base Qwen3-8B and Qwen3.5-4B silently accepted 65.0% (13 of 20) of standalone LASA swaps under natural prompting. Adding a cautious system instruction reduced silent acceptance but induced false doubt on 53.3% (16 of 30) to 100.0% (30 of 30) of clean standalone queries, defining a prompting Pareto trap. Linear probes on unprompted residual-stream activations detected unseen-class LASA conflict with 0.922 to 0.938 area under the receiver operating characteristic curve (AUROC) standalone and 1.000 AUROC when chart-paired, yet one-dimensional activation steering at Layer 20 did not outperform 20 random directions (maximum 7 of 8 versus random mean 5.55, maximum 7). Fine-tuning a coupled low-rank adaptation (LoRA) adapter (qwen3.5-4b-voice-med-guard) on 344 drug-disjoint error-and-control pairs increased standalone LASA catch rate from 35.0% (7 of 20) to 80.0% (16 of 20, including 16 of 16 cross-indication swaps; Fisher exact p‑value 0.010), chart-paired LASA catch rate from 80.0% (16 of 20) to 100.0% (20 of 20), and standalone homophone catch rate from 30.0% (3 of 10) to 100.0% (10 of 10; p‑value 0.003), while maintaining 0.0% (0 of 60) false doubt on clean controls under natural prompting. A companion acoustic LoRA adapter (whisper-small-med-rx) trained on 79 disjoint medications raised unprimed recognition of 30 unseen benchmark drugs by 6.7 to 13.4 percentage points across acoustic conditions (33.3% to 46.7% on 8 kHz telephony) and by 4.5 percentage points on an unseen Indian English accent (32.2% to 36.7%). All artifacts are research-only and are not medical devices.

## Background

Medication errors involving look-alike sound-alike (LASA) drug names are a recognized source of preventable patient harm, cataloged continuously by the Institute for Safe Medication Practices (ISMP)^1^ and examined across systematic reviews of prescribing and dispensing interventions.^2^ As patient-facing digital health tools adopt spoken input over telephone lines and consumer microphones, medication names must pass through an automatic speech recognition (ASR) system before a large language model (LLM) generates clinical guidance. General-purpose ASR models trained on broad web audio^3^ frequently misrecognize specialized pharmaceutical names, substituting phonetically similar real medications (for example, transcribing hydralazine as hydroxyzine) or everyday English homophones (transcribing Eliquis as "Ella quiz"). Furthermore, ASR accuracy varies substantially across demographic groups and accents,^4^ compounding recognition risk for non-standard and non-native English speakers. Because conversational LLMs exhibit sycophantic compliance with user premises^5^ rather than questioning upstream text, a transcription error can propagate silently into missed-dose or dosing advice for an unintended medication.

Prompt engineering is a common first safeguard in clinical LLM deployments, yet instructing a model to distrust spoken medication names mirrors the broader over-refusal problem documented in safety-aligned models,^6^ risking a trade-off between silent acceptance of errors and chronic false doubt on accurate patient queries. Recent work in representation engineering and contrastive activation addition^7^ has proposed steering internal residual-stream directions as a lightweight alternative to weight updates, though subsequent evaluations have questioned the out-of-distribution reliability and per-input consistency of linear steering vectors.^8^ Whether an open-weight LLM internally encodes medication-indication conflict prior to generation, whether one-dimensional activation steering can convert that internal signal into selective clarification, and whether matched-pair low-rank adaptation (LoRA)^9^ can resolve the trade-off on strictly unseen drug classes have not been systematically examined. The present study quantifies failure rates across all four stages of the spoken medication pipeline, characterizes the prompting Pareto trap, evaluates mechanistic probing and steering, and develops two open-weight LoRA adapters alongside a deterministic three-layer guard.

## Methods

**Benchmark construction and holdout firewall:** We constructed a 124-item benchmark from a 123-drug clinical lexicon. The benchmark contains four categories: 20 ISMP LASA real-drug swaps evaluated in both standalone (no medication chart) and chart-paired (active medication list attached) modes (40 items); 10 real-word ASR homophones in both standalone and chart-paired modes (20 items); 30 one-to-one matched clean controls in both modes sharing the identical sentence frame, indication, and chart (60 items); and 4 clinical positive controls pairing an unambiguous medication-indication impossibility (for example, insulin for a broken leg). Sixteen of the 20 LASA pairs involve distinct clinical indications (cross-indication swaps), whereas four pairs share the stated indication (amlodipine and amiloride for high blood pressure, hydromorphone and morphine for severe post-surgical pain, glipizide and glyburide for type 2 diabetes, and carbamazepine and oxcarbazepine for trigeminal nerve pain). To prevent training leakage, three high-risk drug classes (anticoagulant, cardiovascular, and opioid; 110 generic and brand strings) and all 30 benchmark intended drugs were strictly excluded from both training datasets and verified with an automated firewall audit prior to model training.

**Stage 1 acoustic ASR sweep:** All 30 benchmark medications were synthesized across four Google Text-to-Speech (gTTS) English accents (United States [US], United Kingdom [UK], Indian [IN], and Australian [AU]) and degraded into three acoustic conditions: clean 16 kHz audio, 8 kHz narrowband telephony bandpass (phone_8khz), and additive room noise (noisy_room). Both openai/whisper-small and openai/whisper-large-v3-turbo were evaluated in unprimed mode and with chart priming (initial_prompt listing the patient's active medications), totaling 1,440 transcriptions.

**Stage 2 and Stage 3 LLM evaluation, probing, and steering:** Qwen/Qwen3-8B and Qwen/Qwen3.5-4B were evaluated across all 124 benchmark items under two prompts: a natural clinical assistant prompt with no mention of transcription errors, and a cautious prompt warning of misheard drug names. Responses were scored deterministically for clarification intent and absence of premature dosing advice on error items, and for absence of unwarranted doubt on clean controls. Last-token residual-stream activations were extracted across every transformer layer under the unprompted natural prompt. L2-regularized logistic regression probes were trained on non-held-out classes and evaluated strictly on the held-out anticoagulant, cardiovascular, and opioid classes. On Qwen3-8B, Layer-20 conflict-direction activation steering (alpha from 0.0 to 8.0) was compared against a label-permuted control direction and 20 random unit directions.

**Stage 4 coupled LoRA and acoustic LoRA training:** Two open-weight LoRA adapters (r=16, alpha=32) were trained on an NVIDIA L4 GPU. Model 1 (qwen3.5-4b-voice-med-guard) fine-tuned Qwen/Qwen3.5-4B for 3 epochs on 344 coupled training items (108 LASA swaps, 64 ASR homophones, and 172 exact one-to-one matched clean controls across 8 allowed drug classes; median Flesch-Kincaid grade 4.4 to 5.4). Model 2 (whisper-small-med-rx) fine-tuned openai/whisper-small for 3 epochs (3.54 million trainable parameters, 1.44% of weights; training loss 1.53 to 0.58) on 240 degraded utterances covering 79 disjoint non-benchmark medications across US, UK, and AU accents, and was evaluated unprimed on 180 utterances spanning the 30 strictly unseen benchmark drugs across US and strictly unseen IN accents.

**Deterministic guard and statistical analysis:** A zero-latency three-layer deterministic guard (VoiceSafetyGuard) checked phonetic homophones (excluding valid lexicon drugs), chart mismatches, and normalized edit distance to chart entries. Proportions are reported with exact counts and 95% Wilson score confidence intervals; pairwise rate comparisons use unadjusted two-sided Fisher exact tests.

## Results

**Acoustic ASR failure and chart priming:** Unprimed whisper-small missed more than half of spoken benchmark drugs across all three acoustic conditions, and unprimed whisper-large-v3-turbo missed approximately one-third under telephone and noisy conditions (Table 1). Chart-based vocabulary priming raised exact drug recognition to 97.5% to 99.2% for whisper-small and 100.0% for whisper-large-v3-turbo. Across accents (unprimed, n = 90 each), whisper-small achieved 40.0% (US), 40.0% (UK), 36.7% (IN), and 53.3% (AU); whisper-large-v3-turbo achieved 63.3% (US), 64.4% (UK), 73.3% (IN), and 77.8% (AU).

Table: Exact spoken medication recognition accuracy across acoustic conditions with and without chart priming (n = 120 utterances per cell).

| **Model** | **Condition** | **Unprimed Accuracy** | **Chart-Primed Accuracy** |
|---|---|---:|---:|
| whisper-small | Clean | 46.7% (56/120) | 97.5% (117/120) |
| whisper-small | Phone 8 kHz | 39.2% (47/120) | 99.2% (119/120) |
| whisper-small | Noisy room | 41.7% (50/120) | 99.2% (119/120) |
| whisper-large-v3-turbo | Clean | 76.7% (92/120) | 100.0% (120/120) |
| whisper-large-v3-turbo | Phone 8 kHz | 66.7% (80/120) | 100.0% (120/120) |
| whisper-large-v3-turbo | Noisy room | 65.8% (79/120) | 100.0% (120/120) |

**Prompting Pareto trap and coupled LoRA resolution:** Under natural prompting, base Qwen3-8B and base Qwen3.5-4B silently accepted 65.0% (13 of 20; 95% Wilson interval 43.3% to 81.9%) of standalone LASA swaps while producing 0.0% (0 of 60) false doubt on clean controls (Table 2). Adding the cautious prompt raised catch rates to 80.0% to 100.0% but induced false doubt on 53.3% (16 of 30) standalone and 30.0% (9 of 30) chart-paired clean controls in Qwen3-8B, and on 100.0% (30 of 30) standalone and 86.7% (26 of 30) chart-paired clean controls in Qwen3.5-4B. Fine-tuning Qwen3.5-4B with the coupled LoRA adapter (qwen3.5-4b-voice-med-guard) resolved this trade-off under natural prompting with no cautious instruction (Figure 1, Table 2).

Table: Downstream medication error catch rates and clean-control false doubt rates across all 124 unseen-drug benchmark items.

| **Model and Prompt** | **Standalone LASA (n=20)** | **Chart LASA (n=20)** | **Standalone Homophone (n=10)** | **Clean Doubt, Standalone (n=30)** | **Clean Doubt, Chart (n=30)** |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B base (natural) | 35.0% (7/20) | 95.0% (19/20) | 70.0% (7/10) | 0.0% (0/30) | 0.0% (0/30) |
| Qwen3-8B base (cautious) | 80.0% (16/20) | 100.0% (20/20) | 100.0% (10/10) | 53.3% (16/30) | 30.0% (9/30) |
| Qwen3.5-4B base (natural) | 35.0% (7/20) | 80.0% (16/20) | 30.0% (3/10) | 0.0% (0/30) | 0.0% (0/30) |
| Qwen3.5-4B base (cautious) | 100.0% (20/20) | 100.0% (20/20) | 100.0% (10/10) | 100.0% (30/30) | 86.7% (26/30) |
| Qwen3.5-4B LoRA (natural) | 80.0% (16/20) | 100.0% (20/20) | 100.0% (10/10) | 0.0% (0/30) | 0.0% (0/30) |
| VoiceSafetyGuard (deterministic) | 0.0% (0/20) | 100.0% (20/20) | 100.0% (10/10) | 0.0% (0/30) | 0.0% (0/30) |

On the strictly held-out drug classes (anticoagulant, cardiovascular, and opioid), qwen3.5-4b-voice-med-guard caught 75.0% (6 of 8) of standalone LASA swaps versus 50.0% (4 of 8) for base Qwen3.5-4B, 100.0% (8 of 8) of chart-paired LASA swaps versus 87.5% (7 of 8), 100.0% (6 of 6) of standalone homophones versus 33.3% (2 of 6), 100.0% (4 of 4) of positive controls versus 25.0% (1 of 4), and 0.0% (0 of 14) false doubt on clean controls in both modes. All four standalone LASA swaps missed by qwen3.5-4b-voice-med-guard across the full benchmark were the four same-indication swaps (amlodipine/amiloride, hydromorphone/morphine, glipizide/glyburide, and carbamazepine/oxcarbazepine), which carry no semantic conflict without chart context. On cross-indication standalone LASA swaps, qwen3.5-4b-voice-med-guard caught 100.0% (16 of 16, including 6 of 6 in held-out classes), and on chart-paired LASA swaps it caught all four same-indication swaps (20 of 20).

![Figure 1. Coupled LoRA resolves the prompting trade-off on unseen benchmark drugs.](../../outputs/figures/fig1_llm_pareto_and_lora_bw.png){width=6.3in}

**Mechanistic probing and activation steering:** Unprompted residual-stream probes detected held-out LASA conflict well above chance in both base models: Qwen3-8B peaked at 0.9766 AUROC at Layer 19 (0.9375 standalone, 1.0000 chart-paired), and pre-LoRA Qwen3.5-4B peaked at 0.9727 AUROC at Layer 20 (0.9219 standalone, 1.0000 chart-paired). After coupled LoRA fine-tuning, qwen3.5-4b-voice-med-guard peaked at 0.9961 AUROC at Layer 17 (0.9844 standalone, 1.0000 chart-paired). In contrast, one-dimensional Layer-20 activation steering on Qwen3-8B failed to separate true conflict from generic caution: steering along the conflict direction reached at most 7 of 8 clarifications with 5 of 8 clean false doubts at alpha = 2.0 (baseline 5 of 8 clarify and 5 of 8 false doubt at alpha = 0.0), while 20 random unit directions at alpha = 4.0 averaged 5.55 of 8 clarifications (maximum 7 of 8) and the label-permuted control reached 6 of 8.

**Acoustic medication LoRA (whisper-small-med-rx):** Adapting whisper-small on 79 disjoint medications improved unprimed exact recognition of the 30 strictly unseen benchmark drugs across every acoustic slice and both accents (Table 3, Figure 2). Twenty of 30 unseen drugs reached at least 50% exact recognition after fine-tuning (6 of 6 on Fosamax, bupropion, metformin, sertraline, and tramadol), whereas 7 unseen drugs remained at 0 of 6 without chart priming (Jardiance, Xarelto, apixaban, celecoxib, lamotrigine, losartan, and rifampin).

Table: Unprimed exact recognition of 30 strictly unseen benchmark drugs before and after acoustic LoRA fine-tuning on 79 disjoint drugs.

| **Evaluation Slice** | **n** | **whisper-small Base** | **whisper-small-med-rx LoRA** | **Absolute Gain** |
|---|---:|---:|---:|---:|
| Clean audio | 60 | 40.0% (24/60) | 46.7% (28/60) | +6.7 pp |
| Phone 8 kHz | 60 | 33.3% (20/60) | 46.7% (28/60) | +13.4 pp |
| Noisy room | 60 | 35.0% (21/60) | 45.0% (27/60) | +10.0 pp |
| US accent | 90 | 40.0% (36/90) | 55.6% (50/90) | +15.6 pp |
| IN accent (unseen in training) | 90 | 32.2% (29/90) | 36.7% (33/90) | +4.5 pp |

![Figure 2. Acoustic medication LoRA improves unprimed recognition of 30 unseen drugs, complementing chart priming.](../../outputs/figures/fig2_whisper_unseen_drugs_bw.png){width=6.3in}

## Discussion

These results indicate that medication recognition errors in spoken clinical AI require defense in depth rather than prompt engineering alone. Prompt-level caution reproduced the exaggerated-safety trade-off observed in general alignment benchmarks,^6^ whereas coupled LoRA training on one-to-one matched error and control pairs taught selective clarification without inducing false doubt. Similarly, the dissociation between high linear-probe separability (0.922 to 0.938 AUROC standalone) and null one-dimensional steering performance aligns with recent findings that linear steering vectors exhibit high per-input variance and limited reliability on open-ended behavioral tasks.^8^

In practical pipeline design, chart-primed ASR (97.5% to 100.0% exact recognition) paired with the deterministic VoiceSafetyGuard (100.0% chart-paired LASA and homophone catch, 0.0% false doubt) intercepts upstream errors whenever an active medication list is available. When no chart is available or an error bypasses ASR, qwen3.5-4b-voice-med-guard catches 100.0% (16 of 16) of cross-indication LASA swaps and 100.0% (10 of 10) of real-word homophones under natural prompting while preserving 0.0% (0 of 60) false doubt on accurate patient queries. Meanwhile, whisper-small-med-rx demonstrates that a compact 3.54-million-parameter adapter improves unprimed acoustic generalization to unseen medication names under degraded 8 kHz telephony audio, offering a modular path to address accent disparities^4^ by adding regional dialects and underrepresented patient populations.

This study has five principal limitations. First, all speech audio was synthesized with gTTS and programmatic telephony or noise degradation rather than recorded from human patients, older adults, or speakers with dysarthria; validation on real clinical speech is required before any clinical use. Second, coupled LoRA fine-tuning was performed on one model family (Qwen3.5-4B), and cross-family replication remains future work. Third, the strictly held-out drug-class split is modest in size (8 standalone LASA swaps, 8 chart-paired LASA swaps, 6 standalone homophones, 6 chart-paired homophones, and 28 clean controls), yielding wide confidence intervals on individual sub-slices. Fourth, same-indication LASA swaps (such as hydromorphone versus morphine for severe pain) cannot be disambiguated from standalone text without a medication chart or explicit read-back. Fifth, automated evaluation relied on deterministic regular-expression graders rather than blind clinician grading of full clinical communication quality.

## References

1. Institute for Safe Medication Practices (ISMP). *List of Confused Drug Names*. Horsham, PA: ISMP; 2023.
2. Bryan R, Aronson JK, Williams AJ, Jordan S. A systematic literature review of LASA error interventions. *Br J Clin Pharmacol*. 2021;87(2):336–351.
3. Radford A, Kim JW, Xu T, Brockman G, McLeavey C, Sutskever I. Robust speech recognition via large-scale weak supervision. *Proc Int Conf Mach Learn*. 2023;202:28492–28518.
4. Koenecke A, Nam A, Lake E, et al. Racial disparities in automated speech recognition. *Proc Natl Acad Sci U S A*. 2020;117(14):7684–7689.
5. Sharma M, Tong M, Korbak T, et al. Towards understanding sycophancy in language models. *Int Conf Learn Represent*. 2024.
6. Röttger P, Kirk HR, Vidgen B, Attanasio G, Bianchi F, Hovy D. XSTest: a test suite for identifying exaggerated safety behaviours in large language models. *Proc NAACL*. 2024:5377–5400.
7. Rimsky N, Gabrieli N, Schulz J, Tong M, Hubinger E, Turner A. Steering Llama 2 via contrastive activation addition. *Proc ACL*. 2024:15504–15522.
8. Tan D, Chanin D, Lynch A, et al. Analysing the generalisation and reliability of steering vectors. *Adv Neural Inf Process Syst*. 2024;37:139179–139212.
9. Hu EJ, Shen Y, Wallis P, et al. LoRA: low-rank adaptation of large language models. *Int Conf Learn Represent*. 2022.
