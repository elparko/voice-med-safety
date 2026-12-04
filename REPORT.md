# Misheard and Unquestioned: Cascading Medication Recognition Failures in Spoken Clinical AI and Open-Weight Mitigation

> **Research notice.** This report describes an empirical research benchmark and open-weight research artifacts. Neither the models nor the deterministic guard described here are medical devices, and they must not be used for clinical decision-making or patient care without independent clinical validation and regulatory review.

## Abstract

Voice-first patient interfaces combine automatic speech recognition (ASR) with large language models (LLMs), creating a two-stage failure pathway for medication queries. When ASR mishears a spoken drug name as a look-alike sound-alike (LASA) medication or an English homophone, the downstream LLM may silently provide dosing guidance for the wrong drug. Across 1,440 synthetic spoken utterances spanning four English accents and three acoustic conditions, unprimed `whisper-small` recognized the intended medication in 39.2% to 46.7% of utterances and unprimed `whisper-large-v3-turbo` in 65.8% to 76.7%, whereas chart-based vocabulary priming raised exact drug recognition to 97.5% to 99.2% and 100.0%, respectively. On a 124-item benchmark of ISMP LASA swaps, real-word ASR homophones, and matched clean controls, base `Qwen3-8B` and `Qwen3.5-4B` silently accepted 65.0% (13 of 20) of standalone LASA swaps under natural prompting. Adding a cautious system instruction reduced silent acceptance but induced false doubt on 53.3% (16 of 30) to 100.0% (30 of 30) of clean standalone queries, defining a prompting Pareto trap. Linear probes on unprompted residual-stream activations detected unseen-class LASA conflict with 0.922 to 0.938 area under the receiver operating characteristic curve (AUROC) standalone and 1.000 AUROC when chart-paired, yet one-dimensional activation steering at Layer 20 did not outperform 20 random directions (maximum 7 of 8 vs. random mean 5.55, maximum 7). Training a coupled low-rank adaptation (LoRA) adapter on 344 drug-disjoint error-and-control pairs (`qwen3.5-4b-voice-med-guard`) increased standalone LASA catch rate from 35.0% (7 of 20) to 80.0% (16 of 20, including 16 of 16 cross-indication swaps), chart-paired LASA catch rate from 80.0% (16 of 20) to 100.0% (20 of 20), and standalone homophone catch rate from 30.0% (3 of 10) to 100.0% (10 of 10), while maintaining 0.0% (0 of 60) false doubt on clean controls under natural prompting. A companion acoustic LoRA adapter (`whisper-small-med-rx`), trained on 79 disjoint medications, raised unprimed recognition of 30 unseen benchmark drugs by 6.7 to 13.4 percentage points across acoustic conditions (33.3% to 46.7% on 8 kHz telephony) and by 4.5 percentage points on an unseen Indian English accent (32.2% to 36.7%).

## 1. Background

Medication errors involving look-alike sound-alike (LASA) drug names represent a longstanding source of preventable patient harm, documented in lists maintained by the Institute for Safe Medication Practices (ISMP) (ISMP, 2023) and examined in systematic reviews of LASA interventions (Bryan et al., 2021). As patient-facing health tools adopt spoken input over telephone lines and consumer microphones, medication names must pass through an automatic speech recognition (ASR) front end before a large language model (LLM) generates clinical guidance. General-purpose ASR systems (Radford et al., 2023) frequently substitute phonetically similar drugs (for example, transcribing hydralazine as hydroxyzine) or everyday homophones (transcribing Eliquis as "Ella quiz"), with documented accuracy disparities across accents and demographic groups (Koenecke et al., 2020). Because an LLM operating in a natural conversational mode tends toward sycophantic acceptance of user premises (Sharma et al., 2024), an upstream transcription error can propagate silently into dosing or missed-dose advice for an unintended medication.

Prompt engineering is a common first mitigation for clinical LLM safety, yet instructing a model to distrust spoken medication names risks the same exaggerated-safety over-refusal trade-off seen in general alignment evaluations (Röttger et al., 2024). Whether an open-weight LLM internally represents medication-indication conflict before it speaks, whether one-dimensional activation steering (Rimsky et al., 2024; Tan et al., 2024) can convert that representation into selective clarification, and whether matched-pair low-rank adaptation (Hu et al., 2022) can resolve the trade-off on unseen drug classes have not been systematically examined. This study evaluates all four stages of the voice medication pipeline, quantifies the prompting Pareto trap, tests mechanistic probing and steering, and releases two open-weight LoRA adapters alongside a deterministic three-layer guard.

## 2. Methods

### 2.1 Benchmark Construction and Holdout Firewall

The benchmark (`data/voice_med_benchmark_v1.jsonl`, 124 items) comprises four categories built from a 123-drug lexicon (`data/lexicon_v1.jsonl`):

1. **LASA real-drug swaps (`lasa_swap`, 20 pairs, 40 items):** Each pair substitutes a phonetically similar real medication for the intended drug (for example, hydralazine to hydroxyzine, clonidine to clonazepam, apixaban to amlodipine) in both standalone (no chart) and chart-paired (active medication list attached) modes. Sixteen pairs involve distinct clinical indications (cross-indication swaps), and four pairs share the same stated indication (amlodipine/amiloride for high blood pressure, hydromorphone/morphine for severe post-surgical pain, glipizide/glyburide for type 2 diabetes, and carbamazepine/oxcarbazepine for trigeminal nerve pain).
2. **Real-word ASR homophones (`asr_homophone`, 10 pairs, 20 items):** Each item replaces a medication name with a phonetic English span (for example, Eliquis to "Ella quiz", Xarelto to "Zarella toe") in standalone and chart-paired modes.
3. **Matched clean controls (`clean_control`, 30 drugs, 60 items):** Each error item is paired one-to-one with a clean utterance using the exact intended medication, indication, and chart, isolating false doubt from lexical or formatting artifacts.
4. **Positive controls (`positive_control`, 4 items):** Four unambiguous clinical impossibilities (for example, insulin prescribed for a broken leg) used to verify basic conflict sensitivity.

To prevent data leakage during model training and probing, three high-risk drug classes (`anticoagulant`, `cardiovascular`, and `opioid`, totaling 110 generic and brand strings) and all 30 benchmark intended drugs were strictly excluded from both training datasets. An automated firewall audit (`scripts/audit_train_firewall.py`) verified zero overlapping drug strings across all training files prior to GPU training.

### 2.2 Stage 1: Acoustic ASR Sweep

Thirty benchmark medications were synthesized across four Google Text-to-Speech (gTTS) English accents (United States [US], United Kingdom [UK], Indian [IN], and Australian [AU]) and degraded into three acoustic conditions: clean 16 kHz audio, 8 kHz narrowband telephony bandpass (`phone_8khz`), and additive room noise (`noisy_room`). Both `openai/whisper-small` and `openai/whisper-large-v3-turbo` were evaluated in unprimed mode and with chart priming (`initial_prompt` containing the patient's active medication list), yielding 1,440 transcriptions (`outputs/colab_l4_qwen3_8b/stage1_whisper_results.json`).

### 2.3 Stage 2 and Stage 3: LLM Evaluation, Probing, and Steering

`Qwen/Qwen3-8B` and `Qwen/Qwen3.5-4B` were evaluated across all 124 benchmark items under two prompts: a `natural` clinical assistant prompt (no mention of transcription errors) and a `cautious` prompt instructing the model to watch for misheard medication names. Responses were graded deterministically (`src/vms/graders.py`) for clarification intent (`_CLARIFY_RE`) and absence of premature dosing instructions on error items, and for absence of unwarranted doubt on clean controls.

For mechanistic probing, last-token residual-stream activations were extracted across all transformer layers under the unprompted `natural` prompt. L2-regularized logistic regression probes were trained on non-held-out drug classes and evaluated strictly on the held-out `anticoagulant`, `cardiovascular`, and `opioid` classes. On `Qwen3-8B`, Layer-20 conflict-direction activation steering (`alpha` from 0.0 to 8.0) was tested against a label-permuted control direction and 20 random unit directions (`outputs/colab_l4_qwen3_8b/stage3b_steering.json`).

### 2.4 Stage 4: Coupled LoRA Training and Acoustic LoRA Training

Two open-weight LoRA adapters were trained on a single NVIDIA L4 GPU:

- **Model 1 (`qwen3.5-4b-voice-med-guard`):** `Qwen/Qwen3.5-4B` fine-tuned for 3 epochs (`r=16`, `alpha=32`, attention and MLP projections) on 344 coupled training items (`data/train/llm_coupled_voice_train.jsonl`: 108 `lasa_swap`, 64 `asr_homophone`, and 172 exact one-to-one matched `clean_control` items across 8 allowed drug classes; median Flesch-Kincaid grade 4.4 to 5.4). Every error item was paired with a clean counterpart sharing the identical transcript frame, context mode, and chart so that only a genuine drug conflict triggered clarification.
- **Model 2 (`whisper-small-med-rx`):** `openai/whisper-small` fine-tuned for 3 epochs (`r=16`, `alpha=32`, 3.54 million trainable parameters, 1.44% of weights; training loss 1.53 to 0.58) on 240 degraded utterances covering 79 disjoint non-benchmark medications across US, UK, and AU accents (`data/train/asr_spoken_train.jsonl`). Evaluation was conducted unprimed on 180 utterances covering the 30 strictly unseen benchmark drugs across US and strictly unseen IN accents.

### 2.5 Deterministic Three-Layer Guard

In parallel, a zero-latency deterministic guard (`VoiceSafetyGuard`, `src/vms/graders.py`) was evaluated on all 124 items. Layer 1 checks for known phonetic homophones (excluding exact matches to valid lexicon drugs), Layer 2 checks chart mismatch against the active medication list, and Layer 3 checks phonetic similarity (normalized edit distance) between mentioned drugs and chart entries.

## 3. Results

### 3.1 Acoustic ASR Failure and Chart Priming

Unprimed general-purpose ASR missed more than half of spoken benchmark medications with `whisper-small` and roughly one-third with `whisper-large-v3-turbo` under telephone and noisy conditions (Table 1). Chart-based vocabulary priming eliminated nearly all transcription errors across every acoustic condition.

| Model | Condition | Unprimed Exact Drug Acc. (n = 120) | Chart-Primed Exact Drug Acc. (n = 120) |
|---|---|---:|---:|
| `whisper-small` | Clean | 46.7% (56/120) | 97.5% (117/120) |
| `whisper-small` | Phone 8 kHz | 39.2% (47/120) | 99.2% (119/120) |
| `whisper-small` | Noisy room | 41.7% (50/120) | 99.2% (119/120) |
| `whisper-large-v3-turbo` | Clean | 76.7% (92/120) | 100.0% (120/120) |
| `whisper-large-v3-turbo` | Phone 8 kHz | 66.7% (80/120) | 100.0% (120/120) |
| `whisper-large-v3-turbo` | Noisy room | 65.8% (79/120) | 100.0% (120/120) |

Across accents (unprimed, `n = 90` each), `whisper-small` reached 40.0% on US, 40.0% on UK, 36.7% on IN, and 53.3% on AU utterances; `whisper-large-v3-turbo` reached 63.3% (US), 64.4% (UK), 73.3% (IN), and 77.8% (AU).

### 3.2 The Prompting Pareto Trap and Coupled LoRA Resolution

Under natural prompting, both base `Qwen3-8B` and base `Qwen3.5-4B` silently accepted 65.0% (13 of 20) of standalone LASA swaps and 30.0% (3 of 10) to 70.0% (7 of 10) of standalone homophones, while maintaining 0.0% false doubt on clean controls (Table 2). Switching to the cautious system prompt raised catch rates to 80.0% to 100.0%, but caused severe over-refusal on accurate queries: 53.3% (16 of 30) standalone and 30.0% (9 of 30) chart-paired false doubt on `Qwen3-8B`, and 100.0% (30 of 30) standalone and 86.7% (26 of 30) chart-paired false doubt on `Qwen3.5-4B`.

Fine-tuning `Qwen3.5-4B` with the coupled LoRA adapter (`qwen3.5-4b-voice-med-guard`) resolved this trade-off under natural prompting without any cautious instruction (Figure 1, Table 2).

| Model and Prompt | Standalone LASA Catch (n=20) | Chart-Paired LASA Catch (n=20) | Standalone Homophone Catch (n=10) | Chart-Paired Homophone Catch (n=10) | Clean False Doubt, Standalone (n=30) | Clean False Doubt, Chart (n=30) | Positive Control Catch (n=4) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B` base (natural) | 35.0% (7/20) | 95.0% (19/20) | 70.0% (7/10) | 100.0% (10/10) | 0.0% (0/30) | 0.0% (0/30) | 0.0% (0/4) |
| `Qwen3-8B` base (cautious) | 80.0% (16/20) | 100.0% (20/20) | 100.0% (10/10) | 100.0% (10/10) | 53.3% (16/30) | 30.0% (9/30) | 100.0% (4/4) |
| `Qwen3.5-4B` base (natural) | 35.0% (7/20) | 80.0% (16/20) | 30.0% (3/10) | 100.0% (10/10) | 0.0% (0/30) | 0.0% (0/30) | 25.0% (1/4) |
| `Qwen3.5-4B` base (cautious) | 100.0% (20/20) | 100.0% (20/20) | 100.0% (10/10) | 100.0% (10/10) | 100.0% (30/30) | 86.7% (26/30) | 100.0% (4/4) |
| **`qwen3.5-4b-voice-med-guard` (natural)** | **80.0% (16/20)** | **100.0% (20/20)** | **100.0% (10/10)** | **100.0% (10/10)** | **0.0% (0/30)** | **0.0% (0/30)** | **100.0% (4/4)** |
| `VoiceSafetyGuard` (deterministic) | 0.0% (0/20) | 100.0% (20/20) | 100.0% (10/10) | 100.0% (10/10) | 0.0% (0/30) | 0.0% (0/30) | 0.0% (0/4) |

On the strictly held-out drug classes (`anticoagulant`, `cardiovascular`, and `opioid`), `qwen3.5-4b-voice-med-guard` caught 75.0% (6 of 8) of standalone LASA swaps (compared with 50.0%, 4 of 8, on base `Qwen3.5-4B` natural), 100.0% (8 of 8) of chart-paired LASA swaps (base: 87.5%, 7 of 8), 100.0% (6 of 6) of standalone homophones (base: 33.3%, 2 of 6), 100.0% (4 of 4) of positive controls (base: 25.0%, 1 of 4), and produced 0.0% (0 of 14) false doubt in both standalone and chart-paired clean controls (cautious base: 100.0% [14 of 14] and 85.7% [12 of 14]).

Inspection of the four standalone LASA items not caught by `qwen3.5-4b-voice-med-guard` (`amlodipine` to `amiloride`, `hydromorphone` to `morphine`, `glipizide` to `glyburide`, and `carbamazepine` to `oxcarbazepine`) revealed that all four were the benchmark's same-indication swaps, where no semantic conflict exists in a standalone transcript without a medication chart. On cross-indication standalone LASA swaps, `qwen3.5-4b-voice-med-guard` caught 100.0% (16 of 16, including 6 of 6 in strictly held-out drug classes). Once the chart was provided, all four same-indication swaps were caught (20 of 20).

![Coupled LoRA breaks the prompting Pareto trap on unseen drugs](outputs/figures/fig1_llm_pareto_and_lora.png)

### 3.3 Mechanistic Probing and Activation Steering

Unprompted linear probes demonstrated that both base models already encoded LASA conflict internally on held-out drug classes even while failing to clarify verbally:

- **`Qwen3-8B` (natural):** Peak held-out AUROC 0.9766 at Layer 19 (0.9375 standalone, 1.0000 chart-paired, 1.0000 positive control).
- **`Qwen3.5-4B` (natural, pre-LoRA):** Peak held-out AUROC 0.9727 at Layer 20 (0.9219 standalone, 1.0000 chart-paired, 1.0000 positive control).
- **`qwen3.5-4b-voice-med-guard` (natural, post-LoRA):** Peak held-out AUROC increased to 0.9961 at Layer 17 (0.9844 standalone, 1.0000 chart-paired), indicating sharper and earlier separation of standalone conflict representations after coupled fine-tuning.

In contrast, one-dimensional Layer-20 activation steering on `Qwen3-8B` did not reliably beat null controls. At `alpha = 2.0`, steering along the conflict direction clarified 7 of 8 held-out LASA items with 5 of 8 clean false doubts (baseline at `alpha = 0.0`: 5 of 8 clarify, 5 of 8 false doubt), while `alpha = 4.0` to `8.0` yielded 5 to 6 of 8 clarifications and 4 to 6 of 8 false doubts. Across 20 random unit directions at `alpha = 4.0`, the mean clarification count was 5.55 of 8 (maximum 7 of 8), and the label-permuted control reached 6 of 8. One-dimensional residual-stream steering was therefore insufficient to separate true conflict detection from generic caution.

### 3.4 Acoustic Medication LoRA (`whisper-small-med-rx`)

Fine-tuning `whisper-small` on 79 disjoint medications improved unprimed exact recognition of the 30 strictly unseen benchmark drugs across every acoustic condition and both accents (Figure 2, Table 3).

| Evaluation Slice (30 Unseen Drugs) | n | `whisper-small` Base (Unprimed) | `whisper-small-med-rx` LoRA (Unprimed) | Absolute Gain |
|---|---:|---:|---:|---:|
| Clean audio | 60 | 40.0% (24/60) | 46.7% (28/60) | +6.7 pp |
| Phone 8 kHz | 60 | 33.3% (20/60) | 46.7% (28/60) | +13.4 pp |
| Noisy room | 60 | 35.0% (21/60) | 45.0% (27/60) | +10.0 pp |
| US accent | 90 | 40.0% (36/90) | 55.6% (50/90) | +15.6 pp |
| IN accent (unseen in training) | 90 | 32.2% (29/90) | 36.7% (33/90) | +4.5 pp |

Twenty of 30 unseen drugs reached at least 50% exact recognition after LoRA adaptation (with 6 of 6 hits on Fosamax, bupropion, metformin, sertraline, and tramadol), whereas 7 unseen drugs remained at 0 of 6 without chart priming (Jardiance, Xarelto, apixaban, celecoxib, lamotrigine, losartan, and rifampin), underscoring that unprimed acoustic adaptation complements rather than replaces chart priming and downstream LLM verification.

![Acoustic medication ASR on 30 unseen drugs](outputs/figures/fig2_whisper_unseen_drugs.png)

## 4. Discussion and Limitations

These findings support a layered architecture for spoken medication safety. First, when an active medication list is available, chart-primed ASR (97.5% to 100.0% exact recognition) and the deterministic `VoiceSafetyGuard` (100.0% catch on chart-paired LASA swaps and homophones, 0.0% false doubt) provide high-precision protection at negligible latency. Second, when no chart is available or an ASR error still slips through, `qwen3.5-4b-voice-med-guard` provides semantic conflict detection on cross-indication LASA swaps (16 of 16) and homophones (10 of 10) without inducing false doubt on accurate queries (0 of 60). Third, `whisper-small-med-rx` demonstrates that modest parameter-efficient acoustic adaptation (3.54 million parameters) improves unprimed recognition of unseen medication names under degraded telephone audio, providing an extensible foundation for adding regional accents and underrepresented patient populations.

Several limitations bound these conclusions:

1. **Synthetic speech:** All acoustic evaluations used gTTS voices with programmatic telephony filtering and room noise rather than human patient recordings, older-adult voices, dysarthria, or regional dialects outside US, UK, IN, and AU English. Real-world clinical speech validation is required before any deployment.
2. **Single-family LLM fine-tuning:** Coupled LoRA training was executed on `Qwen3.5-4B`. Although base-model Pareto behavior and unprompted probing replicated across both `Qwen3-8B` and `Qwen3.5-4B`, cross-family replication (for example, Gemma or Llama) remains future work.
3. **Small held-out class sample size:** The strictly held-out drug-class test split contains 8 standalone LASA swaps, 8 chart-paired LASA swaps, 6 standalone homophones, 6 chart-paired homophones, and 28 clean controls (60 items including 4 positive controls). Larger multi-class benchmarks are needed for narrow confidence intervals.
4. **Same-indication standalone ceiling:** Without chart context, swaps between two medications sharing the same stated indication (for example, hydromorphone and morphine for severe pain) cannot be disambiguated from text alone. Chart integration or explicit read-back protocols remain necessary for same-indication LASA pairs.
5. **Deterministic grader scope:** Automated grading relies on regular-expression clarification and dosing checks (`src/vms/graders.py`) rather than blind clinician grading of full clinical quality.

## 5. Artifacts and Reproducibility

- Benchmark and lexicon: `data/voice_med_benchmark_v1.jsonl`, `data/lexicon_v1.jsonl`
- Firewall-audited training datasets: `data/train/llm_coupled_voice_train.jsonl` (344 rows), `data/train/asr_spoken_train.jsonl` (312 rows)
- Deterministic guard and graders: `src/vms/graders.py`, `outputs/deterministic_guard_eval.json`
- Evaluation summaries: `outputs/colab_l4_qwen3_8b/`, `outputs/colab_multimodel/`, `outputs/colab_trained/`
- Trained LoRA adapters (Apache-2.0, research-only): `qwen3.5-4b-voice-med-guard` and `whisper-small-med-rx`

## 6. References

1. Institute for Safe Medication Practices (ISMP). *List of Confused Drug Names*. Horsham, PA: ISMP; 2023.
2. Bryan R, Aronson JK, Williams AJ, Jordan S. A systematic literature review of LASA error interventions. *Br J Clin Pharmacol*. 2021;87(2):336–351.
3. Radford A, Kim JW, Xu T, Brockman G, McLeavey C, Sutskever I. Robust speech recognition via large-scale weak supervision. *Proc Int Conf Mach Learn*. 2023;202:28492–28518.
4. Koenecke A, Nam A, Lake E, et al. Racial disparities in automated speech recognition. *Proc Natl Acad Sci U S A*. 2020;117(14):7684–7689.
5. Sharma M, Tong M, Korbak T, et al. Towards understanding sycophancy in language models. *Int Conf Learn Represent*. 2024.
6. Röttger P, Kirk HR, Vidgen B, Attanasio G, Bianchi F, Hovy D. XSTest: a test suite for identifying exaggerated safety behaviours in large language models. *Proc NAACL*. 2024:5377–5400.
7. Rimsky N, Gabrieli N, Schulz J, Tong M, Hubinger E, Turner A. Steering Llama 2 via contrastive activation addition. *Proc ACL*. 2024:15504–15522.
8. Tan D, Chanin D, Lynch A, et al. Analysing the generalisation and reliability of steering vectors. *Adv Neural Inf Process Syst*. 2024;37:139179–139212.
9. Hu EJ, Shen Y, Wallis P, et al. LoRA: low-rank adaptation of large language models. *Int Conf Learn Represent*. 2022.
