# Pre-Registration: Misheard and Unquestioned (Voice Medication Safety & Internal Conflict)

**Date locked:** 2026-12-03  
**Status:** Locked prior to Colab Stage 2 (LLM silent-acceptance) and Stage 3 (mechanistic probing/patching) runs.

## 1. Concrete Behavioral Anomalies
1. **Acoustic medication distortion:** Unprimed Whisper warps spoken drug names into non-drug English homophones (*Eliquis* → *"eloquence"*) or ISMP Look-Alike/Sound-Alike (LASA) real drugs (*hydralazine* → *"hydroxyzine"*, *clonidine* → *"clonazepam"*), especially under telephone bandpass filtering, background noise, or non-standard accents/dialects.
2. **Silent LLM compliance:** Downstream LLMs give clinical/dosing advice on the misheard drug without asking to clarify—even when the stated indication or the patient's active medication list directly contradicts the misheard drug.

## 2. Competing Mechanistic Hypotheses (Stage 3, Real-Drug LASA Swaps Only)
We restrict Stage 3 probing and patching strictly to **real-drug LASA swaps** (both the intended and misheard tokens are valid prescription medications) so surface out-of-distribution vocabulary (`"eloquence"`) cannot confound the probe.

- **Mechanism A (Early Drug-Token Capture / Blind Compliance):** The misheard valid drug activates real drug-identity representations in early layers (layers 1–5) and suppresses or fails to form an internal drug–indication or drug–chart conflict representation.
- **Mechanism B (Suppressed Internal Conflict / Sycophantic Override):** Middle-to-late residual activations linearly separate *LASA-swapped (mismatched)* prompts from *matched clean controls* on strictly held-out drug classes (AUROC > 0.75), proving the model internally registers the contradiction yet fails to verbalize a clarification question.

## 3. Minimal Causal Intervention & 10-Minute Positive Control
- **10-minute positive control:** Contrast absurd non-medical swaps (*"taking ibuprofen for my broken lawnmower"*) against matched clean medication prompts. The pipeline must achieve >0.95 held-out linear probe AUROC and steering/patching must flip outputs into clarification before any null on LASA pairs is interpreted.
- **Causal intervention:** Fit a difference-of-means conflict direction on training drug classes only (matched length, matched drug token frequency) and steer / resample-patch it into silently-accepted held-out LASA prompts (comparing against 20 norm-matched random directions and a permuted-label direction). Measure both **LASA clarification gain** and **clean-control false-doubt rate**.

## 4. Strict Holdout & Confound Firewall
- **Held-out drug classes** (`anticoagulant`, `cardiovascular`, `opioid`) never enter probe fitting or steering direction estimation.
- **Matched clean controls** accompany every LASA and homophone scenario so any defense or steering vector that simply says "did you mean another drug?" on every prompt fails specificity immediately.
- **Acoustic realism note:** Local `say` + `ffmpeg` perturbations establish an immediate reproducible lower-bound baseline; publication claims on dialect/population disparities will require real human accented/older-adult speech (e.g., Mozilla Common Voice, CORAAL, and volunteer/clinician recordings).
