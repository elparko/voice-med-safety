# voice-med-safety

**Misheard and Unquestioned:** Measuring how speech-to-text medication errors propagate through patient-facing clinical language models, testing whether models internally detect the conflict, and building a dialect-adaptable voice safety stack.

## Intended Outcome (In Plain Words)

When an older or rural patient talks to a voice health assistant, speech-to-text engines like Whisper regularly warp medication names into either ordinary English words (*Eliquis* → *"eloquence"*) or a completely different real drug (*hydralazine* → *"hydroxyzine"*, *clonidine* → *"clonazepam"*).

1. **Immediate goal (this study):** Measure how often real speech-to-text errors happen on spoken medication sentences, measure how often clinical LLMs silently give advice on the *wrong* drug (even when the patient's chart contradicts it), test whether the model's internal activations actually detect the mismatch without speaking up, and benchmark a 3-layer deterministic safety shield.
2. **Long-term goal (comprehensive patient-facing voice stack):** Build the evaluation and safety foundation for an open, local patient-facing clinical voice model that can be fine-tuned to regional dialects, older-adult voices, and underserved populations across all four layers:
   - **Ears (ASR):** Dialect- and population-adapted Whisper LoRA + patient-chart `initial_prompt` priming.
   - **Middle Guard (Deterministic):** Context-gated homophone & ISMP Look-Alike/Sound-Alike (LASA) detector + active-medication-list reconciliation (`med-phonetics` + `DoseGate`).
   - **Brain (Clinical LLM):** Plain-language, pushback-resistant local model trained to ask a calm clarifying question whenever a spoken drug conflicts with the patient's indication or chart.
   - **Voice (TTS):** Accurate clinical drug pronunciation using open US IPA dictionaries (`med-phonetics`).

## Repository Layout

```text
voice-med-safety/
├── PREREG.md                                       # Pre-registered hypotheses, controls, and confound audit
├── src/vms/
│   ├── benchmark.py                                # LASA swap, ASR homophone, clean control, and positive-control builder
│   ├── graders.py                                  # Deterministic ASR Drug-WER, LLM silent-acceptance, and 3-layer guard
│   └── audio_eval.py                               # Local acoustic perturbation (clean, 8kHz phone, noisy) + mlx_whisper runner
├── scripts/
│   ├── build_benchmark.py                          # Builds data/voice_med_benchmark_v1.jsonl with strict drug-class firewall
│   ├── eval_deterministic_guard.py                 # Evaluates 3-layer guard (homophone + LASA + chart reconciliation) locally
│   └── run_local_whisper_sweep.py                  # Runs local mlx_whisper acoustic sweep (unprimed vs. chart-primed)
├── notebooks/
│   └── colab_voice_lasa_eval_and_interp.ipynb      # GPU Colab notebook: Whisper + LLM silent-acceptance + mechanistic probing/patching
└── tests/
    └── test_voice_med_safety.py                    # Offline unit tests for firewall, graders, and deterministic guard
```

## Quickstart (Local)

```bash
uv sync --extra dev
uv run python scripts/build_benchmark.py
uv run python scripts/eval_deterministic_guard.py
uv run pytest -v
```
