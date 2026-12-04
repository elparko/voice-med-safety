# Launch Posts (X and Bluesky)

> Written in Parker's casual public voice (`parker-voice`): opens with "I built ...", short lines, real audited v2 numbers, honest limits up front, no emoji on X, no hashtags, no hype words. Fill in `[WHY: ask Parker]` before posting.

---

## X Thread (6 posts)

### Post 1
I built a benchmark and two small open-weight LoRA adapters for catching misheard medication names in voice AI.

[WHY: ask Parker]

Only tested on synthetic text-to-speech audio and 124 benchmark cases so far. Research only, not for clinical use.

https://github.com/elparko/voice-med-safety

### Post 2
When automatic speech recognition runs unprimed on 8 kHz phone audio, whisper-small only got 39.2% of spoken drug names right (47/120).

Passing the patient's active medication list into Whisper's initial_prompt jumped that to 99.2% (119/120), and 100% (360/360) on whisper-large-v3-turbo.

### Post 3
When a misheard drug still hits the language model under a normal prompt, base Qwen3.5-4B got 0/20 strict standalone look-alike sound-alike catches (like hydralazine heard as hydroxyzine) and 0/10 standalone homophone catches.

Adding a cautious prompt broke clean queries instead: 87% to 100% false doubt on accurate drug questions in Qwen3.5-4B.

### Post 4
Unprompted linear probes on Layer 20 activations detected the drug conflict above a 200-permutation null (0.973 AUROC vs 0.742 null).

Residual-norm-calibrated 1D steering at Layer 20 didn't beat 10 random directions though (3/8 vs random 1 to 3/8) and didn't flip positive controls.

### Post 5
So I trained a coupled LoRA on Qwen3.5-4B using 360 drug-disjoint pairs (zero overlap with any benchmark drug or any anticoagulant, cardiovascular, or opioid drug).

Under a normal prompt, strict standalone LASA catch went from 0/20 to 16/20 (McNemar p = 0.00003; 0/8 to 6/8 on held-out drug classes, p = 0.031), audited chart-paired LASA went from 6/20 to 19/20 (p = 0.00024), standalone homophones went from 0/10 to 10/10 (p = 0.002), with 0/60 false doubt and 0/64 wrong-drug guesses.

### Post 6
I also trained a 3.54M-param LoRA on whisper-small across 79 disjoint drugs. On 174 paired utterances of 29 unseen drugs, unprimed accuracy went from 35.6% to 43.7% (McNemar p = 0.016; US p = 0.006, unseen Indian English p = 0.48, not significant).

Still has rough edges: manual review caught wrong Xarelto food advice on 1 of 2 clean items and templated evening-dose wording on some once-daily drugs, and same-indication swaps still need a chart. If you try it let me know what breaks.

---

## Bluesky Single-Post Summary

I built a 124-case benchmark and two small Apache-2.0 LoRA adapters (for Qwen3.5-4B and whisper-small) to test and catch misheard medication names in voice AI.

[WHY: ask Parker]

On strictly unseen drugs under a normal prompt, coupled LoRA training moved Qwen3.5-4B strict standalone sound-alike catch from 0/20 to 16/20 (McNemar p = 0.00003; 0/8 to 6/8 on held-out drug classes, p = 0.031) and audited chart-paired catch from 6/20 to 19/20, with 0/60 false doubt and 0/64 wrong-drug guesses.

Only tested on synthetic TTS audio and 124 cases so far, and manual review still caught clean-control dosing errors (including wrong Xarelto food advice on 1 of 2 clean items). Research only. If you try it let me know what breaks.

https://github.com/elparko/voice-med-safety
