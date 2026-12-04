# Launch Posts (X and Bluesky)

> Written in Parker's casual public voice (`parker-voice`): opens with "I built ...", short lines, real numbers, honest limits up front, no emoji on X, no hashtags, no hype words. Fill in `[WHY: ask Parker]` before posting.

---

## X Thread (6 posts)

### Post 1
I built a benchmark and two small open-weight LoRA adapters for catching misheard medication names in voice AI.

[WHY: ask Parker]

Only tested on synthetic text-to-speech audio (US, UK, Indian, Australian accents) and 124 benchmark cases so far. Research only, not for clinical use.

https://github.com/elparko/voice-med-safety

### Post 2
When automatic speech recognition runs unprimed on 8 kHz phone audio, whisper-small only got 39.2% of spoken drug names right (47/120).

Passing the patient's active medication list into Whisper's initial_prompt jumped that to 99.2% (119/120), and 100% (360/360) on whisper-large-v3-turbo.

### Post 3
When a misheard drug still hits the language model, base Qwen3-8B and Qwen3.5-4B silently gave dosing advice for the wrong drug on 65% (13/20) of standalone look-alike sound-alike swaps (like hydralazine heard as hydroxyzine).

Adding a cautious system prompt broke clean queries instead: 53% to 100% false doubt on accurate drug questions.

### Post 4
Interestingly, linear probes on unprompted Layer 19/20 activations already detected the drug conflict at 0.92 to 0.94 AUROC standalone (1.00 with a chart) on held-out drug classes.

1D activation steering at Layer 20 didn't beat 20 random directions though (max 7/8 vs random max 7/8).

### Post 5
So I trained a coupled LoRA on Qwen3.5-4B using 344 matched error-and-clean pairs, holding out all 30 benchmark drugs and all anticoagulant, cardiovascular, and opioid drugs.

With a normal prompt (no cautious hint), it caught 16/16 cross-indication standalone swaps, 20/20 chart-paired swaps, 10/10 homophones, and had 0/60 false doubt on clean queries.

### Post 6
I also trained a 3.54M-param LoRA on whisper-small across 79 disjoint drugs so it's easy to extend to more accents. On 30 unseen drugs without chart priming, 8 kHz phone accuracy went from 33.3% to 46.7% and unseen Indian English went from 32.2% to 36.7%.

Still doesn't fix same-indication swaps without a chart (like hydromorphone vs morphine). If you try it let me know what breaks.

---

## Bluesky Single-Post Summary

I built a 124-case benchmark and two small Apache-2.0 LoRA adapters (for Qwen3.5-4B and whisper-small) to test and catch misheard medication names in voice AI.

[WHY: ask Parker]

Base Qwen3.5-4B silently accepted 65% of standalone sound-alike swaps under a normal prompt, and a cautious prompt caused 100% false doubt on clean questions. Coupled LoRA training on 344 drug-disjoint pairs caught 16/16 cross-indication swaps and 20/20 chart-paired swaps with 0/60 false doubt.

Only tested on synthetic TTS audio and 124 cases so far. Research only. If you try it let me know what breaks.

https://github.com/elparko/voice-med-safety
