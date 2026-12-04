"""Colab L4 training & held-out evaluation for `whisper-small-med-rx` (Local Medication ASR).

Synthesizes multi-accent (US, UK, AU — holding out `IN` Indian English as an unseen OOD accent!)
+ degraded (clean, 8 kHz phone, noisy room) audio from `asr_spoken_train.jsonl` (strictly disjoint
from all 30 evaluation drugs in `voice_med_benchmark_v1.jsonl`), fine-tunes `openai/whisper-small`
with LoRA (r=16, alpha=32) via Hugging Face Transformers + PEFT, and evaluates Base vs. Fine-Tuned
on BOTH unseen held-out drugs and unseen accent (`IN`) across clean, 8 kHz phone, and noisy room!
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import shutil
import subprocess
import time
from typing import Any

import librosa
import numpy as np
import torch
from gtts import gTTS
from peft import LoraConfig, get_peft_model
from scipy.stats import binomtest
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_wav(text: str, tld: str, out_wav: pathlib.Path) -> pathlib.Path:
    if out_wav.exists():
        return out_wav
    mp3 = out_wav.with_suffix(".mp3")
    gTTS(text=text, lang="en", tld=tld).save(str(mp3))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "16000", "-ac", "1", str(out_wav)],
        check=True,
    )
    mp3.unlink(missing_ok=True)
    return out_wav


def degrade_wav(src: pathlib.Path, dst: pathlib.Path, cond: str) -> pathlib.Path:
    if dst.exists():
        return dst
    if cond == "clean":
        shutil.copyfile(src, dst)
    elif cond == "phone_8khz":
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", "highpass=f=300,lowpass=f=3400,aresample=8000,aresample=16000", str(dst)],
            check=True,
        )
    elif cond == "noisy_room":
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.04:sample_rate=16000",
                "-filter_complex", "[0:a]highpass=f=300,lowpass=f=3400[s];[s][1:a]amix=inputs=2:duration=shortest:normalize=0",
                "-ar", "16000", "-ac", "1", str(dst),
            ],
            check=True,
        )
    return dst


def eval_whisper_hf(
    model: Any,
    processor: WhisperProcessor,
    eval_items: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    model.eval()
    rows = []
    forced_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")
    for item in eval_items:
        audio, _ = librosa.load(item["wav"], sr=16000)
        feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=model.dtype)
        with torch.no_grad():
            gen_ids = model.generate(input_features=feats, forced_decoder_ids=forced_ids, max_new_tokens=96)
        tx = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        hit = bool(re.search(r"\b" + re.escape(item["drug"].lower()) + r"\b", tx.lower()))
        rows.append({**item, "transcript": tx, "exact_hit": hit})

    summary: dict[str, Any] = {}
    for cond in ("clean", "phone_8khz", "noisy_room"):
        sub = [r for r in rows if r["condition"] == cond]
        if sub:
            summary[f"unseen_drugs__{cond}"] = {"n": len(sub), "exact_drug_acc": round(sum(r["exact_hit"] for r in sub) / len(sub), 4)}
    for acc in ("us", "in"):
        sub = [r for r in rows if r["accent"] == acc]
        if sub:
            summary[f"unseen_drugs__accent_{acc}"] = {"n": len(sub), "exact_drug_acc": round(sum(r["exact_hit"] for r in sub) / len(sub), 4)}
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", type=pathlib.Path, default=pathlib.Path("/content/asr_spoken_train.jsonl"))
    ap.add_argument("--bench-jsonl", type=pathlib.Path, default=pathlib.Path("/content/voice_med_benchmark_v1.jsonl"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/whisper_med_rx_out"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--max-train-rows", type=int, default=240)
    args = ap.parse_args()

    set_all_seeds(42)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = pathlib.Path("/content/whisper_train_audio")
    audio_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(42)
    rng.shuffle(train_rows)
    train_rows = train_rows[: args.max_train_rows]

    # Train accents: US, UK, AU (HOLD OUT `IN` Indian English as unseen accent!)
    train_accents = [("us", "com"), ("uk", "co.uk"), ("au", "com.au")]
    train_conds = ["clean", "phone_8khz", "noisy_room"]
    train_audio: list[dict[str, Any]] = []
    for idx, r in enumerate(train_rows):
        acc_name, tld = train_accents[idx % len(train_accents)]
        cond = train_conds[idx % len(train_conds)]
        raw_wav = make_wav(r["text"], tld, audio_dir / f"tr_{idx:04d}_raw.wav")
        deg_wav = degrade_wav(raw_wav, audio_dir / f"tr_{idx:04d}_{cond}.wav", cond)
        train_audio.append({"wav": str(deg_wav), "text": r["text"], "drug": r["drug"]})

    # Held-out unseen evaluation drugs from voice_med_benchmark_v1.jsonl (case-insensitive dedup!)
    bench = [json.loads(ln) for ln in args.bench_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    uniq = {}
    for c in bench:
        if c["category"] in ("lasa_swap", "asr_homophone") and c["context_mode"] == "standalone":
            uniq.setdefault(c["intended_drug"].strip().lower(), c)
    eval_items: list[dict[str, Any]] = []
    for c in list(uniq.values()):
        slug = re.sub(r"[^a-z0-9]+", "_", c["intended_drug"].lower())
        for acc_name, tld in (("us", "com"), ("in", "co.in")):
            raw_wav = make_wav(c["spoken_ground_truth"], tld, audio_dir / f"ev_{slug}_{acc_name}_raw.wav")
            for cond in ("clean", "phone_8khz", "noisy_room"):
                deg_wav = degrade_wav(raw_wav, audio_dir / f"ev_{slug}_{acc_name}_{cond}.wav", cond)
                eval_items.append({"drug": c["intended_drug"], "accent": acc_name, "condition": cond, "wav": str(deg_wav)})
    print(f"[AUDIO] Prepared {len(train_audio)} train + {len(eval_items)} held-out eval wavs in {time.time() - t0:.1f}s", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    processor = WhisperProcessor.from_pretrained("openai/whisper-small", language="en", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small", torch_dtype=dtype).to(device)

    base_eval = eval_whisper_hf(model, processor, eval_items, device)
    print("[BASE WHISPER-SMALL UNSEEN DRUGS]", json.dumps(base_eval["summary"], indent=2), flush=True)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    grad_accum = 8
    total_steps = max(1, (len(train_audio) * args.epochs) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)

    model.train()
    losses = []
    epoch_losses = []
    for ep in range(args.epochs):
        rng.shuffle(train_audio)
        opt.zero_grad(set_to_none=True)
        for idx, item in enumerate(train_audio):
            audio, _ = librosa.load(item["wav"], sr=16000)
            feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            labels = processor.tokenizer(item["text"], return_tensors="pt").input_ids.to(device)
            loss = model(input_features=feats, labels=labels).loss / grad_accum
            loss.backward()
            losses.append(float(loss.item() * grad_accum))
            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(train_audio):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        ep_l = round(float(np.mean(losses[-len(train_audio):])), 4)
        epoch_losses.append(ep_l)
        print(f"[TRAIN WHISPER] epoch {ep + 1}/{args.epochs} | mean_loss={ep_l:.4f}", flush=True)

    adapter_dir = args.out_dir / "whisper-small-med-rx-lora"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)

    ft_eval = eval_whisper_hf(model, processor, eval_items, device)
    print("[FT WHISPER-SMALL-MED-RX UNSEEN DRUGS]", json.dumps(ft_eval["summary"], indent=2), flush=True)

    def paired_mcnemar_slice(pred):
        b_s = [r for r in base_eval["rows"] if pred(r)]
        f_s = [r for r in ft_eval["rows"] if pred(r)]
        b01 = sum(1 for b, f in zip(b_s, f_s) if (not b["exact_hit"]) and f["exact_hit"])
        b10 = sum(1 for b, f in zip(b_s, f_s) if b["exact_hit"] and (not f["exact_hit"]))
        p = float(binomtest(min(b01, b10), b01 + b10, 0.5).pvalue) if (b01 + b10) > 0 else 1.0
        return {"n": len(b_s), "base_hits": sum(b["exact_hit"] for b in b_s), "ft_hits": sum(f["exact_hit"] for f in f_s), "b01_gain": b01, "b10_loss": b10, "mcnemar_p": round(p, 5)}

    paired = {
        "all": paired_mcnemar_slice(lambda r: True),
        "clean": paired_mcnemar_slice(lambda r: r["condition"] == "clean"),
        "phone_8khz": paired_mcnemar_slice(lambda r: r["condition"] == "phone_8khz"),
        "noisy_room": paired_mcnemar_slice(lambda r: r["condition"] == "noisy_room"),
        "accent_us": paired_mcnemar_slice(lambda r: r["accent"] == "us"),
        "accent_in": paired_mcnemar_slice(lambda r: r["accent"] == "in"),
    }
    print("[WHISPER PAIRED MCNEMAR]", json.dumps(paired, indent=2), flush=True)

    report = {
        "seed": 42,
        "train_n": len(train_audio),
        "unique_eval_drugs": len(uniq),
        "epochs": args.epochs,
        "epoch_losses": epoch_losses,
        "elapsed_s": round(time.time() - t0, 1),
        "base_eval": base_eval["summary"],
        "ft_eval": ft_eval["summary"],
        "paired_mcnemar": paired,
        "base_rows": base_eval["rows"],
        "ft_rows": ft_eval["rows"],
    }
    (args.out_dir / "whisper_med_rx_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[DONE] whisper-small-med-rx finished.", flush=True)


if __name__ == "__main__":
    main()
