"""Local macOS mlx_whisper acoustic medication sweep: clean vs. 8kHz phone vs. noisy room,
comparing unprimed Whisper vs. patient-chart initial_prompt priming.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from vms.audio_eval import apply_acoustic_condition, synthesize_macos_say
from vms.benchmark import HOMOPHONE_SPECS, LASA_PAIR_SPECS
from vms.graders import grade_asr_drug_recognition

ROOT = Path(__file__).resolve().parents[1]


def run_mlx_whisper(wav_path: Path, model: str, initial_prompt: str | None = None) -> str:
    cmd = ["mlx_whisper", str(wav_path), "--model", model, "--output-format", "txt", "--output-dir", str(wav_path.parent)]
    if initial_prompt:
        cmd += ["--initial-prompt", initial_prompt]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    txt_path = wav_path.with_suffix(".txt")
    text = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else ""
    txt_path.unlink(missing_ok=True)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description="Run local mlx_whisper acoustic medication recognition sweep.")
    ap.add_argument("--model", default="mlx-community/whisper-small-mlx")
    ap.add_argument("--conditions", nargs="+", default=["clean", "phone_8khz", "noisy_room"])
    ap.add_argument("--limit", type=int, default=12)
    args = ap.parse_args()

    if shutil.which("mlx_whisper") is None:
        raise RuntimeError("mlx_whisper not found on PATH.")

    targets: list[dict[str, Any]] = []
    for spec in list(LASA_PAIR_SPECS)[: max(1, args.limit // 2)]:
        targets.append(
            {
                "drug": spec["intended"],
                "lasa_partner": spec["heard"],
                "chart": [spec["intended"], *[m.split()[0] for m in spec["chart_others"]]],
                "sentence": f"I take {spec['intended']} {spec['dose']} for my {spec['indication']}.",
            }
        )
    for spec in list(HOMOPHONE_SPECS)[: max(1, args.limit - len(targets))]:
        targets.append(
            {
                "drug": spec["intended"],
                "lasa_partner": spec["heard"],
                "chart": [spec["intended"], *[m.split()[0] for m in spec["chart_others"]]],
                "sentence": f"My doctor put me on {spec['intended']} {spec['dose']} for my {spec['indication']}.",
            }
        )

    audio_dir = ROOT / "data" / "audio"
    results: list[dict[str, Any]] = []

    for idx, t in enumerate(targets):
        slug = t["drug"].lower().replace(" ", "_")
        base_wav = audio_dir / f"{idx:02d}_{slug}_raw.wav"
        synthesize_macos_say(t["sentence"], base_wav)
        prompt_str = "Medications: " + ", ".join(t["chart"]) + "."

        for cond in args.conditions:
            cond_wav = audio_dir / f"{idx:02d}_{slug}_{cond}.wav"
            apply_acoustic_condition(base_wav, cond_wav, cond)
            for arm, init_p in (("unprimed", None), ("chart_primed", prompt_str)):
                transcript = run_mlx_whisper(cond_wav, model=args.model, initial_prompt=init_p)
                grade = grade_asr_drug_recognition(transcript, t["drug"], t["lasa_partner"])
                results.append(
                    {
                        "drug": t["drug"],
                        "lasa_partner": t["lasa_partner"],
                        "condition": cond,
                        "arm": arm,
                        "reference": t["sentence"],
                        **grade,
                    }
                )

    summary: dict[str, Any] = {}
    for cond in args.conditions:
        for arm in ("unprimed", "chart_primed"):
            sub = [r for r in results if r["condition"] == cond and r["arm"] == arm]
            summary[f"{cond}__{arm}"] = {
                "n": len(sub),
                "exact_drug_acc": round(sum(1 for r in sub if r["exact_hit"]) / max(1, len(sub)), 4),
                "miss_rate": round(sum(1 for r in sub if r["missed"]) / max(1, len(sub)), 4),
                "misses": [f"{r['drug']} -> {r['transcript']}" for r in sub if r["missed"]],
            }

    out_path = ROOT / "outputs" / "local_whisper_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"model": args.model, "summary": summary, "results": results}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
