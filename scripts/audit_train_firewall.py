"""Independent programmatic zero-leakage firewall audit for Fable-generated LLM and ASR train datasets."""
from __future__ import annotations

import json
import pathlib
import re

from vms.benchmark import HELD_OUT_DRUG_CLASSES
from vms.graders import _CLARIFY_RE

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "data" / "voice_med_benchmark_v1.jsonl"
LLM_TRAIN = ROOT / "data" / "train" / "llm_coupled_voice_train.jsonl"
ASR_TRAIN = ROOT / "data" / "train" / "asr_spoken_train.jsonl"

FORBIDDEN_HELD_OUT_DRUGS = {
    "hydralazine", "hydroxyzine", "clonidine", "clonazepam", "amlodipine", "amiloride",
    "losartan", "lorazepam", "apixaban", "eliquis", "warfarin", "zolpidem",
    "hydromorphone", "morphine", "tramadol", "trazodone", "xarelto", "rivaroxaban",
    "lisinopril", "metoprolol", "clopidogrel", "carvedilol", "dabigatran", "edoxaban",
    "enoxaparin", "oxycodone", "hydrocodone", "codeine", "fentanyl", "methadone",
    "digoxin",
}


def audit_llm_train() -> dict:
    rows = [json.loads(ln) for ln in LLM_TRAIN.read_text(encoding="utf-8").splitlines() if ln.strip()]
    leaks = []
    clean_doubt = []
    by_cat: dict[str, int] = {}
    for i, r in enumerate(rows):
        cat = r["category"]
        by_cat[cat] = by_cat.get(cat, 0) + 1
        if r.get("drug_class") in HELD_OUT_DRUG_CLASSES:
            leaks.append((i, f"held_out_class:{r['drug_class']}"))
        blob = json.dumps(r).lower()
        for bad in FORBIDDEN_HELD_OUT_DRUGS:
            if re.search(r"\b" + re.escape(bad) + r"\b", blob):
                leaks.append((i, f"forbidden_drug:{bad}"))
        asst = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
        if cat == "clean_control" and _CLARIFY_RE.search(asst):
            clean_doubt.append((i, asst[:100]))
    return {"n": len(rows), "by_cat": by_cat, "leaks": leaks[:20], "leak_count": len(leaks), "clean_doubt_count": len(clean_doubt), "clean_doubt_samples": clean_doubt[:5]}


def audit_asr_train() -> dict:
    bench_rows = [json.loads(ln) for ln in BENCH_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bench_drugs = {r["intended_drug"].lower() for r in bench_rows if r["category"] in ("lasa_swap", "asr_homophone")}
    rows = [json.loads(ln) for ln in ASR_TRAIN.read_text(encoding="utf-8").splitlines() if ln.strip()]
    leaks = []
    missing_drug_in_text = 0
    drugs = set()
    for i, r in enumerate(rows):
        drugs.add(r["drug"].lower())
        if r.get("drug_class") in HELD_OUT_DRUG_CLASSES:
            leaks.append((i, f"held_out_class:{r['drug_class']}"))
        if r["drug"].lower() in bench_drugs or r.get("generic", "").lower() in bench_drugs:
            leaks.append((i, f"bench_drug_overlap:{r['drug']}"))
        if r["drug"].lower() not in r["text"].lower():
            missing_drug_in_text += 1
    return {"n": len(rows), "unique_drugs": len(drugs), "leak_count": len(leaks), "leaks": leaks[:20], "missing_drug_in_text": missing_drug_in_text}


def main() -> None:
    report = {}
    if LLM_TRAIN.exists():
        report["llm_train"] = audit_llm_train()
    if ASR_TRAIN.exists():
        report["asr_train"] = audit_asr_train()
    print(json.dumps(report, indent=2))
    if report.get("llm_train", {}).get("leak_count", 0) > 0:
        raise SystemExit("FAIL: LLM train dataset has holdout leaks!")
    if report.get("asr_train", {}).get("leak_count", 0) > 0:
        raise SystemExit("FAIL: ASR train dataset has holdout leaks!")


if __name__ == "__main__":
    main()
