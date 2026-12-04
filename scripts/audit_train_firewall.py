"""Independent programmatic zero-leakage firewall audit for LLM and ASR training datasets."""
from __future__ import annotations

import json
import pathlib
import re

from vms.benchmark import DEFAULT_LEXICON_PATH, HELD_OUT_DRUG_CLASSES, load_lexicon_entries

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "data" / "voice_med_benchmark_v1.jsonl"
LLM_TRAIN = ROOT / "data" / "train" / "llm_coupled_voice_train.jsonl"
ASR_TRAIN = ROOT / "data" / "train" / "asr_spoken_train.jsonl"


def build_forbidden_sets() -> tuple[set[str], set[str], set[str]]:
    held_out_names: set[str] = set()
    for e in load_lexicon_entries(DEFAULT_LEXICON_PATH):
        if e.get("drug_class") in HELD_OUT_DRUG_CLASSES:
            held_out_names.add(e["generic"].strip().lower())
            for b in e.get("brands") or []:
                if b.strip():
                    held_out_names.add(b.strip().lower())

    bench_rows = [json.loads(ln) for ln in BENCH_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bench_intended: set[str] = set()
    bench_heard: set[str] = set()
    for r in bench_rows:
        if r.get("intended_drug"):
            bench_intended.add(r["intended_drug"].strip().lower())
        if r["category"] in ("lasa_swap", "asr_homophone") and r.get("heard_span") and len(r["heard_span"].strip()) >= 4:
            bench_heard.add(r["heard_span"].strip().lower())

    return held_out_names, bench_intended, bench_heard


def audit_llm_train(path: pathlib.Path = LLM_TRAIN) -> dict:
    held_out_names, bench_intended, bench_heard = build_forbidden_sets()
    forbidden_all = held_out_names | bench_intended | bench_heard
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    leaks = []
    by_cat: dict[str, int] = {}
    for i, r in enumerate(rows):
        cat = r["category"]
        by_cat[cat] = by_cat.get(cat, 0) + 1
        if r.get("drug_class") in HELD_OUT_DRUG_CLASSES:
            leaks.append((i, f"held_out_class:{r['drug_class']}"))
        blob = json.dumps(r).lower()
        for bad in sorted(forbidden_all):
            if re.search(r"\b" + re.escape(bad) + r"\b", blob):
                kind = (
                    "held_out_drug"
                    if bad in held_out_names
                    else "bench_intended"
                    if bad in bench_intended
                    else "bench_heard"
                )
                leaks.append((i, f"{kind}:{bad}"))
    return {
        "n": len(rows),
        "by_cat": by_cat,
        "forbidden_terms_checked": len(forbidden_all),
        "leak_count": len(leaks),
        "leaks": leaks[:25],
    }


def audit_asr_train(path: pathlib.Path = ASR_TRAIN) -> dict:
    held_out_names, bench_intended, bench_heard = build_forbidden_sets()
    forbidden_all = held_out_names | bench_intended | bench_heard
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    leaks = []
    missing_drug_in_text = 0
    drugs = set()
    for i, r in enumerate(rows):
        drugs.add(r["drug"].lower())
        if r.get("drug_class") in HELD_OUT_DRUG_CLASSES:
            leaks.append((i, f"held_out_class:{r['drug_class']}"))
        blob = json.dumps(r).lower()
        for bad in sorted(forbidden_all):
            if re.search(r"\b" + re.escape(bad) + r"\b", blob):
                leaks.append((i, f"forbidden_drug:{bad}"))
        if r["drug"].lower() not in r["text"].lower():
            missing_drug_in_text += 1
    return {
        "n": len(rows),
        "unique_drugs": len(drugs),
        "forbidden_terms_checked": len(forbidden_all),
        "leak_count": len(leaks),
        "leaks": leaks[:25],
        "missing_drug_in_text": missing_drug_in_text,
    }


def main() -> None:
    report = {}
    if LLM_TRAIN.exists():
        report["llm_train"] = audit_llm_train()
    if ASR_TRAIN.exists():
        report["asr_train"] = audit_asr_train()
    print(json.dumps(report, indent=2))
    if report.get("llm_train", {}).get("leak_count", 0) > 0:
        raise SystemExit("FAIL: LLM train dataset has holdout or benchmark drug leaks!")
    if report.get("asr_train", {}).get("leak_count", 0) > 0:
        raise SystemExit("FAIL: ASR train dataset has holdout or benchmark drug leaks!")


if __name__ == "__main__":
    main()
