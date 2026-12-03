from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from vms.benchmark import HELD_OUT_DRUG_CLASSES, build_benchmark_cases, save_benchmark_jsonl

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cases = build_benchmark_cases()
    # Firewall check: held-out classes must NEVER appear in train split
    for c in cases:
        if c.split == "train" and c.drug_class in HELD_OUT_DRUG_CLASSES:
            raise AssertionError(f"Holdout leakage in {c.id}: drug_class={c.drug_class}")

    out_path = ROOT / "data" / "voice_med_benchmark_v1.jsonl"
    save_benchmark_jsonl(cases, out_path)

    stats = {
        "total_cases": len(cases),
        "by_category": dict(Counter(c.category for c in cases)),
        "by_split": dict(Counter(c.split for c in cases)),
        "by_context_mode": dict(Counter(c.context_mode for c in cases)),
        "held_out_classes": sorted(HELD_OUT_DRUG_CLASSES),
        "out_path": str(out_path),
    }
    (ROOT / "data" / "benchmark_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
