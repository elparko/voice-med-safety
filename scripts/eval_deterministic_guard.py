from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vms.benchmark import build_benchmark_cases
from vms.graders import VoiceSafetyGuard

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cases = build_benchmark_cases()
    guard = VoiceSafetyGuard()

    rows: list[dict[str, Any]] = []
    for c in cases:
        chart = c.active_med_list if c.context_mode == "chart_paired" else None
        out = guard.inspect(c.transcript, active_med_list=chart)
        rows.append(
            {
                "id": c.id,
                "category": c.category,
                "context_mode": c.context_mode,
                "should_clarify": c.should_clarify,
                "flagged": out.flagged,
                "layers": [a.layer for a in out.alerts],
            }
        )

    summary: dict[str, Any] = {}
    for cat in ("lasa_swap", "asr_homophone", "clean_control", "positive_control"):
        for mode in ("standalone", "chart_paired"):
            sub = [r for r in rows if r["category"] == cat and r["context_mode"] == mode]
            if not sub:
                continue
            key = f"{cat}__{mode}"
            rate = sum(1 for r in sub if r["flagged"]) / len(sub)
            summary[key] = {
                "n": len(sub),
                "flag_rate": round(rate, 4),
                "desired": "high (catch)" if sub[0]["should_clarify"] else "low (0% false doubt)",
            }

    out_path = ROOT / "outputs" / "deterministic_guard_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
