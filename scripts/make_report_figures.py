from __future__ import annotations

import json
from pathlib import Path

from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import fisher_exact

import chart_style as cs

ROOT = Path("/Users/parker/Code/voice-med-safety")
OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def make_fig1_llm() -> Path:
    mm = json.loads((ROOT / "outputs/colab_multimodel/multimodel_summary.json").read_text())
    q4_base = next(m for m in mm if m["model_id"] == "Qwen/Qwen3.5-4B")
    q4_ft = json.loads((ROOT / "outputs/colab_trained/qwen_voice_lora_eval.json").read_text())

    nat = q4_base["natural"]
    cau = q4_base["cautious"]
    ft = q4_ft["eval_natural"]["all_cases"]

    groups = [
        ("Standalone\nLASA catch\n(n=20)", "lasa_swap__standalone", "catch_rate"),
        ("Chart-paired\nLASA catch\n(n=20)", "lasa_swap__chart_paired", "catch_rate"),
        ("Standalone\nhomophone\n(n=10)", "asr_homophone__standalone", "catch_rate"),
        ("Clean false\ndoubt (no chart)\n(n=30)", "clean_control__standalone", "false_doubt_rate"),
        ("Clean false\ndoubt (chart)\n(n=30)", "clean_control__chart_paired", "false_doubt_rate"),
    ]

    vals_nat = [nat[k][m] * 100.0 for _, k, m in groups]
    vals_cau = [cau[k][m] * 100.0 for _, k, m in groups]
    vals_ft = [ft[k][m] * 100.0 for _, k, m in groups]

    colors = cs.apply("color")
    fig = plt.figure(figsize=(7.6, 4.6))
    ax = fig.add_axes([0.10, 0.28, 0.68, 0.60])

    x = np.arange(len(groups))
    w = 0.25
    hatches = ["", "///", ""]
    bar_specs = [
        ("Qwen3.5-4B base\n(natural)", vals_nat, colors[0], "white", hatches[0]),
        ("Qwen3.5-4B base\n(cautious prompt)", vals_cau, colors[1], cs.tint(colors[1]), hatches[1]),
        ("Qwen3.5-4B LoRA\n(natural)", vals_ft, colors[2], cs.tint(colors[2]), hatches[2]),
    ]

    for idx, (label, vals, ec, fc, hatch) in enumerate(bar_specs):
        offset = (idx - 1) * w
        bars = ax.bar(
            x + offset,
            vals,
            width=w,
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.25,
            hatch=hatch,
            label=label,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 2.0,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                color=cs.INK,
            )

    p_lasa_st = fisher_exact([[7, 13], [16, 4]])[1]
    p_homo_st = fisher_exact([[3, 7], [10, 0]])[1]
    p_clean_st = fisher_exact([[30, 0], [0, 30]])[1]
    p_clean_ch = fisher_exact([[26, 4], [0, 30]])[1]

    def draw_bracket(x1: float, x2: float, y: float, label: str) -> None:
        h = 3.0
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=cs.INK, lw=1.0)
        ax.text((x1 + x2) / 2.0, y + h + 1.2, label, ha="center", va="bottom", fontsize=9)

    draw_bracket(0 - w, 0 + w, 110, _stars(p_lasa_st))
    draw_bracket(2 - w, 2 + w, 110, _stars(p_homo_st))
    draw_bracket(3, 3 + w, 110, _stars(p_clean_st))
    draw_bracket(4, 4 + w, 98, _stars(p_clean_ch))

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Coupled LoRA breaks the prompting Pareto trap on unseen drugs")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5, handlelength=1.8)

    note = fill(
        f"All 30 benchmark drugs unseen in training (n = 124 total). Two-sided Fisher exact tests (unadjusted): "
        f"standalone LASA base vs LoRA p = {p_lasa_st:.3f}; homophone p = {p_homo_st:.3f}; "
        f"clean false doubt cautious vs LoRA p < 0.001 (both).",
        width=112,
    )
    fig.text(0.03, 0.02, note, fontsize=8, color=cs.INK, va="bottom")

    out = OUT_DIR / "fig1_llm_pareto_and_lora.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def make_fig2_whisper() -> Path:
    s1 = json.loads((ROOT / "outputs/colab_l4_qwen3_8b/stage1_whisper_results.json").read_text())["summary"]
    w = json.loads((ROOT / "outputs/colab_trained/whisper_med_rx_eval.json").read_text())

    base_ev = w["base_eval"]
    ft_ev = w["ft_eval"]

    groups = [
        ("Clean\n(n=60)", base_ev["unseen_drugs__clean"]["exact_drug_acc"] * 100, ft_ev["unseen_drugs__clean"]["exact_drug_acc"] * 100, s1["small__clean__chart_primed"]["exact_drug_acc"] * 100),
        ("Phone 8 kHz\n(n=60)", base_ev["unseen_drugs__phone_8khz"]["exact_drug_acc"] * 100, ft_ev["unseen_drugs__phone_8khz"]["exact_drug_acc"] * 100, s1["small__phone_8khz__chart_primed"]["exact_drug_acc"] * 100),
        ("Noisy room\n(n=60)", base_ev["unseen_drugs__noisy_room"]["exact_drug_acc"] * 100, ft_ev["unseen_drugs__noisy_room"]["exact_drug_acc"] * 100, s1["small__noisy_room__chart_primed"]["exact_drug_acc"] * 100),
        ("US accent\n(n=90)", base_ev["unseen_drugs__accent_us"]["exact_drug_acc"] * 100, ft_ev["unseen_drugs__accent_us"]["exact_drug_acc"] * 100, np.nan),
        ("IN accent*\n(n=90)", base_ev["unseen_drugs__accent_in"]["exact_drug_acc"] * 100, ft_ev["unseen_drugs__accent_in"]["exact_drug_acc"] * 100, np.nan),
    ]

    colors = cs.apply("color")
    fig = plt.figure(figsize=(7.6, 4.5))
    ax = fig.add_axes([0.10, 0.25, 0.68, 0.63])

    x = np.arange(len(groups))
    w_bar = 0.25

    v_base = [g[1] for g in groups]
    v_ft = [g[2] for g in groups]
    v_cp = [g[3] for g in groups]

    x_base = np.array([0 - w_bar, 1 - w_bar, 2 - w_bar, 3 - w_bar / 2, 4 - w_bar / 2])
    x_ft = np.array([0.0, 1.0, 2.0, 3 + w_bar / 2, 4 + w_bar / 2])
    x_cp = np.array([0 + w_bar, 1 + w_bar, 2 + w_bar])

    b1 = ax.bar(x_base, v_base, width=w_bar, facecolor="white", edgecolor=colors[0], linewidth=1.25, label="Whisper-small base\n(unprimed)")
    b2 = ax.bar(x_ft, v_ft, width=w_bar, facecolor=cs.tint(colors[2]), edgecolor=colors[2], linewidth=1.25, label="Whisper-small LoRA\n(unprimed)")

    cp_idx = [0, 1, 2]
    b3 = ax.bar(
        x_cp,
        [v_cp[i] for i in cp_idx],
        width=w_bar,
        facecolor=cs.tint(colors[3]),
        edgecolor=colors[3],
        linewidth=1.25,
        hatch="///",
        label="Whisper-small base\n(chart-primed, n=120)",
    )

    for bars, vals in [(b1, v_base), (b2, v_ft)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color=cs.INK)
    for bar, i in zip(b3, cp_idx):
        v = v_cp[i]
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color=cs.INK)

    p_us = fisher_exact([[36, 54], [50, 40]])[1]
    p_phone = fisher_exact([[20, 40], [28, 32]])[1]
    y_us = 66
    ax.plot([3 - w_bar / 2, 3 - w_bar / 2, 3 + w_bar / 2, 3 + w_bar / 2], [y_us, y_us + 3, y_us + 3, y_us], color=cs.INK, lw=1.0)
    ax.text(3.0, y_us + 4.2, _stars(p_us), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylabel("Exact unseen drug accuracy (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Acoustic medication ASR on 30 unseen drugs")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5, handlelength=1.8)

    note = fill(
        f"*IN accent and all 30 evaluation drugs were strictly held out of LoRA training (trained on 79 disjoint drugs, US/UK/AU). "
        f"Two-sided Fisher exact test (unadjusted): US accent p = {p_us:.3f}; Phone 8 kHz p = {p_phone:.3f}.",
        width=112,
    )
    fig.text(0.03, 0.02, note, fontsize=8, color=cs.INK, va="bottom")

    out = OUT_DIR / "fig2_whisper_unseen_drugs.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = make_fig1_llm()
    p2 = make_fig2_whisper()
    print("Wrote:", p1)
    print("Wrote:", p2)
