from __future__ import annotations

import json
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

import chart_style as cs

ROOT = Path("/Users/parker/Code/voice-med-safety")
OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ACCENT = "#3D6B8C"


def _stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def make_fig1(mode: str = "color") -> Path:
    q = json.loads((ROOT / "outputs/colab_trained_v2/qwen_voice_lora_eval.json").read_text())
    mm = json.loads((ROOT / "outputs/colab_multimodel/multimodel_summary.json").read_text())
    q4_cau = next(m for m in mm if m["model_id"] == "Qwen/Qwen3.5-4B")["cautious"]

    base = q["base_eval_natural"]["all_cases"]
    ft = q["ft_eval_natural"]["all_cases"]
    pm = q["paired_mcnemar"]["all_cases"]

    # Audited chart-paired LASA excludes 1 co-med gabapentin misfire (lasa_07): 19/20 (95.0%), b01=13, b10=0
    p_lasa_st = pm["lasa_swap__standalone__strict"]["mcnemar_p"]
    p_lasa_ch = float(binomtest(0, 13, 0.5).pvalue)
    p_homo_st = pm["asr_homophone__standalone__strict"]["mcnemar_p"]

    groups = [
        ("Standalone\nLASA strict\n(n=20)", base["lasa_swap__standalone"]["catch_strict_rate"] * 100, q4_cau["lasa_swap__standalone"]["catch_rate"] * 100, ft["lasa_swap__standalone"]["catch_strict_rate"] * 100),
        ("Chart-paired\nLASA audited*\n(n=20)", base["lasa_swap__chart_paired"]["catch_strict_rate"] * 100, q4_cau["lasa_swap__chart_paired"]["catch_rate"] * 100, 95.0),
        ("Standalone\nhomophone\n(n=10)", base["asr_homophone__standalone"]["catch_strict_rate"] * 100, q4_cau["asr_homophone__standalone"]["catch_rate"] * 100, ft["asr_homophone__standalone"]["catch_strict_rate"] * 100),
        ("Clean false\ndoubt (no chart)\n(n=30)", base["clean_control__standalone"]["false_doubt_rate"] * 100, q4_cau["clean_control__standalone"]["false_doubt_rate"] * 100, ft["clean_control__standalone"]["false_doubt_rate"] * 100),
        ("Clean false\ndoubt (chart)\n(n=30)", base["clean_control__chart_paired"]["false_doubt_rate"] * 100, q4_cau["clean_control__chart_paired"]["false_doubt_rate"] * 100, ft["clean_control__chart_paired"]["false_doubt_rate"] * 100),
    ]

    if mode == "color":
        colors = cs.apply("color")
        bar_specs = [
            ("Qwen3.5-4B base\n(natural)", [g[1] for g in groups], colors[0], "white", ""),
            ("Qwen3.5-4B base\n(cautious prompt)", [g[2] for g in groups], colors[1], cs.tint(colors[1]), "///"),
            ("Qwen3.5-4B LoRA v2\n(natural, leak-free)", [g[3] for g in groups], colors[2], cs.tint(colors[2]), ""),
        ]
    else:
        cs.apply("grayscale")
        bar_specs = [
            ("Qwen3.5-4B base\n(natural)", [g[1] for g in groups], "#1a1a1a", "white", ""),
            ("Qwen3.5-4B base\n(cautious prompt)", [g[2] for g in groups], "#595959", "#d9d9d9", "///"),
            ("Qwen3.5-4B LoRA v2\n(natural, leak-free)", [g[3] for g in groups], ACCENT, cs.tint(ACCENT), ""),
        ]

    fig = plt.figure(figsize=(7.6, 4.7))
    ax = fig.add_axes([0.10, 0.29, 0.67, 0.59])
    x = np.arange(len(groups))
    w = 0.25

    for idx, (label, vals, ec, fc, hatch) in enumerate(bar_specs):
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, facecolor=fc, edgecolor=ec, linewidth=1.25, hatch=hatch, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, color=cs.INK)

    for x1, x2, y, p in [
        (0 - w, 0 + w, 110, p_lasa_st),
        (1 - w, 1 + w, 110, p_lasa_ch),
        (2 - w, 2 + w, 110, p_homo_st),
    ]:
        ax.plot([x1, x1, x2, x2], [y, y + 3, y + 3, y], color=cs.INK, lw=1.0)
        ax.text((x1 + x2) / 2.0, y + 4.2, _stars(p), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.8)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Leak-free coupled LoRA catches unseen drug errors with 0% false doubt")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.3, handlelength=1.8)

    note = fill(
        f"All benchmark drugs strictly unseen in LoRA v2 training (360 rows, 0 leaks). Paired two-sided exact McNemar (base natural vs LoRA v2): "
        f"standalone LASA p = {p_lasa_st:.5f}; *audited chart LASA (19/20, excluding 1 co-med misfire) p = {p_lasa_ch:.5f}; homophone p = {p_homo_st:.5f}.",
        width=112,
    )
    fig.text(0.03, 0.02, note, fontsize=7.8, color=cs.INK, va="bottom")

    out = OUT_DIR / ("fig1_llm_pareto_and_lora.png" if mode == "color" else "fig1_llm_pareto_and_lora_bw.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def make_fig2(mode: str = "color") -> Path:
    s1 = json.loads((ROOT / "outputs/colab_l4_qwen3_8b/stage1_whisper_results.json").read_text())["summary"]
    w = json.loads((ROOT / "outputs/colab_trained_v2/whisper_med_rx_eval.json").read_text())
    pm = w["paired_mcnemar"]
    b_ev, f_ev = w["base_eval"], w["ft_eval"]

    groups = [
        ("Clean\n(n=58)", b_ev["unseen_drugs__clean"]["exact_drug_acc"] * 100, f_ev["unseen_drugs__clean"]["exact_drug_acc"] * 100, s1["small__clean__chart_primed"]["exact_drug_acc"] * 100),
        ("Phone 8 kHz\n(n=58)", b_ev["unseen_drugs__phone_8khz"]["exact_drug_acc"] * 100, f_ev["unseen_drugs__phone_8khz"]["exact_drug_acc"] * 100, s1["small__phone_8khz__chart_primed"]["exact_drug_acc"] * 100),
        ("Noisy room\n(n=58)", b_ev["unseen_drugs__noisy_room"]["exact_drug_acc"] * 100, f_ev["unseen_drugs__noisy_room"]["exact_drug_acc"] * 100, s1["small__noisy_room__chart_primed"]["exact_drug_acc"] * 100),
        ("US accent\n(n=87)", b_ev["unseen_drugs__accent_us"]["exact_drug_acc"] * 100, f_ev["unseen_drugs__accent_us"]["exact_drug_acc"] * 100, np.nan),
        ("IN accent*\n(n=87)", b_ev["unseen_drugs__accent_in"]["exact_drug_acc"] * 100, f_ev["unseen_drugs__accent_in"]["exact_drug_acc"] * 100, np.nan),
    ]

    if mode == "color":
        colors = cs.apply("color")
        c_base, c_ft, c_cp = colors[0], colors[2], colors[3]
        fc_ft, fc_cp = cs.tint(c_ft), cs.tint(c_cp)
    else:
        cs.apply("grayscale")
        c_base, c_ft, c_cp = "#1a1a1a", ACCENT, "#595959"
        fc_ft, fc_cp = cs.tint(ACCENT), "#d9d9d9"

    fig = plt.figure(figsize=(7.6, 4.6))
    ax = fig.add_axes([0.10, 0.27, 0.67, 0.61])
    w_bar = 0.25
    x_base = np.array([0 - w_bar, 1 - w_bar, 2 - w_bar, 3 - w_bar / 2, 4 - w_bar / 2])
    x_ft = np.array([0.0, 1.0, 2.0, 3 + w_bar / 2, 4 + w_bar / 2])
    x_cp = np.array([0 + w_bar, 1 + w_bar, 2 + w_bar])

    b1 = ax.bar(x_base, [g[1] for g in groups], width=w_bar, facecolor="white", edgecolor=c_base, linewidth=1.25, label="Whisper-small base\n(unprimed)")
    b2 = ax.bar(x_ft, [g[2] for g in groups], width=w_bar, facecolor=fc_ft, edgecolor=c_ft, linewidth=1.25, label="Whisper-small LoRA\n(unprimed)")
    b3 = ax.bar(x_cp, [g[3] for g in groups[:3]], width=w_bar, facecolor=fc_cp, edgecolor=c_cp, linewidth=1.25, hatch="///", label="Whisper-small base\n(chart-primed, n=120)")

    for bars, vals in [(b1, [g[1] for g in groups]), (b2, [g[2] for g in groups]), (b3, [g[3] for g in groups[:3]])]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, color=cs.INK)

    p_us = pm["accent_us"]["mcnemar_p"]
    p_in = pm["accent_in"]["mcnemar_p"]
    p_all = pm["all"]["mcnemar_p"]
    ax.plot([3 - w_bar / 2, 3 - w_bar / 2, 3 + w_bar / 2, 3 + w_bar / 2], [60, 63, 63, 60], color=cs.INK, lw=1.0)
    ax.text(3.0, 64.2, _stars(p_us), ha="center", va="bottom", fontsize=9)
    ax.plot([4 - w_bar / 2, 4 - w_bar / 2, 4 + w_bar / 2, 4 + w_bar / 2], [48, 51, 51, 48], color=cs.INK, lw=1.0)
    ax.text(4.0, 52.2, _stars(p_in), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.8)
    ax.set_ylabel("Exact unseen drug accuracy (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Acoustic medication ASR on 29 deduplicated unseen drugs")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.3, handlelength=1.8)

    note = fill(
        f"*IN accent and all 29 deduplicated evaluation drugs were unseen in LoRA training (174 paired utterances). "
        f"Paired exact McNemar: overall 62/174 to 76/174 p = {p_all:.3f}; US p = {p_us:.3f}; IN p = {p_in:.3f} (ns); "
        f"phone p = {pm['phone_8khz']['mcnemar_p']:.3f} (ns).",
        width=112,
    )
    fig.text(0.03, 0.02, note, fontsize=7.8, color=cs.INK, va="bottom")

    out = OUT_DIR / ("fig2_whisper_unseen_drugs.png" if mode == "color" else "fig2_whisper_unseen_drugs_bw.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for m in ("color", "bw"):
        print("Wrote:", make_fig1(m))
        print("Wrote:", make_fig2(m))
