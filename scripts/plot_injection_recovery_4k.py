#!/usr/bin/env python3
"""
plot_injection_recovery_4k.py — 4K Diagnostic Plate for the Real-Hubble Synthetic
Injection-and-Recovery Benchmark (v6.1 Brady FRT vs v6.1 Exact MRT vs STScI acstools 3.8.2).
Reads directly from results/injection_recovery_benchmark.json.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def main():
    data = json.load(open("results/injection_recovery_benchmark.json"))
    summ = data["summary"]
    cases = data["cases"]
    ms = summ["methods"]

    order = [m for m in ("brady_b2", "exact_b2", "acstools_b4") if m in ms]
    labels = {
        "brady_b2":    "v6.1 Brady FRT (binsize=2, GPU)",
        "exact_b2":    "v6.1 Exact MRT (binsize=2, GPU)",
        "acstools_b4": "STScI acstools 3.8.2 (binsize=4, 8 CPU)",
    }
    colors = {
        "brady_b2":    "#22C55E",
        "exact_b2":    "#38BDF8",
        "acstools_b4": "#F43F5E",
    }
    markers = {"brady_b2": "o", "exact_b2": "s", "acstools_b4": "^"}

    plt.rcParams.update({
        "figure.facecolor": "#0B0F17",
        "axes.facecolor":   "#111827",
        "axes.edgecolor":   "#334155",
        "axes.labelcolor":  "#E2E8F0",
        "xtick.color":      "#94A3B8",
        "ytick.color":      "#94A3B8",
        "text.color":       "#F1F5F9",
        "grid.color":       "#1E293B",
        "font.family":      "DejaVu Sans",
    })

    fig = plt.figure(figsize=(19.2, 10.8), dpi=200)
    gs = gridspec.GridSpec(2, 2, hspace=0.33, wspace=0.22, left=0.06, right=0.97, top=0.885, bottom=0.08)

    fig.suptitle(
        "Real-Hubble Synthetic Trail Injection & Recovery Benchmark (ACS/WFC 4096×2048, Locked Thresholds)",
        fontsize=16.5, fontweight="bold", color="#F8FAFC", y=0.966
    )
    fig.text(
        0.5, 0.927,
        f"37 Cases across 4 Real Clean HST Scenes (Sparse, Galaxy Cluster, Bright-Star, Crowded M31)  |  "
        f"Single Trails, 2.5–38 px Widths, Parallel Pairs (incl. 5:1 Contrast), Unmodified Negatives",
        ha="center", fontsize=9.8, color="#94A3B8"
    )

    # Panel A: Recall vs Peak Surface Brightness (A / sigma_nat)
    axA = fig.add_subplot(gs[0, 0])
    tiers = ["0.15", "0.25", "0.40", "0.70", "1.20", "2.50"]
    xs = [float(t) for t in tiers]
    for m in order:
        ys = [100.0 * ms[m]["recall_by_amp_tier"][t]["recall"] for t in tiers]
        axA.plot(xs, ys, f"-{markers[m]}", color=colors[m], lw=2.4, ms=7.5,
                 label=f"{labels[m]} (Overall {100*ms[m]['overall_recall']:.1f}%)")
    axA.set_xscale("log")
    axA.set_xticks(xs)
    axA.set_xticklabels(tiers)
    axA.set_ylim(-5, 112)
    axA.set_xlabel("Injected Peak Trail Brightness (A / σ_native per pixel, log scale)")
    axA.set_ylabel("Trail Recovery Rate / Recall (%)")
    axA.set_title("A. Sensitivity Curve: Recovery vs. Trail Brightness", fontsize=11.0, fontweight="bold", pad=8)
    axA.grid(True, alpha=0.25, linestyle="--")
    axA.legend(loc="lower right", fontsize=8.4, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    # Panel B: Recovery by Real Background Regime + Parallel Pairs
    axB = fig.add_subplot(gs[0, 1])
    cats = ["sparse", "galaxy", "bright", "crowded", "parallel\n(both)"]
    cx = np.arange(len(cats))
    w = 0.25
    for idx, m in enumerate(order):
        vals = [100.0 * ms[m]["recall_by_scene"][sc]["recall"] for sc in ("sparse", "galaxy", "bright", "crowded")]
        vals.append(100.0 * ms[m]["parallel_pairs_both_recovered"] / max(1, ms[m]["parallel_pairs_total"]))
        off = (idx - (len(order) - 1) / 2.0) * w
        bars = axB.bar(cx + off, vals, width=w, color=colors[m], alpha=0.88, edgecolor="#0B0F17", lw=0.6, label=labels[m])
        for rect, v in zip(bars, vals):
            axB.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold", color=colors[m])
    axB.set_xticks(cx)
    axB.set_xticklabels(["Sparse\nField", "Galaxy\nCluster", "Bright-Star\nSpikes", "Crowded\nM31", "Parallel Pairs\n(Both Found)"],
                        fontsize=8.6, fontweight="bold")
    axB.set_ylim(0, 128)
    axB.set_ylabel("Recovery Rate (%)")
    axB.set_title("B. Robustness Across Real HST Backgrounds & Parallel Pairs", fontsize=11.0, fontweight="bold", pad=8)
    axB.grid(True, axis="y", alpha=0.25, linestyle="--")
    axB.legend(loc="upper left", fontsize=8.0, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    # Panel C: Native 4096x2048 Mask Quality (Precision, Recall, IoU) & False-Positive Rate
    axC = fig.add_subplot(gs[1, 0])
    m_cats = ["Mask\nPrecision", "Mask\nRecall", "Mask\nIoU", "Negatives\nClean (%)"]
    mx = np.arange(len(m_cats))
    for idx, m in enumerate(order):
        neg_clean = 100.0 * (1.0 - min(1.0, ms[m]["neg_fp_per_chip"]))
        vals = [
            100.0 * ms[m]["mask_precision_mean_on_hits"],
            100.0 * ms[m]["mask_recall_mean_on_hits"],
            100.0 * ms[m]["mask_iou_mean_on_hits"],
            neg_clean,
        ]
        off = (idx - (len(order) - 1) / 2.0) * w
        bars = axC.bar(mx + off, vals, width=w, color=colors[m], alpha=0.88, edgecolor="#0B0F17", lw=0.6,
                       label=f"{labels[m]} (FP={ms[m]['all_fp_total']}/{len(cases)})")
        for rect, v in zip(bars, vals):
            axC.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom",
                     fontsize=7.5, fontweight="bold", color=colors[m])
    axC.set_xticks(mx)
    axC.set_xticklabels(m_cats, fontsize=8.8, fontweight="bold")
    axC.set_ylim(0, 132)
    axC.set_ylabel("Score (%)")
    axC.set_title("C. Native 4096×2048 Pixel Mask Quality (on Hits) & False-Positive Purity", fontsize=11.0, fontweight="bold", pad=8)
    axC.grid(True, axis="y", alpha=0.25, linestyle="--")
    axC.legend(loc="upper center", ncol=1, fontsize=7.8, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155",
               bbox_to_anchor=(0.68, 0.99))

    # Panel D: Sensitivity vs Compute Speed Trade-Off (Log ms/chip)
    axD = fig.add_subplot(gs[1, 1])
    offsets = {
        "brady_b2":    (-14, 22),
        "exact_b2":    (16, -34),
        "acstools_b4": (-145, 16),
    }
    for m in order:
        t_ms = ms[m]["median_compute_ms"]
        rec  = 100.0 * ms[m]["overall_recall"]
        axD.scatter([t_ms], [rec], s=260, color=colors[m], marker=markers[m], edgecolors="#FFFFFF", linewidths=1.5, zorder=6,
                    label=f"{labels[m]}: {t_ms:.1f} ms, {rec:.1f}% recall, {ms[m]['all_fp_total']} FP")
        axD.annotate(f"{m}\n({t_ms:.1f} ms, {rec:.1f}%, {ms[m]['all_fp_total']} FP)",
                     xy=(t_ms, rec), xytext=offsets.get(m, (12, 12)),
                     textcoords="offset points", fontsize=8.4, fontweight="bold", color=colors[m],
                     arrowprops=dict(arrowstyle="-", color=colors[m], lw=0.8, alpha=0.7),
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="#0B0F17", edgecolor=colors[m], lw=0.9))
    axD.set_xscale("log")
    axD.set_xlim(5.0, max(ms[m]["median_compute_ms"] for m in order) * 2.5)
    axD.set_ylim(0, 112)
    axD.set_xlabel("Median Compute Time per 4096×2048 Chip (ms, Log Scale)")
    axD.set_ylabel("Overall Synthetic Trail Recovery Rate (%)")
    axD.set_title("D. Speed vs. Sensitivity Frontier (All 37 Cases, Identical Inputs)", fontsize=11.0, fontweight="bold", pad=8)
    axD.grid(True, which="both", alpha=0.25, linestyle="--")
    axD.legend(loc="lower left", fontsize=8.0, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    out_png = "results/injection_recovery_4k.png"
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[plot] Saved 4K injection-recovery plate -> {out_png}")


if __name__ == "__main__":
    main()
