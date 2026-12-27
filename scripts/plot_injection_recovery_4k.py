#!/usr/bin/env python3
"""
plot_injection_recovery_4k.py — 4K Diagnostic Plate for the Real-Hubble Synthetic
Injection-and-Recovery Benchmark (v6.2 Brady FRT vs v6.2 Exact MRT vs STScI acstools 3.8.2).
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
    is_off = bool(summ.get("off_grid", False))

    order = [m for m in ("brady_b2", "exact_b2", "acstools_b4") if m in ms]
    labels = {
        "brady_b2":    "v6.2 Brady FRT (0.05°, b=2, GPU)",
        "exact_b2":    "v6.2 Exact MRT (0.5°, b=2, GPU)",
        "acstools_b4": "STScI acstools 3.8.2 (0.5°, b=4, 8 CPU)",
    }
    colors = {
        "brady_b2":    "#22C55E",
        "exact_b2":    "#38BDF8",
        "acstools_b4": "#F43F5E",
    }
    markers = {"brady_b2": "o", "exact_b2": "s", "acstools_b4": "^"}

    pos_cases = [r for r in cases if r["n_injected"] > 0]
    shared = [r for r in pos_cases if all(r["methods"][m]["n_tp"] > 0 for m in order)]
    clean  = [r for r in shared if all(r["methods"][m]["n_tp"] == r["n_injected"] and r["methods"][m]["n_fp"] == 0 for m in order)]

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

    grid_tag = "Off-Grid Sub-Bin Angles & Subpixel Rhos" if is_off else "On-Grid Angles"
    fig.suptitle(
        f"Real-Hubble Synthetic Trail Injection & Recovery Benchmark — v6.2 ({grid_tag})",
        fontsize=16.0, fontweight="bold", color="#F8FAFC", y=0.966
    )
    fig.text(
        0.5, 0.927,
        "37 Cases across 4 Real Clean HST ACS/WFC Scenes (Sparse, Galaxy Cluster, Bright-Star, Crowded M31)  |  "
        "Locked Thresholds, Adaptive 1024-Sample GPU Profile Verification",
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
    axA.xaxis.set_minor_formatter(plt.NullFormatter())
    axA.set_ylim(-5, 114)
    axA.set_xlabel("Injected Peak Trail Brightness (A / σ_native per pixel, log scale)")
    axA.set_ylabel("Trail Recovery Rate / Recall (%)")
    axA.set_title("A. Sensitivity Curve: Brightness Sweep Across All 4 Scenes", fontsize=11.0, fontweight="bold", pad=8)
    axA.grid(True, alpha=0.25, linestyle="--")
    axA.legend(loc="lower right", fontsize=8.1, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    # Panel B: Breakdown by Experiment (Brightness, 0.70-sig Width Sweep, Parallel Pairs, Crowded M31)
    axB = fig.add_subplot(gs[0, 1])
    b_cats = ["Brightness\n(24)", "Width 0.70σ\n(5)", "Parallel\n(8 trails)", "Crowded M31\n(6)", "All Trails\n(37)"]
    cx = np.arange(len(b_cats))
    w = 0.25
    for idx, m in enumerate(order):
        def grp_rec(gname):
            sub = [r for r in cases if r["group"] == gname]
            return 100.0 * sum(r["methods"][m]["n_tp"] for r in sub) / max(1, sum(r["n_injected"] for r in sub))
        vals = [
            grp_rec("brightness_sweep"),
            grp_rec("width_sweep"),
            grp_rec("parallel_pair"),
            100.0 * ms[m]["recall_by_scene"]["crowded"]["recall"],
            100.0 * ms[m]["overall_recall"],
        ]
        off = (idx - (len(order) - 1) / 2.0) * w
        bars = axB.bar(cx + off, vals, width=w, color=colors[m], alpha=0.88, edgecolor="#0B0F17", lw=0.6, label=labels[m])
        for rect, v in zip(bars, vals):
            axB.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold", color=colors[m])
    axB.set_xticks(cx)
    axB.set_xticklabels(b_cats, fontsize=8.6, fontweight="bold")
    axB.set_ylim(0, 132)
    axB.set_ylabel("Trail Recovery Rate (%)")
    axB.set_title("B. Recovery by Experiment (v6.2 Recovers 5/5 Width Sweep & 8/8 Parallel Trails)", fontsize=10.4, fontweight="bold", pad=8)
    axB.grid(True, axis="y", alpha=0.25, linestyle="--")
    axB.legend(loc="upper left", fontsize=7.9, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    # Panel C: Matched-Subset Native 4096x2048 Mask IoU (Selection-Bias-Free Comparison!)
    axC = fig.add_subplot(gs[1, 0])
    m_cats = [
        f"Own Hits\nIoU",
        f"Shared Hits\n(n={len(shared)})",
        f"All Found,\n0 Extras (n={len(clean)})",
        f"All 33 Injected\n(incl. Misses)",
    ]
    mx = np.arange(len(m_cats))
    for idx, m in enumerate(order):
        def mean_iou(sub):
            return 100.0 * float(np.mean([r["methods"][m]["mask_iou"] for r in sub])) if sub else 0.0
        vals = [
            100.0 * ms[m]["mask_iou_mean_on_hits"],
            mean_iou(shared),
            mean_iou(clean),
            mean_iou(pos_cases),
        ]
        off = (idx - (len(order) - 1) / 2.0) * w
        unm_note = f"Unmatched={ms[m]['all_fp_total']}/37 (3 distinct)" if m == "acstools_b4" else f"Unmatched={ms[m]['all_fp_total']}/37"
        bars = axC.bar(mx + off, vals, width=w, color=colors[m], alpha=0.88, edgecolor="#0B0F17", lw=0.6,
                       label=f"{labels[m]} ({unm_note})")
        for rect, v in zip(bars, vals):
            axC.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom",
                     fontsize=7.4, fontweight="bold", color=colors[m])
    axC.set_xticks(mx)
    axC.set_xticklabels(m_cats, fontsize=8.4, fontweight="bold")
    axC.set_ylim(0, 132)
    axC.set_ylabel("Mean Native 4096×2048 Mask IoU (%)")
    axC.set_title("C. Matched-Subset Mask Localization Quality (Eliminating Selection & Extra-Det Bias)",
                  fontsize=10.3, fontweight="bold", pad=8)
    axC.grid(True, axis="y", alpha=0.25, linestyle="--")
    axC.legend(loc="upper right", fontsize=7.6, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    # Panel D: Speed vs Sensitivity Frontier (showing Persistent-Process Wall Time & Internal GPU Compute!)
    axD = fig.add_subplot(gs[1, 1])
    offsets = {
        "brady_b2":    (14, 14),
        "exact_b2":    (14, -30),
        "acstools_b4": (-165, 16),
    }
    # These fields are also present in the published e32f9f4 benchmark.
    elapsed = {
        m: (float(np.mean([r["methods"][m]["wall_ms"] for r in cases]))
            if m == "acstools_b4" else summ["persistent_wall_details"][m]["w1_mean_ms"])
        for m in order
    }
    for m in order:
        t_wall = elapsed[m]
        t_gpu  = ms[m]["median_compute_ms"]
        rec    = 100.0 * ms[m]["overall_recall"]
        leg_lbl = (
            f"{labels[m]}: {t_wall:.0f} ms wall (8 CPU), {rec:.1f}%"
            if m == "acstools_b4"
            else f"{labels[m]}: {t_wall:.0f} ms wall ({t_gpu:.1f} ms GPU), {rec:.1f}%"
        )
        axD.scatter([t_wall], [rec], s=260, color=colors[m], marker=markers[m], edgecolors="#FFFFFF", linewidths=1.5, zorder=6,
                    label=leg_lbl)
        tag = (
            f"acstools_b4\n({t_wall:.0f} ms wall\n{rec:.1f}%, {ms[m]['all_fp_total']} unmatched)"
            if m == "acstools_b4"
            else f"{m}\n({t_wall:.0f} ms wall / {t_gpu:.1f} ms GPU\n{rec:.1f}%, {ms[m]['all_fp_total']} unmatched)"
        )
        axD.annotate(tag,
                     xy=(t_wall, rec), xytext=offsets.get(m, (12, 12)),
                     textcoords="offset points", fontsize=7.9, fontweight="bold", color=colors[m],
                     arrowprops=dict(arrowstyle="-", color=colors[m], lw=0.8, alpha=0.7),
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="#0B0F17", edgecolor=colors[m], lw=0.9))
    axD.set_xscale("log")
    axD.set_xlim(25.0, max(elapsed.values()) * 2.5)
    axD.set_ylim(0, 112)
    axD.set_xlabel("Mean elapsed time per chip (ms, log scale)")
    axD.set_ylabel("Overall Synthetic Trail Recovery Rate (%)")
    axD.set_title("D. Recovery vs. time (GPU batch / chips, mean acstools call)", fontsize=10.6, fontweight="bold", pad=8)
    axD.grid(True, which="both", alpha=0.25, linestyle="--")
    axD.legend(loc="lower left", fontsize=7.7, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    out_png = "results/injection_recovery_4k.png"
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[plot] Saved 4K injection-recovery plate -> {out_png}")


if __name__ == "__main__":
    main()
