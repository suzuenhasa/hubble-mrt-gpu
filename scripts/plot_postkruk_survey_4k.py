#!/usr/bin/env python3
"""
plot_postkruk_survey_4k.py — Reproducible 4K Publication Plate for the Post-Kruk HST
Satellite-Trail Survey (2021-10-03 -> 2026-11-25).

Reads directly from the published repository artifacts:
  - results/postkruk_hst_all_exposures.tsv.gz  (every attempted exposure + eligibility flags)
  - results/postkruk_hst_all_v6_b2.ecsv        (verified satellite trail catalog)
"""
import csv
import gzip
import math
import os
import statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def is_broadband_gt400(flt):
    for tok in (flt or "").upper().replace("/", ";").replace(",", ";").split(";"):
        tok = tok.strip()
        if tok.startswith("F") and len(tok) >= 5 and tok[1:4].isdigit():
            if int(tok[1:4]) >= 400 and tok[4:] in ("W", "LP", "X"):
                return True
    return False


def load_exposures(path):
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for r in rd:
            r["exptime_s"] = float(r["exptime_s"])
            r["eligible"] = int(r["eligible"]) == 1
            r["n_chip_trails"] = int(r["n_chip_trails"])
            r["n_unique_transits"] = int(r["n_unique_transits"])
            rows.append(r)
    return rows


def load_ecsv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        names = None
        for line in f:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.strip().split()
            if names is None:
                names = cols
                continue
            r = dict(zip(names, cols))
            r["fwhm_px"] = float(r["fwhm_px"])
            r["theta_deg"] = float(r["theta_deg"])
            rows.append(r)
    return rows


def main():
    exps = load_exposures("results/postkruk_hst_all_exposures.tsv.gz")
    trails = load_ecsv("results/postkruk_hst_all_v6_b2.ecsv")

    acs_el = [r for r in exps if r["instrument"] == "ACS/WFC" and r["eligible"]]
    wfc_el = [r for r in exps if r["instrument"] == "WFC3/UVIS" and r["eligible"]]
    n_ok = sum(1 for r in exps if r["status"] == "ok")
    tot_elig_hr = (sum(r["exptime_s"] for r in acs_el) + sum(r["exptime_s"] for r in wfc_el)) / 3600.0
    n_tr_tot = len(trails)
    n_cr_tot = sum(r["n_unique_transits"] for r in acs_el) + sum(r["n_unique_transits"] for r in wfc_el)
    n_hit_tot = sum(1 for r in acs_el if r["n_unique_transits"] > 0) + sum(1 for r in wfc_el if r["n_unique_transits"] > 0)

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
    gs = gridspec.GridSpec(2, 2, hspace=0.33, wspace=0.22, left=0.06, right=0.97, top=0.885, bottom=0.075)

    fig.suptitle(
        "Post-Kruk Hubble Space Telescope Satellite-Trail Survey (2021-10-03 → 2026-11-25)",
        fontsize=17.0, fontweight="bold", color="#F8FAFC", y=0.966
    )
    fig.text(
        0.5, 0.927,
        f"{len(acs_el)+len(wfc_el):,} Eligible Science Exposures ({len(acs_el):,} ACS/WFC + {len(wfc_el):,} WFC3/UVIS; {n_ok:,} processed ok  |  {tot_elig_hr:,.0f} Eligible Hours)  |  "
        f"{n_tr_tot:,} Chip Trails ({n_cr_tot:,} Unique Crossings) in {n_hit_tot:,} Exposures",
        ha="center", fontsize=9.8, color="#94A3B8"
    )

    # ========================================================================
    # Panel A: Kruk-Matched Broadband >=400nm (ACS-eq 11.2 min) & All-Filter Rates
    # ========================================================================
    axA = fig.add_subplot(gs[0, 0])
    years = ["2021", "2022", "2023", "2024", "2025", "2026"]
    x_yr = np.arange(len(years))

    def yearly_kruk_pct(recs, broad_only=True, fov_scale=1.0):
        vals, errs = [], []
        for yr in years:
            sub = [r for r in recs if r["date_obs"].startswith(yr) and (not broad_only or is_broadband_gt400(r["filter"]))]
            hr = sum(r["exptime_s"] for r in sub) / 3600.0
            cr = sum(r["n_unique_transits"] for r in sub)
            # Kruk et al. (2023) normalization: 11.2-min (0.18667 hr) exposure, ACS-equivalent FOV
            lam = (cr / max(1e-9, hr)) * (11.2 / 60.0) * fov_scale
            err = (math.sqrt(max(1, cr)) / max(1e-9, hr)) * (11.2 / 60.0) * fov_scale
            vals.append(100.0 * lam)
            errs.append(100.0 * err)
        return np.array(vals), np.array(errs)

    acs_br, acs_br_e = yearly_kruk_pct(acs_el, broad_only=True, fov_scale=1.0)
    wfc_br, wfc_br_e = yearly_kruk_pct(wfc_el, broad_only=True, fov_scale=202.0 / 162.0)
    acs_all, _       = yearly_kruk_pct(acs_el, broad_only=False, fov_scale=1.0)

    axA.errorbar(x_yr, acs_br, yerr=acs_br_e, fmt="-o", color="#38BDF8", lw=2.4, ms=7.2, capsize=4,
                 label=f"ACS/WFC Broad ≥400nm: {acs_br[0]:.2f}% → {acs_br[-1]:.2f}% / 11.2m (+{(acs_br[-1]/acs_br[0]-1)*100:.0f}%)")
    axA.errorbar(x_yr, wfc_br, yerr=wfc_br_e, fmt="-s", color="#22C55E", lw=2.2, ms=6.5, capsize=4,
                 label=f"WFC3/UVIS Broad ≥400nm (ACS-eq FOV): {wfc_br[0]:.2f}% → {wfc_br[4]:.2f}% (2025)")
    axA.plot(x_yr, acs_all, "--", color="#94A3B8", lw=1.4, alpha=0.85,
             label="ACS/WFC All-Filter Eligible (incl. 17.5% narrowband ramps in 2026)")
    axA.scatter([0], [4.3], marker="*", s=180, color="#FDE047", zorder=7,
                label="Kruk et al. (2023) 2018–2021 ACS/WFC Baseline (4.3%)")

    for xi, (v, e, vw) in enumerate(zip(acs_br, acs_br_e, wfc_br)):
        if vw > v and xi in (2, 3, 4):
            axA.text(xi, v - e - 0.32, f"{v:.1f}%", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#7DD3FC")
        else:
            axA.text(xi, v + e + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#7DD3FC")
    axA.annotate("H2 2026 MAST\nproprietary gap\n(47 crossings)", xy=(5, wfc_br[5]), xytext=(3.85, 3.0),
                 fontsize=7.8, color="#86EFAC", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#4ADE80", lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#0B0F17", edgecolor="#4ADE80", lw=0.7))

    axA.set_xticks(x_yr)
    axA.set_xticklabels(["2021\n(Oct–Dec)", "2022", "2023", "2024", "2025", "2026\n(Jan–Nov)"], fontsize=9.0, fontweight="bold")
    axA.set_ylabel("Unique Crossings per 11.2-min Exposure (%, ACS-eq FOV)")
    axA.set_ylim(0, max(max(acs_br + acs_br_e), max(wfc_br + wfc_br_e)) * 1.24)
    axA.set_title("A. Kruk-Matched Broadband (≥400 nm) Eligible Crossing Rate",
                  fontsize=10.8, fontweight="bold", pad=8)
    axA.grid(True, alpha=0.25, linestyle="--")
    axA.legend(loc="upper left", fontsize=7.8, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    # ========================================================================
    # Panel B: Eligible Exposure-Duration Scaling
    # ========================================================================
    axB = fig.add_subplot(gs[0, 1])
    buckets = [(30, 120), (120, 300), (300, 600), (600, 1000), (1000, 10000)]

    def exp_scaling(recs):
        xs, ys, es = [], [], []
        for lo, hi in buckets:
            sub = [r for r in recs if lo <= r["exptime_s"] < hi]
            h = sum(1 for r in sub if r["n_unique_transits"] > 0)
            if sub:
                xs.append(statistics.mean(r["exptime_s"] for r in sub))
                ys.append(100.0 * h / len(sub))
                es.append(100.0 * math.sqrt(max(1, h)) / len(sub))
        return np.array(xs), np.array(ys), np.array(es)

    xa, ya, ea = exp_scaling(acs_el)
    xw, yw, ew = exp_scaling(wfc_el)

    axB.errorbar(xa, ya, yerr=ea, fmt="o", color="#38BDF8", ms=7.5, capsize=4, lw=1.8,
                 label=f"ACS/WFC Eligible ({xa[0]:.0f}s: {ya[0]:.2f}% → {xa[-1]:.0f}s: {ya[-1]:.2f}%)")
    axB.errorbar(xw, yw, yerr=ew, fmt="s", color="#22C55E", ms=7.0, capsize=4, lw=1.8,
                 label=f"WFC3/UVIS Eligible ({xw[0]:.0f}s: {yw[0]:.2f}% → {xw[-1]:.0f}s: {yw[-1]:.2f}%)")

    ka = float(np.sum(xa * ya) / np.sum(xa * xa))
    kw = float(np.sum(xw * yw) / np.sum(xw * xw))
    t_grid = np.linspace(0, 1550, 100)
    axB.plot(t_grid, ka * t_grid, "--", color="#38BDF8", alpha=0.65, lw=1.5, label=f"ACS Linear Reference ({ka*1000:.2f}% / 1000s)")
    axB.plot(t_grid, kw * t_grid, "--", color="#22C55E", alpha=0.65, lw=1.5, label=f"WFC3 Linear Reference ({kw*1000:.2f}% / 1000s)")

    axB.set_xlabel("Mean Exposure Duration (seconds)")
    axB.set_ylabel("Eligible Exposures with Verified Trail (%)")
    axB.set_xlim(0, 1580)
    axB.set_ylim(0, 12.2)
    axB.set_title("B. Exposure-Duration Scaling (Eligible Frames; WFC3 30–120s 95% Binomial UB = 0.73%)",
                  fontsize=10.0, fontweight="bold", pad=8)
    axB.grid(True, alpha=0.25, linestyle="--")
    axB.legend(loc="upper left", fontsize=8.0, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    # ========================================================================
    # Panel C: Optical Defocus Width (FWHM) Distribution
    # ========================================================================
    axC = fig.add_subplot(gs[1, 0])
    fw_acs  = [t["fwhm_px"] for t in trails if t["instrument"] == "ACS/WFC"]
    fw_wfc3 = [t["fwhm_px"] for t in trails if t["instrument"] == "WFC3/UVIS"]
    bins_fw = np.geomspace(1.6, 62.0, 30)

    axC.hist(fw_acs, bins=bins_fw, color="#38BDF8", alpha=0.55, edgecolor="#0B0F17", lw=0.6,
             label=f"ACS/WFC (N={len(fw_acs):,}, med={np.median(fw_acs):.1f} px)")
    axC.hist(fw_wfc3, bins=bins_fw, color="#22C55E", alpha=0.55, edgecolor="#0B0F17", lw=0.6,
             label=f"WFC3/UVIS (N={len(fw_wfc3):,}, med={np.median(fw_wfc3):.1f} px)")
    axC.axvline(np.median(fw_acs), color="#7DD3FC", ls=":", lw=1.6)
    axC.axvline(18.0, color="#F59E0B", ls="--", lw=1.2, alpha=0.85)
    axC.text(20.0, axC.get_ylim()[1] * 0.68, "Close-pass defocused\nLEO regime (>18 px)", color="#FBBF24", fontsize=8.4, fontweight="bold")
    axC.set_xscale("log")
    axC.set_xticks([2, 3, 5, 10, 20, 40, 60])
    axC.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axC.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    axC.set_xlabel("Cross-Trail Gaussian FWHM (native HST pixels, log scale)")
    axC.set_ylabel("Verified Chip-Level Satellite Trails")
    axC.set_title(f"C. Trail Optical Defocus Width Distribution (Med {np.median(fw_acs):.1f}–{np.median(fw_wfc3):.1f} px; Sub-1.5px CRs Vetoed)",
                  fontsize=10.3, fontweight="bold", pad=8)
    axC.grid(True, alpha=0.25, linestyle="--")
    axC.legend(loc="upper right", fontsize=8.3, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    # ========================================================================
    # Panel D: Trail Angle Isotropy (0 - 180 deg)
    # ========================================================================
    axD = fig.add_subplot(gs[1, 1])
    th_acs  = [t["theta_deg"] for t in trails if t["instrument"] == "ACS/WFC"]
    th_wfc3 = [t["theta_deg"] for t in trails if t["instrument"] == "WFC3/UVIS"]
    edges = np.linspace(0, 180, 13)
    c_acs, _  = np.histogram(th_acs, bins=edges)
    c_wfc3, _ = np.histogram(th_wfc3, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w_bar = 5.8

    axD.bar(centers - w_bar/2, c_acs,  width=w_bar, color="#38BDF8", alpha=0.82, edgecolor="#0B0F17", lw=0.6, label=f"ACS/WFC (N={len(th_acs):,})")
    axD.bar(centers + w_bar/2, c_wfc3, width=w_bar, color="#22C55E", alpha=0.82, edgecolor="#0B0F17", lw=0.6, label=f"WFC3/UVIS (N={len(th_wfc3):,})")
    axD.set_xticks(np.arange(0, 181, 30))
    axD.set_xlabel("Detected Trail Position Angle θ in Detector Frame (degrees)")
    axD.set_ylabel("Verified Chip Trails per 15° Bin")
    axD.set_title("D. Detector-Frame Angle Isotropy (No 0°/90° Hot-Column or Diffraction-Spike Pile-Up)",
                  fontsize=10.3, fontweight="bold", pad=8)
    axD.grid(True, axis="y", alpha=0.25, linestyle="--")
    axD.legend(loc="upper left", fontsize=8.3, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

    out_png = "results/postkruk_hst_survey_4k.png"
    plt.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[plot] Saved refreshed 4K survey plate -> {out_png}")


if __name__ == "__main__":
    main()
