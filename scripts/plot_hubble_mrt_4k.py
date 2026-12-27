#!/usr/bin/env python3
"""
4K Diagnostic & Benchmark Plate for hubble-mrt-gpu:
  Panel A (Top-Left)    : Real Hubble ACS/WFC Image (MACSJ0717.5+3745-POS5, j97006j5q_flc.fits) with Satellite Trail Overlay
  Panel B (Top-Right)   : Pure-CUDA Exact MRT 2D SNR Sinogram (360 angles x rho) with Peak Lock-On
  Panel C (Bottom-Left) : Perpendicular Cross-Trail Flux Profile & Interquartile Band Along Detected Streak
  Panel D (Bottom-Right): Multi-Resolution Single-Chip Runtime — v6 Brady FRT O(N^2 log N) vs Exact MRT O(N^3) vs CPU & acstools 3.8.2
"""
import json
import os
import struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

OUT_DIR = "results"
with open(os.path.join(OUT_DIR, "hubble_mrt_results.json")) as f:
    meta = json.load(f)

with open(os.path.join(OUT_DIR, "hubble_binned_img.bin"), "rb") as f:
    W, H = struct.unpack("<II", f.read(8))
    img = np.frombuffer(f.read(W * H * 4), dtype=np.float32).reshape(H, W)

sino = None
P, n_th = 0, 0
sino_path = os.path.join(OUT_DIR, "hubble_mrt_snr.bin")
if os.path.exists(sino_path) and os.path.getsize(sino_path) > 8:
    with open(sino_path, "rb") as f:
        P, n_th = struct.unpack("<II", f.read(8))
        raw = f.read(P * n_th * 4)
        if len(raw) == P * n_th * 4 and P > 0 and n_th > 0:
            sino = np.frombuffer(raw, dtype=np.float32).reshape(P, n_th)

sust_path = os.path.join(OUT_DIR, "hubble_sustained_bench.json")
sust_meta = json.load(open(sust_path)) if os.path.exists(sust_path) else None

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
gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.22, 1.0],
                       hspace=0.31, wspace=0.22, left=0.055, right=0.968, top=0.888, bottom=0.072)

benches = meta["benchmarks"]
trails  = meta["trails"]
brady_chip = meta.get("brady_sustained_chip", [])
if not brady_chip and sust_meta:
    by_bs = {}
    nch = max(1, int(sust_meta.get("n_chips", 1)))
    for rr in sust_meta.get("runs", []):
        bs_k = int(rr["binsize"])
        by_bs.setdefault(bs_k, {"binsize": bs_k})
        comp_ms = (rr["preproc_ms"] + rr["radon_ms"] + rr["post_ms"]) / nch
        if rr["mode"] == "brady_frt":
            by_bs[bs_k]["gpu_compute_ms"] = comp_ms
            by_bs[bs_k]["wall_ms"] = rr["wall_median_ms"] / nch
        else:
            by_bs[bs_k]["exact_gpu_compute_ms"] = comp_ms
            by_bs[bs_k]["exact_wall_ms"] = rr["wall_median_ms"] / nch
    brady_chip = [by_bs[b["binsize"]] for b in benches if b["binsize"] in by_bs and "gpu_compute_ms" in by_bs[b["binsize"]]]
bp = next((b for b in benches if b["binsize"] == meta["primary_binsize"]), benches[0])
brady_b4 = next((b for b in brady_chip if b["binsize"] == 4), None)
brady_b2 = next((b for b in brady_chip if b["binsize"] == 2), None)

subtitle_speed = (
    f"v6 Brady FRT (binsize=4/2/1): {brady_chip[0]['gpu_compute_ms']:.1f} / {brady_chip[1]['gpu_compute_ms']:.1f} / {brady_chip[2]['gpu_compute_ms']:.1f} ms GPU per chip  |  "
    f"FP64_OPS = 0, Exact MRT Oracle Err = {bp['oracle_max_abs_err']:.1e}"
    if len(brady_chip) == 3 else
    f"Pure-CUDA MRT: {bp['mrt_gpu_ms']:.1f} ms  |  FP64_OPS = 0, Oracle Err = {bp['oracle_max_abs_err']:.1e}"
)

fig.suptitle(
    "hubble-mrt-gpu  |  Zero-Disk Pure-CUDA Hubble Satellite-Trail Detector (ACS/WFC & WFC3/UVIS)",
    fontsize=16.5, fontweight="bold", color="#F8FAFC", y=0.966
)
fig.text(
    0.5, 0.927,
    f"HST ACS/WFC {meta['dataset']} ({meta['object']}, {meta['filter']}, {meta['exptime_s']:.0f}s) streamed via S3 Range ({meta['stream_mb']:.1f} MB, 0.00 GB disk)  |  "
    f"RTX 2070 (sm_75)  |  {subtitle_speed}",
    ha="center", fontsize=10.0, color="#94A3B8"
)

# ============================================================================
# Panel A: Real Hubble ACS/WFC Image + Satellite Trail Overlay
# ============================================================================
axA = fig.add_subplot(gs[0, 0])
fin = img[np.isfinite(img)]
scale = max(1.0, float(np.median(np.abs(fin))) * 3.0)
disp = np.arcsinh(np.nan_to_num(img, nan=0.0) / scale)
dv0, dv1 = np.percentile(disp, 4), np.percentile(disp, 99.4)
axA.imshow(disp, origin="lower", aspect="auto", cmap="magma", vmin=dv0, vmax=dv1)

colors_t = ["#38BDF8", "#22C55E", "#FDE047", "#F43F5E"]
conf_trails = [t for t in trails if t.get("confirmed", True)] or trails[:1]
bt0 = meta.get("brady_primary_trail")
if bt0:
    axA.plot([bt0["x0_bin"], bt0["x1_bin"]], [bt0["y0_bin"], bt0["y1_bin"]],
             color="#38BDF8", lw=1.6, ls="--", alpha=0.95,
             label=f"v6 Brady FRT #1: ProfSNR={bt0['profile_snr']:.1f}σ | θ={bt0['theta_deg']:.2f}°, ρ={bt0['rho_px']:+.1f}px | FWHM={bt0['fwhm_px']:.1f}px ({bt0['persistence']*100:.0f}% cont.)")
else:
    for idx, t in enumerate(conf_trails[:4]):
        col = colors_t[idx % len(colors_t)]
        fwhm_s = f" | FWHM={t['fwhm_px']:.1f}px" if "fwhm_px" in t else ""
        axA.plot([t["x0_bin"], t["x1_bin"]], [t["y0_bin"], t["y1_bin"]],
                 color=col, lw=1.6, ls="--", alpha=0.92,
                 label=f"Trail #{t['id']}: ProfSNR={t['profile_snr']:.1f}σ | θ={t['theta_deg']:.1f}°, ρ={t['rho_px']:+.0f}px{fwhm_s}")

axA.set_xlabel(f"ACS/WFC X Pixel (binned {meta['primary_binsize']}x -> {W}x{H})")
axA.set_ylabel("ACS/WFC Y Pixel")
axA.set_title(f"A. Real Hubble ACS/WFC {meta['object']} ({meta['filter']}) — Confirmed Satellite Trail",
              fontsize=11.5, fontweight="bold", pad=8)
axA.legend(loc="upper right", fontsize=8.1, framealpha=0.90, facecolor="#0F172A", edgecolor="#334155")

# ============================================================================
# Panel B: 2D Exact MRT SNR Sinogram (or Brady FRT Candidate Map if Exact Sinogram Absent)
# ============================================================================
axB = fig.add_subplot(gs[0, 1])
if sino is not None:
    rho0 = P * 0.5 - 0.5
    sv_max = max(12.0, float(np.percentile(sino, 99.95)))
    imB = axB.imshow(sino, origin="lower", aspect="auto", cmap="inferno",
                     extent=[0.0, 180.0, -rho0, P - 1 - rho0], vmin=-2.0, vmax=min(sv_max, 45.0))
    for idx, t in enumerate(conf_trails[:4]):
        col = colors_t[idx % len(colors_t)]
        axB.scatter([t["theta_deg"]], [t["rho_px"]], s=180, facecolors="none", edgecolors=col, linewidths=2.0, zorder=6)
        axB.annotate(f"#{t['id']} ({t['snr']:.0f}σ)",
                     xy=(t["theta_deg"], t["rho_px"]), xytext=(12, 10 if idx % 2 == 0 else -16),
                     textcoords="offset points", fontsize=8.2, fontweight="bold", color=col,
                     bbox=dict(boxstyle="round,pad=0.20", facecolor="#0B0F17", edgecolor=col, lw=0.8, alpha=0.92))
    cbarB = fig.colorbar(imB, ax=axB, fraction=0.036, pad=0.02)
    cbarB.set_label("MRT Detection SNR (σ)", fontsize=8.5)
    axB.set_xlabel("Projection Angle θ (degrees, Δθ = 0.5° exact MRT reference)")
    axB.set_ylabel("Offset ρ from Chip Center (binned pixels)")
    axB.set_title(f"B. Pure-CUDA Exact MRT Sinogram (IEEE-754 Radix nanmedian, binsize={meta['primary_binsize']})",
                  fontsize=11.0, fontweight="bold", pad=8)
else:
    for t in trails:
        is_c = bool(t.get("confirmed", False))
        axB.scatter([t["theta_deg"]], [t["rho_px"]],
                    s=150 if is_c else 45,
                    color="#38BDF8" if is_c else "#64748B",
                    edgecolors="#FFFFFF" if is_c else "none",
                    linewidths=1.4, zorder=6 if is_c else 3)
        if is_c:
            axB.annotate(f"#{t['id']} (ProfSNR={t['profile_snr']:.1f}σ)",
                         xy=(t["theta_deg"], t["rho_px"]), xytext=(10, 8),
                         textcoords="offset points", fontsize=8.2, fontweight="bold", color="#38BDF8",
                         bbox=dict(boxstyle="round,pad=0.20", facecolor="#0B0F17", edgecolor="#38BDF8", lw=0.8))
    axB.set_xlim(0.0, 180.0)
    axB.grid(True, alpha=0.25, linestyle="--")
    axB.set_xlabel("Projection Angle θ (degrees)")
    axB.set_ylabel("Canonical Offset ρ from Chip Center (binned pixels)")
    axB.set_title("B. v6 Brady FRT Candidate Map (run --exact-mrt for full 2D sinogram)",
                  fontsize=10.8, fontweight="bold", pad=8)

# ============================================================================
# Panel C: Perpendicular Cross-Trail Profile Along Full Streak
# ============================================================================
axC = fig.add_subplot(gs[1, 0])
t0 = bt0 if bt0 else (conf_trails[0] if conf_trails else None)
if t0:
    bs_p = float(meta["primary_binsize"])
    x0, y0 = t0["x0_full"] / bs_p, t0["y0_full"] / bs_p
    x1, y1 = t0["x1_full"] / bs_p, t0["y1_full"] / bs_p
    L = max(1.0, float(np.hypot(x1 - x0, y1 - y0)))
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy, ux
    offs = np.arange(-20, 21)
    prof_med, prof_p25, prof_p75 = [], [], []
    ts = np.linspace(0.05, 0.95, 500)
    for d in offs:
        xs = np.round(x0 + ts * (x1 - x0) + d * nx).astype(int)
        ys = np.round(y0 + ts * (y1 - y0) + d * ny).astype(int)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        vals = img[ys[ok], xs[ok]]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            prof_med.append(float(np.median(vals)))
            prof_p25.append(float(np.percentile(vals, 25)))
            prof_p75.append(float(np.percentile(vals, 75)))
        else:
            prof_med.append(0.0); prof_p25.append(0.0); prof_p75.append(0.0)
    axC.fill_between(offs, prof_p25, prof_p75, color="#38BDF8", alpha=0.22, label="Interquartile Range (25–75%) along streak")
    axC.plot(offs, prof_med, color="#38BDF8", lw=2.2, marker="o", ms=3.5,
             label=f"Median Cross-Trail Profile (θ={t0['theta_deg']:.2f}°, FWHM={t0['fwhm_px']:.1f} native px)")
    axC.axhline(0.0, color="#94A3B8", ls="--", lw=0.9)
    axC.axvline(0.0, color="#FDE047", ls=":", lw=1.1, alpha=0.8)
    axC.set_xlabel(f"Perpendicular Offset from Trail Centerline (binned pixels, 1 px = {meta['primary_binsize']} native ACS px)")
    axC.set_ylabel("Background-Subtracted Flux (electrons / binned px)")
    axC.set_title(f"C. Perpendicular Cross-Section (ProfSNR = {t0['profile_snr']:.1f}σ, Continuity = {t0['persistence']*100:.0f}%)",
                  fontsize=11.3, fontweight="bold", pad=8)
    axC.grid(True, alpha=0.25, linestyle="--")
    axC.legend(loc="upper right", fontsize=8.2, framealpha=0.90, facecolor="#0F172A", edgecolor="#334155")

# ============================================================================
# Panel D: Multi-Resolution Runtime Benchmark (v6 Brady FRT vs Exact MRT vs CPU)
# ============================================================================
axD = fig.add_subplot(gs[1, 1])
labels = [f"binsize={b['binsize']}\n({b['shape'][1]}×{b['shape'][0]})" for b in benches]
x = np.arange(len(benches))

if len(brady_chip) == len(benches):
    w = 0.19
    br_ms = [b["gpu_compute_ms"] for b in brady_chip]
    ex_ms = [b["exact_gpu_compute_ms"] for b in brady_chip]
    c8_ms = [b["cpu_8t_est_ms"] for b in benches]
    c1_ms = [b["cpu_1t_est_ms"] for b in benches]

    b_br = axD.bar(x - 1.5*w, br_ms, width=w, color="#22C55E", edgecolor="#FFFFFF", lw=0.6,
                   label="v6 Brady FRT GPU — O(N² log N), 0.05° (RTX 2070)")
    b_ex = axD.bar(x - 0.5*w, ex_ms, width=w, color="#14B8A6", edgecolor="#FFFFFF", lw=0.6,
                   label="v5 Exact MRT GPU — O(N³), 0.5° (RTX 2070)")
    b_8  = axD.bar(x + 0.5*w, c8_ms, width=w, color="#38BDF8", edgecolor="#FFFFFF", lw=0.6,
                   label="Native C++ FP64 CPU (8 Threads)")
    b_1  = axD.bar(x + 1.5*w, c1_ms, width=w, color="#F59E0B", edgecolor="#FFFFFF", lw=0.6,
                   label="Native C++ FP64 CPU (1 Thread)")

    for rect, ms_v in zip(b_br, br_ms):
        axD.text(rect.get_x() + rect.get_width()/2, ms_v * 1.24, f"{ms_v:.1f}ms",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#4ADE80")
    for rect, ms_v in zip(b_ex, ex_ms):
        lbl = f"{ms_v:.0f}ms" if ms_v >= 100.0 else f"{ms_v:.1f}ms"
        axD.text(rect.get_x() + rect.get_width()/2, ms_v * 1.24, lbl,
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#2DD4BF")
    for rect, ms_v in zip(b_8, c8_ms):
        axD.text(rect.get_x() + rect.get_width()/2, ms_v * 1.22, f"{ms_v/1000:.1f}s",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#38BDF8")
    for rect, ms_v in zip(b_1, c1_ms):
        axD.text(rect.get_x() + rect.get_width()/2, ms_v * 1.22, f"{ms_v/1000:.1f}s",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#F59E0B")
else:
    w = 0.25
    gpu_ms = [b["total_gpu_ms"] for b in benches]
    c8_ms  = [b["cpu_8t_est_ms"] for b in benches]
    c1_ms  = [b["cpu_1t_est_ms"] for b in benches]
    axD.bar(x - w, gpu_ms, width=w, color="#22C55E", edgecolor="#FFFFFF", lw=0.6, label="Pure-CUDA RTX 2070")
    axD.bar(x,     c8_ms,  width=w, color="#38BDF8", edgecolor="#FFFFFF", lw=0.6, label="Native C++ FP64 CPU (8T)")
    axD.bar(x + w, c1_ms,  width=w, color="#F59E0B", edgecolor="#FFFFFF", lw=0.6, label="Native C++ FP64 CPU (1T)")

axD.axhline(14180.0, color="#F43F5E", ls="--", lw=1.5, label="acstools 3.8.2 (8 CPU proc, binsize=4: 14.2 s)")
axD.set_yscale("log")
axD.set_ylim(1.0, max(c1_ms + [25000.0]) * 5.0)
axD.set_xticks(x)
axD.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
axD.set_ylabel("GPU Compute / CPU Wall Time per Chip (ms, Log Scale)")
axD.set_title("D. Multi-Resolution Single-Chip Runtime (RTX 2070 vs. CPU & acstools 3.8.2)",
              fontsize=10.8, fontweight="bold", pad=8)
axD.grid(True, axis="y", which="both", alpha=0.22, linestyle="--")
axD.legend(loc="upper left", fontsize=7.3, framealpha=0.92, facecolor="#0F172A", edgecolor="#334155")

out_png = os.path.join(OUT_DIR, "hubble_mrt_benchmark_4k.png")
plt.savefig(out_png, dpi=200)
plt.close(fig)
print(f"[plot] Saved 4K plate: {out_png}")
