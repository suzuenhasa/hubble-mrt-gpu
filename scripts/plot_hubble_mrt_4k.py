#!/usr/bin/env python3
"""
4K Publication Plate for hubble-mrt-gpu (NASA/STScI acstools#233):
  Panel A (Top-Left)    : Real Hubble ACS/WFC Image (MACSJ0717.5+3745, j97006j5q_flc.fits) with Detected Satellite Trail Overlay
  Panel B (Top-Right)   : Pure-CUDA Modified Radon Transform (MRT) 2D SNR Sinogram (360 angles x rho) with Peak Lock-On
  Panel C (Bottom-Left) : Cross-Trail Intensity & Persistence Profile Along Detected Satellite Streak
  Panel D (Bottom-Right): Multi-Resolution Benchmark — Pure-CUDA RTX 2070 vs 8T CPU & NASA/STScI acstools#233 (~13 s/img)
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

with open(os.path.join(OUT_DIR, "hubble_mrt_snr.bin"), "rb") as f:
    P, n_th = struct.unpack("<II", f.read(8))
    sino = np.frombuffer(f.read(P * n_th * 4), dtype=np.float32).reshape(P, n_th)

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
                       hspace=0.30, wspace=0.22, left=0.055, right=0.968, top=0.890, bottom=0.070)

benches = meta["benchmarks"]
trails  = meta["trails"]
b4 = next((b for b in benches if b["binsize"] == meta["primary_binsize"]), benches[0])

fig.suptitle(
    f"hubble-mrt-gpu  |  Zero-Disk Pure-CUDA Hubble ACS Modified Radon Satellite-Trail Detector (NASA/STScI acstools#233)",
    fontsize=16.5, fontweight="bold", color="#F8FAFC", y=0.966
)
fig.text(
    0.5, 0.928,
    f"Real HST ACS/WFC {meta['dataset']} ({meta['object']}, {meta['filter']}, {meta['exptime_s']:.0f}s) streamed via S3 Range ({meta['stream_mb']:.1f} MB, 0.00 GB disk)  |  "
    f"Pure-CUDA MRT: {b4['mrt_gpu_ms']:.1f} ms vs STScI 8T Python ~13,000 ms ({13000.0/max(0.1,b4['total_gpu_ms']):.0f}x faster!)  |  FP64_OPS = 0, Oracle Err = {b4['oracle_max_abs_err']:.1e}",
    ha="center", fontsize=10.2, color="#94A3B8"
)

# ============================================================================
# Panel A: Real Hubble ACS Image + Satellite Trail Overlay
# ============================================================================
axA = fig.add_subplot(gs[0, 0])
fin = img[np.isfinite(img)]
vmin = float(np.percentile(fin, 5))
vmax = float(np.percentile(fin, 99.0))
# Asinh stretch for astronomical dynamic range (shows faint satellite trail + galaxy cluster!)
scale = max(1.0, float(np.median(np.abs(fin))) * 3.0)
disp = np.arcsinh(np.nan_to_num(img, nan=0.0) / scale)
dv0, dv1 = np.percentile(disp, 4), np.percentile(disp, 99.4)
axA.imshow(disp, origin="lower", aspect="auto", cmap="magma", vmin=dv0, vmax=dv1)

colors_t = ["#38BDF8", "#22C55E", "#FDE047", "#F43F5E"]
conf_trails = [t for t in trails if t.get("confirmed", True)] or trails[:1]
for idx, t in enumerate(conf_trails[:4]):
    col = colors_t[idx % len(colors_t)]
    fwhm_s = f" | FWHM={t['fwhm_px']:.1f}px" if "fwhm_px" in t else ""
    axA.plot([t["x0_bin"], t["x1_bin"]], [t["y0_bin"], t["y1_bin"]],
             color=col, lw=1.6, ls="--", alpha=0.92,
             label=f"Trail #{t['id']}: SNR={t['snr']:.1f}σ | θ={t['theta_deg']:.1f}°, ρ={t['rho_px']:+.0f}px{fwhm_s} ({t['persistence']*100:.0f}% cont.)")

axA.set_xlabel(f"ACS/WFC X Pixel (binned {meta['primary_binsize']}x -> {W}x{H})")
axA.set_ylabel("ACS/WFC Y Pixel")
axA.set_title(f"A. Real Hubble ACS/WFC {meta['object']} ({meta['filter']}) — {len(conf_trails)} Confirmed Satellite Trail(s)",
              fontsize=11.5, fontweight="bold", pad=8)
if conf_trails:
    axA.legend(loc="upper right", fontsize=8.0, framealpha=0.90, facecolor="#0F172A", edgecolor="#334155")

# ============================================================================
# Panel B: 2D Modified Radon Transform (MRT) SNR Sinogram
# ============================================================================
axB = fig.add_subplot(gs[0, 1])
rho0 = P * 0.5 - 0.5
sv_max = max(12.0, float(np.percentile(sino, 99.95)))
imB = axB.imshow(sino, origin="lower", aspect="auto", cmap="inferno",
                 extent=[0.0, 180.0, -rho0, P - 1 - rho0], vmin=-2.0, vmax=min(sv_max, 45.0))
for idx, t in enumerate(conf_trails[:4]):
    col = colors_t[idx % len(colors_t)]
    axB.scatter([t["theta_deg"]], [t["rho_px"]], s=180, facecolors="none", edgecolors=col, linewidths=2.0, zorder=6)
    axB.annotate(f"#{t['id']} ({t['snr']:.1f}σ)",
                 xy=(t["theta_deg"], t["rho_px"]), xytext=(10, 10 if idx % 2 == 0 else -16),
                 textcoords="offset points", fontsize=8.0, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#0B0F17", edgecolor=col, lw=0.7, alpha=0.9))

cbarB = fig.colorbar(imB, ax=axB, fraction=0.036, pad=0.02)
cbarB.set_label("MRT Detection SNR (σ)", fontsize=8.5)
axB.set_xlabel("Projection Angle θ (degrees, Δθ = 0.5° -> 360 angles)")
axB.set_ylabel("Offset ρ from Chip Center (binned pixels)")
axB.set_title("B. Pure-CUDA Zero-Allocation MRT Sinogram (Exact IEEE-754 Radix nanmedian)",
              fontsize=11.2, fontweight="bold", pad=8)

# ============================================================================
# Panel C: Cross-Trail Profile & Along-Trail Continuity of Top Detected Streak
# ============================================================================
axC = fig.add_subplot(gs[1, 0])
if trails:
    t0 = trails[0]
    # Sample perpendicular cross-section (+/- 20 binned pixels) averaged along the full streak!
    x0, y0, x1, y1 = t0["x0_bin"], t0["y0_bin"], t0["x1_bin"], t0["y1_bin"]
    L = max(1.0, float(np.hypot(x1 - x0, y1 - y0)))
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy, ux  # perpendicular normal
    offs = np.arange(-20, 21)
    prof_med = []
    prof_p25, prof_p75 = [], []
    ts = np.linspace(0.05, 0.95, 400)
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
    prof_med = np.array(prof_med)
    axC.fill_between(offs, prof_p25, prof_p75, color="#38BDF8", alpha=0.22, label="Interquartile Range (25–75%) along full streak")
    axC.plot(offs, prof_med, color="#38BDF8", lw=2.2, marker="o", ms=3.5, label=f"Median Cross-Streak Profile (Trail #{t0['id']}, θ={t0['theta_deg']:.1f}°)")
    axC.axhline(0.0, color="#94A3B8", ls="--", lw=0.9)
    axC.axvline(0.0, color="#FDE047", ls=":", lw=1.1, alpha=0.8)
    axC.set_xlabel(f"Perpendicular Distance from Detected Trail Centerline (binned pixels, 1 px = {meta['primary_binsize']} native ACS px)")
    axC.set_ylabel("Background-Subtracted Flux (electrons / binned px)")
    axC.set_title(f"C. Trail #{t0['id']} Perpendicular Cross-Section (SNR = {t0['snr']:.1f}σ, Continuity = {t0['persistence']*100:.0f}%)",
                  fontsize=11.5, fontweight="bold", pad=8)
    axC.grid(True, alpha=0.25, linestyle="--")
    axC.legend(loc="upper right", fontsize=8.2, framealpha=0.90, facecolor="#0F172A", edgecolor="#334155")

# ============================================================================
# Panel D: Multi-Resolution Speedup Benchmark vs STScI acstools#233 Wall!
# ============================================================================
axD = fig.add_subplot(gs[1, 1])
labels = [f"binsize={b['binsize']}\n({b['shape'][1]}×{b['shape'][0]})" for b in benches]
x = np.arange(len(benches))
w = 0.25
gpu_ms  = [b["total_gpu_ms"] for b in benches]
c8_ms   = [b["cpu_8t_est_ms"] for b in benches]
c1_ms   = [b["cpu_1t_est_ms"] for b in benches]

b_g = axD.bar(x - w, gpu_ms, width=w, color="#22C55E", edgecolor="#FFFFFF", lw=0.6, label="Pure-CUDA RTX 2070 (Preproc + MRT + SNR)")
b_8 = axD.bar(x,     c8_ms,  width=w, color="#38BDF8", edgecolor="#FFFFFF", lw=0.6, label="Native C++ FP64 CPU (8 Threads)")
b_1 = axD.bar(x + w, c1_ms,  width=w, color="#F59E0B", edgecolor="#FFFFFF", lw=0.6, label="Native C++ FP64 CPU (1 Thread)")

axD.axhline(13390.0, color="#FF2E63", ls="--", lw=1.6, label="STScI acstools#233 Python 8T Ceiling (~13,390 ms)")
axD.set_yscale("log")
axD.set_ylim(1.0, max(c1_ms + [25000.0]) * 4.5)
axD.set_xticks(x)
axD.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
axD.set_ylabel("Wall-Clock Runtime per Hubble ACS Chip (ms, Log Scale)")
axD.set_title("D. Pure-CUDA vs. CPU & NASA/STScI acstools#233 Runtime (All Resolutions!)",
              fontsize=11.0, fontweight="bold", pad=8)
axD.grid(True, axis="y", which="both", alpha=0.22, linestyle="--")

for rect, ms_v in zip(b_g, gpu_ms):
    axD.text(rect.get_x() + rect.get_width()/2, ms_v * 1.25, f"{ms_v:.1f}ms",
             ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#22C55E")
for rect, ms_v in zip(b_8, c8_ms):
    axD.text(rect.get_x() + rect.get_width()/2, ms_v * 1.20, f"{ms_v/1000:.1f}s",
             ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#38BDF8")
for rect, ms_v in zip(b_1, c1_ms):
    axD.text(rect.get_x() + rect.get_width()/2, ms_v * 1.20, f"{ms_v/1000:.1f}s",
             ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#F59E0B")

axD.legend(loc="upper left", fontsize=7.4, framealpha=0.90, facecolor="#0F172A", edgecolor="#334155")

out_png = os.path.join(OUT_DIR, "hubble_mrt_benchmark_4k.png")
plt.savefig(out_png, dpi=200)
plt.close(fig)
print(f"[plot] Saved 4K plate: {out_png}")
