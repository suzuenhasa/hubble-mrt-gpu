#!/usr/bin/env python3
"""
benchmark_injection_recovery.py — Real-Hubble Synthetic Satellite-Trail Injection & Recovery Benchmark
Compares three implementations head-to-head on identical real negative Hubble ACS/WFC _flc.fits frames:
  1. hubble-mrt-gpu (v6.1 Radix-4 Brady FRT, binsize=2)
  2. hubble-mrt-gpu (v6.1 Exact MRT, binsize=2)
  3. STScI acstools.findsat_mrt.WfcWrapper (binsize=4, default settings, 8 CPU processes)

All detector thresholds are fixed prior to evaluation.
Measures:
  - Recovery rate (recall) vs peak surface brightness (A / sigma_nat)
  - Recovery rate across real backgrounds (sparse, galaxy cluster, bright-star, crowded M31)
  - Recovery rate across trail widths (FWHM 2.5 - 40 native px)
  - Parallel-pair recovery (equal-brightness and 5:1 high-contrast pairs at identical angle)
  - False positives per eligible exposure (negatives + spurious extras)
  - Native 4096x2048 pixel mask precision, recall, and IoU against ground-truth +-3*sigma band
  - Coordinate accuracy (|d_theta|, |d_rho|, canonical rho consistency) and end-to-end wall time
"""

import argparse
import filecmp
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from astropy.io import fits


SCENES = [
    ("sparse",  "jffubbw8q", "https://stpubdata.s3.amazonaws.com/hst/public/jffu/jffubbw8q/jffubbw8q_flc.fits"),
    ("galaxy",  "jeou26mxq", "https://stpubdata.s3.amazonaws.com/hst/public/jeou/jeou26mxq/jeou26mxq_flc.fits"),
    ("bright",  "jf7934bhq", "https://stpubdata.s3.amazonaws.com/hst/public/jf79/jf7934bhq/jf7934bhq_flc.fits"),
    ("crowded", "jepr23imq", "https://stpubdata.s3.amazonaws.com/hst/public/jepr/jepr23imq/jepr23imq_flc.fits"),
]


def angle_diff_deg(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def canonical_rho_native(theta_deg, x0, y0, x1, y1, w=4096, h=2048):
    """Signed perpendicular distance from native chip center along canonical Radon normal (cos th, -sin th)."""
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    mx = 0.5 * (x0 + x1) - cx
    my = 0.5 * (y0 + y1) - cy
    rad = math.radians(theta_deg)
    return mx * math.cos(rad) - my * math.sin(rad)


def inject_trails_into_array(sci, dq, trails_spec, rng):
    """
    Inject one or more synthetic Gaussian satellite trails into native 4096x2048 SCI array.
    Each spec: dict(theta_deg, rho_nat, amp_e, fwhm_px)
    Returns (modified_sci, truth_mask_uint8, truth_list)
    """
    H, W = sci.shape
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    yy, xx = np.mgrid[0:H, 0:W]
    dx_c = (xx - cx).astype(np.float32)
    dy_c = (yy - cy).astype(np.float32)

    out = sci.astype(np.float32, copy=True)
    truth_mask = np.zeros((H, W), dtype=np.uint8)
    truths = []

    for sp in trails_spec:
        th = float(sp["theta_deg"])
        rho = float(sp["rho_nat"])
        amp = float(sp["amp_e"])
        fwhm = float(sp["fwhm_px"])
        sig = fwhm / 2.354820045
        rad = math.radians(th)
        nx, ny = math.cos(rad), -math.sin(rad)
        # Signed distance to centerline
        d = dx_c * nx + dy_c * ny - rho
        band = np.abs(d) <= max(4.0, 5.0 * sig)
        prof = amp * np.exp(-0.5 * (d[band] / sig) ** 2)
        # Add realistic photon Poisson shot noise (gain ~1-2 e-/ADU; FLC is in electrons)
        noisy = rng.poisson(np.maximum(0.0, prof)).astype(np.float32)
        # Keep mean unbiased for sub-electron signals by blending Poisson at >=1 e- or Gaussian sqrt(prof)
        low_m = prof < 2.0
        if np.any(low_m):
            noisy[low_m] = prof[low_m] + rng.normal(0.0, np.sqrt(np.maximum(0.0, prof[low_m]))).astype(np.float32)
        out[band] += noisy
        truth_mask[np.abs(d) <= max(4.0, 3.0 * sig)] = 1
        truths.append({
            "theta_deg": th,
            "rho_nat": rho,
            "amp_e": amp,
            "fwhm_px": fwhm,
            "sigma_px": sig,
        })
    return out, truth_mask, truths


def mask_metrics(pred_mask, truth_mask):
    p = pred_mask > 0
    t = truth_mask > 0
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    iou  = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return prec, rec, iou


def match_detections(truths, dets, theta_tol=3.0, rho_tol_nat=40.0):
    """Greedy 1-to-1 match of detected trails to ground-truth injected trails."""
    edges = []
    for ti, tr in enumerate(truths):
        for di, dt in enumerate(dets):
            dth = angle_diff_deg(tr["theta_deg"], dt["theta_deg"])
            # Handle 0/180 wrap where rho flips sign
            if abs(tr["theta_deg"] - dt["theta_deg"]) > 90.0:
                drho = abs(tr["rho_nat"] + dt["rho_nat"])
            else:
                drho = abs(tr["rho_nat"] - dt["rho_nat"])
            if dth <= theta_tol and drho <= rho_tol_nat:
                edges.append((dth + drho * 0.05, ti, di, dth, drho))
    used_t, used_d = set(), set()
    matches = []
    for _, ti, di, dth, drho in sorted(edges):
        if ti not in used_t and di not in used_d:
            used_t.add(ti)
            used_d.add(di)
            matches.append((ti, di, dth, drho))
    n_tp = len(matches)
    n_fp = len(dets) - n_tp
    unmatched = [dets[di] for di in range(len(dets)) if di not in used_d]
    return matches, n_tp, n_fp, unmatched


def run_gpu_detector(binary, fits_path, out_dir, exact_mrt=False, binsize=2):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [binary, "--fits", fits_path, "--ext", "4", "--binsize", str(binsize), "--out-dir", out_dir]
    if exact_mrt:
        cmd.append("--exact-mrt")
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if cp.returncode != 0:
        raise RuntimeError(f"GPU detector failed ({cmd}): {cp.stderr}")

    res = json.load(open(os.path.join(out_dir, "hubble_mrt_results.json")))
    dets = []
    max_rho_res = 0.0
    for tr in res.get("trails", []):
        if not tr.get("confirmed"):
            continue
        rho_nat = canonical_rho_native(tr["theta_deg"], tr["x0_full"], tr["y0_full"], tr["x1_full"], tr["y1_full"])
        # Also verify internal canonical rho consistency in binned units
        cx_b = (4096 // binsize - 1) * 0.5
        cy_b = (2048 // binsize - 1) * 0.5
        mx_b = (tr["x0_full"] + tr["x1_full"]) / (2.0 * binsize) - cx_b
        my_b = (tr["y0_full"] + tr["y1_full"]) / (2.0 * binsize) - cy_b
        rad = math.radians(tr["theta_deg"])
        proj_b = mx_b * math.cos(rad) - my_b * math.sin(rad)
        max_rho_res = max(max_rho_res, abs(binsize * (proj_b - tr["rho_px"])))
        dets.append({
            "theta_deg": float(tr["theta_deg"]),
            "rho_nat": float(rho_nat),
            "fwhm_px": float(tr["fwhm_px"]),
            "profile_snr": float(tr["profile_snr"]),
        })
    mask_p = os.path.join(out_dir, "hubble_trail_mask.fits")
    with fits.open(mask_p) as hm:
        pred_mask = np.asarray(hm[1].data, dtype=np.uint8)
    gpu_ms = float(res["benchmarks"][0]["total_gpu_ms"]) if res.get("benchmarks") else wall_ms
    return dets, pred_mask, wall_ms, gpu_ms, max_rho_res


def run_acstools_detector(fits_path, out_dir, processes=8):
    import logging, warnings
    from acstools import findsat_mrt
    for lg in ("findsat_mrt", "utils_findsat_mrt", "acstools", "astropy"):
        logging.getLogger(lg).setLevel(logging.ERROR)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = findsat_mrt.WfcWrapper(
            fits_path,
            extension=4,
            binsize=4,
            processes=processes,
            output_dir=out_dir,
            output_root="acst",
            save_catalog=False,
            save_diagnostic=False,
            save_mask=True,
            plot=False,
        )
        w.run_all(trim_catalog=False, plot_streak=False, close_plot=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    dets = []
    pred_mask = np.zeros((2048, 4096), dtype=np.uint8)

    # Read acstools output mask (binsize=4 -> 512x1024; expand 4x4 to native 2048x4096 exactly like update_dq)
    mask_files = sorted(Path(out_dir).glob("*mask*.fits"))
    if mask_files:
        with fits.open(mask_files[0]) as hm:
            for hdu in hm:
                if hdu.data is None:
                    continue
                arr = np.asarray(hdu.data) > 0
                if arr.shape == (2048, 4096):
                    pred_mask = arr.astype(np.uint8)
                    break
                elif arr.shape == (512, 1024):
                    pred_mask = np.repeat(np.repeat(arr.astype(np.uint8), 4, axis=0), 4, axis=1)
                    break

    cat = getattr(w, "source_list", None)
    if cat is not None and len(cat) > 0:
        cols = set(cat.colnames)
        for row in cat:
            if "status" in cols and int(row["status"]) != 2:
                continue
            th = float(row["theta"]) % 180.0 if "theta" in cols else 0.0
            rho_nat = float(row["rho"]) * 4.0 if "rho" in cols else 0.0
            w_px = float(row["width"]) * 4.0 if "width" in cols else 0.0
            dets.append({
                "theta_deg": th,
                "rho_nat": rho_nat,
                "fwhm_px": w_px * (2.35482 / 6.0),
                "profile_snr": float(row["snr"]) if "snr" in cols else 0.0,
            })

    return dets, pred_mask, wall_ms


def build_test_cases(scene_sigma, off_grid=False):
    """Fixed, pre-specified synthetic injection suite (locked prior to running).
    When off_grid=True, shifts every angle away from 0.5-deg search bins (e.g. +0.23/+0.73 deg)
    and shifts every rho to fractional subpixel native offsets so zero truths sit on a search grid!
    """
    cases = []
    # Deterministic sub-bin angular & subpixel radial perturbations (never on 0.5-deg or even-px grid!)
    th_jits  = [0.23, 0.77, 0.31, 0.69, 0.19, 0.83, 0.41, 0.59, 0.27, 0.73, 0.37, 0.63]
    rho_jits = [0.37, -0.63, 0.71, -0.29, 0.53, -0.47, 0.89, -0.17, 0.61, -0.39, 0.43, -0.81]
    j_idx = 0
    def perturb(th, rho):
        nonlocal j_idx
        if not off_grid:
            return th, rho
        tj = th_jits[j_idx % len(th_jits)]
        rj = rho_jits[j_idx % len(rho_jits)]
        j_idx += 1
        return round((th + tj) % 180.0, 3), round(rho + rj, 3)

    # 1. 4 Unmodified Negative Controls (0 injected trails)
    for sc_name, obs_id, _ in SCENES:
        cases.append({
            "case_id": f"neg_{sc_name}",
            "group": "negative",
            "scene": sc_name,
            "obs_id": obs_id,
            "amp_tier": 0.0,
            "trails": [],
        })

    # 2. 24 Single-Trail Brightness x Scene x Orientation/Width Sweep
    #    6 brightness tiers x 4 scenes; angles cover all 4 quadrants + off-center chords
    amp_tiers = [0.15, 0.25, 0.40, 0.70, 1.20, 2.50]
    geom_cycle = [
        (28.0,  -320.0, 4.5),
        (67.0,   180.0, 8.0),
        (118.0, -240.0, 18.0),
        (154.0,  410.0, 5.5),
        (12.0,   520.0, 7.0),
        (101.0, -140.0, 12.0),
    ]
    for si, (sc_name, obs_id, _) in enumerate(SCENES):
        sig_nat = scene_sigma[sc_name]
        for ai, at in enumerate(amp_tiers):
            th, rho, fw = geom_cycle[(ai + si) % len(geom_cycle)]
            th, rho = perturb(th, rho)
            cases.append({
                "case_id": f"single_{sc_name}_a{at:.2f}",
                "group": "brightness_sweep",
                "scene": sc_name,
                "obs_id": obs_id,
                "amp_tier": at,
                "trails": [{"theta_deg": th, "rho_nat": rho, "amp_e": at * sig_nat, "fwhm_px": fw}],
            })

    # 3. 5 Width Sweep cases at fixed moderate brightness (A = 0.70 * sigma_nat) on sparse & galaxy scenes
    for wi, (sc_name, fw, th, rho) in enumerate([
        ("sparse",  2.5,  42.0,  -150.0),
        ("sparse",  5.5, 132.0,   210.0),
        ("sparse", 15.0,  78.0,  -280.0),
        ("galaxy", 28.0,  53.0,   120.0),
        ("galaxy", 38.0, 141.0,  -190.0),
    ]):
        obs_id = dict((s[0], s[1]) for s in SCENES)[sc_name]
        sig_nat = scene_sigma[sc_name]
        th, rho = perturb(th, rho)
        cases.append({
            "case_id": f"width_{sc_name}_fw{fw:.1f}",
            "group": "width_sweep",
            "scene": sc_name,
            "obs_id": obs_id,
            "amp_tier": 0.70,
            "trails": [{"theta_deg": th, "rho_nat": rho, "amp_e": 0.70 * sig_nat, "fwhm_px": fw}],
        })

    # 4. 4 Parallel-Pair Recovery cases (identical angle delta_theta = 0 deg, delta_rho = 160-320 native px)
    #    Includes 2 equal-brightness pairs + 2 high-contrast 5:1 pairs!
    for pi, (sc_name, th, rho1, rho2, a1, a2, fw1, fw2, label) in enumerate([
        ("sparse", 49.0,  -260.0,  +100.0, 1.50, 1.50, 5.5, 5.5, "equal_sparse"),
        ("galaxy", 127.0, -180.0,  +140.0, 1.50, 1.50, 7.0, 7.0, "equal_galaxy"),
        ("sparse", 35.0,  -200.0,  +120.0, 3.00, 0.60, 6.0, 5.0, "contrast5to1_sparse"),
        ("galaxy", 108.0, -240.0,   -40.0, 3.00, 0.60, 8.0, 6.0, "contrast5to1_galaxy"),
    ]):
        obs_id = dict((s[0], s[1]) for s in SCENES)[sc_name]
        sig_nat = scene_sigma[sc_name]
        th_p, rho1_p = perturb(th, rho1)
        _, rho2_p = perturb(th, rho2)
        cases.append({
            "case_id": f"parallel_{label}",
            "group": "parallel_pair",
            "scene": sc_name,
            "obs_id": obs_id,
            "amp_tier": min(a1, a2),
            "trails": [
                {"theta_deg": th_p, "rho_nat": rho1_p, "amp_e": a1 * sig_nat, "fwhm_px": fw1},
                {"theta_deg": th_p, "rho_nat": rho2_p, "amp_e": a2 * sig_nat, "fwhm_px": fw2},
            ],
        })

    return cases


def check_batch_outputs(tmpd, method, records, mask_dir, expected):
    """Check every timed result against the CLI used to score the same case."""
    seen = set()
    with open(records, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("_meta"):
                continue
            cid = rec["obs_id"]
            if cid not in expected or cid in seen:
                raise ValueError(f"{method}: unexpected or duplicate batch ID {cid}")
            seen.add(cid)
            if rec.get("status") != "ok" or rec.get("n_chips") != 1:
                raise ValueError(f"{method}: failed or incomplete case {cid}")
            if rec.get("n_confirmed") != expected[cid]["methods"][method]["n_det"]:
                raise ValueError(f"{method}: wrong detection count for {cid}")
            # Both paths use write_trail_mask_fits, including identical headers.
            ref = Path(tmpd) / f"{cid}_{method}" / "hubble_trail_mask.fits"
            got = Path(mask_dir) / f"{cid}_mask.fits"
            if not ref.stat().st_size or not filecmp.cmp(ref, got, shallow=False):
                raise ValueError(f"{method}: CLI and batch FITS differ for {cid}")
    if seen != set(expected):
        raise ValueError(f"{method}: missing cases {sorted(set(expected) - seen)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="./hubble-mrt-gpu", help="Path to hubble-mrt-gpu binary")
    ap.add_argument("--cache-dir", default="/tmp/hubble_inj_bench", help="Cache directory for real HST FITS scenes")
    ap.add_argument("--out-json", default="results/injection_recovery_benchmark.json", help="Output JSON path")
    ap.add_argument("--acstools-procs", type=int, default=8, help="CPU worker count for acstools.findsat_mrt")
    ap.add_argument("--skip-acstools", action="store_true", help="Skip acstools CPU baseline (GPU-only fast mode)")
    ap.add_argument("--reuse-acstools-from", default="", help="Reuse acstools_b4 metrics from a prior JSON after asserting identical truths")
    ap.add_argument("--off-grid", action="store_true", help="Perturb all angles off 0.5-deg bins and rhos to subpixel values")
    args = ap.parse_args()

    reuse_acstools = {}
    if args.reuse_acstools_from:
        prev_d = json.load(open(args.reuse_acstools_from))
        for pc in prev_d["cases"]:
            if "acstools_b4" in pc["methods"]:
                reuse_acstools[pc["case_id"]] = (pc["truths"], pc["methods"]["acstools_b4"])

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)

    # 1. Download the 4 real clean negative HST ACS/WFC scenes once into cache
    scene_paths = {}
    scene_sigma = {}
    print("=== 1. Preparing 4 Real Clean Negative HST ACS/WFC Scenes (ext=4, 4096x2048) ===")
    for sc_name, obs_id, url in SCENES:
        local_p = os.path.join(args.cache_dir, f"{obs_id}_flc.fits")
        if not os.path.exists(local_p):
            print(f"  Downloading {obs_id}_flc.fits ({sc_name})...")
            urllib.request.urlretrieve(url, local_p)
        scene_paths[sc_name] = local_p
        with fits.open(local_p) as hdul:
            sci = np.asarray(hdul[4].data, dtype=np.float32)
            dq  = np.asarray(hdul[6].data, dtype=np.int16)
            good = ((dq.astype(np.uint16) & (~(4096 | 8192 | 16384) & 0xFFFF)) == 0) & np.isfinite(sci)
            vals = sci[good]
            med = float(np.median(vals))
            sig_nat = float(np.median(np.abs(vals - med)) / 0.67449)
            scene_sigma[sc_name] = max(1.0, sig_nat)
            print(f"  {sc_name:8s} ({obs_id}): sky_med={med:7.2f} e- | native_sigma_MAD={sig_nat:6.2f} e- | good_frac={good.mean()*100:.1f}%")

    cases = build_test_cases(scene_sigma, off_grid=args.off_grid)
    print(f"\n=== 2. Running Fixed {len(cases)}-Case Injection & Recovery Suite (off_grid={args.off_grid}) ===")

    rng = np.random.default_rng(20261227)
    methods = ["brady_b2", "exact_b2"] + ([] if args.skip_acstools else ["acstools_b4"])
    results_by_case = []
    persistent_wall_ms = {}
    persistent_wall_details = {}

    with tempfile.TemporaryDirectory(prefix="hubble_inj_run_") as tmpd:
        manifest_rows = []
        for ci, case in enumerate(cases, 1):
            sc_name = case["scene"]
            src_p = scene_paths[sc_name]
            work_fits = os.path.join(tmpd, f"{case['case_id']}_flc.fits")

            with fits.open(src_p) as hdul:
                sci = np.asarray(hdul[4].data, dtype=np.float32)
                dq  = np.asarray(hdul[6].data, dtype=np.int16)
                if case["trails"]:
                    mod_sci, truth_mask, truths = inject_trails_into_array(sci, dq, case["trails"], rng)
                    hdul[4].data = mod_sci
                else:
                    truth_mask = np.zeros(sci.shape, dtype=np.uint8)
                    truths = []
                hdul.writeto(work_fits, overwrite=True)

            manifest_rows.append((case["case_id"], "ACS/WFC", work_fits))
            row = {
                "case_id": case["case_id"],
                "group": case["group"],
                "scene": sc_name,
                "obs_id": case["obs_id"],
                "amp_tier": case["amp_tier"],
                "n_injected": len(truths),
                "truths": truths,
                "methods": {},
            }

            for m in methods:
                mdir = os.path.join(tmpd, f"{case['case_id']}_{m}")
                if m == "acstools_b4" and case["case_id"] in reuse_acstools:
                    prev_truths, prev_m = reuse_acstools[case["case_id"]]
                    if prev_truths != truths:
                        raise ValueError(f"Truth mismatch when reusing acstools for {case['case_id']}!")
                    row["methods"][m] = dict(prev_m, reused=True)
                    continue
                if m == "brady_b2":
                    dets, pmask, w_ms, g_ms, rho_res = run_gpu_detector(args.binary, work_fits, mdir, exact_mrt=False, binsize=2)
                elif m == "exact_b2":
                    dets, pmask, w_ms, g_ms, rho_res = run_gpu_detector(args.binary, work_fits, mdir, exact_mrt=True, binsize=2)
                else:
                    dets, pmask, w_ms = run_acstools_detector(work_fits, mdir, processes=args.acstools_procs)
                    g_ms, rho_res = w_ms, 0.0

                matches, n_tp, n_fp, unmatched = match_detections(truths, dets)
                prec, rec, iou = mask_metrics(pmask, truth_mask) if truths else (1.0 if pmask.sum() == 0 else 0.0, 1.0, 1.0 if pmask.sum() == 0 else 0.0)
                dths  = [x[2] for x in matches]
                drhos = [x[3] for x in matches]
                row["methods"][m] = {
                    "n_det": len(dets),
                    "n_tp": n_tp,
                    "n_fp": n_fp,
                    "unmatched_dets": [
                        {"theta_deg": round(u["theta_deg"], 3), "rho_nat": round(u["rho_nat"], 2),
                         "fwhm_px": round(u["fwhm_px"], 2), "snr": round(u["profile_snr"], 2)}
                        for u in unmatched
                    ],
                    "both_recovered": (len(truths) == 2 and n_tp == 2),
                    "mask_prec": round(prec, 4),
                    "mask_rec": round(rec, 4),
                    "mask_iou": round(iou, 4),
                    "mean_dth_deg": round(float(np.mean(dths)), 4) if dths else None,
                    "mean_drho_nat": round(float(np.mean(drhos)), 3) if drhos else None,
                    "max_rho_consistency_nat": round(rho_res, 5),
                    "wall_ms": round(w_ms, 2),
                    "compute_ms": round(g_ms, 2),
                }

            results_by_case.append(row)
            summary_str = " | ".join(
                f"{m}:{row['methods'][m]['n_tp']}/{len(truths)}(FP={row['methods'][m]['n_fp']},IoU={row['methods'][m]['mask_iou']:.2f},{row['methods'][m]['compute_ms']:.0f}ms)"
                for m in methods
            )
            print(f"  [{ci:2d}/{len(cases)}] {case['case_id']:30s} -> {summary_str}", flush=True)

        # Equivalent-workload persistent-process benchmark over the EXACT SAME 37 injected FITS files,
        # writing native 4096x2048 FITS masks + JSONL catalog for every single case!
        pmf = os.path.join(tmpd, "all37_injected.tsv")
        with open(pmf, "w") as f:
            for cid, inst, fp in manifest_rows:
                f.write(f"{cid}\t{inst}\t{fp}\n")
        print(f"\n=== 2b. Identical-Workload Persistent-Process Benchmark (all {len(cases)} injected FITS + native FITS masks) ===")
        by_cid = {r["case_id"]: r for r in results_by_case}
        for m_key, ex_flag in (("brady_b2", False), ("exact_b2", True)):
            # Even one reader prefetches while the main thread processes chips.
            # Only elapsed subprocess time measures batch throughput.
            m_dir1 = os.path.join(tmpd, f"masks_w1_{m_key}")
            os.makedirs(m_dir1, exist_ok=True)
            j_out1 = os.path.join(tmpd, f"pers_w1_{m_key}.jsonl")
            cmd1 = [args.binary, "--manifest", pmf, "--out-jsonl", j_out1, "--write-masks-dir", m_dir1,
                    "--ext", "4", "--binsize", "2", "--workers", "1"]
            if ex_flag:
                cmd1.append("--exact-mrt")
            t0 = time.perf_counter()
            subprocess.run(cmd1, check=True, capture_output=True)
            tot_w1_ms = (time.perf_counter() - t0) * 1000.0
            per_case_w1 = []
            for line in Path(j_out1).read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if rec.get("_meta"):
                    continue
                if rec.get("status") != "ok":
                    raise RuntimeError(f"{m_key}: {rec['obs_id']} returned {rec.get('status')}")
                # exp_wall_ms in e32f9f4 is a sum of overlapping component timers.
                ew = float(rec["io_ms"]) + float(rec["gpu_ms"]) + float(rec["mask_ms"])
                per_case_w1.append(ew)
                if rec["obs_id"] in by_cid:
                    by_cid[rec["obs_id"]]["methods"][m_key]["persistent_w1_stage_sum_ms"] = round(ew, 2)
                    by_cid[rec["obs_id"]]["methods"][m_key]["persistent_w1_gpu_ms"] = round(float(rec["gpu_ms"]), 2)
                    by_cid[rec["obs_id"]]["methods"][m_key]["persistent_w1_io_ms"] = round(float(rec["io_ms"]), 2)
                    by_cid[rec["obs_id"]]["methods"][m_key]["persistent_w1_mask_ms"] = round(float(rec["mask_ms"]), 2)
            if len(per_case_w1) != len(cases) or len(by_cid) != len(cases):
                raise ValueError("Case count or unique ID mismatch")
            # Pipelined --workers 4 (overlapping FITS disk reads with GPU + native mask write)
            m_dir4 = os.path.join(tmpd, f"masks_w4_{m_key}")
            os.makedirs(m_dir4, exist_ok=True)
            j_out4 = os.path.join(tmpd, f"pers_w4_{m_key}.jsonl")
            cmd4 = [args.binary, "--manifest", pmf, "--out-jsonl", j_out4, "--write-masks-dir", m_dir4,
                    "--ext", "4", "--binsize", "2", "--workers", "4"]
            if ex_flag:
                cmd4.append("--exact-mrt")
            t4 = time.perf_counter()
            subprocess.run(cmd4, check=True, capture_output=True)
            tot_w4_ms = (time.perf_counter() - t4) * 1000.0

            med_w1 = round(float(np.median(per_case_w1)), 2)
            mean_w1 = round(tot_w1_ms / len(cases), 2)
            mean_w4 = round(tot_w4_ms / len(cases), 2)
            persistent_wall_ms[m_key] = mean_w1
            persistent_wall_details[m_key] = {
                "n_cases": len(cases),
                "writes_native_masks": True,
                "w1_stage_sum_median_ms": med_w1,
                "w1_elapsed_ms": round(tot_w1_ms, 3),
                "w4_elapsed_ms": round(tot_w4_ms, 3),
                "w1_mean_ms": mean_w1,
                "w4_batch_mean_ms": mean_w4,
            }
            print(f"  {m_key:10s} (37 identical injected FITS + 37 native 4096x2048 FITS masks): "
                  f"w1_stage_sum_median={med_w1:.1f} ms | w1_elapsed_per_chip={mean_w1:.1f} ms | "
                  f"w4_elapsed_per_chip={mean_w4:.1f} ms")

        # Validate after all four measurements so comparison reads are never timed.
        for method in persistent_wall_details:
            for workers in (1, 4):
                records = Path(tmpd) / f"pers_w{workers}_{method}.jsonl"
                masks = Path(tmpd) / f"masks_w{workers}_{method}"
                check_batch_outputs(tmpd, method, records, masks, by_cid)
            persistent_wall_details[method]["verified_against_cli"] = True

    if "acstools_b4" in methods:
        cpu_rows = [r["methods"]["acstools_b4"] for r in results_by_case]
        cpu_total = sum(r["wall_ms"] for r in cpu_rows)
        reused = sum(bool(r.get("reused")) for r in cpu_rows)
        persistent_wall_ms["acstools_b4"] = round(cpu_total / len(cpu_rows), 2)
        print(f"  acstools calls total {cpu_total:.2f} ms, {reused} reused timings")
        for method, d in persistent_wall_details.items():
            print(f"  {method}: {cpu_total / d['w1_elapsed_ms']:.2f}x vs summed acstools calls")

    # 3. Aggregate Summary Tables
    summary = {
        "off_grid": args.off_grid,
        "scene_sigma_nat": scene_sigma,
        "persistent_wall_ms": persistent_wall_ms,
        "persistent_wall_details": persistent_wall_details,
        "timing_basis": "GPU W1 subprocess elapsed per chip vs mean acstools call time",
        "acstools_reused_cases": reused if "acstools_b4" in methods else 0,
        "methods": {},
    }
    print("\n" + "=" * 92)
    print("  INJECTION-AND-RECOVERY BENCHMARK SUMMARY")
    print("=" * 92)

    for m in methods:
        neg_cases = [r for r in results_by_case if r["group"] == "negative"]
        pos_cases = [r for r in results_by_case if r["n_injected"] > 0]
        par_cases = [r for r in results_by_case if r["group"] == "parallel_pair"]

        neg_fp = sum(r["methods"][m]["n_fp"] for r in neg_cases)
        all_fp = sum(r["methods"][m]["n_fp"] for r in results_by_case)
        tot_inj = sum(r["n_injected"] for r in pos_cases)
        tot_tp  = sum(r["methods"][m]["n_tp"] for r in pos_cases)
        par_both = sum(1 for r in par_cases if r["methods"][m]["both_recovered"])
        par_tr_tp = sum(r["methods"][m]["n_tp"] for r in par_cases)

        rec_ious = [r["methods"][m]["mask_iou"] for r in pos_cases if r["methods"][m]["n_tp"] > 0]
        rec_precs = [r["methods"][m]["mask_prec"] for r in pos_cases if r["methods"][m]["n_tp"] > 0]
        rec_recs = [r["methods"][m]["mask_rec"] for r in pos_cases if r["methods"][m]["n_tp"] > 0]
        dths = [r["methods"][m]["mean_dth_deg"] for r in pos_cases if r["methods"][m]["mean_dth_deg"] is not None]
        drhos = [r["methods"][m]["mean_drho_nat"] for r in pos_cases if r["methods"][m]["mean_drho_nat"] is not None]
        max_rho_cons = max(r["methods"][m]["max_rho_consistency_nat"] for r in results_by_case)
        med_comp = float(np.median([r["methods"][m]["compute_ms"] for r in results_by_case]))
        med_wall = float(np.median([r["methods"][m]["wall_ms"] for r in results_by_case]))

        by_amp = {}
        for at in [0.15, 0.25, 0.40, 0.70, 1.20, 2.50]:
            sub = [r for r in results_by_case if r["group"] == "brightness_sweep" and abs(r["amp_tier"] - at) < 1e-6]
            tp = sum(r["methods"][m]["n_tp"] for r in sub)
            ni = sum(r["n_injected"] for r in sub)
            by_amp[f"{at:.2f}"] = {"tp": tp, "n": ni, "recall": round(tp / max(1, ni), 4)}

        by_scene = {}
        for sc_name, _, _ in SCENES:
            sub = [r for r in results_by_case if r["group"] == "brightness_sweep" and r["scene"] == sc_name]
            tp = sum(r["methods"][m]["n_tp"] for r in sub)
            ni = sum(r["n_injected"] for r in sub)
            by_scene[sc_name] = {"tp": tp, "n": ni, "recall": round(tp / max(1, ni), 4)}

        msum = {
            "overall_tp": tot_tp,
            "overall_injected": tot_inj,
            "overall_recall": round(tot_tp / max(1, tot_inj), 4),
            "neg_fp_total": neg_fp,
            "neg_fp_per_chip": round(neg_fp / max(1, len(neg_cases)), 4),
            "all_fp_total": all_fp,
            "all_fp_per_chip": round(all_fp / max(1, len(results_by_case)), 4),
            "parallel_pairs_both_recovered": par_both,
            "parallel_pairs_total": len(par_cases),
            "parallel_trails_tp": par_tr_tp,
            "parallel_trails_total": len(par_cases) * 2,
            "mask_precision_mean_on_hits": round(float(np.mean(rec_precs)), 4) if rec_precs else 0.0,
            "mask_recall_mean_on_hits": round(float(np.mean(rec_recs)), 4) if rec_recs else 0.0,
            "mask_iou_mean_on_hits": round(float(np.mean(rec_ious)), 4) if rec_ious else 0.0,
            "median_dth_deg": round(float(np.median(dths)), 4) if dths else None,
            "median_drho_nat_px": round(float(np.median(drhos)), 3) if drhos else None,
            "max_rho_consistency_nat_px": round(max_rho_cons, 5),
            "median_compute_ms": round(med_comp, 2),
            "median_wall_ms": round(med_wall, 2),
            "persistent_wall_ms": persistent_wall_ms[m],
            "recall_by_amp_tier": by_amp,
            "recall_by_scene": by_scene,
        }
        summary["methods"][m] = msum
        print(f"\n[{m}]")
        print(f"  Overall recall : {tot_tp}/{tot_inj} ({100*msum['overall_recall']:.1f}%) | Parallel pairs both: {par_both}/{len(par_cases)} ({par_tr_tp}/{len(par_cases)*2} trails)")
        print(f"  False positives: {neg_fp}/{len(neg_cases)} on unmodified negatives | {all_fp}/{len(results_by_case)} across all chips ({msum['all_fp_per_chip']:.3f}/chip)")
        print(f"  Mask (on hits) : Precision={msum['mask_precision_mean_on_hits']:.3f} | Recall={msum['mask_recall_mean_on_hits']:.3f} | IoU={msum['mask_iou_mean_on_hits']:.3f}")
        print(f"  Geometry       : med |dtheta|={msum['median_dth_deg']} deg | med |drho|={msum['median_drho_nat_px']} nat px | max internal rho err={msum['max_rho_consistency_nat_px']} nat px")
        print(f"  Runtime        : median compute={med_comp:.1f} ms | median CLI wall={med_wall:.1f} ms")
        print(f"  Recall vs A/sig: " + "  ".join(f"{k}:{v['tp']}/{v['n']}" for k, v in by_amp.items()))
        print(f"  Recall by scene: " + "  ".join(f"{k}:{v['tp']}/{v['n']}" for k, v in by_scene.items()))

    out_payload = {"summary": summary, "cases": results_by_case}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[saved] {args.out_json}")


if __name__ == "__main__":
    main()
