#!/usr/bin/env python3
"""
cross_check_visits.py — Same-Visit Multi-Exposure Cross-Checker, Exposure-Eligibility
Audit Table Writer & Astropy ECSV 1.0 Exporter for hubble-mrt-gpu batch JSONL catalogs.

Astrophysical principle (ACS ISR 2022-08 / Kruk et al. 2023 / Nir et al. 2018):
  Hubble observations normally take 2-4 exposures of the same field in one visit
  (identical 6-character IPPPSS visit prefix, e.g. j97006...).
  - A static bright-star diffraction spike, edge-on galaxy, or bad detector column
    appears at the same angle (+-2.5 deg) across multiple sibling exposures in that visit.
  - A real LEO satellite crosses Hubble's FOV in ~0.5 seconds, so it is strictly
    transient: present in 1 exposure and absent at that (theta, rho) in sibling exposures.

Outputs:
  1. Enriched JSONL with visit_status ('transient_verified', 'static_artifact', 'single_visit', ...)
  2. Clean Astropy ECSV 1.0 trail catalog containing verified satellite trails + transit_id.
  3. Optional compact per-exposure TSV/CSV (--out-exposures) recording EVERY attempted exposure
     (including zero-hit exposures) with eligibility flags so survey denominators are 100% reproducible.
"""

import argparse
import collections
import gzip
import json
import math
import sys

CHIP_HEIGHT = {"ACS/WFC": 2048, "WFC3/UVIS": 2051}


def angle_diff_deg(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def canonical_rho_binned(inst, t, binsize=2):
    """Project native endpoint midpoint onto canonical STScI Radon normal (cos th, -sin th)."""
    h = CHIP_HEIGHT.get(inst, 2048)
    cx = (4096 // binsize - 1) / 2.0
    cy = (h // binsize - 1) / 2.0
    mx = (float(t["x0"]) + float(t["x1"])) / (2.0 * binsize) - cx
    my = (float(t["y0"]) + float(t["y1"])) / (2.0 * binsize) - cy
    rad = math.radians(float(t["th"]))
    return mx * math.cos(rad) - my * math.sin(rad)


def exposure_eligibility(r):
    """Separate science eligibility from processing status ('ok')."""
    if r.get("status") != "ok":
        return False, str(r.get("status", "failed"))
    reasons = []
    ef = str(r.get("expflag") or "").strip()
    sc = str(r.get("scan_typ") or "").strip()
    mt = bool(r.get("mtflag"))
    if ef and ef != "NORMAL":
        reasons.append(f"expflag:{ef}")
    if sc and sc not in ("N", "NONE"):
        reasons.append(f"scan_typ:{sc}")
    if mt:
        reasons.append("mtflag")
    return (len(reasons) == 0), ",".join(reasons)


def _chord_dperp(t1, t2):
    xm1, ym1 = 0.5 * (t1["x0"] + t1["x1"]), 0.5 * (t1["y0"] + t1["y1"])
    xm2, ym2 = 0.5 * (t2["x0"] + t2["x1"]), 0.5 * (t2["y0"] + t2["y1"])
    dx1, dy1 = t1["x1"] - t1["x0"], t1["y1"] - t1["y0"]
    l1 = math.hypot(dx1, dy1) or 1.0
    d1 = abs((xm2 - xm1) * (-dy1 / l1) + (ym2 - ym1) * (dx1 / l1))
    dx2, dy2 = t2["x1"] - t2["x0"], t2["y1"] - t2["y0"]
    l2 = math.hypot(dx2, dy2) or 1.0
    d2 = abs((xm1 - xm2) * (-dy2 / l2) + (ym1 - ym2) * (dx2 / l2))
    return min(d1, d2)


def _gap_miss_px(inst, a, b):
    """Native-pixel miss from facing chip gap edges (top of SCI 1, bottom of SCI 4)."""
    top = CHIP_HEIGHT.get(inst, 2048) - 1.0
    return max(0.0, top - max(float(a["y0"]), float(a["y1"])), min(float(b["y0"]), float(b["y1"])))


def seam_offset_px(inst, a, b):
    """Conservative detector-space screen, with SCI 1 below SCI 4.

    Collapse the physical gap. Project the displacement between facing
    endpoints onto the mean Radon normal. This is not a WCS residual.
    Unlike a plain x-distance cut it allows nearly horizontal trails.
    """
    top = CHIP_HEIGHT[inst] - 1.0
    def endpoint(t, choose):
        return choose(((float(t["x0"]), float(t["y0"])),
                       (float(t["x1"]), float(t["y1"]))), key=lambda xy: xy[1])
    x1, y1 = endpoint(a, max)
    x4, y4 = endpoint(b, min)
    delta = (float(b["th"]) - float(a["th"]) + 90.0) % 180.0 - 90.0
    theta = math.radians(float(a["th"]) + delta * 0.5)
    return abs((x4 - x1) * math.cos(theta) - (top - y1 + y4) * math.sin(theta))


def compatible_pair(inst, t, u, angle_tol, max_gap_miss, max_seam_offset_px):
    if {t["ext"], u["ext"]} != {1, 4}:
        return False
    a, b = (t, u) if t["ext"] == 1 else (u, t)
    return (angle_diff_deg(t["th"], u["th"]) <= angle_tol
            and _gap_miss_px(inst, a, b) <= max_gap_miss
            and (max_seam_offset_px is None or
                 seam_offset_px(inst, a, b) <= max_seam_offset_px))


def assign_transits(inst, trails, angle_tol=5.0, max_gap_miss=100.0, max_seam_offset_px=None):
    """Pair opposite-chip detections into unique satellite transits (angle + facing-edge check)."""
    edges = []
    for i, a in enumerate(trails):
        if a["ext"] != 1:
            continue
        for j, b in enumerate(trails):
            if b["ext"] != 4:
                continue
            dth = angle_diff_deg(a["th"], b["th"])
            if compatible_pair(inst, a, b, angle_tol, max_gap_miss, max_seam_offset_px):
                edges.append((dth, i, j))
    used = {}
    tid = 0
    for _, i, j in sorted(edges):
        if i not in used and j not in used:
            tid += 1
            used[i] = tid
            used[j] = tid
    for idx in range(len(trails)):
        if idx not in used:
            tid += 1
            used[idx] = tid
    for idx, t in enumerate(trails):
        t["transit_idx"] = used[idx]
    return tid


def cross_check(in_jsonl, out_jsonl, out_ecsv, out_exposures="",
                theta_tol=2.5, rho_tol=80.0, binsize=2, recompute_rho=False,
                max_seam_offset_px=None, require_two_chips=False):
    # Deduplicate by (instrument, obs_id), keeping the latest complete record (e.g., after retry)
    recs_by_key = {}
    rec_order = []
    with open(in_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("_meta"):
                continue
            key = (r.get("instrument", ""), r["obs_id"])
            if key not in recs_by_key:
                rec_order.append(key)
            recs_by_key[key] = r
    recs = [recs_by_key[k] for k in rec_order]

    # Optionally repair rho_px from canonical endpoint midpoint projection on legacy v6.0 JSONLs
    if recompute_rho:
        for r in recs:
            inst = r.get("instrument", "")
            for t in r.get("trails", []):
                if all(k in t for k in ("x0", "y0", "x1", "y1", "th")):
                    t["rho"] = round(canonical_rho_binned(inst, t, binsize=binsize), 3)

    # Group eligible ok exposures by HST 6-char visit prefix (obs_id[:6]) + instrument
    by_visit = collections.defaultdict(list)
    for r in recs:
        elig, reason = exposure_eligibility(r)
        if elig and require_two_chips and int(r.get("n_chips") or 0) != 2:
            elig, reason = False, "requires_two_chips"
        r["eligible"] = elig
        r["ineligible_reason"] = reason
        if elig:
            visit = r["obs_id"][:6].lower()
            by_visit[(r.get("instrument", ""), visit)].append(r)

    n_ok = sum(1 for r in recs if r.get("status") == "ok")
    n_eligible = sum(1 for r in recs if r.get("eligible"))
    n_raw_conf = 0
    n_static_rejected = 0
    n_gcr_rejected = 0
    n_chord_rejected = 0
    n_slew_rejected = 0
    n_slew_exps = 0
    n_transient_verified = 0
    n_single_visit = 0

    final_rows = []
    exp_rows = []
    out_f = open(out_jsonl, "w", encoding="utf-8") if out_jsonl else None

    for r in recs:
        visit_id = r["obs_id"][:6].lower()
        r["visit_id"] = visit_id
        if r.get("status") != "ok":
            r["n_visit_siblings"] = 0
            r["n_final_confirmed"] = 0
            r["n_unique_transits"] = 0
            if out_f:
                out_f.write(json.dumps(r) + "\n")
            exp_rows.append((r, 0, 0))
            continue

        inst = r.get("instrument", "")
        elig = r["eligible"]
        visit_key = (inst, visit_id)
        siblings = [s for s in by_visit[visit_key] if s["obs_id"] != r["obs_id"]] if elig else []
        n_sib = len(siblings)
        r["n_visit_siblings"] = n_sib

        if not elig:
            for t in r.get("trails", []):
                t["visit_status"] = "ineligible_exposure"
                t["final_confirmed"] = 0
            r["n_final_confirmed"] = 0
            r["n_unique_transits"] = 0
            if out_f:
                out_f.write(json.dumps(r) + "\n")
            exp_rows.append((r, 0, 0))
            continue

        # Stage 1: Same-visit static-artifact cross-check
        stage1_pass = []
        for t in r.get("trails", []):
            if not t.get("conf", 0):
                t["visit_status"] = "rejected_single"
                t["final_confirmed"] = 0
                continue
            n_raw_conf += 1

            if n_sib == 0:
                t["visit_status"] = "single_visit"
                t["final_confirmed"] = 1
                stage1_pass.append(t)
            else:
                matched_sibs = 0
                for sib in siblings:
                    sib_hit = False
                    for st in sib.get("trails", []):
                        if st.get("ext") != t.get("ext"):
                            continue
                        if st.get("pers", 0.0) < 0.50 and st.get("psnr", 0.0) < 6.0:
                            continue
                        dth = angle_diff_deg(t["th"], st["th"])
                        if dth > theta_tol:
                            continue
                        drho = abs(t["rho"] - st["rho"])
                        if abs(t["th"] - st["th"]) > 90.0:
                            drho = abs(t["rho"] + st["rho"])
                        if drho <= rho_tol:
                            sib_hit = True
                            break
                    if sib_hit:
                        matched_sibs += 1

                if matched_sibs > 0:
                    t["visit_status"] = "static_artifact"
                    t["final_confirmed"] = 0
                    n_static_rejected += 1
                else:
                    t["visit_status"] = "transient_verified"
                    t["final_confirmed"] = 1
                    stage1_pass.append(t)

        # Stage 2: Sub-diffraction grazing-incidence cosmic ray guard.
        # External light through HST's 2.4 m mirror cannot focus below ~1.8 px FWHM and crosses
        # both CCD chips ~62% of the time; grazing cosmic rays hit one silicon wafer directly
        # (FWHM < 1.5 px, 0% dual-chip rate, clumpy Landau straggling scv).
        stage2_pass = []
        for t in stage1_pass:
            dual_chip = any(
                u is not t and compatible_pair(inst, t, u, 5.0, 100.0, max_seam_offset_px)
                for u in stage1_pass
            )
            fw = float(t.get("fwhm", 99.0))
            scv = float(t.get("scv", 0.0))
            is_gcr = (not dual_chip) and (
                fw <= 1.50
                or (fw < 1.85 and scv >= 0.45)
                or (fw < 2.20 and scv >= 1.15)
            )
            if is_gcr:
                t["visit_status"] = "grazing_cosmic_ray"
                t["final_confirmed"] = 0
                n_gcr_rejected += 1
            else:
                stage2_pass.append(t)

        # Stage 3: Same-chip overlapping wide-trail chord deduplication.
        by_ext = collections.defaultdict(list)
        for t in stage2_pass:
            by_ext[t["ext"]].append(t)
        stage3_pass = []
        for ext, ts in by_ext.items():
            ordered = sorted(ts, key=lambda x: -float(x.get("psnr", 0.0)))
            kept = []
            for t in ordered:
                is_dup = False
                for k in kept:
                    if angle_diff_deg(t["th"], k["th"]) <= 12.0:
                        tol_px = max(35.0, 1.5 * max(float(t["fwhm"]), float(k["fwhm"])))
                        if _chord_dperp(t, k) <= tol_px:
                            is_dup = True
                            break
                if is_dup:
                    t["visit_status"] = "chord_duplicate"
                    t["final_confirmed"] = 0
                    n_chord_rejected += 1
                else:
                    kept.append(t)
            stage3_pass.extend(kept)

        # Stage 4: Unflagged mid-exposure gyro-slew guard.
        max_par_chip = 0
        for ext in {t["ext"] for t in stage3_pass}:
            kts = [t for t in stage3_pass if t["ext"] == ext]
            for t in kts:
                c = sum(1 for u in kts if angle_diff_deg(t["th"], u["th"]) <= 15.0)
                if c > max_par_chip:
                    max_par_chip = c
        exp_s = float(r.get("exptime_s", 0.0) or 0.0)
        is_unflagged_slew = (len(stage3_pass) >= 5 and exp_s <= 200.0) or (max_par_chip >= 4)

        n_final_exp = 0
        n_transits_exp = 0
        if is_unflagged_slew:
            n_slew_exps += 1
            r["eligible"] = False
            r["ineligible_reason"] = "gyro_slew_unflagged"
            for t in stage3_pass:
                t["visit_status"] = "gyro_slew_unflagged"
                t["final_confirmed"] = 0
                n_slew_rejected += 1
        else:
            n_transits_exp = assign_transits(inst, stage3_pass, angle_tol=5.0, max_gap_miss=100.0,
                                             max_seam_offset_px=max_seam_offset_px)
            for t in stage3_pass:
                t["final_confirmed"] = 1
                if t["visit_status"] == "single_visit":
                    n_single_visit += 1
                else:
                    n_transient_verified += 1
                n_final_exp += 1
                final_rows.append((r, t))

        r["n_final_confirmed"] = n_final_exp
        r["n_unique_transits"] = n_transits_exp
        if out_f:
            out_f.write(json.dumps(r) + "\n")
        exp_rows.append((r, n_final_exp, n_transits_exp))

    if out_f:
        out_f.close()

    # Export Astropy ECSV 1.0 trail catalog
    if out_ecsv:
        with open(out_ecsv, "w", encoding="utf-8") as ef:
            ef.write("# %ECSV 1.0\n")
            ef.write("# ---\n")
            ef.write("# datatype:\n")
            cols = [
                ("obs_id", "string"),
                ("instrument", "string"),
                ("date_obs", "string"),
                ("exptime_s", "float32"),
                ("filter", "string"),
                ("sci_ext", "int32"),
                ("transit_id", "string"),
                ("visit_status", "string"),
                ("n_visit_siblings", "int32"),
                ("theta_deg", "float32"),
                ("rho_px", "float32"),
                ("fwhm_px", "float32"),
                ("width_6sigma_px", "float32"),
                ("profile_snr", "float32"),
                ("mrt_snr", "float32"),
                ("persistence", "float32"),
                ("seg_slope", "float32"),
                ("len_full_px", "float32"),
                ("x0_full", "float32"),
                ("y0_full", "float32"),
                ("x1_full", "float32"),
                ("y1_full", "float32"),
            ]
            for nm, dt in cols:
                ef.write(f"# - {{name: {nm}, datatype: {dt}}}\n")
            ef.write("# schema: astropy-2.0\n")
            ef.write(" ".join(nm for nm, _ in cols) + "\n")
            for r, t in final_rows:
                flt = (r.get("filter") or "UNKNOWN").replace(" ", "_")
                inst = (r.get("instrument") or "UNKNOWN").replace(" ", "_")
                tid_str = f"{r['obs_id']}_T{t.get('transit_idx', 1)}"
                ef.write(
                    f"{r['obs_id']} {inst} {r.get('date_obs','UNKNOWN')} "
                    f"{r.get('exptime_s',0.0):.1f} {flt} {t['ext']} {tid_str} {t['visit_status']} "
                    f"{r.get('n_visit_siblings',0)} {t['th']:.2f} {t['rho']:.2f} "
                    f"{t['fwhm']:.2f} {t['w6s']:.2f} {t['psnr']:.2f} {t['snr']:.1f} "
                    f"{t['pers']:.2f} {t.get('sslope',1.0):.2f} {t['lpx']:.1f} "
                    f"{t['x0']:.2f} {t['y0']:.2f} {t['x1']:.2f} {t['y1']:.2f}\n"
                )

    # Export compact per-exposure audit manifest (every attempted exposure, including zero detections!)
    if out_exposures:
        opener = gzip.open if out_exposures.endswith(".gz") else open
        with opener(out_exposures, "wt", encoding="utf-8") as xf:
            xf.write("obs_id\tinstrument\tvisit_id\tdate_obs\texptime_s\tfilter\tn_chips\tstatus\teligible\tineligible_reason\texpflag\tscan_typ\tmtflag\tn_chip_trails\tn_unique_transits\n")
            for r, nc, nt in exp_rows:
                flt = (r.get("filter") or "").replace("\t", " ")
                efl = (r.get("expflag") or "").replace("\t", " ")
                sct = (r.get("scan_typ") or "").replace("\t", " ")
                ir  = (r.get("ineligible_reason") or "").replace("\t", " ")
                xf.write(
                    f"{r['obs_id']}\t{r.get('instrument','')}\t{r.get('visit_id','')}\t"
                    f"{r.get('date_obs','')}\t{float(r.get('exptime_s') or 0.0):.1f}\t{flt}\t"
                    f"{int(r.get('n_chips') or 0)}\t{r.get('status','')}\t"
                    f"{1 if r.get('eligible') else 0}\t{ir}\t{efl}\t{sct}\t"
                    f"{1 if r.get('mtflag') else 0}\t{nc}\t{nt}\n"
                )

    n_final_exps = len({r["obs_id"] for r, _ in final_rows})
    n_final_transits = sum(nt for _, _, nt in exp_rows)
    n_elig_final = sum(1 for r, _, _ in exp_rows if r.get("eligible"))
    print(f"[cross-check] {len(recs)} total | {n_ok} ok | {n_elig_final} eligible science exposures (after {n_slew_exps} unflagged slews)")
    print(f"[cross-check] raw confirmed={n_raw_conf} -> transient_verified={n_transient_verified}, "
          f"single_visit={n_single_visit}, static_artifact={n_static_rejected}, "
          f"grazing_cosmic_ray={n_gcr_rejected}, chord_duplicate={n_chord_rejected}, "
          f"gyro_slew_unflagged={n_slew_rejected} ({n_slew_exps} exps)")
    print(f"[cross-check] Final verified: {len(final_rows)} chip trails, {n_final_transits} unique transits "
          f"across {n_final_exps}/{n_elig_final} eligible exposures ({100.0 * n_final_exps / max(1, n_elig_final):.2f}%)")
    if out_ecsv:
        print(f"[cross-check] Wrote Astropy ECSV 1.0 catalog -> {out_ecsv}")
    if out_exposures:
        print(f"[cross-check] Wrote per-exposure eligibility manifest -> {out_exposures}")


def main():
    ap = argparse.ArgumentParser(description="Same-visit HST satellite trail cross-checker & ECSV exporter")
    ap.add_argument("--in-jsonl", required=True, help="Input batch JSONL from hubble-mrt-gpu --manifest")
    ap.add_argument("--out-jsonl", default="", help="Optional enriched output JSONL")
    ap.add_argument("--out-ecsv", required=True, help="Output Astropy ECSV 1.0 catalog")
    ap.add_argument("--out-exposures", default="", help="Optional compact per-exposure TSV/TSV.GZ audit manifest")
    ap.add_argument("--theta-tol", type=float, default=2.5, help="Angle match tolerance in degrees")
    ap.add_argument("--rho-tol", type=float, default=80.0, help="Rho offset match tolerance in binned px")
    ap.add_argument("--binsize", type=int, default=2, help="Binned grid factor for canonical rho recomputation")
    ap.add_argument("--recompute-rho", action="store_true", help="Recompute canonical rho_px from native endpoints (for legacy v6.0 JSONL)")
    ap.add_argument("--max-seam-offset-px", type=float, default=None,
                    help="Opt-in transverse seam cutoff in native pixels, e.g. 100. Omit for frozen pairing.")
    ap.add_argument("--require-two-chips", action="store_true",
                    help="Exclude records without two chips before forming visit groups.")
    args = ap.parse_args()
    if args.max_seam_offset_px is not None and (not math.isfinite(args.max_seam_offset_px)
                                                or args.max_seam_offset_px < 0):
        ap.error("--max-seam-offset-px must be finite and nonnegative")
    cross_check(args.in_jsonl, args.out_jsonl, args.out_ecsv, args.out_exposures,
                args.theta_tol, args.rho_tol, args.binsize, args.recompute_rho,
                args.max_seam_offset_px, args.require_two_chips)


if __name__ == "__main__":
    main()
