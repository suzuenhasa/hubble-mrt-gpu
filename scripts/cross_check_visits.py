#!/usr/bin/env python3
"""
cross_check_visits.py — Same-Visit Multi-Exposure Cross-Checker & Astropy ECSV 1.0 Exporter
for hubble-mrt-gpu batch JSONL catalogs.

Astrophysical principle (ACS ISR 2022-08 / Kruk et al. 2023 / Nir et al. 2018):
  Hubble observations normally take 2-4 exposures of the same field in one visit
  (identical 6-character IPPPSS visit prefix, e.g. j97006...).
  - A static bright-star diffraction spike, edge-on galaxy, or bad detector column
    appears at the same angle (+-2.5 deg) across multiple sibling exposures in that visit.
  - A real LEO satellite crosses Hubble's FOV in ~0.5 seconds, so it is strictly
    transient: present in 1 exposure and absent at that (theta, rho) in sibling exposures.

Outputs:
  1. Enriched JSONL with visit_status ('transient_verified', 'static_artifact', 'single_visit')
  2. Clean Astropy ECSV 1.0 trail catalog containing verified satellite trails.
"""

import argparse
import collections
import json
import math
import sys


def angle_diff_deg(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def cross_check(in_jsonl, out_jsonl, out_ecsv, theta_tol=2.5, rho_tol=80.0):
    recs = []
    with open(in_jsonl, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))

    # Group successful exposures by HST 6-char visit prefix (obs_id[:6]) + instrument
    by_visit = collections.defaultdict(list)
    for r in recs:
        if r.get("status") == "ok":
            visit = r["obs_id"][:6].lower()
            by_visit[(r.get("instrument", ""), visit)].append(r)

    n_ok = sum(1 for r in recs if r.get("status") == "ok")
    n_raw_conf = 0
    n_static_rejected = 0
    n_transient_verified = 0
    n_single_visit = 0

    final_rows = []
    out_f = open(out_jsonl, "w") if out_jsonl else None

    for r in recs:
        if r.get("status") != "ok":
            if out_f:
                out_f.write(json.dumps(r) + "\n")
            continue

        visit_key = (r.get("instrument", ""), r["obs_id"][:6].lower())
        siblings = [s for s in by_visit[visit_key] if s["obs_id"] != r["obs_id"]]
        n_sib = len(siblings)
        r["visit_id"] = visit_key[1]
        r["n_visit_siblings"] = n_sib

        n_final_exp = 0
        for t in r.get("trails", []):
            if not t.get("conf", 0):
                t["visit_status"] = "rejected_single"
                continue
            n_raw_conf += 1

            if n_sib == 0:
                t["visit_status"] = "single_visit"
                t["final_confirmed"] = 1
                n_single_visit += 1
                n_final_exp += 1
            else:
                # Check if ANY sibling exposure in the same visit has a candidate (confirmed or unconfirmed
                # persistent/high-SNR feature!) at the same angle (+-theta_tol) and similar rho (+-rho_tol,
                # accounting for typical HST dither shifts!) on the same chip!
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
                        # Handle 180-deg rho sign flip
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
                    n_transient_verified += 1
                    n_final_exp += 1

            if t.get("final_confirmed", 0) == 1:
                final_rows.append((r, t))

        r["n_final_confirmed"] = n_final_exp
        if out_f:
            out_f.write(json.dumps(r) + "\n")

    if out_f:
        out_f.close()

    # Export Astropy ECSV 1.0 catalog
    if out_ecsv:
        with open(out_ecsv, "w") as ef:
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
                ef.write(
                    f"{r['obs_id']} {inst} {r.get('date_obs','UNKNOWN')} "
                    f"{r.get('exptime_s',0.0):.1f} {flt} {t['ext']} {t['visit_status']} "
                    f"{r.get('n_visit_siblings',0)} {t['th']:.2f} {t['rho']:.2f} "
                    f"{t['fwhm']:.2f} {t['w6s']:.2f} {t['psnr']:.2f} {t['snr']:.1f} "
                    f"{t['pers']:.2f} {t.get('sslope',1.0):.2f} {t['lpx']:.1f} "
                    f"{t['x0']:.2f} {t['y0']:.2f} {t['x1']:.2f} {t['y1']:.2f}\n"
                )

    n_final_exps = len({r["obs_id"] for r, _ in final_rows})
    print(f"[cross-check] {n_ok} ok exposures | raw confirmed trails={n_raw_conf} -> "
          f"transient_verified={n_transient_verified}, single_visit={n_single_visit}, "
          f"static_artifact_rejected={n_static_rejected}")
    print(f"[cross-check] Final confirmed: {len(final_rows)} trails across {n_final_exps}/{n_ok} "
          f"exposures ({100.0 * n_final_exps / max(1, n_ok):.2f}%)")
    if out_ecsv:
        print(f"[cross-check] Wrote Astropy ECSV 1.0 catalog -> {out_ecsv}")


def main():
    ap = argparse.ArgumentParser(description="Same-visit HST satellite trail cross-checker & ECSV exporter")
    ap.add_argument("--in-jsonl", required=True, help="Input batch JSONL from hubble-mrt-gpu --manifest")
    ap.add_argument("--out-jsonl", default="", help="Optional enriched output JSONL")
    ap.add_argument("--out-ecsv", required=True, help="Output Astropy ECSV 1.0 catalog")
    ap.add_argument("--theta-tol", type=float, default=2.5, help="Angle match tolerance in degrees")
    ap.add_argument("--rho-tol", type=float, default=80.0, help="Rho offset match tolerance in binned px")
    args = ap.parse_args()
    cross_check(args.in_jsonl, args.out_jsonl, args.out_ecsv, args.theta_tol, args.rho_tol)


if __name__ == "__main__":
    main()
