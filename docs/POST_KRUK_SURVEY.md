> [!WARNING]
> **Experimental GPU Research Prototype — Not Officially Certified.**
>
> `hubble-mrt-gpu` is an open-science GPU/CUDA based prototype for detecting satellite trails. This was created to hopefully help others out and serve as a jump off point, and to further learn and improve my knowledge. It has not been endorsed, verified, or anything like that. I welcome anyone to try it out and see if they can get anything helpful from the results. This information is derived from a run that was done from the prototype. Do not use as a source of truth, it has not been endorsed by any domain experts.

# Post-Kruk Hubble Space Telescope Satellite-Trail Survey (2021–2026)

Uniform Pure-CUDA `hubble-mrt-gpu` (**frozen `v6.2.1`** Radix-4 Brady FRT + adaptive 1,024-sample verification, `binsize=2`) archive scan of **36,331** full-frame public `ACS/WFC` and `WFC3/UVIS` `_flc.fits` exposures taken after the endpoint of Kruk et al. (2023, *Nature Astronomy*, 2002–2021): **`2021-10-03 → 2026-11-25`**. Both the **frozen `v6.2.1` rescan** and the **historical `v6.0` baseline catalogs** are preserved side by side in `results/` for paired reproducibility.

![Post-Kruk HST Satellite-Trail Survey](../results/postkruk_hst_survey_4k.png)

## 1. Archive Scope, Eligibility & Reproducible Denominators (`v6.2.1`)

- **Selection criteria (identical across both cameras):** Public calibrated full-frame `_flc.fits` exposures (`s_xel1 >= 4000`, `s_xel2 >= 2000`, `exptime >= 30 s`, `date_obs >= 2021-10-03`, `release_date <= 2026-11-26`).
- **Processing vs. Science Eligibility (tracked separately):**
  - **Processed `status == "ok"`:** **`36,329 / 36,331` (`99.994%`)** — `13,100 / 13,102` `ACS/WFC` (`2,080.4 hr`) + **`23,229 / 23,229` (`100.00%`)** `WFC3/UVIS` (`3,962.8 hr`); only `2` upstream S3 `stream_fail` exposures (`jf557fvqq`, `jf557fvsq`).
  - **Eligible Science Exposures:** **`33,074`** (`12,969` `ACS/WFC`, `2,062.6 hr` + `20,105` `WFC3/UVIS`, `3,483.8 hr`; **`5,546.4` eligible hours**). Exposures vetoed by runtime guiding/scan/moving-target gates (`EXPFLAG != NORMAL`: `90` ACS + `2,605` WFC3; `SCAN_TYP` spatial scans: `79` WFC3; `MTFLAG = T` moving targets: `37` ACS + `551` WFC3; plus `5` unflagged mid-exposure 1-gyro slews) are excluded from the eligible science denominator because they cannot yield a confirmed trail.
  - **Native `v6.2.1` coordinate geometry (zero post-hoc repair):** Across all **`1,995`** verified chip trails produced without `--recompute-rho`, maximum native midpoint residual against the canonical STScI Radon line is **`0.1407 px`**, maximum native endpoint residual is **`0.2208 px`**, and **`0 / 1,995`** rows exceed `1.0 px` (eliminating all `64` historical `v6.0` endpoint-tilt residuals).
  - **Published per-exposure manifests:** Every attempted exposure — including zero-detection frames, `visit_id`, `exptime_s`, `filter`, `n_chips`, `status`, `eligible`, and `ineligible_reason` — is published in [`results/postkruk_hst_all_v621_exposures.tsv.gz`](../results/postkruk_hst_all_v621_exposures.tsv.gz) (alongside the historical `v6.0` manifest [`results/postkruk_hst_all_exposures.tsv.gz`](../results/postkruk_hst_all_exposures.tsv.gz)).
- **Data volume & compute:** **`3.66 TB`** streamed directly via HTTP Range requests into host/GPU memory (`0.00 GB` raw FITS written to disk) on a single NVIDIA T4 (`~45–52 ms` dual-chip GPU compute/exposure, network-bound at `210–367 MB/s`).

## 2. Headline Catalog Results (`v6.2.1`, Eligible Science Denominator, `--rho-tol 160`)

Unique satellite crossings are assigned per exposure (`transit_id` column in ECSV) by greedy closest-angle pairing across opposite chips within `Δθ <= 5°` **and** a facing-chip-edge proximity check (`<= 100` native px from the inter-chip gap).

| Camera (FOV) | Eligible Exposures (All `ok`) | Eligible Hours | Verified Chip Trails (`v6.0`) | Unique Crossings (`v6.0`) | Eligible Exposures Hit (All `ok` Frac) | Deep (`>= 600s`) Eligible Hit Rate | 2025 Deep (`>= 600s`) | Median FWHM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ACS/WFC** (`11.3 arcmin²`) | `12,969` (`13,100`) | `2,062.6 hr` | **`1,147`** (`976`) | **`803`** (`674`) | `720` (`5.55%` / `5.50%`) | **`9.09%`** (`409 / 4,497`) | **`10.23%`** (`114 / 1,114`) | `5.5 px` (`0.27"`) |
| **WFC3/UVIS** (`7.3 arcmin²`) | `20,105` (`23,229`) | `3,483.8 hr` | **`848`** (`748`) | **`608`** (`533`) | `574` (`2.86%` / `2.47%`) | **`4.79%`** (`343 / 7,164`) | **`6.54%`** (`103 / 1,575`) | `5.7 px` (`0.23"`) |
| **Combined** | **`33,074` (`36,329`)** | **`5,546.4 hr`** | **`1,995`** (`1,724`) | **`1,411`** (`1,207`) | **`1,294` (`3.91%` / `3.56%`)** | **`6.45%`** (`752 / 11,661`) | **`8.07%`** (`217 / 2,689`) | **`5.6 px`** |

- **Multi-satellite single exposures:** **`10.0%`** of affected `ACS/WFC` frames (`72 / 720`) and **`5.9%`** of affected `WFC3/UVIS` frames (`34 / 574`) contain **2–4 distinct satellite crossings**. Three visually verified `ACS/WFC` exposures capture **four separate satellite crossings in a single frame**: **`jf7k03oyq`** (`2024-12-17`, `M81`, `2,551 s`, 5 chip trails), **`jf7k55sxq`** (`2025-11-09`, `M81`, `2,551 s`, 6 chip trails), and **`jfhe01l9q`** (`2026-02-24`, `DELVE1-NORTH`, `1,121 s`, 5 chip trails).

## 3. Paired `v6.0` vs. `v6.2.1` Comparison & Visual Audit Transparency

Matching every verified chip trail across identical exposures and identical `--rho-tol 160` cross-checking isolates exactly what `v6.2.1`'s adaptive 1,024-sample verifier, top-2 parallel peak extraction, and `sigma >= 0.25 px` floor changed:

- **Shared detections:** **`1,688`** chip trails (`1,185` unique transits; `45.6%` dual-chip; median `profile_snr = 45.9`, median `FWHM = 5.43 px`).
- **Dropped from `v6.0` (`36` trails):** Reclassified cleanly by improved `v6.2.1` checks — `7` WFC3 tracks caught inside a newly detected unflagged slew (`if7j01z7q`), `11` matched as same-visit static artifacts once native `rho_px` was fixed, and `18` borderline single-chip tracks below confirmation under dominant-axis sampling.
- **Newly recovered by `v6.2.1` (`307` chip trails / `226` unique transits):**
  - **`96.1%` (`295 / 307`)** are `transient_verified` against sibling exposures in the same visit; **`19.5%` (`44 / 226`)** independently crossed **both** CCD chips; median `profile_snr = 13.5` (vs `45.9` in shared) and median `FWHM = 6.58 px` (fainter and wider defocused trails, including faint UV `F336W`/`F300X` dual-chip tracks such as `ietx4ka6q` and `if1za1otq`).
  - Across science exposures `>= 300 s`, newly recovered transits occur at a flat physical rate per exposure hour (`3.6–4.6 / 100 hr`, rising linearly from `0.42%` → `1.10%` → `1.66%` per exposure across `300–600 s`, `600–1200 s`, and `> 1200 s`).
  - **Visual audit of residual short-exposure edge cases (transparent caveat):** Short `30–120 s` hit rates rose modestly from `v6.0` to `v6.2.1` (`ACS`: `7/971` → `13/970 = 1.34%`, 95% Clopper-Pearson UB `2.12%`; `WFC3`: `1/649` → `4/649 = 0.62%`, 95% UB `1.41%`). Direct visual inspection of 12 `v6.2.1` frames confirmed `3/3` four-transit frames (`jf7k03oyq`, `jf7k55sxq`, `jfhe01l9q`), `3/3` newly recovered dual-chip faint tracks (`ietx4ka6q`, `ieom42t3q`, `if1za1otq`), and `2/3` single-chip faint tracks (`jf569pb2q`, `jfab30a7q`) as unmistakable real trails, while flagging the exact residual false-positive modes in the `<= 100 s` tail: unflagged 1-gyro stellar drifts with `< 4` confirmed tracks (`jfh703vnq`, `jfhl0bimq` `50 s`), rare corner diffraction spikes (`jew8c8cdq`), and a single-visit globular-cluster alignment (`iem403isq`, `OMEGACEN`, `60 s`, `pSNR = 6.8`). These are left untouched to preserve the frozen `v6.2.1-bench` detector configuration.

## 4. Year-by-Year Evolution & Exact Kruk et al. (2023) Comparison (`v6.2.1`)

Matched to Kruk et al. (2023)'s **broadband optical/NIR (`>= 400 nm`, `W`/`LP`/`X`)**, **11.2-minute (`672 s`)**, and **ACS-equivalent FOV** (linear cross-section scale `202" / 162" = 1.247` for `WFC3/UVIS`) criteria with **visit-clustered standard errors**:

| Year | ACS All-Filter Eligible (`/100h`) | ACS Broad `>=400nm` (`/100h`) | ACS Broad `11.2 min` (`v6.0`) | WFC3 All-Filter Eligible (`/100h`) | WFC3 Broad `>=400nm` (`/100h`) | WFC3 Broad `11.2 min` (ACS-eq FOV) |
|---|---:|---:|---:|---:|---:|---:|
| **2021 (Oct–Dec)** | `30.1` (`61` cr / `203h`) | `30.3 ± 4.4` | **`5.65% ± 0.83%`** (`4.35%`) | `13.1` (`23` cr / `176h`) | `18.0 ± 5.7` | **`4.20% ± 1.32%`** |
| **2022** | `37.6` (`155` cr / `413h`) | `37.7 ± 3.9` | `7.05% ± 0.74%` (`5.77%`) | `13.0` (`101` cr / `774h`) | `20.9 ± 2.7` | `4.86% ± 0.64%` |
| **2023** | `33.9` (`128` cr / `377h`) | `34.2 ± 3.2` | `6.38% ± 0.60%` (`5.23%`) | `18.7` (`148` cr / `790h`) | `30.7 ± 3.5` | `7.14% ± 0.82%` |
| **2024** | `42.3` (`106` cr / `250h`) | `41.6 ± 4.6` | `7.76% ± 0.86%` (`6.62%`) | `19.1` (`102` cr / `535h`) | `35.2 ± 3.8` | `8.19% ± 0.89%` |
| **2025** | `43.0` (`222` cr / `517h`) | `47.5 ± 3.5` | `8.87% ± 0.65%` (`7.70%`) | `22.2` (`168` cr / `758h`) | `45.4 ± 4.4` | **`10.56% ± 1.02%`** |
| **2026 (Jan–Nov)** | `43.2` (`131` cr / `303h`) | **`49.5 ± 4.9`** | **`9.25% ± 0.91%`** (`8.13%`) | `14.6` (`66` cr / `452h`) | `27.8 ± 4.0` | `6.46% ± 0.93%` |

- **Monotonic broadband growth (`+64%` over late 2021 in `v6.2.1` ACS/WFC):** Restricting to matched broadband `>= 400 nm` (removing the `17.5%` narrowband ramp-filter shift in 2026 ACS), `ACS/WFC` climbs from **`5.65% ± 0.83%`** in late 2021 (tracking Kruk et al.'s `4.3%` 2018–2021 mean and `5.9%` 2021 endpoint) to **`9.25% ± 0.91%` per 11.2 min (`49.5 ± 4.9 / 100 hr`)** in 2026, while `WFC3/UVIS` climbs from **`4.20% ± 1.32%`** in late 2021 to **`10.56% ± 1.02%`** in 2025.
- **2026 WFC3/UVIS proprietary-period dip (`45.4 → 27.8 / 100 hr`):** Public H2 2026 (`Jul–Nov 2026`) WFC3 broadband observing time drops **4×** due to Cycle 33 GO 6–12 month proprietary locks (leaving mostly shorter SNAP/calibration frames), UV (`< 400 nm`) exposures rose to `55.9%` of eligible WFC3 hours, and the `48` remaining broadband crossings sit `~2.9σ` below 2025.

## 5. Unclamped Grazing Cosmic-Ray Bimodality & 4-Stage Catalog Hygiene

Lowering the Gaussian profile fitter floor in `v6.1+` from `sigma >= 0.60 px` (`FWHM >= 1.413 px`) to **`sigma >= 0.25 px` (`FWHM >= 0.59 px`)** directly tested whether the narrow-trail spike seen in `v6.0` was a fitting-clamp artifact or genuine physics. In the clean `v6.2.1` archive (`2,708` raw confirmed → `1,995` final verified trails after `--rho-tol 160` cross-checking):

1. **Same-visit static artifacts (`458` rejected: `316` ACS, `142` WFC3):** Persistent diffraction spikes, edge-on galaxies, or detector columns present at matching `(theta, rho)` in eligible sibling exposures of the same 6-character HST visit.
2. **Unclamped sub-diffraction grazing cosmic rays (`118` rejected: `43` ACS, `75` WFC3; published in [`results/postkruk_hst_all_v621_gcr.tsv`](../results/postkruk_hst_all_v621_gcr.tsv)):** With the fitting clamp removed, grazing cosmic rays resolve into a smooth, physical bell curve peaking at **`1.08 px` FWHM** (`min = 0.59 px`, `IQR = 0.93–1.28 px`), separated by a deep valley at `1.40–1.85 px` from the optical satellite population (`>= 2.2 px`). Independent dual-chip geometry confirms this physical boundary directly across all transient-verified tracks:
   - **`FWHM < 1.00 px` (`N = 42`):** **`0 / 42` (`0.0%`)** cross both CCD chips.
   - **`FWHM 1.00–1.40 px` (`N = 61`):** **`0 / 61` (`0.0%`)** cross both CCD chips.
   - **`FWHM 1.40–1.85 px` (`N = 14`):** `1 / 14` (`7.1%`) crosses both chips (the HST 2.4 m optical diffraction wall).
   - **`FWHM 1.85–2.50 px` (`N = 59`):** jumps 7× to **`29 / 59` (`49.2%`)** dual-chip.
   - **`FWHM 2.50–5.00 px` (`N = 836`):** **`540 / 836` (`64.6%`)** dual-chip (`55.2%` for `>= 5 px`).
3. **Same-chip overlapping wide-trail chord splits (`71` merged: `34` ACS, `37` WFC3):** Deduplicated overlapping side-lobe chords emitted by bright close-pass ribbons (`FWHM 20–50 px`).
4. **Unflagged mid-exposure 1-gyro slews (`66` tracks across `5` exposures: `jfcp30i8q`, `jfcp05goq`, `jfln02qbq`, `jfln02qdq`, `if7j01z7q`):** Flagged and marked `eligible = 0` in the exposure manifest.

## 6. Catalog & Exposure Manifest Files (Both `v6.2.1` and Historical `v6.0` Preserved)

- **Frozen `v6.2.1` Archive Rescan (native canonical geometry, `0` endpoint residuals `> 0.22 px`):**
  - Combined trail catalog (`1,995` trails, `1,411` unique transits): [`results/postkruk_hst_all_v621_b2.ecsv`](../results/postkruk_hst_all_v621_b2.ecsv)
  - `ACS/WFC` (`1,147` trails, `803` transits) & `WFC3/UVIS` (`848` trails, `608` transits): [`results/postkruk_acs_v621_b2.ecsv`](../results/postkruk_acs_v621_b2.ecsv), [`results/postkruk_wfc3_v621_b2.ecsv`](../results/postkruk_wfc3_v621_b2.ecsv)
  - Unclamped grazing cosmic-ray catalog (`118` sub-diffraction tracks): [`results/postkruk_hst_all_v621_gcr.tsv`](../results/postkruk_hst_all_v621_gcr.tsv)
  - Per-exposure eligibility manifests (`36,331` attempted exposures): [`results/postkruk_hst_all_v621_exposures.tsv.gz`](../results/postkruk_hst_all_v621_exposures.tsv.gz), [`results/postkruk_acs_v621_exposures.tsv.gz`](../results/postkruk_acs_v621_exposures.tsv.gz), [`results/postkruk_wfc3_v621_exposures.tsv.gz`](../results/postkruk_wfc3_v621_exposures.tsv.gz)
- **Historical `v6.0` Archive Scan (preserved for paired comparison):**
  - Trail catalogs (`1,724` trails, `1,207` transits): [`results/postkruk_hst_all_v6_b2.ecsv`](../results/postkruk_hst_all_v6_b2.ecsv), [`results/postkruk_acs_v6_b2.ecsv`](../results/postkruk_acs_v6_b2.ecsv), [`results/postkruk_wfc3_v6_b2.ecsv`](../results/postkruk_wfc3_v6_b2.ecsv)
  - Per-exposure eligibility manifests: [`results/postkruk_hst_all_exposures.tsv.gz`](../results/postkruk_hst_all_exposures.tsv.gz), [`results/postkruk_acs_exposures.tsv.gz`](../results/postkruk_acs_exposures.tsv.gz), [`results/postkruk_wfc3_exposures.tsv.gz`](../results/postkruk_wfc3_exposures.tsv.gz)
