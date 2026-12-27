> [!WARNING]
> **Experimental GPU Research Prototype — Not Officially Certified.**
>
> `hubble-mrt-gpu` is an open-science GPU/CUDA based prototype for detecting satellite trails. This was created to hopefully help others out and serve as a jump off point, and to further learn and improve my knowledge. It has not been endorsed, verified, or anything like that. I welcome anyone to try it out and see if they can get anything helpful from the results. This information is derived from a run that was done from the prototype. Do not use as a source of truth, it has not been endorsed by any domain experts.

# Post-Kruk Hubble Space Telescope Satellite-Trail Survey (2021–2026)

Uniform Pure-CUDA `hubble-mrt-gpu` (`v6` Radix-4 Brady FRT, `binsize=2`) archive scan of **36,331** full-frame public `ACS/WFC` and `WFC3/UVIS` `_flc.fits` exposures taken after the endpoint of Kruk et al. (2023, *Nature Astronomy*, 2002–2021): **`2021-10-03 → 2026-11-25`**.

![Post-Kruk HST Satellite-Trail Survey](../results/postkruk_hst_survey_4k.png)

## 1. Archive Scope, Eligibility & Reproducible Denominators

- **Selection criteria (identical across both cameras):** Public calibrated full-frame `_flc.fits` exposures (`s_xel1 >= 4000`, `s_xel2 >= 2000`, `exptime >= 30 s`, `date_obs >= 2021-10-03`, `release_date <= 2026-11-26`).
- **Processing vs. Science Eligibility (tracked separately):**
  - **Processed `status == "ok"`:** **`36,316 / 36,331` (`99.96%`)** — `13,100 / 13,102` `ACS/WFC` (`2,080.4 hr`) + `23,216 / 23,229` `WFC3/UVIS` (`3,961.5 hr`); `15` upstream S3 `stream_fail` exposures (`2` `jf557*`, `13` `ifx7*`).
  - **Eligible Science Exposures:** **`33,076`** (`12,970` `ACS/WFC`, `2,062.7 hr` + `20,106` `WFC3/UVIS`, `3,484.0 hr`; **`5,546.7` eligible hours**). Exposures vetoed by runtime guiding/scan/moving-target gates (`EXPFLAG != NORMAL`: `90` ACS + `2,592` WFC3; `SCAN_TYP` spatial scans: `79` WFC3; `MTFLAG = T` moving targets; plus `3` unflagged mid-exposure 1-gyro slews) are excluded from the eligible science denominator because they cannot yield a confirmed trail.
  - **Published per-exposure manifests:** Every attempted exposure — including zero-detection frames, `visit_id`, `exptime_s`, `filter`, `n_chips`, `status`, `eligible`, and `ineligible_reason` — is published in [`results/postkruk_hst_all_exposures.tsv.gz`](../results/postkruk_hst_all_exposures.tsv.gz) so all rates and denominators can be independently recomputed without re-downloading FITS files.
- **Data volume & compute:** **`3.65 TB`** streamed directly via HTTP Range requests into host/GPU memory (`0.00 GB` raw FITS written to disk), completed in **`3.2 hours`** wall-clock on a single NVIDIA T4 (`~18 ms` GPU compute/frame, network-bound at `210–361 MB/s`).

## 2. Headline Catalog Results (Eligible Science Denominator)

Unique satellite crossings are assigned per exposure (`transit_id` column in ECSV) by greedy closest-angle pairing across opposite chips within `Δθ <= 5°` **and** a facing-chip-edge proximity check (`<= 100` native px from the inter-chip gap, separating genuine parallel pairs such as `jfge08vcq` from single gap-crossing tracks).

| Camera (FOV) | Eligible Exposures (All `ok`) | Eligible Hours | Verified Chip Trails | Unique Crossings | Eligible Exposures Hit (All `ok` Frac) | Deep (`>= 600s`) Eligible Hit Rate | 2025 Deep (`>= 600s`) | Median FWHM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ACS/WFC** (`11.3 arcmin²`) | `12,970` (`13,100`) | `2,062.7 hr` | **`976`** | **`674`** | `617` (`4.76%` / `4.71%`) | `7.74%` (`348 / 4,497`) | `9.25%` (`103 / 1,114`) | `5.4 px` (`0.27"`) |
| **WFC3/UVIS** (`7.3 arcmin²`) | `20,106` (`23,216`) | `3,484.0 hr` | **`748`** | **`533`** | `502` (`2.50%` / `2.16%`) | `4.21%` (`302 / 7,165`) | `5.84%` (`92 / 1,575`) | `5.7 px` (`0.23"`) |
| **Combined** | **`33,076` (`36,316`)** | **`5,546.7 hr`** | **`1,724`** | **`1,207`** | **`1,119` (`3.38%` / `3.08%`)** | **`5.57%` (`650 / 11,662`)** | **`7.25%` (`195 / 2,689`)** | **`5.5 px`** |

- **Multi-satellite single exposures:** `8.1%` of affected `ACS/WFC` frames (`50 / 617`) and `5.8%` of affected `WFC3/UVIS` frames (`29 / 502`) contain **2–4 distinct satellite crossings**. In particular, **`jf7k03oyq`** (`2024-12-17`, ACS/WFC `F814W`, `2,551 s`, `M81`) captures **four separate satellites** across five chip-level tracks (`153.6°`, `56.2°`, `10.7°` crossing the chip gap within `14 px`, and `95.9°`, all `pSNR = 8.6–116.4`, `transient_verified`). `jfge08vcq` (`2026-01-08`, ACS `F606W`) captures two crisp parallel trails (`0.25°` apart, separated across the chip) consistent with a constellation pair.

## 3. Year-by-Year Evolution & Exact Kruk et al. (2023) Comparison

Kruk et al. (2023) report normalized satellite-crossing fractions for **broadband optical/NIR filters (`>= 400 nm`, `W`/`LP`/`X`)**, scaled to an **11.2-minute (`672 s`) exposure** and an **ACS-equivalent FOV** (linear cross-section scale `202" / 162" = 1.247` for `WFC3/UVIS`). Below we report both the **all-filter eligible rate** and the **Kruk-matched broadband `>= 400 nm` eligible rate** with **visit-clustered standard errors** (accounting for within-visit correlation across HST orbits):

| Year | ACS All-Filter Eligible (`/100h`) | ACS Broad `>=400nm` (`/100h`) | ACS Broad `11.2 min` | WFC3 All-Filter Eligible (`/100h`) | WFC3 Broad `>=400nm` (`/100h`) | WFC3 Broad `11.2 min` (ACS-eq FOV) |
|---|---:|---:|---:|---:|---:|---:|
| **2021 (Oct–Dec)** | `23.2` (`47` cr / `203h`) | `23.3 ± 3.5` | **`4.35% ± 0.66%`** | `10.2` (`18` cr / `176h`) | `18.0 ± 5.7` | **`4.20% ± 1.32%`** |
| **2022** | `30.5` (`126` cr / `413h`) | `30.9 ± 3.4` | `5.77% ± 0.64%` | `11.2` (`87` cr / `774h`) | `18.8 ± 2.5` | `4.39% ± 0.58%` |
| **2023** | `27.8` (`105` cr / `377h`) | `28.0 ± 2.8` | `5.23% ± 0.52%` | `16.2` (`128` cr / `790h`) | `28.4 ± 3.5` | `6.61% ± 0.80%` |
| **2024** | `35.9` (`90` cr / `250h`) | `35.5 ± 4.2` | `6.62% ± 0.78%` | `17.0` (`91` cr / `535h`) | `32.7 ± 3.7` | `7.61% ± 0.87%` |
| **2025** | `37.0` (`191` cr / `517h`) | `41.2 ± 3.2` | `7.70% ± 0.60%` | `19.4` (`147` cr / `758h`) | `41.1 ± 4.3` | **`9.56% ± 1.00%`** |
| **2026 (Jan–Nov)** | `37.9` (`115` cr / `303h`) | **`43.5 ± 4.6`** | **`8.13% ± 0.85%`** | `13.7` (`62` cr / `452h`) | `27.2 ± 4.1` | `6.32% ± 0.95%` |

- **Exact anchor at late 2021:** In Kruk-matched broadband `>= 400 nm`, both cameras land directly on Kruk et al. (2023)'s `4.3%` (2018–2021) baseline — **`4.35% ± 0.66%`** (`ACS/WFC`) and **`4.20% ± 1.32%`** (`WFC3/UVIS`, ACS-eq FOV) — despite the small Q4 2021 opening window (`47` and `10` broadband crossings).
- **Sustained post-Kruk growth (`+87%` in matched broadband ACS/WFC):** All-filter ACS appeared nearly flat from 2025→2026 (`37.0 → 37.9 / 100 hr`) only because narrowband ramp filters (`FR853N`, `FR423N`, `FR388N`, `F658N`) jumped from `< 1%` to **`17.5%`** of ACS observing time in 2026. Restricting to matched broadband `>= 400 nm`, ACS climbs monotonically to **`8.13% ± 0.85%` per 11.2 min (`43.5 ± 4.6 / 100 hr`)** in 2026 (`+87%` over late 2021; `+41%` over full-year 2022).
- **Diagnosis of the 2026 WFC3/UVIS dip (`41.1 → 27.2 / 100 hr`):** Three compounding archive effects explain this drop:
  1. **MAST proprietary period:** Public H2 2026 (`Jul–Nov 2026`) WFC3 broadband observing time drops **4×** (`26.8 hr` total across 5 months vs `105.2 hr` in `Jul–Nov 2025` and `146.2 hr` in `Jan–Jun 2026`), because Cycle 33 GO WFC3 deep programs remain under 6–12 month proprietary lock. The remaining public late-2026 WFC3 pool is heavily skewed toward shorter SNAP/calibration frames (`median exptime = 425 s` vs `545 s` in 2024; only `97` exposures `>= 1,000 s` vs `292` in 2025).
  2. **UV filter fraction:** UV (`< 400 nm`) exposures rose to `55.9%` of eligible WFC3 hours in 2026 (where sunlit satellites are ~5–10× fainter: `4.4 / 100 hr` vs `27.2 / 100 hr` in broadband).
  3. **Small-N variance:** With `47` broadband crossings across `173.1 hr`, the 2026 WFC3 broadband rate (`27.2 ± 4.1 / 100 hr`) is `~2.3σ` below 2025 (`41.1 ± 4.3 / 100 hr`).
- **Purity & exposure-duration scaling:** Across eligible exposures, hit fraction scales closely with duration (`WFC3/UVIS` `30–120 s`: `1 / 649` = `0.154%`, exact one-sided 95% Clopper-Pearson binomial upper bound **`0.729%`** on the per-exposure false-hit rate; `ACS/WFC` `30–120 s`: `7 / 971` = `0.721%`, 95% UB `1.350%`). Because exposure-duration scaling alone cannot separate time-proportional false positives from real crossings, false-positive rate per eligible chip and catalog precision are independently measured via our real-Hubble synthetic injection-and-recovery benchmark (`results/injection_recovery_benchmark.json`).

## 4. Automated Runtime & 4-Stage Post-Scan Catalog Hygiene

- **Runtime non-science gates:** Automatically flagged and excluded `2,682` non-`NORMAL` `EXPFLAG` exposures (`90` ACS + `2,592` WFC3, primarily `TDF-DOWN AT EXPSTART`), `79` WFC3 spatial scans, and moving-target (`MTFLAG = T`) frames.
- **Post-scan 4-stage verification (`scripts/cross_check_visits.py --rho-tol 160 --recompute-rho`, `2,064` raw → `1,724` final verified trails):**
  1. **Same-visit static artifacts (`159` rejected: `116` ACS, `43` WFC3):** Persistent diffraction spikes, edge-on galaxies, or detector columns present at matching `(theta, rho)` in eligible sibling exposures of the same 6-character HST visit. (Canonical `rho_px` recomputed from refined native endpoints gives `0 / 1,724` coordinate discrepancies > `0.01` native px.)
  2. **Sub-diffraction grazing-incidence cosmic rays (`101` rejected: `35` ACS, `66` WFC3):** In the `v6.0` scan, the LM Gaussian profile fitter clamped `sigma >= 0.60 px` (`FWHM >= 1.413 px`), causing `92 / 101` rejected narrow cosmic rays (and `0 / 1,724` confirmed satellite trails) to pile up at the `1.413 px` lower boundary. Independent physical evidence confirms these are grazing silicon cosmic rays rather than optical trails: `0 / 93` (`0.0%`) of `FWHM <= 1.50 px` detections crossed both CCD chips (vs `62–65%` for optical trails above `1.85 px`), `31%` occurred in UV filters, `82%` showed clumpy Landau energy straggling (`scv >= 0.45`), and native-pixel visual zooms confirmed sharp 1-pixel segmented tracks. The `v6.1` codebase lowers the fitter floor to `sigma >= 0.25 px` (`FWHM >= 0.59 px`) for future archive rescans so sub-diffraction widths are measured directly without lower-bound pile-up.
  3. **Same-chip overlapping wide-trail chord splits (`52` merged: `27` ACS, `25` WFC3):** Deduplicated overlapping side-lobe chords (`Δθ <= 12°`, `d_perp <= max(35 px, 1.5 * FWHM)`) emitted by bright close-pass ribbons (`FWHM 20–50 px`).
  4. **Unflagged mid-exposure 1-gyro slews (`28` tracks across `3` ACS exposures: `jfcp30i8q`, `jfln02qbq`, `jfln02qdq`):** Caught rare exposures where guide-star lock dropped mid-exposure while `EXPFLAG` remained `NORMAL` (these `3` exposures are also marked `eligible = 0` in the published exposure manifest).
- **Version & Caveat Transparency (`v6.0` Archive Scan vs. `v6.1` Codebase):** The `36,331`-exposure archive scan above was executed with `v6.0` (`binsize=2`) and post-processed with canonical `rho_px` repair and eligible-denominator auditing (`0` `rho_px` discrepancies). The `v6.1` codebase fixes a shared-memory synchronization hazard in `gpu_trail_segments_kernel` (now verified `0` hazards under `compute-sanitizer --tool racecheck`), removes the 10-candidate output cap prior to finalization, emits top-2 spatially separated peaks per Brady slope row for parallel pairs, and lowers the Gaussian `sigma` floor to `0.25 px`. A uniform `v6.1` Colab T4 rescan (~3 hr) is planned to eliminate any residual `v6.0` cap/floor/race caveats from the archival catalog.

## 5. Catalog & Exposure Manifest Files

- Combined trail catalog (`1,724` trails, `1,207` unique transits): [`results/postkruk_hst_all_v6_b2.ecsv`](../results/postkruk_hst_all_v6_b2.ecsv)
- `ACS/WFC` trail catalog (`976` trails, `674` unique transits): [`results/postkruk_acs_v6_b2.ecsv`](../results/postkruk_acs_v6_b2.ecsv)
- `WFC3/UVIS` trail catalog (`748` trails, `533` unique transits): [`results/postkruk_wfc3_v6_b2.ecsv`](../results/postkruk_wfc3_v6_b2.ecsv)
- Per-exposure eligibility manifests (`36,331` attempted exposures, incl. zero-hit frames): [`results/postkruk_hst_all_exposures.tsv.gz`](../results/postkruk_hst_all_exposures.tsv.gz), [`results/postkruk_acs_exposures.tsv.gz`](../results/postkruk_acs_exposures.tsv.gz), [`results/postkruk_wfc3_exposures.tsv.gz`](../results/postkruk_wfc3_exposures.tsv.gz)
