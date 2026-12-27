> [!WARNING]
> **Experimental GPU Research Prototype — Not Officially Certified.**
>
> `hubble-mrt-gpu` is an open-science GPU/CUDA based prototype for detecting satellite trails. This was created to hopefully help others out and serve as a jump off point, and to further learn and improve my knowledge. It has not been endorsed, verified, or anything like that. I welcome anyone to try it out and see if they can get anything helpful from the results. This information is derived from a run that was done from the prototype. Do not use as a source of truth, it has not been endorsed by any domain experts.

# Post-Kruk Hubble Space Telescope Satellite-Trail Survey (2021–2026)

Uniform Pure-CUDA `hubble-mrt-gpu` (`v6` Radix-4 Brady FRT, `binsize=2`) archive scan of **36,331** full-frame public `ACS/WFC` and `WFC3/UVIS` `_flc.fits` exposures taken after the endpoint of Kruk et al. (2023, *Nature Astronomy*, 2002–2021): **`2021-10-03 → 2026-11-25`**.

![Post-Kruk HST Satellite-Trail Survey](../results/postkruk_hst_survey_4k.png)

## 1. Archive Scope & Execution Summary

- **Selection criteria (identical across both cameras):** Public calibrated full-frame `_flc.fits` exposures (`s_xel1 >= 4000`, `s_xel2 >= 2000`, `exptime >= 30 s`, `date_obs >= 2021-10-03`, `release_date <= 2026-11-26`).
- **Processed:** **`36,316 / 36,331` ok (`99.96%`)** — `13,100 / 13,102` `ACS/WFC` + `23,216 / 23,229` `WFC3/UVIS` (`15` upstream S3 `stream_fail` exposures: `2` `jf557*`, `13` `ifx7*`).
- **Data volume & compute:** **`3.65 TB`** streamed directly via HTTP Range requests into host/GPU memory (`0.00 GB` raw FITS written to disk) covering **`6,041.9` observing hours** (`2,080.4 hr` `ACS/WFC` + `3,961.5 hr` `WFC3/UVIS`), completed in **`3.2 hours`** wall-clock on a single NVIDIA T4 (`~18 ms` GPU compute/frame, network-bound at `210–361 MB/s`).

## 2. Headline Catalog Results

| Camera (FOV) | Ok Exposures | Observing Hours | Verified Chip Trails | Unique Transits | Exposures Hit | Deep (`>= 600s`) Hit Rate | 2025 Deep (`>= 600s`) | Median FWHM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ACS/WFC** (`11.3 arcmin²`) | `13,100` | `2,080.4 hr` | **`976`** | **`672`** | `617` (`4.71%`) | `7.69%` (`348 / 4,525`) | `9.24%` (`103 / 1,115`) | `5.4 px` (`0.27"`) |
| **WFC3/UVIS** (`7.3 arcmin²`) | `23,216` | `3,961.5 hr` | **`746`** | **`530`** | `500` (`2.15%`) | `3.74%` (`300 / 8,032`) | `5.03%` (`91 / 1,810`) | `5.7 px` (`0.23"`) |
| **Combined** | **`36,316`** | **`6,041.9 hr`** | **`1,722`** | **`1,202`** | **`1,117` (`3.08%`)** | **`5.16%` (`648 / 12,557`)** | **`6.63%` (`194 / 2,925`)** | **`5.5 px`** |

- **Multi-satellite single exposures:** `7.8%` of affected `ACS/WFC` frames (`48 / 617`) and `5.6%` of affected `WFC3/UVIS` frames (`28 / 500`) contain **2–3 distinct satellites** (e.g., `jfab12faq`, `if7j01z7q`, `iey506jtq`).

## 3. Year-by-Year Evolution & Comparison to Kruk et al. (2023) / ACS ISR 2022-08

Because mean `ACS/WFC` exposure time shortened from `655 s` (`2023`) to `498 s` (`2026`), exposure-time-normalized Poisson probabilities (`P(>=1) = 1 - exp(-lambda * T)`) are reported both at Kruk et al. (2023)'s typical **11-minute (`660 s`) exposure** and at **`1,000 s`**:

| Year | ACS Mean Exp | ACS Unique Sats / 100hr | ACS @ 11 min | ACS @ 1,000s | WFC3 Unique Sats / 100hr | WFC3 @ 11 min | WFC3 @ 1,000s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2021 (Oct–Dec)** | `569 s` | `23.1` | `4.15%` | `6.22%` | `9.6` | `1.75%` | `2.64%` |
| **2022** | `631 s` | `30.3` | `5.40%` | `8.06%` | `10.2` | `1.85%` | `2.79%` |
| **2023** | `655 s` | `27.4` | `4.90%` | `7.33%` | `14.0` | `2.53%` | `3.82%` |
| **2024** | `539 s` | `35.3` | `6.26%` | `9.33%` | `14.6` | `2.65%` | `3.98%` |
| **2025** | `545 s` | `36.9` | **`6.54%`** | **`9.74%`** | `16.7` | **`3.02%`** | **`4.55%`** |
| **2026 (Jan–Nov)** | `498 s` | **`37.0`** | **`6.57%`** | **`9.78%`** | `11.7` | `2.13%` | `3.21%` |

- **Continuity at late 2021:** `WFC3/UVIS` (`1.75%` @ 11 min) matches Kruk et al. (2023)'s `1.7%` baseline directly; `ACS/WFC` (`4.15%` @ 11 min / `6.22%` @ 1,000s) connects smoothly with Kruk et al. (`4.3%` in 2018–2021; `5.9% ± 0.9%` in 2021) and Stark et al. (ACS ISR 2022-08, `~10%` on deep ACS exposures; our observed `>= 1,000s` ACS rate is `9.90%`).
- **Post-Kruk surge:** Normalized chip-trail rates rise **`+67%`** on `ACS/WFC` (`33.0 → 55.0 trails / 100 hr`) and **`+79%`** on `WFC3/UVIS` (`12.8 → 22.9 trails / 100 hr`) from late 2021 to 2025, with `ACS/WFC` unique-transit probability holding at **`6.57%` per 11-min exposure (`9.78%` per 1,000s)** in 2026—reflecting both rapid LEO megaconstellation growth and Hubble's orbital decay below the main `~540–550 km` shell.
- **Purity verification:** Zero-intercept Poisson exposure-duration scaling holds across both cameras (`WFC3/UVIS` `30–120s`: `0.13%` [`1 / 762`] → `>= 1,000s`: `5.49%`; `ACS/WFC` `30–120s`: `0.71%` → `>= 1,000s`: `9.90%`), bounding false-positive contamination to **`< 0.2%`** and establishing these rates as conservative lower bounds.

## 4. Automated Runtime & 4-Stage Post-Scan Catalog Hygiene

- **Runtime non-science guards:** Automatically bypassed `2,682` non-`NORMAL` `EXPFLAG` exposures (`90` ACS + `2,592` WFC3) and `79` WFC3 spatial scans.
- **Post-scan 4-stage verification (`scripts/cross_check_visits.py --rho-tol 160`, `2,064` raw → `1,722` final verified trails):**
  1. **Same-visit static artifacts (`161` rejected: `116` ACS, `45` WFC3):** Persistent diffraction spikes, edge-on galaxies, or detector columns present at matching `(theta, rho)` in sibling exposures of the same 6-character HST visit.
  2. **Sub-diffraction grazing-incidence cosmic rays (`101` rejected: `35` ACS, `66` WFC3):** Visual native-pixel zoom audit of a `FWHM = 1.41 px` histogram spike revealed an exact physical phase transition at Hubble's `~1.8 px` optical diffraction floor: `0 / 93` (`0.0%`) of `FWHM <= 1.50 px` detections crossed both CCD chips (vs `62–65%` for optical trails across all bins above `1.85 px`), `31%` occurred in UV filters, `82%` showed clumpy Landau energy straggling (`scv >= 0.45`), and their rate anticorrelated with the 2024–2025 solar maximum.
  3. **Same-chip overlapping wide-trail chord splits (`52` merged: `27` ACS, `25` WFC3):** Deduplicated overlapping side-lobe chords (`Δθ <= 12°`, `d_perp <= max(35 px, 1.5 * FWHM)`) emitted by bright close-pass ribbons (`FWHM 20–50 px`).
  4. **Unflagged mid-exposure 1-gyro slews (`28` tracks across `3` ACS exposures: `jfcp30i8q`, `jfln02qbq`, `jfln02qdq`):** Caught rare exposures where guide-star lock dropped mid-exposure while the `EXPFLAG` header remained `NORMAL`.

## 5. Catalog Files

- Combined (`1,722` verified trails): [`results/postkruk_hst_all_v6_b2.ecsv`](../results/postkruk_hst_all_v6_b2.ecsv)
- `ACS/WFC` (`976` verified trails): [`results/postkruk_acs_v6_b2.ecsv`](../results/postkruk_acs_v6_b2.ecsv)
- `WFC3/UVIS` (`746` verified trails): [`results/postkruk_wfc3_v6_b2.ecsv`](../results/postkruk_wfc3_v6_b2.ecsv)
