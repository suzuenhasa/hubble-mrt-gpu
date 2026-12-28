> [!WARNING]
> **Experimental GPU Research Prototype — Not Officially Certified.**
>
> `hubble-mrt-gpu` is an open-science GPU/CUDA based prototype for detecting satellite trails. This was created to hopefully help others out and serve as a jump off point, and to further learn and improve my knowledge. It has not been endorsed, verified, or anything like that. I welcome anyone to try it out and see if they can get anything helpful from the results. This information is derived from a run that was done from the prototype. Do not use as a source of truth, it has not been endorsed by any domain experts.

# Post-Kruk Hubble Space Telescope Satellite-Trail Survey (2021–2026)

Uniform Pure-CUDA `hubble-mrt-gpu` (**frozen `v6.2.1`** Radix-4 Brady FRT + adaptive 1,024-sample verification, `binsize=2`) archive scan of **36,331** public `ACS/WFC` and `WFC3/UVIS` `_flc.fits` exposures taken after the endpoint of Kruk et al. (2023, *Nature Astronomy*, 2002–2021): **`2021-10-03 → 2026-11-25`**. The primary `v6.2.1` reduction below applies the opt-in transverse seam screen (`--max-seam-offset-px 100`) and two-chip full-frame screen (`--require-two-chips`) on the full raw `v6.2.1` batch JSONL; both the `v6.2.1` reduction (including the complete Stage-1 pre-veto candidate table) and the historical `v6.0` baseline catalogs are preserved in `results/`.

![Post-Kruk HST Satellite-Trail Survey](../results/postkruk_hst_survey_4k.png)

## 1. Archive Scope, Two-Chip Full-Frame Eligibility & Native Geometry (`v6.2.1`)

- **Archive selection:** Public calibrated `_flc.fits` exposures (`s_xel1 >= 4000`, `s_xel2 >= 2000`, `exptime >= 30 s`, `date_obs >= 2021-10-03`, `release_date <= 2026-11-26`).
- **Processing vs. Two-Chip Full-Frame Science Eligibility:**
  - **Processed `status == "ok"`:** **`36,329 / 36,331` (`99.994%`)** — `13,100 / 13,102` `ACS/WFC` + **`23,229 / 23,229` (`100.00%`)** `WFC3/UVIS`; the `2` failures (`jf557fvqq`, `jf557fvsq`) return HTTP `404` on S3 range requests.
  - **Half-frame subarray exclusion (`--require-two-chips`):** Auditing the `241` eligible single-chip WFC3 exposures showed **`241 / 241`** have FITS primary headers `SUBARRAY = T`, `APERTURE = UVIS2-2K4-SUB`, `FILTER = F438W` (admitted by the `4000 × 2000` size cut; contributing `13.65 hr`, `5` hits, `5` crossings). Requiring `n_chips == 2` before visit grouping cleanly excludes all `241` subarrays (`ineligible_reason = requires_two_chips`). Note: future archive manifests should also record `SUBARRAY` and `APERTURE` directly from FITS headers.
  - **Eligible Two-Chip Science Exposures:** **`32,833`** (`12,969` `ACS/WFC`, `2,062.6 hr` + `19,864` `WFC3/UVIS`, `3,470.1 hr`; **`5,532.8` eligible hours**), excluding `EXPFLAG != NORMAL`, `SCAN_TYP` spatial scans, `MTFLAG = T` moving targets, the `241` single-chip subarrays, and `5` unflagged mid-exposure 1-gyro slews.
  - **Native `v6.2.1` internal line-consistency diagnostic (zero post-hoc `--recompute-rho`):** Across all `1,990` retained chip candidates, maximum native midpoint residual is **`0.1407 px`**, maximum native endpoint residual is **`0.22085 px`** (**all endpoints `< 0.23` native px**, `0 / 1,990` above `1.0 px`, down from `64` in `v6.0`).
  - **Published per-exposure manifests:** Every attempted exposure — including zero-detection frames, `visit_id`, `exptime_s`, `filter`, `n_chips`, `status`, `eligible`, and `ineligible_reason` — is published in [`results/postkruk_hst_all_v621_exposures.tsv.gz`](../results/postkruk_hst_all_v621_exposures.tsv.gz).
- **Data volume & compute:** **`3.66 TB`** streamed directly via HTTP Range requests into host/GPU memory (`0.00 GB` raw FITS written to disk) on a single NVIDIA T4 (`~45–52 ms` dual-chip GPU compute/exposure, network-bound at `210–367 MB/s`).

## 2. Headline Catalog Results (`v6.2.1`, Two-Chip Eligible, `--rho-tol 160 --max-seam-offset-px 100 --require-two-chips`)

Cross-chip association (`assign_transits()` in `scripts/cross_check_visits.py`) pairs opposite-chip candidates (`SCI 1` and `SCI 4`) within `Δθ <= 5°`, facing-edge proximity `<= 100 px`, **and** collapsed transverse seam offset `<= 100` native px (`seam_offset_px()`). Replaying the full raw `v6.2.1` JSONL with this seam screen fixed all three cross-chip pairing errors caught by independent FITS-WCS auditing — swapping partners in `jfjo4dy2q` (WCS misses `8.79"/8.96"` → `0.119"/0.054"`, matching `38.56/38.60 px` and `3.32/3.54 px` widths) and splitting `jfjo6ca9q` (`103.01"` miss) and `jept18jfq` (`18.28"` miss) — with **zero** upstream changes to Stage-2 cosmic-ray or Stage-4 slew decisions.

| Camera (FOV) | Eligible Two-Chip (All `ok`) | Eligible Hours | Chip Candidates (`v6.0`) | Candidate Crossings (`v6.0`) | Eligible Exposures Hit | Deep (`>= 600s`) Hit Rate | 2025 Deep (`>= 600s`) | Median FWHM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ACS/WFC** (`202" × 202"`) | `12,969` (`13,100`) | `2,062.6 hr` | **`1,147`** (`976`) | **`805`** (`674`) | `720` (`5.55%`) | **`9.09%`** (`409 / 4,497`) | **`10.23%`** (`114 / 1,114`) | `5.5 px` |
| **WFC3/UVIS** (`160"–162"`) | `19,864` (`23,229`) | `3,470.1 hr` | **`843`** (`748`) | **`603`** (`533`) | `569` (`2.86%`) | **`4.79%`** (`343 / 7,164`) | **`6.54%`** (`103 / 1,575`) | `5.7 px` |
| **Combined** | **`32,833` (`36,329`)** | **`5,532.8 hr`** | **`1,990`** (`1,724`) | **`1,408`** (`1,207`) | **`1,289` (`3.93%`)** | **`6.45%`** (`752 / 11,661`) | **`8.07%`** (`217 / 2,689`) | **`5.6 px`** |

- **Multi-satellite single exposures:** **`10.0%`** of affected `ACS/WFC` frames (`72 / 720`) and **`5.9%`** of affected `WFC3/UVIS` frames (`34 / 569`) contain **2–4 distinct candidate crossings**. Three visually inspected `ACS/WFC` frames capture **four separate satellite crossings in one exposure**: `jf7k03oyq` (`2024-12-17`, `M81`, `2,551 s`), `jf7k55sxq` (`2025-11-09`, `M81`, `2,551 s`), and `jfhe01l9q` (`2026-02-24`, `DELVE1-NORTH`, `1,121 s`).

## 3. Paired `v6.0` vs. `v6.2.1` Comparison & Visual Audit Caveats

Across the `33,074` exposures eligible in both scans prior to the two-chip subarray screen, candidate crossings rose **`+17.3%`** (`1,203 → 1,411`; `+16.9%` across separate full totals), with `1,688` shared chip detections, `307` additions (`37` extending an existing opposite-chip crossing + `270` forming `226` wholly new crossings, `96.1%` `transient_verified`, median `pSNR = 13.5` vs `45.9`), and `36` removals (`7` caught inside newly flagged slews `jfcp05goq` and `if7j01z7q`, `11` matched as same-visit static artifacts once native `rho_px` was fixed, and `18` borderline tracks under dominant-axis sampling).

- **Single-chip visual audit transparency:** Direct single-chip visual inspection of 12 `v6.2.1` frames confirmed `3/3` four-crossing frames (`jf7k03oyq`, `jf7k55sxq`, `jfhe01l9q`), `3/3` newly recovered dual-chip faint UV/optical tracks (`ietx4ka6q`, `ieom42t3q`, `if1za1otq`), and `2/3` single-chip faint tracks (`jf569pb2q`, `jfab30a7q`) as genuine trails (note: each montage panel showed one chip, so it did not verify opposite-chip associations). The inspection also flagged specific residual false-positive modes kept untouched to preserve the frozen `v6.2.1-bench` detector:
  - *Short-exposure (`<= 100 s`) edge cases:* unflagged 1-gyro stellar drifts with `< 4` confirmed tracks (`jfh703vnq`, `jfhl0bimq`, `50 s`) and a single-visit globular-cluster alignment (`iem403isq`, `OMEGACEN`, `60 s`, `pSNR = 6.8`).
  - *Longer-exposure (`> 100 s`) edge case:* a bright-star corner diffraction spike in `jew8c8cdq` (`574 s`, `CAS-A-NW`).
  - *Borderline review pairs noted by WCS audit:* `jf541wbnq` (`1.43"` miss, mismatched widths `17.15` vs `2.60 px`) and `jepx45lvq` (`1.70"` unlinked broad short chord at `Δθ = 5.90°`).

## 4. Year-by-Year Evolution & Kruk-Style Standardized Rates (`v6.2.1`, Two-Chip)

Following Kruk et al. (2023, Eq. 4), the standardized crossing rate scales broadband (`>= 400 nm`, `W`/`LP`/`X`) crossing counts by total eligible observing hours, an **11.2-minute (`672 s`)** reference duration, and Kruk's Table 1 field-width ratio **`202" / 160" = 1.2625`** for `WFC3/UVIS` (using the STScI WFC3 Handbook's `162"` gives `10.50%` in 2025 and `6.42%` in 2026). Note that Kruk et al.'s `4.3%` (2018–2021) headline figure is an **observed fraction of images containing at least one visually verified trail**, distinct from the standardized crossing rate per 11.2 min below. Uncertainties are visit-clustered sandwich standard errors.

| Year | ACS All-Filter (`/100h`) | ACS Broad `>=400nm` (`/100h`) | ACS Kruk-Style `11.2 min` (`v6.0`) | WFC3 All-Filter (`/100h`) | WFC3 Broad `>=400nm` (`/100h`) | WFC3 Kruk-Style `11.2 min` (`202"/160"`) |
|---|---:|---:|---:|---:|---:|---:|
| **2021 (Oct–Dec)** | `30.6` (`62` / `203h`) | `30.8 ± 4.5` | `5.74% ± 0.85%` (`4.35%`) | `13.2` (`23` / `175h`) | `18.5 ± 5.8` | `4.36% ± 1.37%` |
| **2022** | `37.6` (`155` / `413h`) | `37.7 ± 3.9` | `7.05% ± 0.74%` (`5.77%`) | `13.1` (`101` / `771h`) | `21.0 ± 2.8` | `4.96% ± 0.65%` |
| **2023** | `33.9` (`128` / `377h`) | `34.2 ± 3.2` | `6.38% ± 0.60%` (`5.23%`) | `18.8` (`148` / `787h`) | `30.9 ± 3.6` | `7.29% ± 0.84%` |
| **2024** | `42.3` (`106` / `250h`) | `41.6 ± 4.6` | `7.76% ± 0.86%` (`6.62%`) | `18.8` (`100` / `532h`) | `34.7 ± 3.8` | `8.18% ± 0.91%` |
| **2025** | `43.2` (`223` / `517h`) | `47.7 ± 3.5` | `8.91% ± 0.65%` (`7.70%`) | `22.0` (`166` / `755h`) | `45.1 ± 4.4` | **`10.63% ± 1.03%`** |
| **2026 (Jan–Nov)** | `43.2` (`131` / `303h`) | **`49.5 ± 4.9`** | **`9.25% ± 0.91%`** (`8.13%`) | `14.5` (`65` / `450h`) | `27.6 ± 4.0` | `6.50% ± 0.95%` |

- The complete broadband `ACS/WFC` series shows a slight dip in 2023 before rising through 2024–2026 (`+61%` from late 2021 to 2026); the restricted two-filter `F606W + F814W >= 300 s` series below increases in every calendar year.
- **2026 WFC3/UVIS sampling note:** Only `5` of the `47` two-chip WFC3 broadband crossings in 2026 fall between July and 25 November, where public matched observing time drops from `108.8 hr` (2025) to `26.9 hr` (2026) consistent with Cycle 33 proprietary periods (though the archive manifest alone cannot prove the cause of the lower 2026 rate).

## 5. Exploratory Finding: Width-Stratified Growth (`ACS/WFC F606W + F814W >= 300 s`)

Restricting `ACS/WFC` to its two dominant optical filters (`F606W`, `F814W`) with `exptime >= 300 s` (`8,129` exposures, `2,788` visits, `1,442.2 hr`, `593` candidate crossings; raw annual rates `32.3, 34.0, 36.7, 42.8, 46.8, 50.8 / 100 hr`) and fitting a visit-clustered log-linear Poisson count model controlling for log exposure time, filter, observing month, and duration bin reveals an exploratory width-dependent split (reported in the independent audit):

| Candidate Subset (`ACS F606W+F814W >= 300 s`) | Crossings | Adjusted Annual Rate Change | Pointwise 95% CI |
|---|---:|---:|---:|
| **All candidate crossings** | `593` | **`+12.4% / yr`** | `+5.5%` to `+19.8%` |
| **Dual-chip only** | `252` | **`+17.2% / yr`** | `+7.4%` to `+27.9%` |
| **Wider tracks (`FWHM >= 5 px`)** | `334` | **`+22.4% / yr`** | `+11.8%` to `+34.0%` |
| **Narrower tracks (`FWHM < 5 px`)** | `259` | `+1.1% / yr` | `-7.1%` to `+10.1%` |

The width-growth contrast persists in `v6.0` (`+25.5%` vs `+1.1%`), complete calendar years `2022–2025` (`+22.4%` vs `+0.03%`), excluding the `jf7k` M81 program (`+17.7%` vs `+0.9%`), and with the seam-offset screen (`+22.4%` vs `+1.5%`). **Caveat:** This is an exploratory pattern in detected candidates; width alone cannot identify satellite altitude or constellation without controlling for detection completeness, pointing direction, brightness, and defocus via a blinded, stratified 1,000-trail injection experiment.

## 6. Complete Stage-1 Pre-Veto Width Distribution & 4-Stage Catalog Hygiene

Lowering the Gaussian fitter floor in `v6.1+` from `sigma >= 0.60 px` (`FWHM >= 1.413 px`) to **`sigma >= 0.25 px` (`FWHM >= 0.59 px`)** removes the lower-bound pile-up seen in `v6.0`. To make the full Stage-1 → Stage-4 filtering chain auditable (including subsequent `chord_duplicate` and `gyro_slew_unflagged` rejects), all **`2,245` Stage-1 transient candidates** (passing static-artifact cross-checking before Stages 2–4) are exported in [`results/postkruk_hst_all_v621_preveto.tsv.gz`](../results/postkruk_hst_all_v621_preveto.tsv.gz) with their raw seam-screened dual-chip flag (`dual_chip_seam100`) and final stage decision:

- **Narrow veto population (`118` rows: `43` ACS, `75` WFC3; exported in [`results/postkruk_hst_all_v621_gcr.tsv`](../results/postkruk_hst_all_v621_gcr.tsv)):** Median width **`1.0845 px` FWHM** (`min = 0.59 px`, `IQR = 0.93–1.28 px`), with `102` rows below `1.40 px`. Because the Stage-2 veto rule explicitly requires `not dual_chip`, zero dual-chip tracks within the vetoed subset itself is imposed by construction; however, evaluating `dual_chip_seam100` on the **complete unfiltered Stage-1 pre-veto table (`2,245` rows)** shows:
  - `FWHM [0.50, 1.00) px`: `0 / 41` (`0.0%`) dual-chip
  - `FWHM [1.00, 1.40) px`: `0 / 61` (`0.0%`) dual-chip (`0 / 102` total below `1.40 px` pre-veto)
  - `FWHM [1.40, 1.85) px`: `1 / 14` (`7.1%`) dual-chip
  - `FWHM [1.85, 2.50) px`: `31 / 64` (`48.4%`) dual-chip
  - `FWHM [2.50, 5.00) px`: `534 / 850` (`62.8%`) dual-chip (`655 / 1,215 = 53.9%` for `>= 5.0 px`)
  - *Physical note:* HST's optical PSF width varies with wavelength and detector (e.g., WFC3 Handbook Table 6.7), so this pooled histogram supports a distinct narrow single-chip population rather than a single universal diffraction cutoff.
- **Other post-scan stages:** `456` same-visit static artifacts (`316` ACS, `140` WFC3), `71` wide-trail chord duplicates (`34` ACS, `37` WFC3), and `66` tracks across `5` unflagged 1-gyro slews (`jfcp30i8q`, `jfcp05goq`, `jfln02qbq`, `jfln02qdq`, `if7j01z7q`).

## 7. Catalog & Audit Manifest Files (`v6.2.1` Two-Chip Seam-Screened & Historical `v6.0`)

- **Frozen `v6.2.1` Two-Chip Seam-Screened Reduction (`all native endpoints < 0.23 px`):**
  - Combined (`1,990` chip candidates, `1,408` crossings) & per-camera catalogs: [`results/postkruk_hst_all_v621_b2.ecsv`](../results/postkruk_hst_all_v621_b2.ecsv), [`results/postkruk_acs_v621_b2.ecsv`](../results/postkruk_acs_v621_b2.ecsv), [`results/postkruk_wfc3_v621_b2.ecsv`](../results/postkruk_wfc3_v621_b2.ecsv)
  - Complete Stage-1 pre-veto audit table (`2,245` rows with pre-veto `dual_chip_seam100` & stage decisions) & narrow-veto table (`118` rows): [`results/postkruk_hst_all_v621_preveto.tsv.gz`](../results/postkruk_hst_all_v621_preveto.tsv.gz), [`results/postkruk_hst_all_v621_gcr.tsv`](../results/postkruk_hst_all_v621_gcr.tsv)
  - Per-exposure eligibility manifests (`36,331` attempted exposures): [`results/postkruk_hst_all_v621_exposures.tsv.gz`](../results/postkruk_hst_all_v621_exposures.tsv.gz), [`results/postkruk_acs_v621_exposures.tsv.gz`](../results/postkruk_acs_v621_exposures.tsv.gz), [`results/postkruk_wfc3_v621_exposures.tsv.gz`](../results/postkruk_wfc3_v621_exposures.tsv.gz)
- **Historical `v6.0` Baseline (preserved for paired comparison):**
  - Trail catalogs (`1,724` trails, `1,207` crossings): [`results/postkruk_hst_all_v6_b2.ecsv`](../results/postkruk_hst_all_v6_b2.ecsv), [`results/postkruk_acs_v6_b2.ecsv`](../results/postkruk_acs_v6_b2.ecsv), [`results/postkruk_wfc3_v6_b2.ecsv`](../results/postkruk_wfc3_v6_b2.ecsv)
  - Per-exposure manifests: [`results/postkruk_hst_all_exposures.tsv.gz`](../results/postkruk_hst_all_exposures.tsv.gz), [`results/postkruk_acs_exposures.tsv.gz`](../results/postkruk_acs_exposures.tsv.gz), [`results/postkruk_wfc3_exposures.tsv.gz`](../results/postkruk_wfc3_exposures.tsv.gz)
