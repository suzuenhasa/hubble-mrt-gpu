> [!WARNING]
> **Experimental GPU Research Prototype — Not Officially Certified.**
>
> `hubble-mrt-gpu` is an open-science GPU/CUDA based prototype for detecting satellite trails. This was created to hopefully help others out and serve as a jump off point, and to further learn and improve my knowledge. It has not been endorsed, verified, or anything like that. I welcome anyone to try it out and see if they can get anything helpful from the results. 

# hubble-mrt-gpu

CUDA C++17 satellite-trail detector for Hubble Space Telescope `ACS/WFC` and `WFC3/UVIS` `_flc.fits` exposures (related to [spacetelescope/acstools#233](https://github.com/spacetelescope/acstools/issues/233)). Streams science (`SCI`) and data-quality (`DQ`) extensions directly from STScI's public S3 bucket into host/GPU memory via persistent Keep-Alive HTTP Range requests without writing raw input files to disk, or reads local FITS files directly (`--fits`).

![Hubble MRT Benchmark](results/hubble_mrt_benchmark_4k.png)

## Method

- **Zero-disk dual-chip S3 streaming & local FITS input:** Walks FITS HDU headers via `libcurl` HTTP Range requests (or local `--fits` I/O) and streams raw big-endian `SCI` and `DQ` payloads for both chips (`HDU 1`/`3` and `HDU 4`/`6`, `~100.9 MB` per exposure; `--ext 1` or `--ext 4` selects a single chip), skipping unused `ERR` extensions. Single-chip `WFC3/UVIS` files are verified via `Content-Range` / HTTP `416` EOF checks (transient late HTTP errors fail cleanly rather than silently downgrading a 2-chip exposure), and non-nominal guiding/scan/moving-target headers (`EXPFLAG != NORMAL`, `SCAN_TYP != N`, `MTFLAG = T`) are tracked explicitly as `eligible: false` separately from processing status.
- **Radix-4 Brady FRT (default) & Exact MRT (`--exact-mrt`):**
  - *Default (`O(N² log N)` Brady FRT):* Performs GPU `__byte_perm` endian swap, `DQ` masking (`4096 | 8192 | 16384`), 1-pass histogram sky median/MAD subtraction, Huber clipping (`±4.5σ`), and a 4-quadrant SMEM-fused Radix-4 Brady Fast Discrete Radon Transform (`0.05°` angular resolution) fused with a 4-scale Ricker matched filter and top-2 spatially separated per-slope peak extraction for parallel trails (`FP64_OPS = 0` in SASS).
  - *Reference (`--exact-mrt`, `O(N³)`):* Evaluates the exact Modified Radon Transform directly from a 2D `cudaArray` via `tex2Dgather<float4>` (bilinear interpolation matching `skimage.transform.warp(order=1)`) with a two-pass value-quantized histogram + warp Bitonic / IEEE-754 radix `nanmedian` (`FP64_OPS = 0` in SASS).
- **GPU candidate verification & canonical geometry:** Extracts each candidate's perpendicular median profile directly on the native `4096 × 2048` chip, fits a 4-parameter Gaussian + cubic baseline (`sigma >= 0.25 px` floor; `FWHM`, `6σ` mask width, `profile_snr`), translates the infinite line along the canonical Radon normal `(cos θ, −sin θ)` and re-intersects the detector rectangle so native endpoints and binned `rho_px` agree to `< 0.005` native px, then checks 10-segment continuity/uniformity, local multi-scale 2D Hessian Frangi ridgeness, and coherent PSF quadrupole star-trailing on GPU. All `<= 16` candidates are finalized before limiting diagnostic outputs so confirmed trails are never crowded out.
- **Same-visit cross-check:** For archive batch runs (`--manifest`), [`scripts/cross_check_visits.py`](scripts/cross_check_visits.py) separates transient satellite trails from static diffraction spikes and detector columns across eligible same-visit sibling exposures and emits both verified Astropy ECSV 1.0 trail catalogs (with `transit_id`) and compact per-exposure eligibility manifests (`--out-exposures`).

## Outputs

- `results/hubble_trail_mask.fits` — multi-extension native-resolution 8-bit FITS trail mask (`MASK,1` and `MASK,2`; `1` = confirmed trail within `max(4 px, ±3σ)`, `0` = clean) carrying self-contained `TAN-SIP` WCS headers (external `CPDIS`/`D2IM` lookup-table cards are stripped so Astropy loads cleanly with `0` dangling extension warnings; verified `<= 0.05–0.12` ACS px against full HST distortion tables across corners, center, and chip gap).
- `results/hubble_trail_cat.ecsv` — Astropy ECSV 1.0 catalog (`sci_ext, id, confirmed, theta_deg, rho_px, gauss_amp, gauss_sigma_px, fwhm_px, width_px, profile_snr, mrt_snr, mf_snr, persistence, ray_length, x0_full, y0_full, x1_full, y1_full`).
- `results/hubble_mrt_results.json`, `results/hubble_sustained_bench.json`, and `results/hubble_mrt_benchmark_4k.png` — timing summaries and 4K diagnostic plate.
- Batch mode (`--manifest`): deadlock-free, config-guarded resumable per-exposure JSONL (`--out-jsonl`, `--resume`, auto-recovering truncated tails and retrying failed exposures) with explicit `eligible` and `ineligible_reason` fields.

## Injection-and-Recovery Benchmark (`v6.1` Brady FRT vs. Exact MRT vs. `acstools 3.8.2`)

To quantify sensitivity, false-positive purity, mask accuracy, and parallel-trail recovery with locked thresholds (`scripts/benchmark_injection_recovery.py`), we injected synthetic Gaussian satellite trails (+ Poisson shot noise) into **4 real clean negative HST ACS/WFC `_flc.fits` scenes** (`jffubbw8q` sparse field, `jeou26mxq` MACSJ0417 galaxy cluster, `jf7934bhq` GRAN5 bright-star field, `jepr23imq` crowded M31 field) across **37 test cases**: `4` unmodified negatives, `24` brightness × scene × orientation cases (`A / σ_nat ∈ {0.15, 0.25, 0.40, 0.70, 1.20, 2.50}`), `5` width-sweep cases (`FWHM = 2.5–38 px`), and `4` identical-angle parallel pairs (including `5:1` bright+faint contrast pairs).

![Real-Hubble Injection-and-Recovery Benchmark](results/injection_recovery_4k.png)

| Metric (`37` Real-HST Cases, `ext=4`, Locked Thresholds) | `v6.1` Brady FRT (`binsize=2`, GPU) | `v6.1` Exact MRT (`binsize=2`, GPU) | STScI `acstools 3.8.2` (`binsize=4`, 8 CPU) |
|---|---:|---:|---:|
| **Overall Synthetic Recall** (`37` trails) | **`16 / 37` (`43.2%`)** | `15 / 37` (`40.5%`) | `25 / 37` (`67.6%`) |
| **Bright / Moderate Recall** (`A >= 1.2σ_nat`) | `7 / 8` (`87.5%`) | `6 / 8` (`75.0%`) | `7 / 8` (`87.5%`) |
| **Crowded M31 Stellar Field Recall** | **`3 / 6` (`50.0%`)** | `2 / 6` (`33.3%`) | `2 / 6` (`33.3%`) |
| **Parallel Pairs — Both Recovered** (incl. `5:1` contrast) | `3 / 4` (`7 / 8` trails) | `3 / 4` (`7 / 8` trails) | `4 / 4` (`8 / 8` trails) |
| **False Positives — Unmodified Negatives** | **`0 / 4` (`0.000/chip`)** | **`0 / 4` (`0.000/chip`)** | `2 / 4` (`0.500/chip`) |
| **False Positives — All `37` Chips** | **`0 / 37` (`0.000/chip`)** | **`0 / 37` (`0.000/chip`)** | `16 / 37` (`0.432/chip`) |
| **Native `4096×2048` Mask Precision / Recall / IoU** | **`0.941 / 0.947 / 0.891`** | **`0.983 / 0.936 / 0.921`** | `0.454 / 0.980 / 0.446` |
| **Geometry Accuracy** (`med |Δθ|`, `med |Δρ|`) | **`0.024°`**, **`0.166` nat px** | **`0.000°`**, **`0.109` nat px** | `0.099°`, `2.773` nat px |
| **Max Internal Canonical `rho_px` Error** | **`0.00016` nat px** | **`0.00010` nat px** | — |
| **Median Compute Runtime / Chip** | **`18.1 ms` (`764×`)** | **`61.3 ms` (`226×`)** | `13,828 ms` (`1×`) |

**Key takeaway:** Switching from `O(N³)` Exact MRT to `O(N² log N)` Radix-4 Brady FRT sacrifices **zero** sensitivity (`43.2%` vs `40.5%`, outperforming Exact MRT in crowded M31 and bright-star fields) while running **`3.4×` faster than Exact MRT** and **`764×` faster than `acstools 3.8.2`**. Relative to `acstools` (`minsnr=5`, `persist=0.5`, `0.432 FP/chip`), `hubble-mrt-gpu` operates at a high-purity archival operating point (`0.000 FP/chip`, `0.89–0.92` mask IoU, `16–25×` tighter centerline accuracy), trading faint-end recall below `~0.7σ_nat` for unsupervised archive cleanliness. Full per-case data are in [`results/injection_recovery_benchmark.json`](results/injection_recovery_benchmark.json).

## Post-Kruk 5-Year Archive Survey (`2021-10-03 → 2026-11-25`)

Using `v6` Brady FRT (`binsize=2`) streamed directly from STScI's public S3 archive (`0.00 GB` disk, `3.65 TB` streamed, `3.2 hours` on a single NVIDIA T4), we processed **36,316 / 36,331** public post-Kruk full-frame `ACS/WFC` and `WFC3/UVIS` exposures, yielding **33,076 eligible science exposures** (`12,970` ACS/WFC + `20,106` WFC3/UVIS; **`5,546.7` eligible hours**) after excluding non-`NORMAL` `EXPFLAG`, spatial-scan, moving-target, and unflagged gyro-slew frames from the science denominator. After 4-stage cross-checking and canonical `rho_px` repair (`0 / 1,724` coordinate discrepancies), the verified catalog contains **`1,724` chip-level trails (`1,207` unique satellite crossings)** across **`1,119` eligible exposures (`3.38%`; `3.08%` of all processed `ok` frames)**, including exposures with up to **four separate satellites** (`jf7k03oyq`).

Matched directly to **Kruk et al. (2023)**'s broadband (`>= 400 nm`), 11.2-minute, ACS-equivalent FOV criteria, both cameras anchor on Kruk's `4.3%` (2018–2021) baseline in late 2021 (**`4.35% ± 0.66%`** ACS, **`4.20% ± 1.32%`** WFC3) and surge monotonically — with broadband `ACS/WFC` reaching **`8.13% ± 0.85%` per 11.2 min (`+87%`)** in 2026 and `WFC3/UVIS` reaching **`9.56% ± 1.00%`** in 2025 (with an H2 2026 WFC3 proprietary-period sampling dip documented in detail).

![Post-Kruk HST Survey](results/postkruk_hst_survey_4k.png)

Full year-by-year eligible & Kruk-matched tables, `v6.0` archive scan caveats vs `v6.1` fixes, Astropy ECSV 1.0 trail catalogs, and complete per-exposure eligibility manifests (`results/postkruk_hst_all_exposures.tsv.gz`) are in [`docs/POST_KRUK_SURVEY.md`](docs/POST_KRUK_SURVEY.md).

## Single-Chip Multi-Resolution Scaling (`v6.1`, RTX 2070, `j97006j5q_flc.fits`, `ext=4`)

Measured on NVIDIA GeForce RTX 2070 (`sm_75`, CUDA 11.8, 30-iteration sustained P0-clock runs exported directly to [`results/hubble_sustained_bench.json`](results/hubble_sustained_bench.json)):

| `binsize` | Grid | `v6.1` Brady FRT (`0.05°`)<br>Radon / GPU Compute (Median Wall incl. H2D) | Exact MRT (`0.5°`)<br>Radon / GPU Compute (Median Wall incl. H2D) | C++ FP64 CPU<br>`8T` / `1T` | Exact MRT CPU FP64 Oracle (4 uniform + 4 random angles) |
|---:|---|---:|---:|---:|---|
| `4` | `1024 × 512` | `2.1 ms` / `7.2 ms` (`17.6 ms`) | `10.6 ms` / `14.9 ms` (`29.0 ms`) | `1.29 s` / `7.32 s` | `1,456` attempted, `1,456` eq-len (`0` diff1, `0` mism), `1,000` eval, `max_abs = 2.87e-2` e⁻ |
| `2` | `2048 × 1024` | `6.6 ms` / `11.7 ms` (`23.4 ms`) | `41.6 ms` / `48.6 ms` (`65.0 ms`) | `4.87 s` / `26.23 s` | `2,904` attempted, `2,904` eq-len (`0` diff1, `0` mism), `1,997` eval, `max_abs = 1.20e-2` e⁻ |
| `1` | `4096 × 2048` | `27.9 ms` / `35.3 ms` (`47.7 ms`) | `158.1 ms` / `172.2 ms` (`189.7 ms`) | `33.96 s` / `139.79 s` | `5,800` attempted, `5,742` eq-len (`58` diff1, `0` mism), `3,923` eval, `max_abs = 5.63e-3` e⁻ |

*Reference:* `acstools 3.8.2` (`findsat_mrt`, 8 CPU processes, `binsize=4`, `ext=4`) runs in `14.18 s` on `j97006j5q_flc.fits` (`806×` speedup for `v6.1` Brady FRT at `binsize=4`, `489×` for Exact MRT).

## Build, Verify & Run

```bash
# Build (0 warnings), audit SASS FP64_OPS = 0, run compute-sanitizer memcheck + racecheck
# on BOTH Brady FRT & Exact MRT, strict FP64 oracle, rho_px, WCS mask & batch regressions
bash verify_repro.sh

# Single exposure from STScI S3 (default v6.1 Brady FRT, dual-chip, binsize=2) or local FITS
./hubble-mrt-gpu --binsize 2 --out-dir results
./hubble-mrt-gpu --fits /path/to/exposure_flc.fits --binsize 2 --out-dir results

# Sustained P0-clock benchmark (exports results/hubble_sustained_bench.json directly)
./hubble-mrt-gpu --bench-sustained 30 --ext 4 --out-dir results

# Real-Hubble 3-way synthetic injection-and-recovery benchmark (Brady vs Exact vs acstools)
python3 scripts/benchmark_injection_recovery.py --binary ./hubble-mrt-gpu --out-json results/injection_recovery_benchmark.json
python3 scripts/plot_injection_recovery_4k.py

# Resumable batch scan over an S3 or local manifest (tab-separated: obs_id, instrument, url_or_path)
./hubble-mrt-gpu --manifest manifest.tsv --out-jsonl catalog.jsonl --resume --binsize 2 --workers 8
python3 scripts/cross_check_visits.py --in-jsonl catalog.jsonl --out-jsonl catalog_checked.jsonl \
    --out-ecsv catalog.ecsv --out-exposures exposures.tsv.gz --rho-tol 160
```

## License

MIT — see [LICENSE](LICENSE).
