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
- **Two-pass adaptive GPU candidate verification & canonical geometry (`v6.2`):** Extracts each candidate's perpendicular median profile directly on the native `4096 × 2048` chip (`<= 128` samples in Pass 1), then—**before final confirmation**—adaptively re-evaluates promising borderline/faint candidates in Pass 2 using a shared-memory Bitonic sort over up to `1,024` distinct native pixels with locked confirmation thresholds. Pass-2 triggers when a candidate passes edge/length clearance (`len_full_px >= 450 px`, midpoint `>= 60 px` from chip borders) and bad-pixel clearance (`bad_dq_frac <= 0.14`, or `<= 0.08` within `2°` of vertical) with positive fitted amplitude (`gauss_amp > 0`), `1.5 <= profile_snr < 14.0`, and `max(mrt_snr, mf_snr) >= 15.0`. All three native profile and 10-segment continuity samplers cap sample counts by the dominant-axis span (`floor(max(|dx|, |dy|)) - 1`, and `floor(0.1 * max(|dx|, |dy|)) - 1` per segment up to `64` pts/seg) so the dominant-axis step stays strictly `> 1 px` and avoids FP32 ties-to-even coordinate duplication even on short diagonals. Fits a 4-parameter Gaussian + cubic baseline (`sigma >= 0.25 px` floor; `FWHM`, `6σ` mask width, `profile_snr`), translates the infinite line along the canonical Radon normal `(cos θ, −sin θ)` and re-intersects the detector rectangle so native endpoints and binned `rho_px` agree to `< 0.005` native px, then checks 10-segment continuity/uniformity, local multi-scale 2D Hessian Frangi ridgeness, and coherent PSF quadrupole star-trailing on GPU. All `<= 16` candidates are finalized before limiting diagnostic outputs so confirmed trails are never crowded out.
- **Same-visit cross-check:** For archive batch runs (`--manifest`), [`scripts/cross_check_visits.py`](scripts/cross_check_visits.py) separates transient satellite trails from static diffraction spikes and detector columns across eligible same-visit sibling exposures and emits both verified Astropy ECSV 1.0 trail catalogs (with `transit_id`) and compact per-exposure eligibility manifests (`--out-exposures`).

## Outputs

- `results/hubble_trail_mask.fits` — multi-extension native-resolution 8-bit FITS trail mask (`MASK,1` and `MASK,2`; `1` = confirmed trail within `max(4 px, ±3σ)`, `0` = clean) carrying self-contained `TAN-SIP` WCS headers (external `CPDIS`/`D2IM` lookup-table cards are stripped so Astropy loads cleanly with `0` dangling extension warnings; verified `<= 0.05–0.12` ACS px against full HST distortion tables across corners, center, and chip gap).
- `results/hubble_trail_cat.ecsv` — Astropy ECSV 1.0 catalog (`sci_ext, id, confirmed, theta_deg, rho_px, gauss_amp, gauss_sigma_px, fwhm_px, width_px, profile_snr, mrt_snr, mf_snr, persistence, ray_length, x0_full, y0_full, x1_full, y1_full`).
- `results/hubble_mrt_results.json`, `results/hubble_sustained_bench.json`, and `results/hubble_mrt_benchmark_4k.png` — timing summaries and 4K diagnostic plate.
- Batch mode (`--manifest`): deadlock-free, config- and version-guarded resumable per-exposure JSONL (`--out-jsonl`, `--resume`, validating `version`, `binsize`, `dtheta`, `exact_mrt`, `sci_ext`, and requested `--write-masks-dir` mask existence, auto-recovering truncated tails, and retrying failed exposures) with explicit `eligible`/`ineligible_reason` fields, per-exposure stage timers (`io_ms`, `gpu_ms`, `mask_ms`, `stage_sum_ms`), and optional batch native FITS mask export (`--write-masks-dir`).

## Off-Grid Injection-and-Recovery Benchmark (`v6.2` Brady FRT vs. Exact MRT vs. `acstools 3.8.2`)

To quantify sensitivity, purity, mask localization, parallel-trail separation, and end-to-end speed without angular-grid alignment bias (`scripts/benchmark_injection_recovery.py --off-grid`), we injected synthetic Gaussian satellite trails (+ Poisson shot noise) at **randomized off-grid sub-bin angles (`0/37` on the `0.5°` search grid) and non-integer subpixel `rho` offsets (`0/37` even native pixels)** into **4 real clean negative HST ACS/WFC `_flc.fits` scenes** (`jffubbw8q` sparse field, `jeou26mxq` MACSJ0417 galaxy cluster, `jf7934bhq` GRAN5 bright-star field, `jepr23imq` crowded M31 field) across **37 test cases**: `4` unmodified controls, `24` brightness × scene × orientation cases (`A / σ_nat ∈ {0.15, 0.25, 0.40, 0.70, 1.20, 2.50}`), `5` faint-trail width-sweep cases at `0.70σ_nat` (`FWHM = 2.5–38 px`), and `4` identical-angle parallel pairs (including `5:1` bright+faint contrast pairs). All detector thresholds were held locked.

![Real-Hubble Injection-and-Recovery Benchmark](results/injection_recovery_4k.png)

| Metric (`37` Off-Grid Real-HST Cases, `ext=4`, Locked Thresholds) | `v6.2` Brady FRT (`0.05°`, `b=2`, GPU) | `v6.2` Exact MRT (`0.5°`, `b=2`, GPU) | STScI `acstools 3.8.2` (`0.5°`, `b=4`, 8 CPU) |
|---|---:|---:|---:|
| **Overall Synthetic Recall** (`37` trails) | **`24 / 37` (`64.9%`)** | `16 / 37` (`43.2%`) | **`24 / 37` (`64.9%`)** |
| **Brightness Sweep** (`24` trails, `0.15–2.50σ_nat`) | **`11 / 24` (`45.8%`)** | `9 / 24` (`37.5%`) | **`11 / 24` (`45.8%`)** |
| **Width Sweep at `0.70σ_nat`** (`FWHM = 2.5–38 px`) | **`5 / 5` (`100%`)** | `0 / 5` (`0%`) | **`5 / 5` (`100%`)** |
| **All Nine `0.70σ_nat` Injections** (brightness + width) | **`9 / 9` (`100%`)** | `2 / 9` (`22.2%`) | `7 / 9` (`77.8%`) |
| **Parallel Pairs — Both Recovered** (incl. `5:1` contrast) | **`4 / 4` (`8 / 8` trails)** | `3 / 4` (`7 / 8` trails) | **`4 / 4` (`8 / 8` trails)** |
| **Crowded M31 Stellar Field Recall** (`6` trails) | **`3 / 6` (`50.0%`)** | `2 / 6` (`33.3%`) | `2 / 6` (`33.3%`) |
| **Unmatched Detections — Unmodified Controls** (`4` chips) | **`0 / 4`** | **`0 / 4`** | `2 / 4` (`2` distinct) |
| **Unmatched Detections — All `37` Chips** | **`0 / 37`** | **`0 / 37`** | `18 / 37` (`3` distinct)\* |
| **Mask IoU — Each Method's Own Hits** (Prec / Rec) | **`0.953`** (`0.965 / 0.987`) | `0.712` (`0.736 / 0.955`) | `0.369` (`0.372 / 0.992`) |
| **Mask IoU — Shared Hits (`n = 13`, all 3 recovered)** | **`0.958`** (Rec `0.986`) | `0.712` (Rec `0.955`) | `0.339` (Rec `0.993`) |
| **Mask IoU — All Found, Zero Extras (`n = 6`, all 3)** | **`0.964`** (Rec `0.977`) | `0.747` (Rec `0.988`) | `0.535` (Rec `0.988`) |
| **Mask IoU — All `33` Injected Cases (incl. Misses)** | **`0.578`** (Rec `0.598`) | `0.281` (Rec `0.376`) | `0.227` (Rec `0.633`) |
| **Geometry Accuracy** (`med |Δθ|`, `med |Δρ|`) | **`0.012°`**, **`0.076` nat px** | `0.170°`, `0.350` nat px | `0.193°`, `3.470` nat px |
| **Max Internal Canonical `rho_px` Error** | **`0.00026` nat px** | **`0.00009` nat px** | — |
| **37-Case Batch Elapsed Wall / Chip** (same `37` injected FITS + native FITS masks)\*\* | **`76.9 ms` (`2.84 s` total, `213.6×`)** | **`114.8 ms` (`4.25 s` total, `143.1×`)** | `16,418 ms` (`607.5 s` total, `1×`)\*\*\* |
| **Fresh-Process CLI Median Wall / Chip** (cold CUDA ctx + FITS I/O + native mask) | `918.3 ms` (`15.6×`) | `2,062.9 ms` (`7.0×`) | `14,357 ms` (`1×`)\*\*\* |
| **Internal GPU Compute Median / Chip** (H2D + Preproc + Radon + Verify) | **`23.3 ms` (`616×`)** | `67.7 ms` (`212×`) | — |

*\*Unmatched-detection clustering for `acstools 3.8.2`:* Inspecting coordinates in [`results/injection_recovery_benchmark.json`](results/injection_recovery_benchmark.json) shows that the `18` unmatched detections across `37` chips are **not** 18 independent false positives; they cluster into **3 distinct wide-FWHM (`81–99 px`) background features**: one recurring static galaxy-cluster ridge in `jeou26mxq` (`θ ≈ 173.5°`, `ρ ≈ +416 px`, `FWHM ≈ 81 px`, `10/11` cases including the unmodified control), one recurring static scattered-light band in `jf7934bhq` (`θ ≈ 84.4°`, `ρ ≈ −723 px`, `FWHM ≈ 99 px`, `7/7` cases including control), and one isolated `90 px` detection in `single_sparse_a0.40`.

*\*\*Equivalent-workload batch elapsed timing & byte-for-byte mask check:* Measured as total subprocess elapsed wall time divided by `37` via `--manifest --workers 1 --write-masks-dir` across the **exact same 37 injected `_flc.fits` files** (reading each `~170 MB` local FITS file, executing GPU detection + verification, and writing full native `4096×2048` 8-bit FITS masks + JSONL catalog for every case; `2.84 s` Brady / `4.25 s` Exact on warm OS page cache right after generating the 37 files, vs `4.75 s` / `127.9×` in an earlier colder-cache pass; `--workers 4` adds local disk contention at `3.39 s` / `5.01 s`). After timing completes, the benchmark harness verifies every batch observation ID, detection count, and every written FITS mask **byte-for-byte** against the single-image CLI mask (`verified_against_cli: true` for both worker counts).

*\*\*\*Reused `acstools 3.8.2` baseline:* The 37 `acstools_b4` measurements (`607.47 s` summed across 37 calls, mean `16,418 ms`, median `14,357 ms`, 8 CPU processes, writing binned `1024×512` masks) are reused from the identical deterministic-seed off-grid suite (`acstools_reused_cases: 37`, asserted against identical synthetic truths).

### Paired Pixel-Preservation Comparison (`v6.2` Brady FRT vs. `acstools 3.8.2`)

Reconstructing the native `4096×2048` synthetic reference masks (`max(4 px, ±3σ)`) across the **11 cases where both `v6.2` Brady FRT and `acstools 3.8.2` recovered every injected trail with zero extra detections** (`13` trails, `1,103,371` reference-mask pixels) eliminates both selection bias and extra-detection penalties:

| Paired Clean-Recovery Metric (`11` cases, `13` trails, `1.10M` ref pixels) | `v6.2` Brady FRT | STScI `acstools 3.8.2` |
|---|---:|---:|
| **Cases with Higher Mask IoU** | **`11 / 11`** (`18 / 18` incl. extras) | `0 / 11` |
| **Mean Native `4096×2048` Mask IoU** | **`0.9657`** | `0.5112` |
| **Mean / Pooled Pixel Recall** | `98.21%` / `97.93%` | **`98.91%`** / **`98.76%`** |
| **Pixels Masked Outside Reference Bands** | **`14,540–14,611`** | `948,427–948,858` |
| **Reference Pixels Missed Inside Bands** | `22,823–22,904` | **`13,674–13,774`** |

Under this benchmark's `max(4 px, ±3σ)` reference-mask definition, `v6.2` Brady FRT produces **`~65×` less excess masking**—preserving **`~934,000` additional uncontaminated pixels** outside the synthetic trail bands at the cost of `~9,100` additional missed pixels inside them (four-decimal rounding bounds; real-data stellar photometry before injection and after masking is the natural next step to measure downstream photometric recovery directly).

**Key findings:**
1. **Adaptive verification & complementarity:** Adding Pass-2 dense profile verification and 64-pt/segment continuity with locked thresholds raises `v6.2` Brady FRT recovery on this 37-trail off-grid suite to **`24 / 37` (`64.9%`)**, matching `acstools 3.8.2` overall (including **`9 / 9`** across all `0.70σ` brightness + width injections and **`8 / 8`** parallel trails) with **`0 / 37`** unmatched detections. The two methods are complementary (`22` trails recovered in common): `acstools` exclusively recovers `2` ultra-faint sparse-field trails (`0.25σ`, `0.40σ`), while Brady FRT exclusively recovers `2` moderate `0.70σ` trails in complex backgrounds (bright-star field and crowded M31).
2. **Independent published negative stress test (`0 / 40` chips across `400` candidates):** To audit raw false-positive purity outside the 4 benchmark backgrounds, we streamed **20 additional eligible archival HST exposures** (`18` unique visits, `10` `ACS/WFC` + `10` `WFC3/UVIS`, `40` chips, `11,996 s` total exposure time, `2.02 GB` streamed, including **8 Omega Centauri exposures** across `NGC5139-WFC` and `OMEGACEN`—4 from each camera) through `v6.2.1` Brady FRT. Across `400` recorded diagnostic candidates (`237` receiving Pass-2 dense 1024-sample verification, including a `jezz02lpq` artifact reaching `profile_snr = 314.6` vetoed at `44.5%` bad-DQ + `0%` persistence, and `11` borderline candidates stopped by a single veto layer), `v6.2.1` produced **`0 / 40` raw confirmed trails** even before same-visit cross-checking. Both [`results/negative_stress_20_manifest.tsv`](results/negative_stress_20_manifest.tsv) and [`results/negative_stress_20_results.jsonl`](results/negative_stress_20_results.jsonl) are committed for independent audit.
3. **Off-grid angular resolution matters:** On `0.5°`-aligned angles, `v6.2` Exact MRT recovers `22 / 37` (`59.5%`, `0.960` IoU) and Brady FRT recovers `24 / 37` (`64.9%`, `0.955` IoU). When trails sit `~0.19°–0.23°` off a `0.5°` search grid (`4096 × sin 0.23° ≈ 16 px` endpoint walk-off), `0.5°` Exact MRT drops to `16 / 37` (`0.712` IoU, `med |Δθ| = 0.17°`) and `acstools` degrades to `0.369` IoU (`med |Δρ| = 3.47 px`), while `0.05°` Brady FRT remains invariant (`24 / 37`, `0.953` IoU, `med |Δθ| = 0.012°`, `med |Δρ| = 0.076 px`).
4. **End-to-end throughput & storage bottleneck:** Running across all 37 identical injected `_flc.fits` files and writing byte-verified native `4096×2048` FITS masks, `v6.2.1` Brady FRT completes **10 minutes (`607.5 s`) of reference processing in `2.84 s`** (`76.9 ms/chip`, **`213.6×`** on warm page cache; `4.75 s` / **`127.9×`** colder cache) on an RTX 2070, shifting the remaining bottleneck entirely from GPU compute (`~17–23 ms`) to local FITS disk I/O and mask writing.

## Post-Kruk 5-Year Archive Survey (`2021-10-03 → 2026-11-25`, Frozen `v6.2.1` Rescan)

Using the frozen **`v6.2.1`** Brady FRT detector (`binsize=2`, adaptive `1,024`-sample verification, `sigma >= 0.25 px` floor, canonical Radon geometry) streamed directly from STScI's public S3 archive (`0.00 GB` disk, `3.66 TB` streamed on a single NVIDIA T4), we rescanned **36,329 / 36,331 (`99.994%`)** public post-Kruk `ACS/WFC` and `WFC3/UVIS` exposures (`23,229 / 23,229` WFC3 ok, `13,100 / 13,102` ACS ok). Reprocessing the retained raw JSONLs with the opt-in transverse seam screen (`--max-seam-offset-px 100`, fixing three cross-chip pairings verified against FITS WCS) and two-chip full-frame screen (`--require-two-chips`, excluding `241` `UVIS2-2K4-SUB` half-frame subarrays) yields **32,833 eligible two-chip exposures** (`12,969` ACS/WFC + `19,864` WFC3/UVIS; **`5,532.8` eligible hours**). With **zero post-hoc coordinate repair**, all **`1,990`** retained chip candidates satisfy native internal endpoint agreement **`< 0.23 px`** (`max = 0.22085 px`, `0 / 1,990` above `1.0 px`), spanning **`1,408` candidate crossings** across **`1,289` eligible exposures (`3.93%`; `9.09%` of deep `>= 600 s` ACS frames)** — **`+17.3%`** over the paired `v6.0` baseline (`1,203 → 1,411` prior to subarray exclusion), including **three visually inspected 4-crossing exposures** (`jf7k03oyq`, `jf7k55sxq`, `jfhe01l9q`).

- **Exploratory width-stratified growth (`ACS F606W + F814W >= 300 s`, `8,129` exposures, `593` crossings):** Controlling for exposure duration, filter, observing month, and visit clustering, overall crossings rise **`+12.4% / yr`** (`+5.5%` to `+19.8%`), concentrated in **wider tracks (`FWHM >= 5 px`: `+22.4% / yr`, `+11.8%` to `+34.0%`)** while **narrower tracks (`FWHM < 5 px`: `+1.1% / yr`, `-7.1%` to `+10.1%`)** remain flat — an exploratory candidate-level pattern awaiting a stratified 1,000-trail completeness test.
- **Unclamped narrow-veto population & complete pre-veto table:** Lowering the fitter floor to `0.59 px` resolves the `118` narrow vetoes around median **`1.08 px` FWHM** (`102` below `1.40 px`); across the complete **`2,245`-row Stage-1 pre-veto table** (`results/postkruk_hst_all_v621_preveto.tsv.gz`), `0 / 102` (`0.0%`) pre-veto candidates below `1.40 px` have a seam-matched opposite-chip partner vs `48–63%` above `1.85 px`.
- **Kruk-style standardized broadband (`>= 400 nm`, `11.2 min`, `202"/160"` FOV) evolution:** Standardized broadband `ACS/WFC` rises from **`5.74% ± 0.85%`** in late 2021 to **`9.25% ± 0.91%` per 11.2 min** in 2026 (with a slight dip in 2023; `F606W+F814W >= 300 s` rises every year), while two-chip `WFC3/UVIS` rises from **`4.36% ± 1.37%`** in late 2021 to **`10.63% ± 1.03%`** in 2025 (with an H2 2026 WFC3 public-time drop and visual-audit caveats documented transparently).

![Post-Kruk HST Survey](results/postkruk_hst_survey_4k.png)

Full year-by-year standardized tables, exploratory width-trend details, paired `v6.0` vs. `v6.2.1` audit & visual-inspection caveats, complete Stage-1 pre-veto table (`results/postkruk_hst_all_v621_preveto.tsv.gz`), and both `v6.2.1` & `v6.0` ECSV catalogs + per-exposure eligibility manifests are in [`docs/POST_KRUK_SURVEY.md`](docs/POST_KRUK_SURVEY.md).

## Single-Chip Multi-Resolution Scaling (Idle-P0 RTX 2070, `j97006j5q_flc.fits`, `ext=4`)

Measured on an idle NVIDIA GeForce RTX 2070 (`sm_75`, CUDA 11.8, 30-iteration sustained P0-clock runs exported directly to [`results/hubble_sustained_bench.json`](results/hubble_sustained_bench.json); `v6.1` baseline — `v6.2`'s adaptive 1024-sample Pass-2 verification adds `+2.2 ms` median GPU compute across the 37-case benchmark above):

| `binsize` | Grid | Brady FRT (`0.05°`)<br>Radon / GPU Compute (Median Wall incl. H2D) | Exact MRT (`0.5°`)<br>Radon / GPU Compute (Median Wall incl. H2D) | C++ FP64 CPU<br>`8T` / `1T` | Exact MRT CPU FP64 Oracle (4 uniform + 4 random angles) |
|---:|---|---:|---:|---:|---|
| `4` | `1024 × 512` | `2.1 ms` / `7.2 ms` (`17.6 ms`) | `10.6 ms` / `14.9 ms` (`29.0 ms`) | `1.29 s` / `7.32 s` | `1,456` attempted, `1,456` eq-len (`0` diff1, `0` mism), `1,000` eval, `max_abs = 2.87e-2` e⁻ |
| `2` | `2048 × 1024` | `6.6 ms` / `11.7 ms` (`23.4 ms`) | `41.6 ms` / `48.6 ms` (`65.0 ms`) | `4.87 s` / `26.23 s` | `2,904` attempted, `2,904` eq-len (`0` diff1, `0` mism), `1,997` eval, `max_abs = 1.20e-2` e⁻ |
| `1` | `4096 × 2048` | `27.9 ms` / `35.3 ms` (`47.7 ms`) | `158.1 ms` / `172.2 ms` (`189.7 ms`) | `33.96 s` / `139.79 s` | `5,800` attempted, `5,742` eq-len (`58` diff1, `0` mism), `3,923` eval, `max_abs = 5.63e-3` e⁻ |

*Reference:* `acstools 3.8.2` (`findsat_mrt`, 8 CPU processes, `binsize=4`, `ext=4`) runs in `14.18 s` on `j97006j5q_flc.fits` (`806×` speedup vs. `17.6 ms` single-chip H2D+GPU wall at `binsize=4`, `489×` for Exact MRT; see the 37-case benchmark above for full local-FITS persistent-process wall comparisons).

## Build, Verify & Run

```bash
# Build (0 warnings), audit SASS FP64_OPS = 0, run compute-sanitizer memcheck + racecheck
# on BOTH Brady FRT & Exact MRT, strict FP64 oracle, rho_px, WCS mask & batch regressions
bash verify_repro.sh

# Single exposure from STScI S3 (default v6.2 Brady FRT, dual-chip, binsize=2) or local FITS
./hubble-mrt-gpu --binsize 2 --out-dir results
./hubble-mrt-gpu --fits /path/to/exposure_flc.fits --binsize 2 --out-dir results

# Sustained P0-clock benchmark (exports results/hubble_sustained_bench.json directly)
./hubble-mrt-gpu --bench-sustained 30 --ext 4 --out-dir results

# Real-Hubble 3-way off-grid synthetic injection-and-recovery benchmark (Brady vs Exact vs acstools)
python3 scripts/benchmark_injection_recovery.py --binary ./hubble-mrt-gpu --off-grid --out-json results/injection_recovery_benchmark.json
python3 scripts/plot_injection_recovery_4k.py

# Resumable batch scan over an S3 or local manifest (tab-separated: obs_id, instrument, url_or_path)
./hubble-mrt-gpu --manifest manifest.tsv --out-jsonl catalog.jsonl --resume --binsize 2 --workers 8
python3 scripts/cross_check_visits.py --in-jsonl catalog.jsonl --out-jsonl catalog_checked.jsonl \
    --out-ecsv catalog.ecsv --out-exposures exposures.tsv.gz --rho-tol 160
```

## License

MIT — see [LICENSE](LICENSE).
