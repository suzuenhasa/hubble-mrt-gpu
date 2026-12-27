> [!WARNING]
> **Experimental GPU Research Prototype — Not Officially Certified.**
>
> `hubble-mrt-gpu` is an open-science GPU/CUDA based prototype for detecting satellite trails. This was created to hopefully help others out and serve as a jump off point, and to further learn and improve my knowledge. It has not been endorsed, verified, or anything like that. I welcome anyone to try it out and see if they can get anything helpful from the results. 

# hubble-mrt-gpu

CUDA C++17 satellite-trail detector for Hubble Space Telescope `ACS/WFC` and `WFC3/UVIS` `_flc.fits` exposures (related to [spacetelescope/acstools#233](https://github.com/spacetelescope/acstools/issues/233)). Streams science (`SCI`) and data-quality (`DQ`) extensions directly from STScI's public S3 bucket into host/GPU memory via persistent Keep-Alive HTTP Range requests without writing raw input files to disk.

![Hubble MRT Benchmark](results/hubble_mrt_benchmark_4k.png)

## Method

- **Zero-disk dual-chip S3 streaming:** Walks FITS HDU headers via `libcurl` HTTP Range requests and streams raw big-endian `SCI` and `DQ` payloads for both chips (`HDU 1`/`3` and `HDU 4`/`6`, `~100.9 MB` per exposure; `--ext 1` or `--ext 4` selects a single chip), preserving full WCS and SIP header cards verbatim while skipping unused `ERR` extensions. Single-chip `WFC3/UVIS` files and non-nominal guiding/scan headers (`EXPFLAG != NORMAL`, `SCAN_TYP != N`) are handled automatically.
- **Radix-4 Brady FRT (default) & Exact MRT (`--exact-mrt`):**
  - *Default (`O(N² log N)` Brady FRT):* Performs GPU `__byte_perm` endian swap, `DQ` masking (`4096 | 8192 | 16384`), 1-pass histogram sky median/MAD subtraction, Huber clipping (`±4.5σ`), and a 4-quadrant SMEM-fused Radix-4 Brady Fast Discrete Radon Transform (`0.05°` angular resolution) fused directly with a 4-scale Ricker matched filter (`FP64_OPS = 0` in SASS).
  - *Reference (`--exact-mrt`, `O(N³)`):* Evaluates the exact Modified Radon Transform directly from a 2D `cudaArray` via `tex2Dgather<float4>` (bilinear interpolation matching `skimage.transform.warp(order=1)`) with a two-pass value-quantized histogram + warp Bitonic / IEEE-754 radix `nanmedian` (`FP64_OPS = 0` in SASS).
- **GPU candidate verification & same-visit cross-check:** Extracts each candidate's perpendicular median profile directly on the native `4096 x 2048` chip, fits a 4-parameter Gaussian + baseline (`FWHM`, `6σ` mask width, `profile_snr`), checks 10-segment continuity/uniformity, local multi-scale 2D Hessian Frangi ridgeness, and coherent PSF quadrupole star-trailing on GPU. For archive batch runs (`--manifest`), [`scripts/cross_check_visits.py`](scripts/cross_check_visits.py) separates transient satellite trails from static diffraction spikes and detector columns across same-visit sibling exposures.

## Outputs

- `results/hubble_trail_mask.fits` — multi-extension native-resolution 8-bit FITS trail mask (`MASK,1` and `MASK,2`; `1` = confirmed trail within `±3σ`, `0` = clean) with full input WCS + SIP header cards copied verbatim.
- `results/hubble_trail_cat.ecsv` — Astropy ECSV 1.0 catalog (`sci_ext, id, confirmed, theta_deg, rho_px, gauss_amp, gauss_sigma_px, fwhm_px, width_px, profile_snr, mrt_snr, mf_snr, persistence, ray_length, x0_full, y0_full, x1_full, y1_full`).
- `results/hubble_mrt_results.json` and `results/hubble_mrt_benchmark_4k.png` — timing summary and 4K diagnostic plate.
- Batch mode (`--manifest`): resumable per-exposure JSONL (`--out-jsonl`, `--resume`) convertible to cross-checked Astropy ECSV 1.0 via `scripts/cross_check_visits.py`.

## Post-Kruk 5-Year Archive Survey (`2021-10-03 → 2026-11-25`)

Using `v6` Brady FRT (`binsize=2`) streamed directly from STScI's public S3 archive (`0.00 GB` disk, `3.65 TB` streamed, `3.2 hours` on a single NVIDIA T4), we scanned all **36,331** public post-Kruk full-frame `ACS/WFC` (`13,100` ok) and `WFC3/UVIS` (`23,216` ok) exposures covering `6,042` observing hours. After 4-stage cross-checking (`scripts/cross_check_visits.py`, rejecting `161` static artifacts, `101` sub-diffraction grazing cosmic rays, `52` wide-trail chord splits, and `3` unflagged mid-exposure 1-gyro slews), the verified catalog contains **`1,722` chip-level trails (`1,202` unique satellite transits)** across **`1,117` exposures (`3.08%`)**. Both cameras independently measure a **`+67–79%`** exposure-time-normalized surge from late 2021 to 2025, with `ACS/WFC` reaching **`6.57%` per standard 11-min exposure (`9.78%` per 1,000 s)** in 2026 and zero-intercept Poisson linearity bounding the false-positive floor below `0.2%`.

![Post-Kruk HST Survey](results/postkruk_hst_survey_4k.png)

Full breakdown, Kruk et al. (2023) / ACS ISR 2022-08 comparison tables, and Astropy ECSV 1.0 catalogs are in [`docs/POST_KRUK_SURVEY.md`](docs/POST_KRUK_SURVEY.md) and [`results/postkruk_hst_all_v6_b2.ecsv`](results/postkruk_hst_all_v6_b2.ecsv).

## Validation & Benchmarks

Measured on NVIDIA GeForce RTX 2070 (`sm_75`, CUDA 11.8, 30-iteration sustained runs at locked P0 clocks) and an 8-thread CPU on the same host (`j97006j5q_flc.fits`, `MACSJ0717.5+3745-POS5`, `F814W`).

### Single-Chip Multi-Resolution Scaling (`ext=4`, `j97006j5q_flc.fits`)

| `binsize` | Grid | `v6` Brady FRT (`0.05°`)<br>Radon / GPU Compute (incl. H2D) | Exact MRT (`0.5°`)<br>Radon / GPU Compute (incl. H2D) | C++ FP64 CPU<br>`8T` / `1T` | Exact MRT CPU FP64 Oracle |
|---:|---|---:|---:|---:|---|
| `4` | `1024 x 512` | `2.0 ms` / `7.3 ms` (`17.7 ms`) | `10.2 ms` / `14.7 ms` (`30.7 ms`) | `1.59 s` / `5.91 s` | `728` rays, `0` len err, `max_abs = 2.53e-2` e⁻ |
| `2` | `2048 x 1024` | `6.1 ms` / `10.8 ms` (`21.0 ms`) | `39.8 ms` / `46.5 ms` (`61.9 ms`) | `6.47 s` / `25.14 s` | `1,452` rays, `0` len err, `max_abs = 4.14e-3` e⁻ |
| `1` | `4096 x 2048` | `24.6 ms` / `31.1 ms` (`41.9 ms`) | `156.3 ms` / `170.9 ms` (`189.0 ms`) | `31.81 s` / `135.50 s` | `2,900` rays, `0` len err, `max_abs = 5.63e-3` e⁻ |

*Reference:* `acstools 3.8.2` (`findsat_mrt`, 8 CPU processes, `binsize=4`, `ext=4`) runs in `14.18 s` on `j97006j5q_flc.fits` (`48.53°, -191.45 px` vs. `v6` Brady `48.56°, -191.72 px` in `binsize=4` units, `FWHM 4.5 px`).

### Dual-Chip Full-Exposure Throughput (`ext=1+4`, RTX 2070)

| `binsize` | `v6` Brady FRT (`O(N² log N)`)<br>Radon / GPU Compute (Wall incl. H2D) | Exact MRT (`O(N³)`)<br>Radon / GPU Compute (Wall incl. H2D) |
|---:|---:|---:|
| `4` | `3.8 ms` / `18.6 ms` (`47.8 ms`, `20.9 exp/s`) | `22.0 ms` / `31.6 ms` (`62.5 ms`, `16.0 exp/s`) |
| `2` | `12.2 ms` / `22.9 ms` (`45.9 ms`, `21.8 exp/s`) | `79.9 ms` / `94.3 ms` (`126.2 ms`, `7.9 exp/s`) |
| `1` | `49.8 ms` / `63.2 ms` (`85.2 ms`, `11.7 exp/s`) | `315.4 ms` / `346.1 ms` (`380.6 ms`, `2.6 exp/s`) |

## Build & Run

```bash
# Build, audit FP64_OPS = 0, and run compute-sanitizer memcheck
bash verify_repro.sh

# Single exposure (default v6 Brady FRT, dual-chip, binsize=2) + WCS FITS mask & ECSV
./hubble-mrt-gpu --binsize 2 --out-dir results

# Sustained P0-clock benchmark (Brady FRT vs. Exact MRT at binsize=4/2/1)
./hubble-mrt-gpu --bench-sustained 30

# Resumable batch scan over an S3 manifest (tab-separated: obs_id, instrument, s3_url)
./hubble-mrt-gpu --manifest manifest.tsv --out-jsonl catalog.jsonl --resume --binsize 2 --workers 8
python3 scripts/cross_check_visits.py --in-jsonl catalog.jsonl --out-jsonl catalog_checked.jsonl --out-ecsv catalog.ecsv --rho-tol 160
```

## License

MIT — see [LICENSE](LICENSE).
