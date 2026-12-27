# hubble-mrt-gpu

CUDA C++17 implementation of the Modified Radon Transform (MRT) satellite-trail detector used in STScI's [`acstools.findsat_mrt`](https://github.com/spacetelescope/acstools) (related to [acstools#233](https://github.com/spacetelescope/acstools/issues/233)). Streams Hubble ACS/WFC `_flc.fits` science and data-quality extensions directly from STScI's public S3 bucket via HTTP Range requests without writing raw input files to disk.

![Hubble MRT Benchmark](results/hubble_mrt_benchmark_4k.png)

## Method

- **Dual-chip S3 streaming:** Peeks FITS HDU headers via `libcurl` HTTP Range requests and streams both ACS/WFC chips (`HDU 1`/`3` for WFC2 and `HDU 4`/`6` for WFC1, `100.9 MB` total; `--ext 1` or `--ext 4` selects a single chip), preserving all WCS and SIP header cards verbatim while skipping unused `ERR` extensions.
- **Preprocessing & MRT kernel:** Applies the ACS/WFC `DQ` bitmask (`ignore_flags = 4096 | 8192 | 16384`), subtracts exact GPU radix `nanmedian` background, rebins via `block_reduce(nansum)`, and evaluates the MRT directly from a 2D `cudaArray` using `tex2Dgather<float4>` (exact bilinear sampling matching `skimage.transform.warp(order=1)` without allocating rotated 2D frames). Exact ray medians use a two-pass value-quantized histogram (`1.58 KB` shared memory per block) with warp Bitonic sort and an IEEE-754 radix fallback (`FP64_OPS = 0` in SASS).
- **Matched filtering & native 1D Gaussian profile fitting:** Runs a 5-scale GPU Ricker/Mexican-hat matched filter along `rho` across the sinogram (`sigma = 1, 2, 4, 8, 12` binned px), extracts each candidate's perpendicular median cross-section directly on the full `4096 x 2048` image, fits a 4-parameter Gaussian + baseline (`A`, `d0`, `sigma`, `FWHM`, `width = 6 * sigma`, refined `profile_snr`, sub-pixel endpoint shift) via Levenberg-Marquardt, and runs a 10-segment continuity check (`persistence`) matching `acstools.findsat_mrt`.

## Outputs

- `results/hubble_trail_mask.fits` — multi-extension `4096 x 2048` 8-bit FITS trail mask (`HDU 1` `MASK,1` for WFC2, `HDU 2` `MASK,2` for WFC1; `1` = confirmed trail within `+/- 3 * sigma`, `0` = clean) with the full input WCS + SIP header cards copied verbatim into each extension.
- `results/hubble_trail_cat.ecsv` — Astropy ECSV 1.0 catalog covering all processed chips (`sci_ext, id, confirmed, theta_deg, rho_px, gauss_amp, gauss_sigma_px, fwhm_px, width_px, profile_snr, mrt_snr, mf_snr, persistence, ray_length, x0_full, y0_full, x1_full, y1_full`).
- `results/hubble_mrt_results.json` and `results/hubble_mrt_benchmark_4k.png` — timing summary and 4K diagnostic plate.

## Validation & Benchmarks

Measured on NVIDIA GeForce RTX 2070 (`sm_75`, CUDA 11.8) and an 8-thread CPU on the same host (`360` angles, `dtheta = 0.5 deg`):

### Head-to-Head vs. `acstools 3.8.2` (`binsize=4`, `ext=4`, 8 CPU processes)

| Exposure | `acstools 3.8.2` (8T) | `hubble-mrt-gpu` (Total / MRT) | Confirmed Trail Comparison (`persistence = 1.0`) |
|---|---:|---:|---|
| `j97006j5q_flc.fits` (`F814W`) | `14.18 s` | `21.8 ms` / `15.2 ms` | `acstools`: `(48.53 deg, -191.45 px)` · GPU: `(48.50 deg, -192.19 px, FWHM 18.5 px)` |
| `jc8m32j5q_flc.fits` (`F606W`, `acstools` test image) | `15.02 s` | `22.2 ms` / `13.2 ms` | Trail A: `(141.35 deg, +313.47 px)` vs `(141.50 deg, +315.0 px)`<br>Trail B: `(74.72 deg, +14.52 px)` vs `(75.00 deg, +14.0 px)` |

### Multi-Resolution Scaling (`j97006j5q_flc.fits`, `ext=4`, `360` angles)

| `binsize` | Grid | GPU MRT / Total | C++ FP64 8T / 1T | CPU FP64 Oracle |
|---:|---|---:|---:|---|
| `4` | `1024 x 512` | `15.22 ms` / `21.75 ms` | `2.23 s` / `7.29 s` | `728` rays, `0` length mismatches, `max_abs = 2.53e-2` e- |
| `2` | `2048 x 1024` | `50.65 ms` / `56.57 ms` | `5.02 s` / `25.21 s` | `1,452` rays, `0` length mismatches, `max_abs = 4.14e-3` e- |
| `1` (unbinned) | `4096 x 2048` | `146.90 ms` / `153.93 ms` | `45.10 s` / `150.69 s` | `2,900` rays, `0` length mismatches, `max_abs = 5.63e-3` e- |

## Build & Run

```bash
# Build, audit FP64_OPS = 0, and run compute-sanitizer memcheck
bash verify_repro.sh

# Process both ACS/WFC chips, run binsize=4/2/1 benchmarks, and export WCS FITS mask + ECSV catalog
./hubble-mrt-gpu --bench-all --out-dir results
python3 scripts/plot_hubble_mrt_4k.py
```

## License

MIT — see [LICENSE](LICENSE).
