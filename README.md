# hubble-mrt-gpu

CUDA C++17 implementation of the Modified Radon Transform (MRT) satellite-trail detector used in STScI's [`acstools.findsat_mrt`](https://github.com/spacetelescope/acstools) (related to [acstools#233](https://github.com/spacetelescope/acstools/issues/233)). Streams Hubble ACS/WFC `_flc.fits` science and data-quality extensions directly from STScI's public S3 bucket via HTTP Range requests without writing raw input files to disk.

![Hubble MRT Benchmark](results/hubble_mrt_benchmark_4k.png)

## Method

- **Input streaming:** Peeks FITS HDU headers via `libcurl` HTTP Range requests and streams only the requested `SCI` (float32) and `DQ` (int16) extensions into RAM, skipping `ERR` extensions (`50.6 MB` streamed for `j97006j5q_flc.fits`).
- **Preprocessing:** Applies the ACS/WFC `DQ` bitmask (`ignore_flags = 4096 | 8192 | 16384`), subtracts exact GPU radix `nanmedian` background, and rebins via `block_reduce(nansum)`.
- **MRT kernel:** Uses a 2D `cudaArray` with `tex2Dgather<float4>` for exact bilinear sampling matching `skimage.transform.warp(order=1)` without allocating rotated 2D images. Exact `nanmedian` along each ray is computed with a two-pass value-quantized histogram (`1.58 KB` shared memory per block) plus warp-level Bitonic sort and an IEEE-754 radix fallback. Compiled for `sm_75` with `FP64_OPS = 0` in SASS.

## Outputs

- `results/hubble_trail_mask.fits` — native `4096 x 2048` 8-bit FITS trail mask (`1` = masked trail, `0` = clean) for narrow persistent trails (`width <= 60` native px, `persistence >= 0.75`).
- `results/hubble_trail_cat.ecsv` — Astropy ECSV 1.0 catalog (`id, theta_deg, rho_px, width_px, snr, persistence, ray_length, x0_full, y0_full, x1_full, y1_full`).
- `results/hubble_mrt_results.json` and `results/hubble_mrt_benchmark_4k.png` — timing summary and diagnostic plate.

## Scope & Limitations

- Processes one ACS chip (`--ext 4` by default) per invocation; pass `--ext 1` for the other chip.
- Skips `ERR` HDUs; noise estimation follows `acstools` MAD scaling on `SCI` rather than variance weighting.
- Trail post-filtering uses a simple cross-sinogram FWHM width and segment persistence check, whereas `acstools.findsat_mrt` additionally runs multi-width matched-filter kernels and Gaussian profile fitting (`photutils`).
- `hubble_trail_mask.fits` writes the pixel mask and basic exposure metadata; it does not yet copy the full input WCS header.

## Validation & Benchmarks

Measured on NVIDIA GeForce RTX 2070 (`sm_75`, CUDA 11.8) and an 8-thread CPU on the same host (`360` angles, `dtheta = 0.5 deg`):

### Head-to-Head vs. `acstools 3.8.2` (`binsize=4`, `ext=4`, 8 CPU processes)

| Exposure | `acstools 3.8.2` (8T) | `hubble-mrt-gpu` (Total / MRT) | Trail Comparison (`persistence = 1.0`) |
|---|---:|---:|---|
| `j97006j5q_flc.fits` (`F814W`) | `14.18 s` | `22.0 ms` / `13.2 ms` | `acstools`: `(48.53 deg, -191.45 px)` · GPU: `(48.50 deg, -192.0 px)` |
| `jc8m32j5q_flc.fits` (`F606W`, `acstools` test image) | `15.02 s` | `22.2 ms` / `13.2 ms` | Trail A: `(141.35 deg, +313.47 px)` vs `(141.50 deg, +315.0 px)`<br>Trail B: `(74.72 deg, +14.52 px)` vs `(75.00 deg, +14.0 px)` |

### Multi-Resolution Scaling (`j97006j5q_flc.fits`, `360` angles)

| `binsize` | Grid | GPU MRT / Total | C++ FP64 8T / 1T | CPU FP64 Oracle |
|---:|---|---:|---:|---|
| `4` | `1024 x 512` | `13.23 ms` / `21.99 ms` | `1.65 s` / `6.20 s` | `728` rays, `0` length mismatches, `max_abs = 2.53e-2` e- |
| `2` | `2048 x 1024` | `44.47 ms` / `48.66 ms` | `4.98 s` / `24.00 s` | `1,452` rays, `0` length mismatches, `max_abs = 4.14e-3` e- |
| `1` (unbinned) | `4096 x 2048` | `147.09 ms` / `152.41 ms` | `31.62 s` / `140.46 s` | `2,900` rays, `0` length mismatches, `max_abs = 5.63e-3` e- |

## Build & Run

```bash
# Build, audit FP64_OPS = 0, and run compute-sanitizer memcheck
bash verify_repro.sh

# Run full binsize=4, 2, 1 benchmark and export FITS mask + ECSV catalog
./hubble-mrt-gpu --bench-all --out-dir results
python3 scripts/plot_hubble_mrt_4k.py
```

## License

MIT — see [LICENSE](LICENSE).
