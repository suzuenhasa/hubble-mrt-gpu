> [!WARNING]
> **Experimental Pure-CUDA Research Prototype — Not Officially Endorsed by NASA or STScI.**
>
> `hubble-mrt-gpu` is an independent open-science pure-CUDA implementation of the **Modified Radon Transform (`MRT`)** satellite-trail algorithm from NASA/STScI's [`spacetelescope/acstools`](https://github.com/spacetelescope/acstools) (`findsat_mrt` / `utils_findsat_mrt`), built to address performance bottleneck issue [`spacetelescope/acstools#233`](https://github.com/spacetelescope/acstools/issues/233).

# `hubble-mrt-gpu` — Zero-Disk Pure-CUDA Hubble ACS Modified Radon Transform (`MRT`) Satellite-Trail Detector

In [`spacetelescope/acstools#233`](https://github.com/spacetelescope/acstools/issues/233) (*"Improve speed of `findsat_mrt` routine"*), STScI Hubble ACS maintainers reported **`15–30 seconds` per image** on 8 CPU threads (reduced to **`~10–13.4 s/image`** with `bottleneck` and stalled on Python `multiprocessing.shared_memory`), while ACS team lead `@nagrogin` explicitly asked about a GPU execution path to process the entire Hubble ACS archive.

**`hubble-mrt-gpu`** solves the bottleneck from first principles in **100% pure CUDA C++17** (`sm_75`, **`FP64_OPS = 0`** verified via `cuobjdump --dump-sass`, Dekker `df64` hi-lo coordinates, zero Python/NumPy/CuPy runtime dependencies, zero `cudaMallocHost`, **`0.00 GB` raw disk**):

1. **Zero-Disk STScI Public AWS S3 HTTP Range Streamer (`src/stream_hst_s3.cpp`):**
   - Peeks FITS HDU headers via HTTP `Range` requests on anonymous STScI S3 (`https://stpubdata.s3.amazonaws.com/hst/public/...`), skips both `33.55 MB` `ERR` HDUs completely (`67.1 MB` skipped!), and streams **only** `SCI` (`4096 × 2048` float32) + `DQ` (`4096 × 2048` int16) straight into RAM (`50.6 MB` streamed, `0.00 GB` disk).
2. **Exact NASA `WfcWrapper` GPU Preprocessing (`Kernel 1`):**
   - Applies Hubble ACS DQ bitmask (`ignore_flags = 4096 | 8192 | 16384`), computes exact IEEE-754 `nanmedian` background via 4-pass `O(N)` GPU radix histograms, subtracts background, and performs `block_reduce(nansum)` rebinning (`binsize = 4, 2, 1`) completely resident in VRAM.
3. **Zero-Allocation Fused Bilinear-Warp + Exact IEEE-754 Radix `nanmedian` MRT (`Kernel 2`):**
   - Eliminates `skimage.transform.warp`'s 360 full rotated 2D image allocations (`~24 GB` RAM churn) completely!
   - Each CUDA threadblock analytically clips its `(rho, theta)` ray to the unpadded `H × W` image, evaluates exact `skimage.transform.warp(order=1, mode='constant', cval=NaN)` bilinear samples in `df64` rotated coordinates, and computes the **bit-exact IEEE-754 `nanmedian`** in `O(L)` via 4-pass 8-bit shared-memory radix selection (with a zero-overflow streaming fallback for full native `4096 × 2048` chords up to `4,580` pixels!).
4. **Exact STScI `TrailFinder` SNR Sinogram & Trail Endpoint Extraction (`Kernel 3`):**
   - Computes `image_mad`, `image_stddev = image_mad / 0.67449`, `mrt_err = 1.25 * image_stddev / sqrt(length)`, 2D `SNR(rho, theta)` sinogram, exact `streak_endpoints(rho, -theta, shape)`, and cross-streak continuity persistence.

![Hubble ACS Modified Radon Transform Satellite-Trail Detection & Multi-Resolution GPU Benchmark](results/hubble_mrt_benchmark_4k.png)

---

## Multi-Resolution Benchmark & Verification (NVIDIA RTX 2070, `sm_75`)

Tested on NASA's exact official `findsat_mrt` documentation Hubble ACS/WFC exposure **`j97006j5q_flc.fits`** (Galaxy Cluster **`MACS J0717.5+3745`**, `F814W`, `670 s`, `HDU 4 SCI + HDU 6 DQ`, `360` angles `Δθ = 0.5°`):

| Resolution (`binsize`) | Pure-CUDA MRT (`Kernel 2`) | **Total GPU** (`Preproc + MRT + SNR`) | Native C++ FP64 CPU (`8T` / `1T`) | Speedup vs `8T` C++ / `1T` C++ / STScI `8T` Python (`~13.4 s`) | CPU FP64 Oracle (`len_mism` / `max_abs_err`) | Primary Trail #1 SNR |
|---|---:|---:|---:|---:|---:|---:|
| **`binsize = 4` (`1024 × 512`)** | **`47.83 ms`** | **`52.85 ms`** | `1.03 s` / `5.80 s` | **`21.5×`** / **`121.3×`** / **`~253×`** | `728` rays: **`0`** / `2.44e-02` e⁻ (`5e-8` rel) | **`2,836.2σ`** (`48.5°`, `100%`) |
| **`binsize = 2` (`2048 × 1024`)** | **`133.32 ms`** | **`136.79 ms`** | `4.74 s` / `24.22 s` | **`35.6×`** / **`181.7×`** / **`~98×`** | `1,452` rays: **`0`** / `3.86e-03` e⁻ | **`4,130.2σ`** (`48.5°`, `100%`) |
| **`binsize = 1` (`4096 × 2048` FULL RES!)** | **`839.37 ms`** | **`842.88 ms`** | `35.04 s` / `144.49 s` | **`41.7×`** / **`172.1×`** / **`~16×`** | `2,900` rays: **`0`** / `2.33e-03` e⁻ | **`2,903.7σ`** (`48.5°`, `100%`) |

- **SASS & Memory Audit:** **`0` compiler warnings (`-Wall -Wextra`)**, **`FP64_OPS = 0`** verified via `cuobjdump --dump-sass`, **`compute-sanitizer --tool memcheck = 0 errors`**.
- **Archive-Scale Throughput:** At `52.85 ms` per chip (`~18.9` Hubble ACS chips/sec on a single consumer RTX 2070), an entire `100,000`-chip Hubble ACS archive scan takes **`~1.5 hours` of GPU compute** instead of **`~15.5 days`** on 8-core Python!

---

## Build, Verify & Run

```bash
# 1. Build (0 warnings), verify FP64_OPS = 0, and run compute-sanitizer memcheck on live Hubble S3 data
bash verify_repro.sh

# 2. Run full 3-resolution benchmark (binsize = 4, 2, 1) on NASA's j97006j5q_flc.fits (0.00 GB raw disk!)
./hubble-mrt-gpu --bench-all --binsize 4 --out-dir results

# 3. Render 4K publication plate (results/hubble_mrt_benchmark_4k.png)
python3 scripts/plot_hubble_mrt_4k.py
```

## License & Data Attribution
- **Code:** MIT License ([LICENSE](LICENSE)).
- **Public Space Telescope Data:** NASA / ESA / STScI Hubble Space Telescope ACS/WFC Public Archive (`s3://stpubdata/hst/public/`).
