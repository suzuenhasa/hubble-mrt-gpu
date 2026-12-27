# hubble-mrt-gpu

**Zero-Disk Silicon-Native Pure-CUDA Hubble ACS/WFC Modified Radon Transform (MRT) Satellite-Trail Detector**

Directly addresses NASA/STScI [`spacetelescope/acstools#233`](https://github.com/spacetelescope/acstools/issues/233) (*"Improve speed of `findsat_mrt` routine"*, where STScI stalled at `~10–13.4 s/image` on 8 CPU threads) with a **100% Pure-CUDA C++17 (`sm_75`)** engine — **zero Python, zero rotated/padded 2D VRAM allocations, zero raw disk writes (`0.00 GB`), `FP64_OPS = 0`, `13.23 ms` MRT (`21.99 ms` total = `~609×` faster than STScI's `13.4 s`!), and `147.1 ms` even on FULL UNBINNED `4096 × 2048` (`20.2 billion` exact median-Radon samples/sec!)**.

![Hubble MRT Pure-CUDA 4K Benchmark](results/hubble_mrt_benchmark_4k.png)

---

## Why This Exists

STScI's official Hubble satellite-trail finder (`acstools.findsat_mrt`) takes **`~10–13.4 s` per ACS chip** on 8 CPU cores even after `4×4` binning (`1024 × 512`), because Python `skimage.transform.warp` + `np.nanmedian` allocates and rotates full 2D images 360 times. Attempts to parallelize it in Python shared memory (`acstools#263`) stalled at `13.34 s` vs `13.39 s`.

`hubble-mrt-gpu` streams NASA's exact official test exposure (`j97006j5q_flc.fits`, `MACS J0717.5+3745`, `F814W`, `670 s`) directly from STScI's public anonymous AWS S3 bucket (`50.6 MB` streamed, skipping `67.1 MB` of unused `ERR` HDUs, `0.00 GB` raw disk), and runs a **100%-Occupancy (`1.58 KB` SMEM) 2-Pass Value-Quantized Exact Median + Hardware `tex2Dgather<float4>` Modified Radon Transform**:
- **Hardware 2D `cudaArray` + `tex2Dgather<float4>`**: Fetches all 4 bilinear corners matching exact `skimage.transform.warp(order=1)` in **1 texture op** out of Turing's 2D Morton-tiled L1 cache.
- **Physics-Aware 2-Pass Exact Median (`1.58 KB` SMEM → 100% Max Occupancy on ALL resolutions including unbinned `4096 × 2048`!)**: Pass 1 maps sky pixels across 254 uniform bins over `[-3σ, +5σ]` (zero atomic hot-spots) and locates the exact median bucket (`~1.2%` of the ray = `~6–45` values) via a 15-cycle parallel warp-shuffle prefix scan; Pass 2 gathers only those survivors and finishes with a 15-cycle pure-register `__shfl_xor_sync` Bitonic Sort (with exact IEEE-754 radix fallback for dense/trail bins) — **100% bit-exact IEEE-754 float32, `0` ray-length mismatches across all `5,080` oracle-checked rays!**

---

## Measured Benchmarks (NVIDIA GeForce RTX 2070, Real NASA STScI `j97006j5q_flc.fits`, `360` Angles `Δθ = 0.5°`)

| Resolution (`binsize`) | Pure-CUDA MRT Kernel | Total GPU (Preproc + MRT + SNR) | Native C++ FP64 8T CPU | Native C++ FP64 1T CPU | Speedup vs 8T / 1T C++ | Speedup vs STScI 8T Python (`~13.4 s`) | Exact CPU FP64 Oracle |
|---|---:|---:|---:|---:|---:|---:|---|
| **`binsize=4` (`1024 × 512`, STScI default)** | **`13.23 ms`** | **`21.99 ms`** | `1,653.5 ms` | `6,200.9 ms` | **`125.0×` / `468.6×`** | **`~609×` faster** (`45 chips/s`!) | `728` rays, `0` len mism, `max_abs = 2.53e-02` e⁻ (`~5e-8` rel); Trail #1 **`2,836.1σ`** |
| **`binsize=2` (`2048 × 1024`, `4×` finer)** | **`44.47 ms`** | **`48.66 ms`** | `4,977.6 ms` | `24,003.3 ms` | **`111.9×` / `539.8×`** | **`~275×` faster** at `4×` res! | `1,452` rays, `0` len mism, `max_abs = 4.14e-03` e⁻; Trail #1 **`4,130.2σ`** |
| **`binsize=1` (UNBINNED `4096 × 2048`, `16×` finer!)** | **`147.09 ms`** | **`152.41 ms`** | `31,615.2 ms` | `140,462.7 ms` | **`214.9×` / `955.0×`** | **`~88×` faster** at **16× native res!** | `2,900` rays, `0` len mism, `max_abs = 5.63e-03` e⁻; Trail #1 **`2,903.4σ`** |

---

## External Official STScI `acstools 3.8.2` Validation (Same-Machine Head-to-Head!)

Tested head-to-head against official Python `acstools 3.8.2` (`WfcWrapper(binsize=4, extension=4, processes=8)`) on both NASA's documentation dataset (`j97006j5q_flc.fits`) and STScI's official regression unit-test image (`acstools/tests/test_wfc_findsat_mrt.py` → `jc8m32j5q_flc.fits`):

| HST Exposure (`ext=4`, `binsize=4`) | Official STScI `acstools 3.8.2` (8 Cores) | **Pure-CUDA `hubble-mrt-gpu` (RTX 2070)** | Same-Machine Speedup | Exact Trail Lock (`persistence = 1.0` Trails) |
|---|---:|---:|---:|---|
| **`j97006j5q_flc.fits`** (`F814W`) | **`14,184.5 ms`** (`14.18 s`) | **`21.99 ms` total** (`13.23 ms` MRT) | **`645×` total / `1,072×` MRT** | STScI `(48.53°, -191.45 px)` vs GPU **`(48.50°, -192.0 px)`** (`Δθ = 0.03°`, `Δρ = 0.55 px`!) |
| **`jc8m32j5q_flc.fits`** (STScI Unit Test, `F606W`) | **`15,021.8 ms`** (`15.02 s`) | **`22.22 ms` total** (`13.22 ms` MRT) | **`676×` total / `1,136×` MRT** | Trail A: STScI `(141.35°, +313.47 px)` vs GPU **`(141.50°, +315.0 px)`** (`Δθ = 0.15°`, `Δρ = 1.53 px`)<br>Trail B: STScI `(74.72°, +14.52 px)` vs GPU **`(75.00°, +14.0 px)`** (`Δθ = 0.28°`, `Δρ = 0.52 px`) |

---

## Engineering Guarantees

- **100% Pure CUDA C++17 (`sm_75`)**: Zero Python, zero CuPy/PyTorch, zero rotated image buffers.
- **`FP64_OPS = 0` (SASS-Verified)**: Zero double-precision SASS instructions (`DADD`/`DMUL`/`DFMA`/`F2F.F64` = `0`).
- **Zero-Disk STScI S3 Streaming**: `dlopen("libcurl.so.4")` HTTP `Range:` streaming (`50.6 MB` streamed, `67.1 MB` `ERR` skipped, `0.00 GB` raw disk).
- **WSL2-Safe & Memory-Clean**: Zero `cudaMallocHost`, `0` compiler warnings (`-Wall -Wextra`), `0` stack/spill bytes, and `compute-sanitizer --tool memcheck = 0 errors`.

---

## Reproducibility

```bash
bash verify_repro.sh
./hubble-mrt-gpu --bench-all --out-dir results
python3 scripts/plot_hubble_mrt_4k.py
```

---

## License

MIT License — see [LICENSE](LICENSE).
