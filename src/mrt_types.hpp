#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace hubblemrt {

struct HstImageHost {
    std::string url;
    std::string dataset;
    std::string instrument;
    std::string object_name;
    std::string filter_name;
    std::string date_obs;
    std::string expflag;
    std::string scan_typ;
    bool        mtflag       = false;
    int         sci_ext      = 4; // 1 (WFC2) or 4 (WFC1) — STScI acstools example uses ext=4!
    double      exptime_s    = 0.0;
    double      ra_targ      = 0.0;
    double      dec_targ     = 0.0;
    int         width        = 0;
    int         height       = 0;
    uint64_t    bytes_streamed = 0;
    uint64_t    file_total_bytes = 0;
    double      stream_ms    = 0.0;
    std::vector<uint8_t> raw_sci_be; // Raw big-endian float32 FITS bytes directly from S3 (swapped on GPU!)
    std::vector<uint8_t> raw_dq_be;  // Raw big-endian int16 FITS bytes directly from S3 (swapped on GPU!)
    std::vector<float>   sci; // Optional host FP32 fallback (empty in zero-CPU-touch streaming mode)
    std::vector<int16_t> dq;  // Optional host int16 fallback (empty in zero-CPU-touch streaming mode)
    std::vector<std::string> wcs_cards; // Verbatim 80-byte WCS/SIP/metadata FITS cards from input SCI HDU
};

struct MrtConfig {
    int   binsize       = 4;       // 4 (1024x512), 2 (2048x1024), or 1 (native 4096x2048!)
    float dtheta_deg    = 0.5f;    // STScI default: np.arange(0, 180, 0.5) -> 360 angles!
    int   min_length    = 25;      // Minimum valid pixels along ray
    float snr_thresh    = 6.0f;    // Detection SNR threshold in MRT sinogram
    float max_width_px  = 150.0f;  // Maximum Gaussian 6*sigma trail width in native pixels (75 px @ 2x2)
    uint16_t dq_ignore_mask = 4096u | 8192u | 16384u; // Exact NASA WfcWrapper default!
    bool  use_brady_frt = true;    // True O(N^2 log N) Huber-Clipped Radix-4 Brady FRT (20x+ faster than O(N^3) MRT!)
    bool  run_oracle    = true;    // Run exact CPU FP64 oracle & 1T/8T CPU timing (disable in batch mode)
    bool  copy_arrays   = true;    // Copy binned image / sinogram arrays back to host
};

struct TrailDetection {
    int   id            = 0;
    int   sci_ext       = 4;    // Input SCI HDU index (1 = WFC2, 4 = WFC1)
    int   rho_idx       = 0;
    int   theta_idx     = 0;
    float rho_px        = 0.0f; // Binned-image rho offset from center
    float theta_deg     = 0.0f; // Angle in [0, 180)
    float mrt_val       = 0.0f; // Median Radon intensity (electrons / binned px)
    float mrt_err       = 0.0f; // 1.25 * image_stddev / sqrt(length)
    float snr           = 0.0f; // (mrt_val - med_mrt) / mrt_err
    float mf_snr        = 0.0f; // Multi-width matched-filter peak SNR on GPU sinogram
    float mf_width_px   = 0.0f; // Best-matching matched-filter scale (native px)
    float gauss_amp     = 0.0f; // Fitted 1D Gaussian amplitude on native 4096x2048 image (e-)
    float gauss_sigma_px = 0.0f;// Fitted 1D Gaussian sigma (native px)
    float fwhm_px       = 0.0f; // 2.35482 * gauss_sigma_px (native px)
    float width_px      = 0.0f; // 6.0 * gauss_sigma_px (exact acstools 2 * 3*sigma trail width)
    float profile_snr   = 0.0f; // Re-estimated native image-space SNR (gauss_amp / baseline_rms)
    float fit_rms       = 0.0f; // Gaussian profile fit residual RMS (e-)
    bool  confirmed     = false;// Passed Gaussian width, profile SNR, and segment persistence checks
    int   ray_length    = 0;    // Number of valid pixels along ray
    float x0_full       = 0.0f; // Native 4096x2048 pixel endpoints (sub-pixel Gaussian refined)
    float y0_full       = 0.0f;
    float x1_full       = 0.0f;
    float y1_full       = 0.0f;
    float x0_bin        = 0.0f; // Binned pixel endpoints
    float y0_bin        = 0.0f;
    float x1_bin        = 0.0f;
    float y1_bin        = 0.0f;
    float persistence   = 0.0f; // Fraction of trail segments passing native-space continuity check
    float peak_flux     = 0.0f; // Median flux along streak on unbinned image
    float len_full_px   = 0.0f; // Native-resolution streak length in pixels
    float bad_dq_frac   = 0.0f; // Fraction of streak pixels flagged bad/saturated in DQ
    float seg_ratio     = 0.0f; // Max-to-median segment flux ratio (uniformity check vs diffraction spikes)
    float seg_cv        = 0.0f; // Robust MAD/median of segment fluxes
    float seg_slope     = 0.0f; // End-to-end monotonic brightness ratio (first-3 vs last-3 segments)
    int   parallel_peaks = 0;   // Distinct parallel sinogram peaks at same angle (trailed-star / drift detector)
    float frangi_score  = 0.0f; // Mean 2D multi-scale Hessian Frangi ridgeness along the MRT trail
    int   reject_flags  = 0;    // Bitmask: 1=edge/short, 2=bleed, 4=low_snr/diffuse, 8=mt/trailed, 16=spike, 32=low_pers
    bool  dense_refined = false;// True if adaptive high-density (up to 1024-sample) GPU profile pass ran
    float pass1_psnr    = 0.0f; // Pass-1 (128-sample) profile SNR before dense refinement
    int   pass1_rflg    = 0;    // Pre-refinement diagnostic flag (0=unrefined)
};

struct CurvedArcDetection {
    int   id            = 0;
    int   sci_ext       = 4;
    int   npix_bin      = 0;
    float span_full_px  = 0.0f; // Native chord span (px)
    float sagitta_px    = 0.0f; // Peak bowing height from straight chord (native px)
    float bend_deg      = 0.0f; // Total smooth tangent-angle bend end-to-end (deg)
    float fit_rms_px    = 0.0f; // Parabola ribbon fit RMS (native px)
    float tang_agree    = 0.0f; // Fraction of arc pixels whose Hessian tangent agrees with fitted curve
    float mean_frangi   = 0.0f; // Mean 2D Frangi ridgeness along arc
    float x0_full       = 0.0f; // Bounding/endpoint coordinates (native px)
    float y0_full       = 0.0f;
    float x1_full       = 0.0f;
    float y1_full       = 0.0f;
};

struct MrtRunResult {
    int   bin_w          = 0;
    int   bin_h          = 0;
    int   pad_p          = 0;
    int   n_theta        = 0;
    float bg_median      = 0.0f;
    float image_mad      = 0.0f;
    float image_stddev   = 0.0f;
    float mrt_median     = 0.0f;
    // Coherent PSF star-trailing diagnostics (moving-target / gyro-drift detector)
    int   psf_n_stars    = 0;
    float psf_coh_e      = 0.0f;
    float psf_coh_theta  = 0.0f;
    // Timings
    double h2d_ms        = 0.0;
    double preproc_ms    = 0.0;
    double mrt_gpu_ms    = 0.0;
    double stats_gpu_ms  = 0.0;
    double frangi_gpu_ms = 0.0;
    double total_gpu_ms  = 0.0;
    double d2h_ms        = 0.0;
    // Exact CPU FP64 Oracle & Multi-Thread Benchmark
    int    oracle_rays_checked    = 0;
    int    oracle_rays_equal_len  = 0;
    int    oracle_rays_evaluated  = 0;
    int    oracle_len_diff1       = 0;
    int    oracle_len_mismatches  = 0;
    float  oracle_max_abs_err     = 0.0f;
    double cpu_1t_est_ms         = 0.0;
    double cpu_8t_est_ms         = 0.0;
    double speedup_vs_1t         = 0.0;
    double speedup_vs_8t         = 0.0;
    // Outputs (compact host copies for plotting / verification)
    std::vector<float> binned_img;  // [bin_h * bin_w]
    std::vector<float> mrt_sino;    // [pad_p * n_theta]
    std::vector<int32_t> mrt_len;   // [pad_p * n_theta]
    std::vector<float> mrt_snr;     // [pad_p * n_theta]
    std::vector<TrailDetection> trails;
    std::vector<CurvedArcDetection> curved_arcs;
};

// Zero-disk STScI Public S3 FITS Range Streamer + Local FITS Loader (loads ONLY target SCI + DQ HDUs!)
bool stream_hst_acs_s3(const std::string& s3_url, int sci_ext, HstImageHost& out);
bool stream_hst_acs_s3_multi(const std::string& s3_url, const std::vector<int>& sci_exts,
                             std::vector<HstImageHost>& out_chips, bool quiet = false, int range_threads = 4);
bool load_hst_fits_local_multi(const std::string& fits_path, const std::vector<int>& sci_exts,
                               std::vector<HstImageHost>& out_chips, bool quiet = false);

// Pure-CUDA O(N^2 log N) Radix-4 Brady FRT + Exact Native Verification (default) & O(N^3) Exact MRT Oracle
bool run_hubble_mrt_gpu(const HstImageHost& img, const MrtConfig& cfg, MrtRunResult& res);
bool run_hubble_brady_gpu(const HstImageHost& img, const MrtConfig& cfg, MrtRunResult& res);

} // namespace hubblemrt
