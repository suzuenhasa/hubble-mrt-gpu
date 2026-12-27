#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace hubblemrt {

struct HstImageHost {
    std::string url;
    std::string dataset;
    std::string object_name;
    std::string filter_name;
    std::string date_obs;
    int         sci_ext      = 4; // 1 (WFC2) or 4 (WFC1) — STScI acstools example uses ext=4!
    double      exptime_s    = 0.0;
    double      ra_targ      = 0.0;
    double      dec_targ     = 0.0;
    int         width        = 0;
    int         height       = 0;
    uint64_t    bytes_streamed = 0;
    uint64_t    file_total_bytes = 0;
    double      stream_ms    = 0.0;
    std::vector<float>   sci; // [height * width] big-endian decoded to host FP32
    std::vector<int16_t> dq;  // [height * width] big-endian decoded to host int16
};

struct MrtConfig {
    int   binsize       = 4;       // 4 (1024x512), 2 (2048x1024), or 1 (native 4096x2048!)
    float dtheta_deg    = 0.5f;    // STScI default: np.arange(0, 180, 0.5) -> 360 angles!
    int   min_length    = 25;      // Minimum valid pixels along ray
    float snr_thresh    = 6.0f;    // Detection SNR threshold in MRT sinogram
    uint16_t dq_ignore_mask = 4096u | 8192u | 16384u; // Exact NASA WfcWrapper default!
};

struct TrailDetection {
    int   id            = 0;
    int   rho_idx       = 0;
    int   theta_idx     = 0;
    float rho_px        = 0.0f; // Binned-image rho offset from center
    float theta_deg     = 0.0f; // Angle in [0, 180)
    float mrt_val       = 0.0f; // Median Radon intensity (electrons / binned px)
    float mrt_err       = 0.0f; // 1.25 * image_stddev / sqrt(length)
    float snr           = 0.0f; // (mrt_val - med_mrt) / mrt_err
    int   ray_length    = 0;    // Number of valid pixels along ray
    float x0_full       = 0.0f; // Native 4096x2048 pixel endpoints
    float y0_full       = 0.0f;
    float x1_full       = 0.0f;
    float y1_full       = 0.0f;
    float x0_bin        = 0.0f; // Binned pixel endpoints
    float y0_bin        = 0.0f;
    float x1_bin        = 0.0f;
    float y1_bin        = 0.0f;
    float persistence   = 0.0f; // Fraction of ray bins above +2 sigma (distinguishes real trails vs bright stars!)
    float peak_flux     = 0.0f; // Median flux along streak on unbinned image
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
    // Timings
    double h2d_ms        = 0.0;
    double preproc_ms    = 0.0;
    double mrt_gpu_ms    = 0.0;
    double stats_gpu_ms  = 0.0;
    double total_gpu_ms  = 0.0;
    double d2h_ms        = 0.0;
    // Exact CPU FP64 Oracle & Multi-Thread Benchmark
    int    oracle_rays_checked   = 0;
    int    oracle_len_mismatches = 0;
    float  oracle_max_abs_err    = 0.0f;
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
};

// Zero-disk STScI Public S3 FITS Range Streamer (streams ONLY target SCI + DQ HDUs!)
bool stream_hst_acs_s3(const std::string& s3_url, int sci_ext, HstImageHost& out);

// Pure-CUDA Zero-Allocation Fused Modified Radon Transform + Exact CPU FP64 Oracle
bool run_hubble_mrt_gpu(const HstImageHost& img, const MrtConfig& cfg, MrtRunResult& res);

} // namespace hubblemrt
