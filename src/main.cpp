// main.cpp — hubble-mrt-gpu CLI entry point & multi-resolution benchmark + JSON/binary exporter
#include "mrt_types.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

using namespace hubblemrt;

static std::string json_esc(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c >= 0x20) out.push_back(static_cast<char>(c));
    }
    return out;
}

int main(int argc, char** argv) {
    // NASA's EXACT official findsat_mrt documentation Hubble ACS/WFC satellite-trail example: j97006j5q_flc.fits (ext=4)!
    std::string s3_url = "https://stpubdata.s3.amazonaws.com/hst/public/j970/j97006j5q/j97006j5q_flc.fits";
    int sci_ext = 4;
    int binsize = 4;
    float dtheta = 0.5f;
    bool bench_all_bins = false;
    std::string out_dir = "results";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--url") == 0 && i + 1 < argc) s3_url = argv[++i];
        else if (std::strcmp(argv[i], "--ext") == 0 && i + 1 < argc) sci_ext = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--binsize") == 0 && i + 1 < argc) binsize = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dtheta") == 0 && i + 1 < argc) dtheta = static_cast<float>(std::atof(argv[++i]));
        else if (std::strcmp(argv[i], "--bench-all") == 0) bench_all_bins = true;
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
    }

    std::printf("===========================================================================\n");
    std::printf("  hubble-mrt-gpu — Pure-CUDA Hubble ACS Modified Radon Satellite-Trail Hunter\n");
    std::printf("  Addressing NASA/STScI acstools#233 | Zero-Disk S3 Streaming | FP64_OPS = 0\n");
    std::printf("===========================================================================\n");

    HstImageHost img;
    if (!stream_hst_acs_s3(s3_url, sci_ext, img)) {
        std::fprintf(stderr, "Failed to stream Hubble ACS FITS from STScI S3.\n");
        return 1;
    }

    std::vector<int> bins_to_run = bench_all_bins ? std::vector<int>{4, 2, 1} : std::vector<int>{binsize};
    std::vector<MrtRunResult> runs;
    MrtRunResult primary_res;
    int primary_bs = binsize;

    for (int bs : bins_to_run) {
        MrtConfig cfg;
        cfg.binsize    = bs;
        cfg.dtheta_deg = dtheta;
        cfg.min_length = (bs == 4) ? 50 : ((bs == 2) ? 100 : 200);
        cfg.snr_thresh = 6.0f;

        std::printf("\n--- Running Pure-CUDA MRT (binsize=%d -> %dx%d, %d angles, dtheta=%.2f deg) ---\n",
                    bs, img.width / bs, img.height / bs, static_cast<int>(180.0f / dtheta), dtheta);
        MrtRunResult r;
        if (!run_hubble_mrt_gpu(img, cfg, r)) {
            std::fprintf(stderr, "GPU MRT failed for binsize=%d\n", bs);
            return 1;
        }
        std::printf("  Preproc (DQ+Med+Rebin): %7.2f ms | Fused MRT GPU: %7.2f ms | SNR Stats: %5.2f ms | TOTAL GPU: %7.2f ms\n",
                    r.preproc_ms, r.mrt_gpu_ms, r.stats_gpu_ms, r.total_gpu_ms);
        std::printf("  Native C++ CPU Est    : 1T = %8.1f ms (%.1fx) | 8T = %8.1f ms (%.1fx) | vs STScI Python (~13,000 ms): %.0fx!\n",
                    r.cpu_1t_est_ms, r.speedup_vs_1t, r.cpu_8t_est_ms, r.speedup_vs_8t,
                    13000.0 / std::max(0.1, r.total_gpu_ms));
        std::printf("  Exact CPU FP64 Oracle : %d rays checked | len_mismatches=%d | max_abs_err=%.3e\n",
                    r.oracle_rays_checked, r.oracle_len_mismatches, r.oracle_max_abs_err);
        std::printf("  Detected Trails       : %zu (bg_med=%.2f, img_std=%.2f, mrt_med=%.3f)\n",
                    r.trails.size(), r.bg_median, r.image_stddev, r.mrt_median);
        for (const auto& t : r.trails) {
            std::printf("    Trail #%d: SNR=%6.1f | theta=%5.1f deg, rho=%+7.1f px | len=%4d | persist=%4.0f%% | full_px=(%.0f,%.0f)->(%.0f,%.0f)\n",
                        t.id, t.snr, t.theta_deg, t.rho_px, t.ray_length, t.persistence * 100.0f,
                        t.x0_full, t.y0_full, t.x1_full, t.y1_full);
        }
        if (bs == primary_bs || runs.empty()) primary_res = r;
        runs.push_back(std::move(r));
    }

    // Export primary binned image + MRT SNR sinogram binary for 4K visualization
    {
        std::ofstream f(out_dir + "/hubble_binned_img.bin", std::ios::binary);
        uint32_t hdr[2] = {static_cast<uint32_t>(primary_res.bin_w), static_cast<uint32_t>(primary_res.bin_h)};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(primary_res.binned_img.data()), primary_res.binned_img.size() * sizeof(float));
    }
    {
        std::ofstream f(out_dir + "/hubble_mrt_snr.bin", std::ios::binary);
        uint32_t hdr[2] = {static_cast<uint32_t>(primary_res.pad_p), static_cast<uint32_t>(primary_res.n_theta)};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(primary_res.mrt_snr.data()), primary_res.mrt_snr.size() * sizeof(float));
    }

    // Export structured JSON summary
    {
        std::ofstream f(out_dir + "/hubble_mrt_results.json");
        f << std::fixed << std::setprecision(4);
        f << "{\n"
          << "  \"dataset\": \"" << json_esc(img.dataset) << "\",\n"
          << "  \"s3_url\": \"" << json_esc(img.url) << "\",\n"
          << "  \"object\": \"" << json_esc(img.object_name) << "\",\n"
          << "  \"filter\": \"" << json_esc(img.filter_name) << "\",\n"
          << "  \"date_obs\": \"" << json_esc(img.date_obs) << "\",\n"
          << "  \"sci_ext\": " << img.sci_ext << ",\n"
          << "  \"exptime_s\": " << img.exptime_s << ",\n"
          << "  \"native_shape\": [" << img.height << ", " << img.width << "],\n"
          << "  \"stream_mb\": " << (img.bytes_streamed / 1e6) << ",\n"
          << "  \"raw_disk_gb\": 0.0,\n"
          << "  \"stream_ms\": " << img.stream_ms << ",\n"
          << "  \"primary_binsize\": " << primary_bs << ",\n"
          << "  \"benchmarks\": [\n";
        for (size_t i = 0; i < runs.size(); ++i) {
            const auto& r = runs[i];
            f << "    {\"binsize\": " << bins_to_run[i]
              << ", \"shape\": [" << r.bin_h << ", " << r.bin_w << "]"
              << ", \"pad_p\": " << r.pad_p << ", \"n_theta\": " << r.n_theta
              << ", \"h2d_ms\": " << r.h2d_ms
              << ", \"preproc_ms\": " << r.preproc_ms
              << ", \"mrt_gpu_ms\": " << r.mrt_gpu_ms
              << ", \"stats_gpu_ms\": " << r.stats_gpu_ms
              << ", \"total_gpu_ms\": " << r.total_gpu_ms
              << ", \"d2h_ms\": " << r.d2h_ms
              << ", \"cpu_1t_est_ms\": " << r.cpu_1t_est_ms
              << ", \"cpu_8t_est_ms\": " << r.cpu_8t_est_ms
              << ", \"speedup_vs_1t\": " << r.speedup_vs_1t
              << ", \"speedup_vs_8t\": " << r.speedup_vs_8t
              << ", \"oracle_rays\": " << r.oracle_rays_checked
              << ", \"oracle_len_mismatches\": " << r.oracle_len_mismatches
              << ", \"oracle_max_abs_err\": " << std::scientific << r.oracle_max_abs_err << std::fixed
              << ", \"n_trails\": " << r.trails.size() << "}" << (i + 1 < runs.size() ? "," : "") << "\n";
        }
        f << "  ],\n  \"trails\": [\n";
        for (size_t i = 0; i < primary_res.trails.size(); ++i) {
            const auto& t = primary_res.trails[i];
            f << "    {\"id\": " << t.id << ", \"snr\": " << t.snr
              << ", \"theta_deg\": " << t.theta_deg << ", \"rho_px\": " << t.rho_px
              << ", \"ray_length\": " << t.ray_length << ", \"persistence\": " << t.persistence
              << ", \"mrt_val\": " << t.mrt_val << ", \"peak_flux\": " << t.peak_flux
              << ", \"x0_bin\": " << t.x0_bin << ", \"y0_bin\": " << t.y0_bin
              << ", \"x1_bin\": " << t.x1_bin << ", \"y1_bin\": " << t.y1_bin
              << ", \"x0_full\": " << t.x0_full << ", \"y0_full\": " << t.y0_full
              << ", \"x1_full\": " << t.x1_full << ", \"y1_full\": " << t.y1_full
              << "}" << (i + 1 < primary_res.trails.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }

    std::printf("\n[done] Wrote %s/hubble_mrt_results.json + binary visualization arrays\n", out_dir.c_str());
    return 0;
}
