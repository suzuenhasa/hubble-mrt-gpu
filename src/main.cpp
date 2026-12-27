// main.cpp — hubble-mrt-gpu CLI entry point, dual-chip ACS/WFC MRT + Gaussian profile fitting + WCS FITS/ECSV export
#include "mrt_types.hpp"
#include "fits_writer.hpp"
#include <algorithm>
#include <cmath>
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
    // NASA's official findsat_mrt Hubble ACS/WFC satellite-trail example: j97006j5q_flc.fits
    std::string s3_url = "https://stpubdata.s3.amazonaws.com/hst/public/j970/j97006j5q/j97006j5q_flc.fits";
    int sci_ext = 0; // 0 = process BOTH ACS/WFC chips (HDU 1 WFC2 + HDU 4 WFC1); or pass --ext 1 / --ext 4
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
    std::printf("  Dual-Chip ACS/WFC | Matched Filter + Gaussian Profile Fit | FP64_OPS = 0\n");
    std::printf("===========================================================================\n");

    std::vector<int> exts_to_run = (sci_ext > 0) ? std::vector<int>{sci_ext} : std::vector<int>{1, 4};
    std::vector<HstImageHost> chips;
    if (!stream_hst_acs_s3_multi(s3_url, exts_to_run, chips) || chips.empty()) {
        std::fprintf(stderr, "Failed to stream Hubble ACS FITS from STScI S3.\n");
        return 1;
    }

    // Choose primary chip for multi-resolution scaling benchmark & 4K sinogram export (ext=4 if present, else first)
    size_t primary_chip_idx = 0;
    for (size_t i = 0; i < chips.size(); ++i) if (chips[i].sci_ext == 4) primary_chip_idx = i;

    std::vector<int> bins_to_run = bench_all_bins ? std::vector<int>{4, 2, 1} : std::vector<int>{binsize};
    std::vector<MrtRunResult> chip_primary_runs(chips.size());
    std::vector<MrtRunResult> bench_runs;
    int primary_bs = binsize;

    for (size_t ci = 0; ci < chips.size(); ++ci) {
        const auto& img = chips[ci];
        std::vector<int> bs_list = (ci == primary_chip_idx) ? bins_to_run : std::vector<int>{primary_bs};
        for (int bs : bs_list) {
            MrtConfig cfg;
            cfg.binsize    = bs;
            cfg.dtheta_deg = dtheta;
            cfg.min_length = (bs == 4) ? 50 : ((bs == 2) ? 100 : 200);
            cfg.snr_thresh = 6.0f;

            std::printf("\n--- Chip ext=%d (WFC%d) | binsize=%d -> %dx%d, %d angles, dtheta=%.2f deg ---\n",
                        img.sci_ext, (img.sci_ext == 4 ? 1 : 2),
                        bs, img.width / bs, img.height / bs, static_cast<int>(180.0f / dtheta), dtheta);
            MrtRunResult r;
            if (!run_hubble_mrt_gpu(img, cfg, r)) {
                std::fprintf(stderr, "GPU MRT failed for ext=%d binsize=%d\n", img.sci_ext, bs);
                return 1;
            }
            std::printf("  Preproc (DQ+Med+Rebin): %7.2f ms | Fused MRT GPU: %7.2f ms | SNR+MF GPU: %5.2f ms | TOTAL GPU: %7.2f ms\n",
                        r.preproc_ms, r.mrt_gpu_ms, r.stats_gpu_ms, r.total_gpu_ms);
            std::printf("  Native C++ CPU Est    : 1T = %8.1f ms (%.1fx) | 8T = %8.1f ms (%.1fx)\n",
                        r.cpu_1t_est_ms, r.speedup_vs_1t, r.cpu_8t_est_ms, r.speedup_vs_8t);
            std::printf("  Exact CPU FP64 Oracle : %d rays checked | len_mismatches=%d | max_abs_err=%.3e\n",
                        r.oracle_rays_checked, r.oracle_len_mismatches, r.oracle_max_abs_err);
            int n_conf = 0;
            for (const auto& t : r.trails) if (t.confirmed) ++n_conf;
            std::printf("  Candidates / Confirmed: %zu / %d (bg_med=%.2f, img_std=%.2f, mrt_med=%.3f)\n",
                        r.trails.size(), n_conf, r.bg_median, r.image_stddev, r.mrt_median);
            for (const auto& t : r.trails) {
                std::printf("    [%s] ext=%d #%d: MRT=%.1f MF=%.1f ProfSNR=%.1f | th=%5.1f rho=%+7.1f | FWHM=%4.1f W6s=%5.1f px | persist=%3.0f%%\n",
                            t.confirmed ? "TRAIL" : "cand ", t.sci_ext, t.id, t.snr, t.mf_snr, t.profile_snr,
                            t.theta_deg, t.rho_px, t.fwhm_px, t.width_px, t.persistence * 100.0f);
            }
            if (bs == primary_bs) chip_primary_runs[ci] = r;
            if (ci == primary_chip_idx) bench_runs.push_back(std::move(r));
        }
    }

    const auto& p_img = chips[primary_chip_idx];
    const auto& p_res = chip_primary_runs[primary_chip_idx];

    // Export primary chip binned image + MRT SNR sinogram binary for 4K visualization
    {
        std::ofstream f(out_dir + "/hubble_binned_img.bin", std::ios::binary);
        uint32_t hdr[2] = {static_cast<uint32_t>(p_res.bin_w), static_cast<uint32_t>(p_res.bin_h)};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(p_res.binned_img.data()), p_res.binned_img.size() * sizeof(float));
    }
    {
        std::ofstream f(out_dir + "/hubble_mrt_snr.bin", std::ios::binary);
        uint32_t hdr[2] = {static_cast<uint32_t>(p_res.pad_p), static_cast<uint32_t>(p_res.n_theta)};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(p_res.mrt_snr.data()), p_res.mrt_snr.size() * sizeof(float));
    }

    // Export structured JSON summary
    {
        uint64_t total_streamed = 0;
        for (const auto& c : chips) total_streamed += c.bytes_streamed;
        std::ofstream f(out_dir + "/hubble_mrt_results.json");
        f << std::fixed << std::setprecision(4);
        f << "{\n"
          << "  \"dataset\": \"" << json_esc(p_img.dataset) << "\",\n"
          << "  \"s3_url\": \"" << json_esc(p_img.url) << "\",\n"
          << "  \"object\": \"" << json_esc(p_img.object_name) << "\",\n"
          << "  \"filter\": \"" << json_esc(p_img.filter_name) << "\",\n"
          << "  \"date_obs\": \"" << json_esc(p_img.date_obs) << "\",\n"
          << "  \"sci_ext\": " << p_img.sci_ext << ",\n"
          << "  \"n_chips_processed\": " << chips.size() << ",\n"
          << "  \"exptime_s\": " << p_img.exptime_s << ",\n"
          << "  \"native_shape\": [" << p_img.height << ", " << p_img.width << "],\n"
          << "  \"stream_mb\": " << (total_streamed / 1e6) << ",\n"
          << "  \"raw_disk_gb\": 0.0,\n"
          << "  \"stream_ms\": " << chips.back().stream_ms << ",\n"
          << "  \"primary_binsize\": " << primary_bs << ",\n"
          << "  \"benchmarks\": [\n";
        for (size_t i = 0; i < bench_runs.size(); ++i) {
            const auto& r = bench_runs[i];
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
              << ", \"n_trails\": " << r.trails.size() << "}" << (i + 1 < bench_runs.size() ? "," : "") << "\n";
        }
        f << "  ],\n  \"trails\": [\n";
        for (size_t i = 0; i < p_res.trails.size(); ++i) {
            const auto& t = p_res.trails[i];
            f << "    {\"id\": " << t.id << ", \"sci_ext\": " << t.sci_ext
              << ", \"confirmed\": " << (t.confirmed ? "true" : "false")
              << ", \"snr\": " << t.snr << ", \"mf_snr\": " << t.mf_snr
              << ", \"profile_snr\": " << t.profile_snr
              << ", \"gauss_amp\": " << t.gauss_amp << ", \"gauss_sigma_px\": " << t.gauss_sigma_px
              << ", \"fwhm_px\": " << t.fwhm_px << ", \"width_px\": " << t.width_px
              << ", \"fit_rms\": " << t.fit_rms
              << ", \"theta_deg\": " << t.theta_deg << ", \"rho_px\": " << t.rho_px
              << ", \"ray_length\": " << t.ray_length << ", \"persistence\": " << t.persistence
              << ", \"mrt_val\": " << t.mrt_val << ", \"peak_flux\": " << t.peak_flux
              << ", \"x0_bin\": " << t.x0_bin << ", \"y0_bin\": " << t.y0_bin
              << ", \"x1_bin\": " << t.x1_bin << ", \"y1_bin\": " << t.y1_bin
              << ", \"x0_full\": " << t.x0_full << ", \"y0_full\": " << t.y0_full
              << ", \"x1_full\": " << t.x1_full << ", \"y1_full\": " << t.y1_full
              << "}" << (i + 1 < p_res.trails.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }

    // 1. Standard Astropy ECSV 1.0 catalog covering all processed ACS chips
    {
        std::ofstream ecsv(out_dir + "/hubble_trail_cat.ecsv");
        ecsv << "# %ECSV 1.0\n"
             << "# ---\n"
             << "# datatype:\n"
             << "# - {name: sci_ext, datatype: int32}\n"
             << "# - {name: id, datatype: int32}\n"
             << "# - {name: confirmed, datatype: int32}\n"
             << "# - {name: theta_deg, datatype: float32}\n"
             << "# - {name: rho_px, datatype: float32}\n"
             << "# - {name: gauss_amp, datatype: float32}\n"
             << "# - {name: gauss_sigma_px, datatype: float32}\n"
             << "# - {name: fwhm_px, datatype: float32}\n"
             << "# - {name: width_px, datatype: float32}\n"
             << "# - {name: profile_snr, datatype: float32}\n"
             << "# - {name: mrt_snr, datatype: float32}\n"
             << "# - {name: mf_snr, datatype: float32}\n"
             << "# - {name: persistence, datatype: float32}\n"
             << "# - {name: ray_length, datatype: int32}\n"
             << "# - {name: x0_full, datatype: float32}\n"
             << "# - {name: y0_full, datatype: float32}\n"
             << "# - {name: x1_full, datatype: float32}\n"
             << "# - {name: y1_full, datatype: float32}\n"
             << "# schema: astropy-2.0\n"
             << "sci_ext id confirmed theta_deg rho_px gauss_amp gauss_sigma_px fwhm_px width_px profile_snr mrt_snr mf_snr persistence ray_length x0_full y0_full x1_full y1_full\n";
        ecsv << std::fixed << std::setprecision(3);
        for (size_t ci = 0; ci < chips.size(); ++ci) {
            for (const auto& t : chip_primary_runs[ci].trails) {
                ecsv << t.sci_ext << " " << t.id << " " << (t.confirmed ? 1 : 0) << " "
                     << t.theta_deg << " " << t.rho_px << " "
                     << t.gauss_amp << " " << t.gauss_sigma_px << " "
                     << t.fwhm_px << " " << t.width_px << " "
                     << t.profile_snr << " " << t.snr << " " << t.mf_snr << " "
                     << t.persistence << " " << t.ray_length << " "
                     << t.x0_full << " " << t.y0_full << " " << t.x1_full << " " << t.y1_full << "\n";
            }
        }
    }

    // 2. Multi-extension native 4096x2048 BITPIX=8 FITS trail mask with VERBATIM input WCS + SIP headers!
    {
        int total_confirmed = 0;
        for (size_t ci = 0; ci < chips.size(); ++ci)
            for (const auto& t : chip_primary_runs[ci].trails) if (t.confirmed) ++total_confirmed;

        std::ofstream mf(out_dir + "/hubble_trail_mask.fits", std::ios::binary);
        fitsout::write_header_block(mf, {
            fitsout::card_bool("SIMPLE", true, "Standard FITS format"),
            fitsout::card_int("BITPIX", 8),
            fitsout::card_int("NAXIS", 0),
            fitsout::card_bool("EXTEND", true, "Contains MASK image extensions with full WCS"),
            fitsout::card_str("OBJECT", p_img.object_name),
            fitsout::card_str("FILTER", p_img.filter_name),
            fitsout::card_str("DATE-OBS", p_img.date_obs),
            fitsout::card_dbl("EXPTIME", p_img.exptime_s, "Exposure time (s)"),
            fitsout::card_int("NCHIPS", static_cast<int>(chips.size()), "Number of ACS chips masked"),
            fitsout::card_int("NTRAILS", total_confirmed, "Confirmed satellite trails across all chips"),
        });

        for (size_t ci = 0; ci < chips.size(); ++ci) {
            const auto& img = chips[ci];
            const auto& rr  = chip_primary_runs[ci];
            std::vector<uint8_t> mask(static_cast<size_t>(img.width) * img.height, 0);
            int n_chip_trails = 0;
            for (const auto& t : rr.trails) {
                if (!t.confirmed) continue;
                ++n_chip_trails;
                double dx = t.x1_full - t.x0_full, dy = t.y1_full - t.y0_full;
                double len2 = dx * dx + dy * dy;
                if (len2 < 1.0) continue;
                double inv_len = 1.0 / std::sqrt(len2);
                double nx = -dy * inv_len, ny = dx * inv_len;
                // Mask exact +/- 3*sigma (= width_px / 2) matching acstools.findsat_mrt
                double half_w = std::max(4.0, 0.5 * static_cast<double>(t.width_px));
                for (int y = 0; y < img.height; ++y) {
                    for (int x = 0; x < img.width; ++x) {
                        double d = std::fabs((x - t.x0_full) * nx + (y - t.y0_full) * ny);
                        if (d <= half_w) mask[static_cast<size_t>(y) * img.width + x] = 1;
                    }
                }
            }
            std::vector<fitsout::Card> cards = {
                fitsout::card_str("XTENSION", "IMAGE"),
                fitsout::card_int("BITPIX", 8, "8-bit trail mask (1=trail, 0=clean)"),
                fitsout::card_int("NAXIS", 2),
                fitsout::card_int("NAXIS1", img.width),
                fitsout::card_int("NAXIS2", img.height),
                fitsout::card_int("PCOUNT", 0),
                fitsout::card_int("GCOUNT", 1),
                fitsout::card_str("EXTNAME", "MASK"),
                fitsout::card_int("EXTVER", (img.sci_ext == 4 ? 2 : 1)),
                fitsout::card_int("SCIEXT", img.sci_ext, "Source SCI HDU index"),
                fitsout::card_int("NTRAILS", n_chip_trails, "Confirmed trails written to mask"),
            };
            // Copy full input WCS + SIP + D2IM/CPDIS cards verbatim from the streamed HST SCI header!
            for (const auto& wc : img.wcs_cards) cards.push_back(fitsout::card_raw80(wc));
            fitsout::write_header_block(mf, cards);
            fitsout::write_u8(mf, mask.data(), mask.size());
        }
    }

    std::printf("\n[done] Wrote %s/hubble_mrt_results.json, hubble_trail_cat.ecsv, hubble_trail_mask.fits\n", out_dir.c_str());
    return 0;
}
