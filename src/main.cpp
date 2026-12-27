// main.cpp — hubble-mrt-gpu CLI entry point, dual-chip ACS/WFC MRT + Gaussian profile fitting + WCS FITS/ECSV export
#include "mrt_types.hpp"
#include "fits_writer.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

using namespace hubblemrt;

static constexpr const char* kDetectorVersion = "v6.2.1";

static long long mask_file_bytes(const std::string& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || st.st_size % 2880 != 0) return 0;
    return static_cast<long long>(st.st_size);
}

static bool is_complete_json_object(const std::string& line) {
    size_t a = line.find_first_not_of(" \t\r\n");
    if (a == std::string::npos || line[a] != '{') return false;
    size_t b = line.find_last_not_of(" \t\r\n");
    if (b == std::string::npos || line[b] != '}') return false;
    int depth = 0;
    bool in_str = false, esc = false;
    for (size_t i = a; i <= b; ++i) {
        char c = line[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth < 0) return false;
                if (depth == 0 && i != b) return false;
            }
        }
    }
    return (!in_str && depth == 0);
}

static bool extract_json_str(const std::string& line, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\":\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    size_t q = line.find('"', p);
    if (q == std::string::npos) return false;
    out = line.substr(p, q - p);
    return true;
}

static bool extract_json_token(const std::string& line, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < line.size() && line[p] == ' ') ++p;
    size_t q = p;
    while (q < line.size() && line[q] != ',' && line[q] != '}' && line[q] != ' ') ++q;
    out = line.substr(p, q - p);
    return !out.empty();
}

static std::string exposure_ineligible_reason(const HstImageHost& c) {
    std::vector<std::string> reasons;
    if (!c.expflag.empty() && c.expflag != "NORMAL") reasons.push_back("expflag:" + c.expflag);
    if (!c.scan_typ.empty() && c.scan_typ != "N" && c.scan_typ != "NONE") reasons.push_back("scan_typ:" + c.scan_typ);
    if (c.mtflag) reasons.push_back("mtflag");
    std::string out;
    for (size_t i = 0; i < reasons.size(); ++i) {
        if (i > 0) out += ",";
        out += reasons[i];
    }
    return out;
}

static std::string json_esc(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c >= 0x20) out.push_back(static_cast<char>(c));
    }
    return out;
}

struct ManifestItem {
    std::string obs_id;
    std::string instrument;
    std::string s3_url;
};

struct PrefetchedExposure {
    ManifestItem item;
    bool stream_ok = false;
    double io_ms = 0.0;
    std::vector<HstImageHost> chips;
};

static bool write_trail_mask_fits(
    const std::string& path,
    const std::vector<HstImageHost>& chips,
    const std::vector<MrtRunResult>& runs)
{
    if (chips.empty() || chips.size() != runs.size()) return false;
    const auto& p_img = chips[0];
    int total_confirmed = 0;
    for (size_t ci = 0; ci < chips.size(); ++ci)
        for (const auto& t : runs[ci].trails) if (t.confirmed) ++total_confirmed;

    std::ofstream mf(path, std::ios::binary);
    if (!mf) return false;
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
        const auto& rr  = runs[ci];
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
            if (std::fabs(nx) > 1e-4) {
                double inv_nx = 1.0 / nx;
                double x_span = std::fabs(half_w * inv_nx) + 1.0;
                for (int y = 0; y < img.height; ++y) {
                    double xc = t.x0_full - (y - t.y0_full) * ny * inv_nx;
                    int xlo = std::max(0, static_cast<int>(std::floor(xc - x_span)));
                    int xhi = std::min(img.width - 1, static_cast<int>(std::ceil(xc + x_span)));
                    uint8_t* row_p = mask.data() + static_cast<size_t>(y) * img.width;
                    for (int x = xlo; x <= xhi; ++x) {
                        double d = std::fabs((x - t.x0_full) * nx + (y - t.y0_full) * ny);
                        if (d <= half_w) row_p[x] = 1;
                    }
                }
            } else {
                for (int y = 0; y < img.height; ++y) {
                    uint8_t* row_p = mask.data() + static_cast<size_t>(y) * img.width;
                    for (int x = 0; x < img.width; ++x) {
                        double d = std::fabs((x - t.x0_full) * nx + (y - t.y0_full) * ny);
                        if (d <= half_w) row_p[x] = 1;
                    }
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
        for (const auto& wc : img.wcs_cards) cards.push_back(fitsout::card_raw80(wc));
        fitsout::write_header_block(mf, cards);
        fitsout::write_u8(mf, mask.data(), mask.size());
    }
    mf.close();
    return static_cast<bool>(mf);
}

// Publish only a closed, complete file. The temporary file is on the same filesystem.
static bool publish_batch_mask(const std::string& path,
                               const std::vector<HstImageHost>& chips,
                               const std::vector<MrtRunResult>& runs,
                               long long& bytes) {
    std::string tmp = path + ".part.XXXXXX";
    int fd = ::mkstemp(&tmp[0]);
    if (fd < 0) return false;
    if (::close(fd) == 0 && write_trail_mask_fits(tmp, chips, runs)) {
        bytes = mask_file_bytes(tmp);
        if (bytes > 0 && std::rename(tmp.c_str(), path.c_str()) == 0) return true;
    }
    std::remove(tmp.c_str());
    return false;
}

static int run_manifest_batch(
    const std::string& manifest_path, const std::string& out_jsonl,
    bool resume, int n_workers, int sci_ext, int binsize, float dtheta, bool exact_mrt,
    const std::string& write_masks_dir = "")
{
    std::unordered_set<std::string> done_ids;
    bool has_existing_meta = false;
    bool needs_separator = false;
    size_t n_prev_failed = 0;
    if (resume) {
        std::ifstream prev(out_jsonl, std::ios::binary);
        if (prev) {
            std::string line;
            std::streamoff last_good_pos = 0;
            bool saw_truncated_tail = false;
            while (std::getline(prev, line)) {
                const bool unterminated = prev.eof();
                std::streamoff cur_pos = prev.tellg();
                if (cur_pos < 0) {
                    prev.clear();
                    prev.seekg(0, std::ios::end);
                    cur_pos = prev.tellg();
                }
                if (line.empty()) { last_good_pos = cur_pos; continue; }
                if (!is_complete_json_object(line)) {
                    // A newline-terminated broken record may have valid rows after it.
                    if (!unterminated || prev.bad()) {
                        std::fprintf(stderr, "[batch] Corrupt checkpoint record. Refusing to truncate %s\n",
                                     out_jsonl.c_str());
                        return 1;
                    }
                    saw_truncated_tail = true;
                    break;
                }
                last_good_pos = cur_pos;
                needs_separator = unterminated;
                if (line.find("\"_meta\":true") != std::string::npos) {
                    if (has_existing_meta) {
                        std::fprintf(stderr, "[batch] Duplicate checkpoint metadata\n");
                        return 1;
                    }
                    has_existing_meta = true;
                    std::string m_ver, m_bs, m_dt, m_ex, m_se;
                    if (!extract_json_str(line, "version", m_ver) || m_ver != kDetectorVersion) {
                        std::fprintf(stderr, "[batch] Resume config mismatch: checkpoint version=%s != %s\n",
                                     m_ver.empty() ? "<missing>" : m_ver.c_str(), kDetectorVersion);
                        return 1;
                    }
                    if (!extract_json_token(line, "binsize", m_bs) || std::atoi(m_bs.c_str()) != binsize) {
                        std::fprintf(stderr, "[batch] Resume config mismatch: checkpoint binsize=%s != requested %d\n",
                                     m_bs.c_str(), binsize);
                        return 1;
                    }
                    if (!extract_json_token(line, "dtheta", m_dt) || std::fabs(std::atof(m_dt.c_str()) - static_cast<double>(dtheta)) > 1e-3) {
                        std::fprintf(stderr, "[batch] Resume config mismatch: checkpoint dtheta=%s != requested %.3f\n",
                                     m_dt.c_str(), dtheta);
                        return 1;
                    }
                    if (!extract_json_token(line, "exact_mrt", m_ex) || ((m_ex == "true") != exact_mrt)) {
                        std::fprintf(stderr, "[batch] Resume config mismatch: checkpoint exact_mrt=%s != requested %s\n",
                                     m_ex.c_str(), exact_mrt ? "true" : "false");
                        return 1;
                    }
                    if (!extract_json_token(line, "sci_ext", m_se) || std::atoi(m_se.c_str()) != sci_ext) {
                        std::fprintf(stderr, "[batch] Resume config mismatch: checkpoint sci_ext=%s != requested %d\n",
                                     m_se.c_str(), sci_ext);
                        return 1;
                    }
                    continue;
                }
                if (!has_existing_meta) {
                    std::fprintf(stderr, "[batch] Missing checkpoint metadata before observations\n");
                    return 1;
                }
                std::string oid, st;
                if (extract_json_str(line, "obs_id", oid) && extract_json_str(line, "status", st)) {
                    // Match cross_check_visits.py: the most recent attempt supersedes older ones.
                    done_ids.erase(oid);
                    if (st == "ok") {
                        bool mask_ok = write_masks_dir.empty();
                        if (!mask_ok) {
                            // Old rows without a recorded size need one mask refresh.
                            std::string expected;
                            const auto bytes = mask_file_bytes(write_masks_dir + "/" + oid + "_mask.fits");
                            mask_ok = bytes > 0 && extract_json_token(line, "mask_bytes", expected)
                                      && expected == std::to_string(bytes);
                        }
                        if (mask_ok) done_ids.insert(oid);
                        else ++n_prev_failed; // mask requested but missing: re-run cleanly!
                    } else {
                        ++n_prev_failed; // failed rows will be cleanly retried!
                    }
                } else {
                    std::fprintf(stderr, "[batch] Missing obs_id/status in checkpoint row\n");
                    return 1;
                }
            }
            if (prev.bad()) {
                std::fprintf(stderr, "[batch] Error reading checkpoint %s\n", out_jsonl.c_str());
                return 1;
            }
            prev.close();
            if (saw_truncated_tail) {
                std::fprintf(stderr, "[batch] Recovering truncated tail in %s (truncating to %lld bytes)\n",
                             out_jsonl.c_str(), static_cast<long long>(last_good_pos));
                if (::truncate(out_jsonl.c_str(), static_cast<off_t>(last_good_pos)) != 0) {
                    std::fprintf(stderr, "[batch] Failed to truncate corrupt tail in %s\n", out_jsonl.c_str());
                    return 1;
                }
            }
            if (!done_ids.empty() || n_prev_failed > 0) {
                std::printf("[batch] Resuming from %s: %zu ok completed (skipping), %zu previous failures will retry.\n",
                            out_jsonl.c_str(), done_ids.size(), n_prev_failed);
            }
        }
    }

    std::vector<ManifestItem> todo;
    {
        std::ifstream mf(manifest_path);
        if (!mf) {
            std::fprintf(stderr, "[batch] Cannot open manifest: %s\n", manifest_path.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(mf, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::stringstream ss(line);
            std::string c0, c1, c2;
            std::getline(ss, c0, '\t');
            std::getline(ss, c1, '\t');
            std::getline(ss, c2, '\t');
            if (c0 == "obs_id" || c0 == "observation_id") continue; // header
            ManifestItem it;
            if (!c2.empty()) { it.obs_id = c0; it.instrument = c1; it.s3_url = c2; }
            else if (!c1.empty()) { it.obs_id = c0; it.s3_url = c1; }
            else {
                it.s3_url = c0;
                size_t sl = c0.rfind('/');
                it.obs_id = (sl != std::string::npos) ? c0.substr(sl + 1) : c0;
            }
            if (done_ids.count(it.obs_id)) continue;
            todo.push_back(std::move(it));
        }
    }

    const size_t total = todo.size();
    std::printf("===========================================================================\n");
    std::printf("  hubble-mrt-gpu BATCH SCANNER (Zero-Disk S3 Prefetch -> Pure-CUDA MRT)\n");
    std::printf("  Queued: %zu exposures | Workers: %d | binsize=%d | dtheta=%.2f deg\n",
                total, n_workers, binsize, dtheta);
    std::printf("  Output: %s (append/flush per exposure)\n", out_jsonl.c_str());
    std::printf("===========================================================================\n");
    std::fflush(stdout);
    if (total == 0) return 0;

    // Open and validate output stream BEFORE starting producer threads (prevents queue deadlock on open error!)
    std::ofstream out(out_jsonl, resume ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc));
    if (!out) {
        std::fprintf(stderr, "[batch] Cannot open output file: %s\n", out_jsonl.c_str());
        return 1;
    }
    if (needs_separator) {
        out << '\n';
        out.flush();
        if (!out) return 1;
    }
    if (!resume || !has_existing_meta) {
        out << "{\"_meta\":true,\"version\":\"" << kDetectorVersion << "\",\"binsize\":" << binsize
            << ",\"dtheta\":" << std::fixed << std::setprecision(3) << dtheta
            << ",\"exact_mrt\":" << (exact_mrt ? "true" : "false")
            << ",\"sci_ext\":" << sci_ext << "}\n";
        out.flush();
        if (!out) {
            std::fprintf(stderr, "[batch] Failed writing metadata header to %s\n", out_jsonl.c_str());
            return 1;
        }
    }

    std::vector<int> exts_to_run = (sci_ext > 0) ? std::vector<int>{sci_ext} : std::vector<int>{1, 4};
    // Keep 1 persistent TLS Keep-Alive connection per worker when workers >= 4 (0 repeated TLS handshakes!)
    int range_threads = (n_workers >= 4) ? 1 : 4;

    // Bounded producer-consumer queue (max 5 decoded exposures in RAM ~600 MB) with cooperative cancellation
    constexpr size_t kMaxQueue = 5;
    std::mutex q_mtx;
    std::condition_variable cv_not_full, cv_not_empty;
    std::deque<PrefetchedExposure> queue;
    std::atomic<size_t> next_idx{0};
    std::atomic<int> active_producers{n_workers};
    std::atomic<bool> abort_flag{false};

    // Change wait predicates under q_mtx so the notification cannot fall
    // between a waiter's predicate check and its transition to sleep.
    auto cancel_producers = [&]() {
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            abort_flag.store(true);
        }
        cv_not_full.notify_all();
        cv_not_empty.notify_all();
    };

    std::vector<std::thread> producers;
    for (int w = 0; w < n_workers; ++w) {
        producers.emplace_back([&]() {
            while (!abort_flag.load()) {
                size_t idx = next_idx.fetch_add(1);
                if (idx >= total) break;
                PrefetchedExposure pe;
                pe.item = todo[idx];
                bool is_http = (pe.item.s3_url.rfind("http://", 0) == 0 ||
                                pe.item.s3_url.rfind("https://", 0) == 0);
                auto tio0 = std::chrono::steady_clock::now();
                pe.stream_ok = is_http
                    ? stream_hst_acs_s3_multi(pe.item.s3_url, exts_to_run, pe.chips, true, range_threads)
                    : load_hst_fits_local_multi(pe.item.s3_url, exts_to_run, pe.chips, true);
                pe.io_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tio0).count();
                std::unique_lock<std::mutex> lk(q_mtx);
                cv_not_full.wait(lk, [&]() { return abort_flag.load() || queue.size() < kMaxQueue; });
                if (abort_flag.load()) break;
                queue.push_back(std::move(pe));
                lk.unlock();
                cv_not_empty.notify_one();
            }
            std::lock_guard<std::mutex> lk(q_mtx);
            if (active_producers.fetch_sub(1) == 1) {
                cv_not_empty.notify_all();
            }
        });
    }

    auto t_start = std::chrono::steady_clock::now();
    size_t n_done = 0, n_ok = 0, n_fail = 0, n_with_trail = 0, n_total_trails = 0;
    uint64_t total_stream_bytes = 0;
    double total_gpu_ms = 0.0;
    bool io_error = false;

    MrtConfig cfg;
    cfg.binsize       = binsize;
    cfg.dtheta_deg    = dtheta;
    cfg.min_length    = (binsize == 4) ? 50 : ((binsize == 2) ? 100 : 200);
    cfg.snr_thresh    = 6.0f;
    cfg.use_brady_frt = !exact_mrt;
    cfg.run_oracle    = false;
    cfg.copy_arrays   = false;

    while (true) {
        PrefetchedExposure pe;
        {
            std::unique_lock<std::mutex> lk(q_mtx);
            cv_not_empty.wait(lk, [&]() { return !queue.empty() || active_producers.load() == 0; });
            if (queue.empty() && active_producers.load() == 0) break;
            pe = std::move(queue.front());
            queue.pop_front();
        }
        cv_not_full.notify_one();

        ++n_done;
        std::ostringstream js;
        js << std::fixed << std::setprecision(3);

        if (!pe.stream_ok || pe.chips.empty()) {
            ++n_fail;
            js << "{\"obs_id\":\"" << json_esc(pe.item.obs_id)
               << "\",\"instrument\":\"" << json_esc(pe.item.instrument)
               << "\",\"status\":\"stream_fail\",\"eligible\":false,\"ineligible_reason\":\"stream_fail\",\"n_confirmed\":0,\"trails\":[]}\n";
            out << js.str();
            out.flush();
            if (!out) {
                std::fprintf(stderr, "[batch] I/O write/flush failure on %s\n", out_jsonl.c_str());
                io_error = true;
                cancel_producers();
                break;
            }
        } else {
            uint64_t exp_bytes = 0;
            for (const auto& c : pe.chips) exp_bytes += c.bytes_streamed;
            total_stream_bytes += exp_bytes;

            bool gpu_ok = true;
            double exp_gpu_ms = 0.0;
            double exp_mask_ms = 0.0;
            long long exp_mask_bytes = 0;
            int exp_confirmed = 0;
            std::vector<TrailDetection> all_trails;
            std::vector<CurvedArcDetection> all_arcs;
            std::vector<MrtRunResult> chip_runs;
            if (!write_masks_dir.empty()) chip_runs.reserve(pe.chips.size());
            std::vector<float> bg_meds, img_stds;
            int psf_n = 0; float psf_e = 0.0f, psf_th = 0.0f;

            for (const auto& chip : pe.chips) {
                MrtRunResult r;
                bool ok_c = cfg.use_brady_frt ? run_hubble_brady_gpu(chip, cfg, r) : run_hubble_mrt_gpu(chip, cfg, r);
                if (!ok_c) { gpu_ok = false; break; }
                exp_gpu_ms += r.total_gpu_ms;
                bg_meds.push_back(r.bg_median);
                img_stds.push_back(r.image_stddev);
                if (r.psf_n_stars > psf_n) { psf_n = r.psf_n_stars; psf_e = r.psf_coh_e; psf_th = r.psf_coh_theta; }
                for (const auto& t : r.trails) {
                    if (t.confirmed) ++exp_confirmed;
                    all_trails.push_back(t);
                }
                for (const auto& a : r.curved_arcs) all_arcs.push_back(a);
                if (!write_masks_dir.empty()) chip_runs.push_back(std::move(r));
            }
            if (gpu_ok && !write_masks_dir.empty()) {
                auto tm0 = std::chrono::steady_clock::now();
                std::string mpath = write_masks_dir + "/" + pe.item.obs_id + "_mask.fits";
                if (!publish_batch_mask(mpath, pe.chips, chip_runs, exp_mask_bytes)) {
                    std::fprintf(stderr, "[batch] Failed writing mask FITS: %s\n", mpath.c_str());
                    io_error = true;
                    cancel_producers();
                    break;
                }
                exp_mask_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
            }

            if (!gpu_ok) {
                ++n_fail;
                js << "{\"obs_id\":\"" << json_esc(pe.item.obs_id)
                   << "\",\"instrument\":\"" << json_esc(pe.item.instrument)
                   << "\",\"status\":\"gpu_fail\",\"eligible\":false,\"ineligible_reason\":\"gpu_fail\",\"n_confirmed\":0,\"trails\":[]}\n";
            } else {
                ++n_ok;
                total_gpu_ms += exp_gpu_ms;
                if (exp_confirmed > 0) { ++n_with_trail; n_total_trails += exp_confirmed; }
                const auto& c0 = pe.chips[0];
                std::string inst_out = !pe.item.instrument.empty() ? pe.item.instrument : c0.instrument;
                std::string inelig = exposure_ineligible_reason(c0);
                js << "{\"obs_id\":\"" << json_esc(pe.item.obs_id)
                   << "\",\"instrument\":\"" << json_esc(inst_out)
                   << "\",\"date_obs\":\"" << json_esc(c0.date_obs)
                   << "\",\"exptime_s\":" << c0.exptime_s
                   << ",\"filter\":\"" << json_esc(c0.filter_name)
                   << "\",\"target\":\"" << json_esc(c0.object_name)
                   << "\",\"shape\":[" << c0.height << "," << c0.width << "]"
                   << ",\"n_chips\":" << pe.chips.size()
                   << ",\"stream_mb\":" << (exp_bytes / 1e6)
                   << ",\"io_ms\":" << pe.io_ms
                   << ",\"gpu_ms\":" << exp_gpu_ms
                   << ",\"mask_ms\":" << exp_mask_ms
                   << ",\"mask_bytes\":" << exp_mask_bytes
                   << ",\"stage_sum_ms\":" << (pe.io_ms + exp_gpu_ms + exp_mask_ms)
                   << ",\"bg_med\":" << (bg_meds.empty() ? 0.0f : bg_meds[0])
                   << ",\"img_std\":" << (img_stds.empty() ? 0.0f : img_stds[0])
                   << ",\"mtflag\":" << (c0.mtflag ? 1 : 0)
                   << ",\"expflag\":\"" << json_esc(c0.expflag) << "\""
                   << ",\"scan_typ\":\"" << json_esc(c0.scan_typ) << "\""
                   << ",\"eligible\":" << (inelig.empty() ? "true" : "false")
                   << ",\"ineligible_reason\":\"" << json_esc(inelig) << "\""
                   << ",\"psf_n\":" << psf_n
                   << ",\"psf_e\":" << psf_e
                   << ",\"psf_th\":" << psf_th
                   << ",\"status\":\"ok\",\"n_confirmed\":" << exp_confirmed
                   << ",\"trails\":[";
                for (size_t i = 0; i < all_trails.size(); ++i) {
                    const auto& t = all_trails[i];
                    if (i > 0) js << ",";
                    js << "{\"ext\":" << t.sci_ext
                       << ",\"conf\":" << (t.confirmed ? 1 : 0)
                       << ",\"rflg\":" << t.reject_flags
                       << ",\"snr\":" << t.snr
                       << ",\"mf_snr\":" << t.mf_snr
                       << ",\"psnr\":" << t.profile_snr
                       << ",\"amp\":" << t.gauss_amp
                       << ",\"sig\":" << t.gauss_sigma_px
                       << ",\"fwhm\":" << t.fwhm_px
                       << ",\"w6s\":" << t.width_px
                       << ",\"rms\":" << t.fit_rms
                       << ",\"th\":" << t.theta_deg
                       << ",\"rho\":" << t.rho_px
                       << ",\"pers\":" << t.persistence
                       << ",\"srat\":" << t.seg_ratio
                       << ",\"scv\":" << t.seg_cv
                       << ",\"sslope\":" << t.seg_slope
                       << ",\"ppks\":" << t.parallel_peaks
                       << ",\"frg\":" << t.frangi_score
                       << ",\"rlen\":" << t.ray_length
                       << ",\"lpx\":" << t.len_full_px
                       << ",\"bdq\":" << t.bad_dq_frac
                       << ",\"dref\":" << (t.dense_refined ? 1 : 0)
                       << ",\"p1_psnr\":" << t.pass1_psnr
                       << ",\"x0\":" << t.x0_full << ",\"y0\":" << t.y0_full
                       << ",\"x1\":" << t.x1_full << ",\"y1\":" << t.y1_full << "}";
                }
                js << "],\"n_curved\":" << all_arcs.size() << ",\"curved_arcs\":[";
                for (size_t i = 0; i < all_arcs.size(); ++i) {
                    const auto& a = all_arcs[i];
                    if (i > 0) js << ",";
                    js << "{\"ext\":" << a.sci_ext
                       << ",\"npix\":" << a.npix_bin
                       << ",\"span\":" << a.span_full_px
                       << ",\"sag\":" << a.sagitta_px
                       << ",\"bend\":" << a.bend_deg
                       << ",\"rms\":" << a.fit_rms_px
                       << ",\"tagr\":" << a.tang_agree
                       << ",\"frg\":" << a.mean_frangi
                       << ",\"x0\":" << a.x0_full << ",\"y0\":" << a.y0_full
                       << ",\"x1\":" << a.x1_full << ",\"y1\":" << a.y1_full << "}";
                }
                js << "]}\n";
            }
            out << js.str();
            out.flush();
            if (!out) {
                std::fprintf(stderr, "[batch] I/O write/flush failure on %s\n", out_jsonl.c_str());
                io_error = true;
                cancel_producers();
                break;
            }
        }

        if (n_done % 25 == 0 || n_done == total) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            double rate = (sec > 0.0) ? (static_cast<double>(n_done) / sec) : 0.0;
            double mbs  = (sec > 0.0) ? (static_cast<double>(total_stream_bytes) / 1e6 / sec) : 0.0;
            double eta  = (rate > 0.0) ? (static_cast<double>(total - n_done) / rate) : 0.0;
            double pct_tr = (n_ok > 0) ? (100.0 * n_with_trail / n_ok) : 0.0;
            std::printf("[batch] %4zu/%zu | ok=%zu fail=%zu | %.2f exp/s | %.1f MB/s | avg_gpu=%.1f ms | trails=%zu/%zu (%.1f%%) | ETA %.0fs\n",
                        n_done, total, n_ok, n_fail, rate, mbs,
                        (n_ok > 0 ? total_gpu_ms / n_ok : 0.0),
                        n_with_trail, n_ok, pct_tr, eta);
            std::fflush(stdout);
        }
    }

    for (auto& th : producers) th.join();
    if (io_error) return 1;
    double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("\n[batch DONE] %zu ok, %zu fail | %.2f GB streamed (0.00 GB disk) in %.1fs (%.1f MB/s, %.2f exp/s) | %zu/%zu exposures w/ confirmed trails (%zu total trails)\n",
                n_ok, n_fail, total_stream_bytes / 1e9, tot_sec,
                (tot_sec > 0 ? total_stream_bytes / 1e6 / tot_sec : 0.0),
                (tot_sec > 0 ? n_done / tot_sec : 0.0),
                n_with_trail, n_ok, n_total_trails);
    return 0;
}

int main(int argc, char** argv) {
    // NASA's official findsat_mrt Hubble ACS/WFC satellite-trail example: j97006j5q_flc.fits
    std::string s3_url = "https://stpubdata.s3.amazonaws.com/hst/public/j970/j97006j5q/j97006j5q_flc.fits";
    std::string local_fits;
    int sci_ext = 0; // 0 = process BOTH ACS/WFC chips (HDU 1 WFC2 + HDU 4 WFC1); or pass --ext 1 / --ext 4
    int binsize = 4;
    float dtheta = 0.5f;
    bool bench_all_bins = false;
    bool exact_mrt = false;
    bool strict_oracle = false;
    int  bench_sustained = 0;
    std::string out_dir = "results";
    std::string manifest_path;
    std::string out_jsonl = "results/batch_results.jsonl";
    std::string write_masks_dir;
    bool resume = false;
    int workers = 4;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--url") == 0 && i + 1 < argc) s3_url = argv[++i];
        else if (std::strcmp(argv[i], "--fits") == 0 && i + 1 < argc) local_fits = argv[++i];
        else if (std::strcmp(argv[i], "--ext") == 0 && i + 1 < argc) sci_ext = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--binsize") == 0 && i + 1 < argc) binsize = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dtheta") == 0 && i + 1 < argc) dtheta = static_cast<float>(std::atof(argv[++i]));
        else if (std::strcmp(argv[i], "--bench-all") == 0) bench_all_bins = true;
        else if (std::strcmp(argv[i], "--exact-mrt") == 0) exact_mrt = true;
        else if (std::strcmp(argv[i], "--strict-oracle") == 0) strict_oracle = true;
        else if (std::strcmp(argv[i], "--bench-sustained") == 0 && i + 1 < argc) bench_sustained = std::max(1, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--manifest") == 0 && i + 1 < argc) manifest_path = argv[++i];
        else if (std::strcmp(argv[i], "--out-jsonl") == 0 && i + 1 < argc) out_jsonl = argv[++i];
        else if (std::strcmp(argv[i], "--write-masks-dir") == 0 && i + 1 < argc) write_masks_dir = argv[++i];
        else if (std::strcmp(argv[i], "--resume") == 0) resume = true;
        else if (std::strcmp(argv[i], "--workers") == 0 && i + 1 < argc) workers = std::max(1, std::atoi(argv[++i]));
    }

    if (!manifest_path.empty()) {
        return run_manifest_batch(manifest_path, out_jsonl, resume, workers, sci_ext, binsize, dtheta, exact_mrt, write_masks_dir);
    }

    std::printf("===========================================================================\n");
    std::printf("  hubble-mrt-gpu — Pure-CUDA Hubble ACS Modified Radon Satellite-Trail Hunter\n");
    std::printf("  Dual-Chip ACS/WFC | Matched Filter + Gaussian Profile Fit | FP64_OPS = 0\n");
    std::printf("===========================================================================\n");

    std::vector<int> exts_to_run = (sci_ext > 0) ? std::vector<int>{sci_ext} : std::vector<int>{1, 4};
    std::vector<HstImageHost> chips;
    bool loaded = !local_fits.empty()
        ? load_hst_fits_local_multi(local_fits, exts_to_run, chips, false)
        : stream_hst_acs_s3_multi(s3_url, exts_to_run, chips);
    if (!loaded || chips.empty()) {
        std::fprintf(stderr, "Failed to load Hubble FITS input.\n");
        return 1;
    }

    // Sustained back-to-back GPU compute benchmark (zero network wait / zero P8 idle clock drops!)
    if (bench_sustained > 0) {
        std::printf("\n=== SUSTAINED %d-ITERATION GPU BENCHMARK (%zu chip(s) in RAM, 0 network wait) ===\n",
                    bench_sustained, chips.size());
        struct SustRow {
            int bs; bool brady; int iters; int n_conf;
            double mean_ms, med_ms, min_ms, max_ms, h2d_ms, pre_ms, radon_ms, post_ms;
            std::vector<double> samples_ms;
        };
        std::vector<SustRow> srows;
        for (int bs : {4, 2, 1}) {
            for (bool use_brady : {true, false}) {
                MrtConfig bcfg;
                bcfg.binsize       = bs;
                bcfg.dtheta_deg    = dtheta;
                bcfg.min_length    = (bs == 4) ? 50 : ((bs == 2) ? 100 : 200);
                bcfg.snr_thresh    = 6.0f;
                bcfg.use_brady_frt = use_brady;
                bcfg.run_oracle    = false;
                bcfg.copy_arrays   = false;
                // 3-iter warmup to lock P0 boost clocks
                for (int w = 0; w < 3; ++w) {
                    for (const auto& c : chips) {
                        MrtRunResult tmp;
                        bool ok_w = use_brady ? run_hubble_brady_gpu(c, bcfg, tmp)
                                              : run_hubble_mrt_gpu(c, bcfg, tmp);
                        if (!ok_w) {
                            std::fprintf(stderr, "[bench] GPU failure during warmup (bs=%d, brady=%d)\n", bs, use_brady ? 1 : 0);
                            return 1;
                        }
                    }
                }
                int iters = (bs == 1 && !use_brady) ? std::min(bench_sustained, 5) : bench_sustained;
                double sum_pre = 0, sum_radon = 0, sum_post = 0, sum_h2d = 0;
                int n_conf = 0;
                std::vector<double> samples_ms;
                samples_ms.reserve(iters);
                for (int it = 0; it < iters; ++it) {
                    auto ti0 = std::chrono::steady_clock::now();
                    n_conf = 0;
                    for (const auto& c : chips) {
                        MrtRunResult r;
                        bool ok_r = use_brady ? run_hubble_brady_gpu(c, bcfg, r)
                                              : run_hubble_mrt_gpu(c, bcfg, r);
                        if (!ok_r) {
                            std::fprintf(stderr, "[bench] GPU failure at iter %d (bs=%d, brady=%d)\n", it, bs, use_brady ? 1 : 0);
                            return 1;
                        }
                        sum_h2d   += r.h2d_ms;
                        sum_pre   += r.preproc_ms;
                        sum_radon += r.mrt_gpu_ms;
                        sum_post  += r.stats_gpu_ms + r.frangi_gpu_ms;
                        for (const auto& tr : r.trails) if (tr.confirmed) ++n_conf;
                    }
                    samples_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count());
                }
                std::vector<double> sorted_s = samples_ms;
                std::sort(sorted_s.begin(), sorted_s.end());
                double sum_w = 0.0;
                for (double v : samples_ms) sum_w += v;
                double wall_ms = sum_w / iters;
                double med_ms  = sorted_s[iters / 2];
                double exp_per_s = 1000.0 / wall_ms;
                double sec_13k   = 13102.0 * wall_ms / 1000.0;
                std::printf("  binsize=%d | %-20s | mean=%6.2f med=%6.2f ms/exp (H2D=%4.1f Pre=%4.1f Radon=%5.1f Post=%4.1f) | %6.1f exp/s | 13,102 exps = %5.1f s | conf=%d\n",
                            bs, use_brady ? "v6 Brady O(N^2logN)" : "v5 Exact O(N^3)",
                            wall_ms, med_ms, sum_h2d/iters, sum_pre/iters, sum_radon/iters, sum_post/iters,
                            exp_per_s, sec_13k, n_conf);
                std::fflush(stdout);
                srows.push_back({bs, use_brady, iters, n_conf, wall_ms, med_ms, sorted_s.front(), sorted_s.back(),
                                 sum_h2d/iters, sum_pre/iters, sum_radon/iters, sum_post/iters, std::move(samples_ms)});
            }
        }
        std::ofstream bf(out_dir + "/hubble_sustained_bench.json");
        if (bf) {
            bf << std::fixed << std::setprecision(4)
               << "{\n  \"dataset\": \"" << json_esc(chips[0].dataset) << "\",\n"
               << "  \"n_chips\": " << chips.size() << ",\n"
               << "  \"dtheta_deg\": " << dtheta << ",\n"
               << "  \"runs\": [\n";
            for (size_t i = 0; i < srows.size(); ++i) {
                const auto& sr = srows[i];
                bf << "    {\"binsize\": " << sr.bs
                   << ", \"mode\": \"" << (sr.brady ? "brady_frt" : "exact_mrt") << "\""
                   << ", \"iters\": " << sr.iters << ", \"confirmed\": " << sr.n_conf
                   << ", \"wall_mean_ms\": " << sr.mean_ms << ", \"wall_median_ms\": " << sr.med_ms
                   << ", \"wall_min_ms\": " << sr.min_ms << ", \"wall_max_ms\": " << sr.max_ms
                   << ", \"h2d_ms\": " << sr.h2d_ms << ", \"preproc_ms\": " << sr.pre_ms
                   << ", \"radon_ms\": " << sr.radon_ms << ", \"post_ms\": " << sr.post_ms
                   << ", \"samples_ms\": [";
                for (size_t k = 0; k < sr.samples_ms.size(); ++k) {
                    if (k > 0) bf << ", ";
                    bf << sr.samples_ms[k];
                }
                bf << "]}" << (i + 1 < srows.size() ? "," : "") << "\n";
            }
            bf << "  ]\n}\n";
            std::printf("[bench] Wrote %s/hubble_sustained_bench.json\n", out_dir.c_str());
        }
        return 0;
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
            cfg.binsize       = bs;
            cfg.dtheta_deg    = dtheta;
            cfg.min_length    = (bs == 4) ? 50 : ((bs == 2) ? 100 : 200);
            cfg.snr_thresh    = 6.0f;
            cfg.use_brady_frt = !exact_mrt;

            std::printf("\n--- Chip ext=%d (WFC%d) | %s | binsize=%d -> %dx%d ---\n",
                        img.sci_ext, (img.sci_ext == 4 ? 1 : 2),
                        cfg.use_brady_frt ? "O(N^2 log N) Brady FRT" : "O(N^3) Exact MRT",
                        bs, img.width / bs, img.height / bs);
            MrtRunResult r;
            bool ok_r = cfg.use_brady_frt ? run_hubble_brady_gpu(img, cfg, r) : run_hubble_mrt_gpu(img, cfg, r);
            if (!ok_r) {
                std::fprintf(stderr, "GPU Radon failed for ext=%d binsize=%d\n", img.sci_ext, bs);
                return 1;
            }
            std::printf("  Preproc (1-Pass Sky+Clip): %6.2f ms | %s GPU: %6.2f ms | Verify+Post GPU: %5.2f ms | TOTAL GPU: %6.2f ms\n",
                        r.preproc_ms, cfg.use_brady_frt ? "Brady FRT" : "Fused MRT",
                        r.mrt_gpu_ms, r.stats_gpu_ms, r.total_gpu_ms);
            std::printf("  Native C++ CPU Est    : 1T = %8.1f ms (%.1fx) | 8T = %8.1f ms (%.1fx)\n",
                        r.cpu_1t_est_ms, r.speedup_vs_1t, r.cpu_8t_est_ms, r.speedup_vs_8t);
            std::printf("  Exact CPU FP64 Oracle : %d attempted | %d equal-len | %d diff1 | %d mismatch(>1) | %d evaluated | max_abs_err=%.3e\n",
                        r.oracle_rays_checked, r.oracle_rays_equal_len, r.oracle_len_diff1,
                        r.oracle_len_mismatches, r.oracle_rays_evaluated, r.oracle_max_abs_err);
            if (strict_oracle && !cfg.use_brady_frt) {
                float tol = std::max(0.1f, 0.005f * r.image_stddev);
                if (r.oracle_rays_evaluated == 0 || r.oracle_len_mismatches > 0 || r.oracle_max_abs_err > tol) {
                    std::fprintf(stderr, "FAIL: Strict oracle numerical check failed (eval=%d, mism=%d, err=%.3e > tol=%.3e)\n",
                                 r.oracle_rays_evaluated, r.oracle_len_mismatches, r.oracle_max_abs_err, tol);
                    return 2;
                }
            }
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
    if (!p_res.mrt_snr.empty()) {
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
              << ", \"oracle_rays_equal_len\": " << r.oracle_rays_equal_len
              << ", \"oracle_rays_evaluated\": " << r.oracle_rays_evaluated
              << ", \"oracle_len_diff1\": " << r.oracle_len_diff1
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
              << ", \"pass1_profile_snr\": " << t.pass1_psnr
              << ", \"dense_refined\": " << (t.dense_refined ? "true" : "false")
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

    // 2. Multi-extension native 4096x2048 BITPIX=8 FITS trail mask with self-contained TAN-SIP WCS headers
    if (!write_trail_mask_fits(out_dir + "/hubble_trail_mask.fits", chips, chip_primary_runs)) {
        std::fprintf(stderr, "Failed to write %s/hubble_trail_mask.fits\n", out_dir.c_str());
        return 1;
    }

    std::printf("\n[done] Wrote %s/hubble_mrt_results.json, hubble_trail_cat.ecsv, hubble_trail_mask.fits\n", out_dir.c_str());
    return 0;
}
