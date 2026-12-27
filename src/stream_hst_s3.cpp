// stream_hst_s3.cpp
// 100% Zero-Disk AWS S3 HTTP Range Streamer for NASA/STScI Hubble ACS/WFC FITS!
// Peeks FITS HDU headers (~28 KB each) via HTTP Range requests, skips both 33.5 MB ERR HDUs
// completely, and streams ONLY the requested SCI (float32) + DQ (int16) extensions into RAM!
// ZERO raw input bytes touch disk!

#include "mrt_types.hpp"
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace hubblemrt {

namespace {

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

struct CurlApi {
    using global_init_fn  = int(*)(long);
    using easy_init_fn    = void*(*)();
    using easy_reset_fn   = void(*)(void*);
    using easy_cleanup_fn = void(*)(void*);
    using easy_setopt_fn  = int(*)(void*, int, ...);
    using easy_perform_fn = int(*)(void*);
    using easy_getinfo_fn = int(*)(void*, int, ...);

    void* handle = nullptr;
    global_init_fn  global_init  = nullptr;
    easy_init_fn    easy_init    = nullptr;
    easy_reset_fn   easy_reset   = nullptr;
    easy_cleanup_fn easy_cleanup = nullptr;
    easy_setopt_fn  easy_setopt  = nullptr;
    easy_perform_fn easy_perform = nullptr;
    easy_getinfo_fn easy_getinfo = nullptr;

    CurlApi() {
        handle = dlopen("libcurl.so.4", RTLD_NOW | RTLD_LOCAL);
        if (!handle) handle = dlopen("libcurl.so", RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error("Cannot dlopen libcurl.so.4");
        auto sym = [&](const char* nm) {
            void* p = dlsym(handle, nm);
            if (!p) throw std::runtime_error(std::string("Missing libcurl symbol: ") + nm);
            return p;
        };
        global_init  = reinterpret_cast<global_init_fn>(sym("curl_global_init"));
        easy_init    = reinterpret_cast<easy_init_fn>(sym("curl_easy_init"));
        easy_reset   = reinterpret_cast<easy_reset_fn>(sym("curl_easy_reset"));
        easy_cleanup = reinterpret_cast<easy_cleanup_fn>(sym("curl_easy_cleanup"));
        easy_setopt  = reinterpret_cast<easy_setopt_fn>(sym("curl_easy_setopt"));
        easy_perform = reinterpret_cast<easy_perform_fn>(sym("curl_easy_perform"));
        easy_getinfo = reinterpret_cast<easy_getinfo_fn>(sym("curl_easy_getinfo"));
        global_init(3L);
    }
};

static const CurlApi& curl_api() {
    static CurlApi api;
    return api;
}

constexpr int kOptUrl            = 10002;
constexpr int kOptWriteData      = 10001;
constexpr int kOptWriteFunction  = 20011;
constexpr int kOptHeaderData     = 10029;
constexpr int kOptHeaderFunction = 20079;
constexpr int kOptRange          = 10007;
constexpr int kOptUserAgent      = 10018;
constexpr int kOptFollowLocation = 52;
constexpr int kOptTimeout        = 13;
constexpr int kOptConnectTimeout = 78;
constexpr int kOptNoSignal       = 99;
constexpr int kOptTcpKeepAlive   = 213;
constexpr int kInfoResponseCode  = 0x200002;

struct HeaderParseState {
    uint64_t total_size = 0;
};

static size_t header_cb(char* buffer, size_t size, size_t nitems, void* ud) {
    size_t n = size * nitems;
    auto* st = static_cast<HeaderParseState*>(ud);
    // Parse "Content-Range: bytes start-end/TOTAL" (or "*/TOTAL")
    if (n >= 14) {
        std::string line(buffer, n);
        std::string low = line;
        for (char& ch : low) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        if (low.rfind("content-range:", 0) == 0) {
            size_t sl = line.find('/');
            if (sl != std::string::npos) {
                const char* p = line.c_str() + sl + 1;
                while (*p == ' ') ++p;
                if (*p >= '0' && *p <= '9') {
                    st->total_size = static_cast<uint64_t>(std::strtoull(p, nullptr, 10));
                }
            }
        }
    }
    return n;
}

static size_t write_vec_cb(void* ptr, size_t size, size_t nmemb, void* ud) {
    auto* v = static_cast<std::vector<uint8_t>*>(ud);
    size_t n = size * nmemb;
    size_t old = v->size();
    v->resize(old + n);
    std::memcpy(v->data() + old, ptr, n);
    return n;
}

struct ThreadCurl {
    void* h = nullptr;
    ThreadCurl() { h = curl_api().easy_init(); }
    ~ThreadCurl() { if (h) curl_api().easy_cleanup(h); }
};

static void* get_thread_curl() {
    thread_local ThreadCurl tc;
    return tc.h;
}

static bool http_range(void* curl, const std::string& url, uint64_t off, uint64_t len,
                       std::vector<uint8_t>& out, int retries = 3,
                       long* out_http_code = nullptr, uint64_t* out_total_size = nullptr)
{
    const auto& C = curl_api();
    char rhdr[64];
    std::snprintf(rhdr, sizeof(rhdr), "%llu-%llu",
                  static_cast<unsigned long long>(off),
                  static_cast<unsigned long long>(off + len - 1));
    if (out_http_code) *out_http_code = 0;
    for (int a = 0; a < retries; ++a) {
        out.clear();
        out.reserve(static_cast<size_t>(len));
        HeaderParseState hst;
        C.easy_reset(curl);
        C.easy_setopt(curl, kOptUrl, url.c_str());
        C.easy_setopt(curl, kOptRange, rhdr);
        C.easy_setopt(curl, kOptWriteFunction, reinterpret_cast<void*>(write_vec_cb));
        C.easy_setopt(curl, kOptWriteData, &out);
        C.easy_setopt(curl, kOptHeaderFunction, reinterpret_cast<void*>(header_cb));
        C.easy_setopt(curl, kOptHeaderData, &hst);
        C.easy_setopt(curl, kOptFollowLocation, 1L);
        C.easy_setopt(curl, kOptTimeout, 90L);
        C.easy_setopt(curl, kOptConnectTimeout, 15L);
        C.easy_setopt(curl, kOptTcpKeepAlive, 1L);
        C.easy_setopt(curl, kOptUserAgent, "hubble-mrt-gpu/1.0 (open-science research)");
        C.easy_setopt(curl, kOptNoSignal, 1L);
        int res = C.easy_perform(curl);
        long code = 0;
        C.easy_getinfo(curl, kInfoResponseCode, &code);
        if (out_http_code) *out_http_code = code;
        if (out_total_size && hst.total_size > 0) *out_total_size = hst.total_size;
        if (res == 0 && (code == 206 || code == 200)) return true;
        if (res == 0 && (code == 404 || code == 403 || code == 416)) return false; // fast-fail on missing/out-of-range
        std::this_thread::sleep_for(std::chrono::milliseconds(250 * (1 << a)));
    }
    return false;
}

// Parallel multi-chunk HTTP Range downloader (reuses thread_local keep-alive TLS handle when n_threads <= 1!)
static bool http_range_parallel(const std::string& url, uint64_t off, uint64_t total_len,
                                std::vector<uint8_t>& out, int n_threads = 4)
{
    if (total_len < (4u << 20) || n_threads <= 1) {
        void* c = get_thread_curl();
        if (!c) return false;
        return http_range(c, url, off, total_len, out) && out.size() >= total_len;
    }
    out.resize(static_cast<size_t>(total_len));
    std::vector<std::thread> ths;
    std::vector<int> ok_flags(n_threads, 0);
    uint64_t chunk = (total_len + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        uint64_t s = static_cast<uint64_t>(t) * chunk;
        if (s >= total_len) { ok_flags[t] = 1; continue; }
        uint64_t l = std::min(chunk, total_len - s);
        ths.emplace_back([&, t, s, l]() {
            void* c = curl_api().easy_init();
            std::vector<uint8_t> buf;
            if (http_range(c, url, off + s, l, buf) && buf.size() >= l) {
                std::memcpy(out.data() + s, buf.data(), static_cast<size_t>(l));
                ok_flags[t] = 1;
            }
            curl_api().easy_cleanup(c);
        });
    }
    for (auto& th : ths) th.join();
    for (int f : ok_flags) if (!f) return false;
    return true;
}

static std::string trim_fits_val(const char* card80) {
    const char* eq = static_cast<const char*>(std::memchr(card80, '=', 10));
    if (!eq) return {};
    std::string s(eq + 1, card80 + 80);
    size_t sl = s.find('/');
    if (sl != std::string::npos) s.resize(sl);
    size_t a = s.find_first_not_of(" \t'");
    if (a == std::string::npos) return {};
    size_t b = s.find_last_not_of(" \t'");
    return s.substr(a, b - a + 1);
}

struct HduInfo {
    int         index      = 0;
    std::string extname;
    int         extver     = 0;
    int         bitpix     = 0;
    int         naxis      = 0;
    int         naxis1     = 0;
    int         naxis2     = 0;
    uint64_t    hdr_off    = 0;
    uint64_t    hdr_bytes  = 0;
    uint64_t    data_off   = 0;
    uint64_t    data_bytes = 0;
    std::vector<std::string> wcs_cards;
};

static bool is_preserved_wcs_card(const std::string& k) {
    if (k.empty() || k == "SIMPLE" || k == "XTENSION" || k == "BITPIX" || k == "NAXIS" ||
        k == "NAXIS1" || k == "NAXIS2" || k == "PCOUNT" || k == "GCOUNT" ||
        k == "EXTNAME" || k == "EXTVER" || k == "EXTEND" || k == "BUNIT" ||
        k == "BZERO" || k == "BSCALE" || k == "CHECKSUM" || k == "DATASUM" ||
        k == "COMMENT" || k == "HISTORY" || k == "END") {
        return false;
    }
    // Preserve self-contained TAN-SIP WCS & pointing metadata cards verbatim.
    // Intentionally OMIT external lookup-table distortion references (CPDIS*, DP*, D2IM*) because
    // standalone trail masks do not embed external WCSDVARR/D2IMARR table extensions; retaining
    // dangling table references causes Astropy WCS warnings/errors on load.
    return (k.rfind("CTYPE", 0) == 0 || k.rfind("CRPIX", 0) == 0 || k.rfind("CRVAL", 0) == 0 ||
            k.rfind("CD", 0) == 0    || k.rfind("CUNIT", 0) == 0 || k == "WCSNAME"           ||
            k == "WCSAXES"           || k.rfind("LTV", 0) == 0   || k.rfind("LTM", 0) == 0   ||
            k.rfind("A_", 0) == 0    || k.rfind("B_", 0) == 0    || k.rfind("AP_", 0) == 0   ||
            k.rfind("BP_", 0) == 0   || k == "RADESYS"           || k == "EQUINOX"           ||
            k == "ORIENTAT"          || k == "PA_APER"           || k == "VAFACTOR"          ||
            k == "CCDCHIP"           || k == "RA_APER"           || k == "DEC_APER");
}

struct PrimaryMeta {
    std::string filt1, filt2, filt_single, instrume, detector, obj_name, date_obs, expflag, scan_typ;
    bool   mtflag    = false;
    double exptime_s = 0.0;
    double ra_targ   = 0.0;
    double dec_targ  = 0.0;
};

static bool parse_header_chunk(
    const uint8_t* data, size_t len, uint64_t scan_off, int h,
    HduInfo& hi, int& pcount, int& gcount, PrimaryMeta& pm)
{
    for (size_t b = 0; b + 2880 <= len; b += 2880) {
        for (size_t c = 0; c < 2880; c += 80) {
            const char* card = reinterpret_cast<const char*>(data + b + c);
            if (std::memcmp(card, "END     ", 8) == 0) {
                hi.hdr_bytes = scan_off + b + 2880;
                return true;
            }
            std::string k(card, 8);
            while (!k.empty() && k.back() == ' ') k.pop_back();
            if (k == "BITPIX")  hi.bitpix = std::atoi(trim_fits_val(card).c_str());
            else if (k == "NAXIS")  hi.naxis = std::atoi(trim_fits_val(card).c_str());
            else if (k == "NAXIS1") hi.naxis1 = std::atoi(trim_fits_val(card).c_str());
            else if (k == "NAXIS2") hi.naxis2 = std::atoi(trim_fits_val(card).c_str());
            else if (k == "PCOUNT") pcount = std::atoi(trim_fits_val(card).c_str());
            else if (k == "GCOUNT") gcount = std::atoi(trim_fits_val(card).c_str());
            else if (k == "EXTNAME") hi.extname = trim_fits_val(card);
            else if (k == "EXTVER")  hi.extver = std::atoi(trim_fits_val(card).c_str());
            else if (h == 0 && k == "INSTRUME") pm.instrume = trim_fits_val(card);
            else if (h == 0 && k == "DETECTOR") pm.detector = trim_fits_val(card);
            else if (h == 0 && k == "TARGNAME") pm.obj_name = trim_fits_val(card);
            else if (h == 0 && k == "FILTER1")  pm.filt1 = trim_fits_val(card);
            else if (h == 0 && k == "FILTER2")  pm.filt2 = trim_fits_val(card);
            else if (h == 0 && k == "FILTER")   pm.filt_single = trim_fits_val(card);
            else if (h == 0 && k == "DATE-OBS") pm.date_obs = trim_fits_val(card);
            else if (h == 0 && k == "MTFLAG")   pm.mtflag = (trim_fits_val(card) == "T");
            else if (h == 0 && k == "EXPFLAG")  pm.expflag = trim_fits_val(card);
            else if (h == 0 && k == "SCAN_TYP") pm.scan_typ = trim_fits_val(card);
            else if (h == 0 && k == "EXPTIME")  pm.exptime_s = std::atof(trim_fits_val(card).c_str());
            else if (h == 0 && k == "RA_TARG")  pm.ra_targ = std::atof(trim_fits_val(card).c_str());
            else if (h == 0 && k == "DEC_TARG") pm.dec_targ = std::atof(trim_fits_val(card).c_str());
            if (is_preserved_wcs_card(k)) hi.wcs_cards.emplace_back(card, 80);
        }
    }
    return false;
}

static std::string compose_filter_name(const PrimaryMeta& pm) {
    if (!pm.filt_single.empty()) return pm.filt_single;
    if (pm.filt1.find("CLEAR") != std::string::npos) return pm.filt2;
    if (pm.filt2.find("CLEAR") != std::string::npos) return pm.filt1;
    return pm.filt1 + (pm.filt2.empty() ? "" : "+" + pm.filt2);
}

} // namespace

bool stream_hst_acs_s3_multi(const std::string& s3_url, const std::vector<int>& sci_exts,
                             std::vector<HstImageHost>& out_chips, bool quiet, int range_threads) {
    out_chips.clear();
    if (sci_exts.empty()) return false;
    double t0 = now_ms();
    size_t sl = s3_url.rfind('/');
    std::string dataset = (sl != std::string::npos) ? s3_url.substr(sl + 1) : s3_url;

    int max_ext = 0;
    for (int e : sci_exts) max_ext = std::max(max_ext, e + 2);
    void* curl = get_thread_curl();
    if (!curl) return false;

    std::vector<HduInfo> hdus;
    uint64_t off = 0;
    uint64_t known_file_size = 0;
    PrimaryMeta pm;
    uint64_t hdr_streamed = 0;

    if (!quiet) std::printf("[s3-hst] Peeking FITS HDU table via HTTP Range (%s, zero disk)...\n", dataset.c_str());
    for (int h = 0; h <= max_ext; ++h) {
        // If Content-Range already proved exact EOF right after HDU 3, stop cleanly (genuine 1-chip FITS!)
        if (h >= 4 && hdus.size() >= 4 && known_file_size > 0 && off >= known_file_size) {
            break;
        }
        HduInfo hi;
        hi.index   = h;
        hi.hdr_off = off;
        bool found_end = false;
        int pcount = 0, gcount = 1;
        uint64_t scan_off = 0;
        constexpr uint64_t kChunk = 34560; // 12 FITS blocks
        constexpr uint64_t kMaxHdr = 288000; // 100 FITS blocks max

        while (!found_end && scan_off < kMaxHdr) {
            std::vector<uint8_t> part;
            long http_code = 0;
            uint64_t cr_total = 0;
            bool ok_req = http_range(curl, s3_url, off + scan_off, kChunk, part, 3, &http_code, &cr_total);
            if (cr_total > 0) known_file_size = cr_total;
            if (!ok_req || part.size() < 2880) {
                // Only treat missing HDU 4+ as a genuine 1-chip FITS when EOF is proven
                // (HTTP 416 Range Not Satisfiable at start of HDU, or offset >= Content-Range total size).
                // Never mask a transient HTTP 5xx/timeout/truncation as a valid 1-chip exposure!
                bool proven_eof = (h >= 4 && hdus.size() >= 4 && scan_off == 0 &&
                                   (http_code == 416 || (known_file_size > 0 && off >= known_file_size)));
                if (proven_eof) { found_end = false; break; }
                if (!quiet) std::fprintf(stderr, "[s3-hst] Failed reading HDU %d header at offset %llu (http=%ld, total=%llu, %s)\n",
                                         h, static_cast<unsigned long long>(off + scan_off), http_code,
                                         static_cast<unsigned long long>(known_file_size), dataset.c_str());
                return false;
            }
            hdr_streamed += part.size();
            found_end = parse_header_chunk(part.data(), part.size(), scan_off, h, hi, pcount, gcount, pm);
            scan_off += part.size();
        }
        if (!found_end) {
            bool proven_eof = (h >= 4 && hdus.size() >= 4 && scan_off == 0 &&
                               (known_file_size > 0 && off >= known_file_size));
            if (proven_eof) break;
            if (!quiet) std::fprintf(stderr, "[s3-hst] HDU %d header incomplete or > %llu bytes (%s)\n",
                                     h, static_cast<unsigned long long>(kMaxHdr), dataset.c_str());
            return false;
        }
        uint64_t nelem = (hi.naxis == 0) ? 0ULL :
                         (hi.naxis == 1 ? static_cast<uint64_t>(hi.naxis1)
                                        : static_cast<uint64_t>(hi.naxis1) * static_cast<uint64_t>(hi.naxis2));
        hi.data_off   = off + hi.hdr_bytes;
        hi.data_bytes = static_cast<uint64_t>(std::abs(hi.bitpix) / 8) *
                        static_cast<uint64_t>(gcount) * (static_cast<uint64_t>(pcount) + nelem);
        uint64_t data_pad = ((hi.data_bytes + 2879ULL) / 2880ULL) * 2880ULL;
        hdus.push_back(std::move(hi));
        off = hdus.back().data_off + data_pad;
    }

    std::string filter_name = compose_filter_name(pm);
    std::string inst_full = pm.instrume + (pm.detector.empty() ? "" : "/" + pm.detector);

    for (size_t ci = 0; ci < sci_exts.size(); ++ci) {
        int sci_ext = sci_exts[ci];
        int dq_ext  = sci_ext + 2;
        if (dq_ext >= static_cast<int>(hdus.size())) {
            if (!out_chips.empty()) continue; // Proven 1-chip exposure already loaded
            return false;
        }
        const HduInfo& h_sci = hdus[sci_ext];
        const HduInfo& h_dq  = hdus[dq_ext];
        if (h_sci.extname != "SCI" || h_dq.extname != "DQ" ||
            h_sci.bitpix != -32 || h_dq.bitpix != 16 || h_sci.naxis1 <= 0 || h_sci.naxis2 <= 0) {
            if (!out_chips.empty()) continue; // 1-chip WFC3/ACS exposure (e.g. HDU 4 is D2IMARR, not SCI 2)
            if (!quiet) std::fprintf(stderr, "[s3-hst] Unexpected SCI/DQ format for ext=%d (%s)\n", sci_ext, dataset.c_str());
            return false;
        }
        HstImageHost out;
        out.url              = s3_url;
        out.dataset          = dataset;
        out.instrument       = inst_full;
        out.object_name      = pm.obj_name;
        out.filter_name      = filter_name;
        out.date_obs         = pm.date_obs;
        out.expflag          = pm.expflag;
        out.scan_typ         = pm.scan_typ;
        out.mtflag           = pm.mtflag;
        out.sci_ext          = sci_ext;
        out.exptime_s        = pm.exptime_s;
        out.ra_targ          = pm.ra_targ;
        out.dec_targ         = pm.dec_targ;
        out.width            = h_sci.naxis1;
        out.height           = h_sci.naxis2;
        out.file_total_bytes = (known_file_size > 0) ? known_file_size : off;
        out.wcs_cards        = h_sci.wcs_cards;
        out.bytes_streamed   = (ci == 0) ? hdr_streamed : 0ULL;

        if (!quiet) {
            std::printf("[s3-hst] Target='%s' Filter=%s Date=%s Exp=%.1fs | Streaming HDU %d SCI (%.2f MB) + HDU %d DQ (%.2f MB) + %zu WCS/SIP cards...\n",
                        out.object_name.c_str(), out.filter_name.c_str(), out.date_obs.c_str(), out.exptime_s,
                        sci_ext, h_sci.data_bytes / 1e6, dq_ext, h_dq.data_bytes / 1e6, out.wcs_cards.size());
            std::fflush(stdout);
        }

        // Zero CPU byte-swap & zero extra RAM copy: move raw big-endian S3 buffers straight into HstImageHost for GPU __byte_perm!
        if (!http_range_parallel(s3_url, h_sci.data_off, h_sci.data_bytes, out.raw_sci_be, range_threads)) return false;
        if (!http_range_parallel(s3_url, h_dq.data_off,  h_dq.data_bytes,  out.raw_dq_be,  range_threads)) return false;
        out.bytes_streamed += out.raw_sci_be.size() + out.raw_dq_be.size();
        const size_t npix = static_cast<size_t>(out.width) * static_cast<size_t>(out.height);
        if (out.raw_sci_be.size() < npix * 4 || out.raw_dq_be.size() < npix * 2) return false;
        out.stream_ms = now_ms() - t0;
        out_chips.push_back(std::move(out));
    }

    uint64_t tot_b = 0;
    for (const auto& c : out_chips) tot_b += c.bytes_streamed;
    if (!quiet) {
        std::printf("[s3-hst] Streamed %zu chip(s) (%.2f MB total, 0.00 GB disk) in %.2f s\n",
                    out_chips.size(), tot_b / 1e6, (now_ms() - t0) / 1000.0);
    }
    return true;
}

bool stream_hst_acs_s3(const std::string& s3_url, int sci_ext, HstImageHost& out) {
    std::vector<HstImageHost> chips;
    if (!stream_hst_acs_s3_multi(s3_url, {sci_ext}, chips) || chips.empty()) return false;
    out = std::move(chips[0]);
    return true;
}

bool load_hst_fits_local_multi(const std::string& fits_path, const std::vector<int>& sci_exts,
                               std::vector<HstImageHost>& out_chips, bool quiet) {
    out_chips.clear();
    if (sci_exts.empty()) return false;
    double t0 = now_ms();
    std::ifstream f(fits_path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (!quiet) std::fprintf(stderr, "[fits-local] Cannot open FITS file: %s\n", fits_path.c_str());
        return false;
    }
    uint64_t file_size = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);

    size_t sl = fits_path.rfind('/');
    std::string dataset = (sl != std::string::npos) ? fits_path.substr(sl + 1) : fits_path;
    int max_ext = 0;
    for (int e : sci_exts) max_ext = std::max(max_ext, e + 2);

    std::vector<HduInfo> hdus;
    uint64_t off = 0, hdr_read = 0;
    PrimaryMeta pm;
    constexpr uint64_t kMaxHdr = 288000;

    for (int h = 0; h <= max_ext; ++h) {
        if (off >= file_size) {
            if (h >= 4 && hdus.size() >= 4) break; // Proven EOF on 1-chip FITS
            return false;
        }
        HduInfo hi;
        hi.index   = h;
        hi.hdr_off = off;
        bool found_end = false;
        int pcount = 0, gcount = 1;
        uint64_t scan_off = 0;
        std::vector<uint8_t> blk(2880);
        while (!found_end && scan_off < kMaxHdr && off + scan_off + 2880 <= file_size) {
            f.seekg(static_cast<std::streamoff>(off + scan_off), std::ios::beg);
            if (!f.read(reinterpret_cast<char*>(blk.data()), 2880)) return false;
            hdr_read += 2880;
            found_end = parse_header_chunk(blk.data(), 2880, scan_off, h, hi, pcount, gcount, pm);
            scan_off += 2880;
        }
        if (!found_end) return false;
        uint64_t nelem = (hi.naxis == 0) ? 0ULL :
                         (hi.naxis == 1 ? static_cast<uint64_t>(hi.naxis1)
                                        : static_cast<uint64_t>(hi.naxis1) * static_cast<uint64_t>(hi.naxis2));
        hi.data_off   = off + hi.hdr_bytes;
        hi.data_bytes = static_cast<uint64_t>(std::abs(hi.bitpix) / 8) *
                        static_cast<uint64_t>(gcount) * (static_cast<uint64_t>(pcount) + nelem);
        uint64_t data_pad = ((hi.data_bytes + 2879ULL) / 2880ULL) * 2880ULL;
        hdus.push_back(std::move(hi));
        off = hdus.back().data_off + data_pad;
    }

    std::string filter_name = compose_filter_name(pm);
    std::string inst_full = pm.instrume + (pm.detector.empty() ? "" : "/" + pm.detector);

    for (size_t ci = 0; ci < sci_exts.size(); ++ci) {
        int sci_ext = sci_exts[ci];
        int dq_ext  = sci_ext + 2;
        if (dq_ext >= static_cast<int>(hdus.size())) {
            if (!out_chips.empty()) continue;
            return false;
        }
        const HduInfo& h_sci = hdus[sci_ext];
        const HduInfo& h_dq  = hdus[dq_ext];
        if (h_sci.extname != "SCI" || h_dq.extname != "DQ" ||
            h_sci.bitpix != -32 || h_dq.bitpix != 16 || h_sci.naxis1 <= 0 || h_sci.naxis2 <= 0) {
            if (!out_chips.empty()) continue;
            return false;
        }
        HstImageHost out;
        out.url              = fits_path;
        out.dataset          = dataset;
        out.instrument       = inst_full;
        out.object_name      = pm.obj_name;
        out.filter_name      = filter_name;
        out.date_obs         = pm.date_obs;
        out.expflag          = pm.expflag;
        out.scan_typ         = pm.scan_typ;
        out.mtflag           = pm.mtflag;
        out.sci_ext          = sci_ext;
        out.exptime_s        = pm.exptime_s;
        out.ra_targ          = pm.ra_targ;
        out.dec_targ         = pm.dec_targ;
        out.width            = h_sci.naxis1;
        out.height           = h_sci.naxis2;
        out.file_total_bytes = file_size;
        out.wcs_cards        = h_sci.wcs_cards;
        out.bytes_streamed   = (ci == 0) ? hdr_read : 0ULL;

        out.raw_sci_be.resize(static_cast<size_t>(h_sci.data_bytes));
        f.seekg(static_cast<std::streamoff>(h_sci.data_off), std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(out.raw_sci_be.data()), static_cast<std::streamsize>(h_sci.data_bytes))) return false;
        out.raw_dq_be.resize(static_cast<size_t>(h_dq.data_bytes));
        f.seekg(static_cast<std::streamoff>(h_dq.data_off), std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(out.raw_dq_be.data()), static_cast<std::streamsize>(h_dq.data_bytes))) return false;
        out.bytes_streamed += out.raw_sci_be.size() + out.raw_dq_be.size();
        const size_t npix = static_cast<size_t>(out.width) * static_cast<size_t>(out.height);
        if (out.raw_sci_be.size() < npix * 4 || out.raw_dq_be.size() < npix * 2) return false;
        out.stream_ms = now_ms() - t0;
        out_chips.push_back(std::move(out));
    }
    return !out_chips.empty();
}

} // namespace hubblemrt
