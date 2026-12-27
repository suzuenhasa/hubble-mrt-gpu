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
constexpr int kOptRange          = 10007;
constexpr int kOptUserAgent      = 10018;
constexpr int kOptFollowLocation = 52;
constexpr int kOptTimeout        = 13;
constexpr int kOptConnectTimeout = 78;
constexpr int kOptNoSignal       = 99;
constexpr int kOptTcpKeepAlive   = 213;
constexpr int kInfoResponseCode  = 0x200002;

static size_t write_vec_cb(void* ptr, size_t size, size_t nmemb, void* ud) {
    auto* v = static_cast<std::vector<uint8_t>*>(ud);
    size_t n = size * nmemb;
    size_t old = v->size();
    v->resize(old + n);
    std::memcpy(v->data() + old, ptr, n);
    return n;
}

static bool http_range(void* curl, const std::string& url, uint64_t off, uint64_t len,
                       std::vector<uint8_t>& out, int retries = 3)
{
    const auto& C = curl_api();
    char rhdr[64];
    std::snprintf(rhdr, sizeof(rhdr), "%llu-%llu",
                  static_cast<unsigned long long>(off),
                  static_cast<unsigned long long>(off + len - 1));
    for (int a = 0; a < retries; ++a) {
        out.clear();
        out.reserve(static_cast<size_t>(len));
        C.easy_reset(curl);
        C.easy_setopt(curl, kOptUrl, url.c_str());
        C.easy_setopt(curl, kOptRange, rhdr);
        C.easy_setopt(curl, kOptWriteFunction, reinterpret_cast<void*>(write_vec_cb));
        C.easy_setopt(curl, kOptWriteData, &out);
        C.easy_setopt(curl, kOptFollowLocation, 1L);
        C.easy_setopt(curl, kOptTimeout, 90L);
        C.easy_setopt(curl, kOptConnectTimeout, 15L);
        C.easy_setopt(curl, kOptTcpKeepAlive, 1L);
        C.easy_setopt(curl, kOptUserAgent, "hubble-mrt-gpu/1.0 (open-science research)");
        C.easy_setopt(curl, kOptNoSignal, 1L);
        int res = C.easy_perform(curl);
        long code = 0;
        C.easy_getinfo(curl, kInfoResponseCode, &code);
        if (res == 0 && (code == 206 || code == 200)) return true;
        if (res == 0 && (code == 404 || code == 403 || code == 416)) return false; // fast-fail on missing/out-of-range
        std::this_thread::sleep_for(std::chrono::milliseconds(250 * (1 << a)));
    }
    return false;
}

// Parallel multi-chunk HTTP Range downloader for fast zero-disk HDU streaming
static bool http_range_parallel(const std::string& url, uint64_t off, uint64_t total_len,
                                std::vector<uint8_t>& out, int n_threads = 4)
{
    out.resize(static_cast<size_t>(total_len));
    if (total_len < (4u << 20) || n_threads <= 1) {
        void* c = curl_api().easy_init();
        std::vector<uint8_t> tmp;
        bool ok = http_range(c, url, off, total_len, tmp);
        curl_api().easy_cleanup(c);
        if (!ok || tmp.size() < total_len) return false;
        std::memcpy(out.data(), tmp.data(), static_cast<size_t>(total_len));
        return true;
    }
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
    // Preserve all WCS, SIP, distortion, and pointing geometry cards verbatim
    return (k.rfind("CTYPE", 0) == 0 || k.rfind("CRPIX", 0) == 0 || k.rfind("CRVAL", 0) == 0 ||
            k.rfind("CD", 0) == 0    || k.rfind("CUNIT", 0) == 0 || k.rfind("WCS", 0) == 0   ||
            k.rfind("LTV", 0) == 0   || k.rfind("LTM", 0) == 0   || k.rfind("A_", 0) == 0    ||
            k.rfind("B_", 0) == 0    || k.rfind("AP_", 0) == 0   || k.rfind("BP_", 0) == 0   ||
            k.rfind("CPDIS", 0) == 0 || k.rfind("DP", 0) == 0    || k.rfind("D2IM", 0) == 0  ||
            k == "RADESYS" || k == "EQUINOX" || k == "ORIENTAT" || k == "PA_APER" ||
            k == "VAFACTOR" || k == "CCDCHIP" || k == "RA_APER" || k == "DEC_APER");
}

static inline float read_be_f32(const uint8_t* p) {
    uint32_t u;
    std::memcpy(&u, p, 4);
    u = __builtin_bswap32(u);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline int16_t read_be_i16(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    u = __builtin_bswap16(u);
    return static_cast<int16_t>(u);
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
    void* curl = curl_api().easy_init();
    if (!curl) return false;

    std::vector<HduInfo> hdus;
    uint64_t off = 0;
    std::string filt1, filt2, filt_single, instrume, detector, obj_name, date_obs, expflag, scan_typ;
    bool mtflag = false;
    double exptime_s = 0.0, ra_targ = 0.0, dec_targ = 0.0;
    uint64_t hdr_streamed = 0;

    if (!quiet) std::printf("[s3-hst] Peeking FITS HDU table via HTTP Range (%s, zero disk)...\n", dataset.c_str());
    for (int h = 0; h <= max_ext; ++h) {
        std::vector<uint8_t> blk;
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
            if (!http_range(curl, s3_url, off + scan_off, kChunk, part) || part.size() < 2880) {
                // Gracefully support 1-chip FITS files (only HDUs 0..3 present) if chip 1 already found
                if (h >= 4 && hdus.size() >= 4) { found_end = false; break; }
                if (!quiet) std::fprintf(stderr, "[s3-hst] Failed reading HDU %d header at offset %llu (%s)\n",
                                         h, static_cast<unsigned long long>(off + scan_off), dataset.c_str());
                curl_api().easy_cleanup(curl);
                return false;
            }
            hdr_streamed += part.size();
            for (size_t b = 0; b + 2880 <= part.size() && !found_end; b += 2880) {
                for (size_t c = 0; c < 2880; c += 80) {
                    const char* card = reinterpret_cast<const char*>(part.data() + b + c);
                    if (std::memcmp(card, "END     ", 8) == 0) {
                        hi.hdr_bytes = scan_off + b + 2880;
                        found_end = true;
                        break;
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
                    else if (h == 0 && k == "INSTRUME") instrume = trim_fits_val(card);
                    else if (h == 0 && k == "DETECTOR") detector = trim_fits_val(card);
                    else if (h == 0 && k == "TARGNAME") obj_name = trim_fits_val(card);
                    else if (h == 0 && k == "FILTER1")  filt1 = trim_fits_val(card);
                    else if (h == 0 && k == "FILTER2")  filt2 = trim_fits_val(card);
                    else if (h == 0 && k == "FILTER")   filt_single = trim_fits_val(card);
                    else if (h == 0 && k == "DATE-OBS") date_obs = trim_fits_val(card);
                    else if (h == 0 && k == "MTFLAG")   mtflag = (trim_fits_val(card) == "T");
                    else if (h == 0 && k == "EXPFLAG")  expflag = trim_fits_val(card);
                    else if (h == 0 && k == "SCAN_TYP") scan_typ = trim_fits_val(card);
                    else if (h == 0 && k == "EXPTIME")  exptime_s = std::atof(trim_fits_val(card).c_str());
                    else if (h == 0 && k == "RA_TARG")  ra_targ = std::atof(trim_fits_val(card).c_str());
                    else if (h == 0 && k == "DEC_TARG") dec_targ = std::atof(trim_fits_val(card).c_str());
                    if (is_preserved_wcs_card(k)) hi.wcs_cards.emplace_back(card, 80);
                }
            }
            scan_off += part.size();
        }
        if (!found_end) {
            if (h >= 4 && hdus.size() >= 4) break; // 1-chip FITS file ended cleanly after HDU 3
            if (!quiet) std::fprintf(stderr, "[s3-hst] HDU %d header > %llu bytes (%s)\n",
                                     h, static_cast<unsigned long long>(kMaxHdr), dataset.c_str());
            curl_api().easy_cleanup(curl);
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
    curl_api().easy_cleanup(curl);

    std::string filter_name;
    if (!filt_single.empty()) filter_name = filt_single;
    else if (filt1.find("CLEAR") != std::string::npos) filter_name = filt2;
    else if (filt2.find("CLEAR") != std::string::npos) filter_name = filt1;
    else filter_name = filt1 + (filt2.empty() ? "" : "+" + filt2);
    std::string inst_full = instrume + (detector.empty() ? "" : "/" + detector);

    for (size_t ci = 0; ci < sci_exts.size(); ++ci) {
        int sci_ext = sci_exts[ci];
        int dq_ext  = sci_ext + 2;
        if (dq_ext >= static_cast<int>(hdus.size())) {
            if (!out_chips.empty()) continue; // 1-chip exposure already loaded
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
        out.object_name      = obj_name;
        out.filter_name      = filter_name;
        out.date_obs         = date_obs;
        out.expflag          = expflag;
        out.scan_typ         = scan_typ;
        out.mtflag           = mtflag;
        out.sci_ext          = sci_ext;
        out.exptime_s        = exptime_s;
        out.ra_targ          = ra_targ;
        out.dec_targ         = dec_targ;
        out.width            = h_sci.naxis1;
        out.height           = h_sci.naxis2;
        out.file_total_bytes = off;
        out.wcs_cards        = h_sci.wcs_cards;
        out.bytes_streamed   = (ci == 0) ? hdr_streamed : 0ULL;

        if (!quiet) {
            std::printf("[s3-hst] Target='%s' Filter=%s Date=%s Exp=%.1fs | Streaming HDU %d SCI (%.2f MB) + HDU %d DQ (%.2f MB) + %zu WCS/SIP cards...\n",
                        out.object_name.c_str(), out.filter_name.c_str(), out.date_obs.c_str(), out.exptime_s,
                        sci_ext, h_sci.data_bytes / 1e6, dq_ext, h_dq.data_bytes / 1e6, out.wcs_cards.size());
            std::fflush(stdout);
        }

        std::vector<uint8_t> raw_sci, raw_dq;
        if (!http_range_parallel(s3_url, h_sci.data_off, h_sci.data_bytes, raw_sci, range_threads)) return false;
        if (!http_range_parallel(s3_url, h_dq.data_off,  h_dq.data_bytes,  raw_dq,  range_threads)) return false;
        out.bytes_streamed += raw_sci.size() + raw_dq.size();

        const size_t npix = static_cast<size_t>(out.width) * static_cast<size_t>(out.height);
        out.sci.resize(npix);
        out.dq.resize(npix);
        for (size_t i = 0; i < npix; ++i) {
            out.sci[i] = read_be_f32(raw_sci.data() + i * 4);
            out.dq[i]  = read_be_i16(raw_dq.data()  + i * 2);
        }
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

} // namespace hubblemrt
