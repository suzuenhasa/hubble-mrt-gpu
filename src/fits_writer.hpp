#pragma once
// Minimal dependency-free FITS writer (IEEE-754 big-endian, 2880-byte blocks).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace fitsout {

struct Card {
    std::string key;
    std::string val;     // already formatted (string with quotes, number, or T/F)
    std::string comment;
    std::string raw80;   // optional verbatim 80-byte FITS card
};

inline std::string format_card(const Card& c) {
    if (c.raw80.size() == 80) return c.raw80;
    char buf[81];
    std::memset(buf, ' ', 80);
    buf[80] = '\0';
    size_t klen = std::min<size_t>(8, c.key.size());
    std::memcpy(buf, c.key.data(), klen);
    buf[8] = '=';
    buf[9] = ' ';
    std::string rhs;
    if (!c.val.empty() && c.val[0] == '\'') {
        rhs = c.val;
        if (rhs.size() < 20) rhs.append(20 - rhs.size(), ' ');
    } else {
        if (c.val.size() < 20) rhs.append(20 - c.val.size(), ' ');
        rhs += c.val;
    }
    if (!c.comment.empty()) rhs += " / " + c.comment;
    size_t rlen = std::min<size_t>(70, rhs.size());
    std::memcpy(buf + 10, rhs.data(), rlen);
    return std::string(buf, 80);
}

inline Card card_raw80(const std::string& raw) {
    std::string s = raw;
    if (s.size() < 80) s.append(80 - s.size(), ' ');
    else if (s.size() > 80) s.resize(80);
    return {"", "", "", s};
}
inline Card card_str(const char* k, const std::string& s, const char* cmt = "") {
    std::string q = "'" + s;
    if (q.size() < 9) q.append(9 - q.size(), ' ');
    q += "'";
    return {k, q, cmt, ""};
}
inline Card card_int(const char* k, int64_t v, const char* cmt = "") {
    return {k, std::to_string(v), cmt, ""};
}
inline Card card_dbl(const char* k, double v, const char* cmt = "") {
    char b[48];
    std::snprintf(b, sizeof(b), "%.12G", v);
    return {k, b, cmt, ""};
}
inline Card card_bool(const char* k, bool v, const char* cmt = "") {
    return {k, v ? "T" : "F", cmt, ""};
}

inline void write_header_block(std::ofstream& ofs, const std::vector<Card>& cards) {
    std::string hdr;
    hdr.reserve((cards.size() + 1) * 80);
    for (const auto& c : cards) hdr += format_card(c);
    std::string end_card(80, ' ');
    std::memcpy(&end_card[0], "END", 3);
    hdr += end_card;
    size_t pad = (2880 - (hdr.size() % 2880)) % 2880;
    hdr.append(pad, ' ');
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
}

inline void write_pad_zeros(std::ofstream& ofs, size_t data_bytes) {
    size_t pad = (2880 - (data_bytes % 2880)) % 2880;
    if (pad > 0) {
        std::vector<char> z(pad, 0);
        ofs.write(z.data(), static_cast<std::streamsize>(pad));
    }
}

inline void write_f32_be(std::ofstream& ofs, const float* data, size_t n) {
    std::vector<uint32_t> buf(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &data[i], 4);
        buf[i] = ((u & 0x000000FFu) << 24) | ((u & 0x0000FF00u) << 8) |
                 ((u & 0x00FF0000u) >> 8)  | ((u & 0xFF000000u) >> 24);
    }
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n * 4));
    write_pad_zeros(ofs, n * 4);
}

inline void write_u8(std::ofstream& ofs, const uint8_t* data, size_t n) {
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
    write_pad_zeros(ofs, n);
}

} // namespace fitsout
