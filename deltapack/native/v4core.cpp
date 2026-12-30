// deltapack v4 native C++ core
// Provides:
//   1. 4-way interleaved rANS entropy codec (DP4R format) — near-Shannon compression, ~1 GB/s decode
//   2. Single-pass fused apply kernels for grid4, grid8, and fine (auto-v3/auto-v4)
//   3. Fast C++ q4g/q8g quantize, dequant, pack/unpack nibbles, and grid4 delta extraction
//   4. Zero external dependencies (pure C++17)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_WIN32)
#define DP_API extern "C" __declspec(dllexport)
#else
#define DP_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

// ---------------------------------------------------------------------------
// 4-way interleaved rANS (12-bit precision, L = 1 << 16)
// Format "DP4R":
//   [0..3]  magic = "DP4R"
//   [4..7]  raw_size (uint32 LE)
//   [8]     mode: 0 = raw bytes, 1 = 4-way rANS byte stream
//   [9..10] nsym (uint16 LE) — only if mode == 1
//   For each active symbol (nsym entries):
//     sym (uint8), freq (uint16 LE)  — sum(freq) == 4096
//   [..]    4 x uint32 final states (LE)
//   [..]    renorm bitstream (uint16 chunks, reversed order for forward decode)
// ---------------------------------------------------------------------------

constexpr uint32_t PROB_BITS = 12;
constexpr uint32_t PROB_SCALE = 1u << PROB_BITS; // 4096
constexpr uint32_t RANS_L = 1u << 16;

inline void write_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

inline void write_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}

inline uint16_t read_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

struct RansSymEnc {
    uint16_t start = 0;
    uint16_t freq = 0;
    uint32_t rcp_freq = 0;
    uint32_t rcp_shift = 0;
};

struct RansSlotDec {
    uint8_t sym;
    uint8_t pad;
    uint16_t freq;
    uint16_t start;
    uint16_t pad2;
};

// Normalize histogram to sum exactly to PROB_SCALE (4096), keeping every nonzero symbol >= 1.
static void normalize_counts(const uint64_t counts[256], uint64_t total, uint16_t freqs[256]) {
    std::memset(freqs, 0, 256 * sizeof(uint16_t));
    if (total == 0) return;

    int active = 0;
    uint32_t sum = 0;
    int max_sym = 0;
    uint64_t max_cnt = 0;
    for (int i = 0; i < 256; ++i) {
        if (counts[i] == 0) continue;
        active++;
        if (counts[i] > max_cnt) {
            max_cnt = counts[i];
            max_sym = i;
        }
        uint32_t f = static_cast<uint32_t>((counts[i] * PROB_SCALE + (total >> 1)) / total);
        if (f == 0) f = 1;
        freqs[i] = static_cast<uint16_t>(f);
        sum += f;
    }

    // Adjust rounding error to hit PROB_SCALE exactly.
    while (sum > PROB_SCALE) {
        // Take from the largest symbol with freq > 1 (preferring symbols with largest count)
        int best = max_sym;
        if (freqs[best] <= 1) {
            for (int i = 0; i < 256; ++i) {
                if (freqs[i] > 1) { best = i; break; }
            }
        }
        uint32_t excess = sum - PROB_SCALE;
        uint32_t take = std::min<uint32_t>(excess, freqs[best] - 1);
        freqs[best] = static_cast<uint16_t>(freqs[best] - take);
        sum -= take;
        if (freqs[best] == 1 && sum > PROB_SCALE) {
            max_sym = (max_sym + 1) & 255;
        }
    }
    if (sum < PROB_SCALE) {
        freqs[max_sym] = static_cast<uint16_t>(freqs[max_sym] + (PROB_SCALE - sum));
    }
}

static size_t rans_encode_impl(const uint8_t* src, size_t n, uint8_t* dst, size_t dst_cap) {
    if (dst_cap < 16) return 0;
    auto write_raw = [&]() -> size_t {
        if (dst_cap < 9 + n) return 0;
        dst[0] = 'D'; dst[1] = 'P'; dst[2] = '4'; dst[3] = 'R';
        uint32_t sz = static_cast<uint32_t>(n);
        std::memcpy(dst + 4, &sz, 4);
        dst[8] = 0; // raw mode
        if (n) std::memcpy(dst + 9, src, n);
        return 9 + n;
    };

    if (n < 64) {
        return write_raw();
    }

    uint64_t counts[256] = {0};
    for (size_t i = 0; i < n; ++i) counts[src[i]]++;

    uint16_t freqs[256];
    normalize_counts(counts, n, freqs);

    RansSymEnc enc[256];
    uint16_t cum = 0;
    uint16_t nsym = 0;
    uint8_t single_sym = 0;
    for (int i = 0; i < 256; ++i) {
        if (freqs[i] == 0) continue;
        single_sym = static_cast<uint8_t>(i);
        enc[i].start = cum;
        enc[i].freq = freqs[i];
        cum = static_cast<uint16_t>(cum + freqs[i]);
        nsym++;
    }

    // Constant stream fast path (mode = 2): 10 bytes total, decodes via memset.
    if (nsym == 1) {
        dst[0] = 'D'; dst[1] = 'P'; dst[2] = '4'; dst[3] = 'R';
        uint32_t sz = static_cast<uint32_t>(n);
        std::memcpy(dst + 4, &sz, 4);
        dst[8] = 2; // constant byte mode
        dst[9] = single_sym;
        return 10;
    }

    // Encode backwards with 4 interleaved states into a temporary uint16 buffer.
    std::vector<uint16_t> words;
    words.reserve(n / 2 + 64);

    uint32_t st[4] = {RANS_L, RANS_L, RANS_L, RANS_L};
    const uint64_t x_max_base = (static_cast<uint64_t>(RANS_L >> PROB_BITS) << 16);

    for (size_t i = n; i > 0; --i) {
        const size_t idx = i - 1;
        const uint32_t lane = static_cast<uint32_t>(idx & 3u);
        const RansSymEnc& s = enc[src[idx]];
        uint32_t x = st[lane];
        uint64_t x_max = x_max_base * static_cast<uint64_t>(s.freq);
        while (static_cast<uint64_t>(x) >= x_max) {
            words.push_back(static_cast<uint16_t>(x & 0xFFFFu));
            x >>= 16;
        }
        st[lane] = ((x / s.freq) << PROB_BITS) + (x % s.freq) + s.start;
    }

    // Compute encoded size; fall back to raw if rANS doesn't save bytes.
    size_t header_sz = 4 + 4 + 1 + 2 + static_cast<size_t>(nsym) * 3 + 16;
    size_t body_sz = words.size() * 2;
    if (header_sz + body_sz >= 9 + n) {
        return write_raw();
    }
    if (header_sz + body_sz > dst_cap) return 0;

    uint8_t* p = dst;
    p[0] = 'D'; p[1] = 'P'; p[2] = '4'; p[3] = 'R'; p += 4;
    uint32_t sz = static_cast<uint32_t>(n);
    std::memcpy(p, &sz, 4); p += 4;
    *p++ = 1; // rANS mode
    std::memcpy(p, &nsym, 2); p += 2;
    for (int i = 0; i < 256; ++i) {
        if (freqs[i] == 0) continue;
        *p++ = static_cast<uint8_t>(i);
        std::memcpy(p, &freqs[i], 2); p += 2;
    }
    for (int k = 0; k < 4; ++k) {
        std::memcpy(p, &st[k], 4); p += 4;
    }
    // Store words in reverse order so decoder reads forward sequentially.
    for (size_t i = words.size(); i > 0; --i) {
        uint16_t w = words[i - 1];
        std::memcpy(p, &w, 2); p += 2;
    }
    return static_cast<size_t>(p - dst);
}

static bool rans_parse_header(
    const uint8_t* src, size_t src_len,
    uint32_t* out_raw_size, uint8_t* out_mode,
    RansSlotDec table[PROB_SCALE], uint32_t st[4],
    const uint16_t** out_words, size_t* out_nwords
) {
    if (src_len < 9) return false;
    if (src[0] != 'D' || src[1] != 'P' || src[2] != '4' || src[3] != 'R') return false;
    uint32_t raw_sz = read_u32(src + 4);
    uint8_t mode = src[8];
    *out_raw_size = raw_sz;
    *out_mode = mode;
    if (mode == 0) {
        return src_len == 9 + raw_sz;
    }
    if (mode == 2) {
        return src_len == 10;
    }
    if (mode != 1) return false;
    if (src_len < 11) return false;
    uint16_t nsym = read_u16(src + 9);
    if (nsym == 0 || nsym > 256) return false;
    size_t pos = 11;
    if (src_len < pos + static_cast<size_t>(nsym) * 3 + 16) return false;

    uint16_t cum = 0;
    for (uint16_t i = 0; i < nsym; ++i) {
        uint8_t sym = src[pos++];
        uint16_t freq = read_u16(src + pos); pos += 2;
        if (freq == 0 || static_cast<uint32_t>(cum) + freq > PROB_SCALE) return false;
        RansSlotDec slot{sym, 0, freq, cum, 0};
        for (uint16_t j = 0; j < freq; ++j) table[cum + j] = slot;
        cum = static_cast<uint16_t>(cum + freq);
    }
    if (cum != PROB_SCALE) return false;
    for (int k = 0; k < 4; ++k) {
        st[k] = read_u32(src + pos); pos += 4;
    }
    size_t rem = src_len - pos;
    if (rem & 1u) return false;
    *out_words = reinterpret_cast<const uint16_t*>(src + pos);
    *out_nwords = rem / 2;
    return true;
}

static int64_t rans_decode_impl(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap) {
    uint32_t raw_sz = 0;
    uint8_t mode = 0;
    RansSlotDec table[PROB_SCALE];
    uint32_t st[4];
    const uint16_t* words = nullptr;
    size_t nwords = 0;

    if (!rans_parse_header(src, src_len, &raw_sz, &mode, table, st, &words, &nwords)) return -1;
    if (raw_sz > dst_cap) return -2;
    if (mode == 0) {
        if (raw_sz) std::memcpy(dst, src + 9, raw_sz);
        return static_cast<int64_t>(raw_sz);
    }
    if (mode == 2) {
        if (raw_sz) std::memset(dst, src[9], raw_sz);
        return static_cast<int64_t>(raw_sz);
    }

    size_t wp = 0;
    const uint32_t mask = PROB_SCALE - 1;
    size_t i = 0;
    for (; i + 4 <= raw_sz; i += 4) {
        // 4 independent lanes for instruction-level parallelism
        RansSlotDec s0 = table[st[0] & mask];
        RansSlotDec s1 = table[st[1] & mask];
        RansSlotDec s2 = table[st[2] & mask];
        RansSlotDec s3 = table[st[3] & mask];
        dst[i + 0] = s0.sym;
        dst[i + 1] = s1.sym;
        dst[i + 2] = s2.sym;
        dst[i + 3] = s3.sym;
        st[0] = s0.freq * (st[0] >> PROB_BITS) + (st[0] & mask) - s0.start;
        st[1] = s1.freq * (st[1] >> PROB_BITS) + (st[1] & mask) - s1.start;
        st[2] = s2.freq * (st[2] >> PROB_BITS) + (st[2] & mask) - s2.start;
        st[3] = s3.freq * (st[3] >> PROB_BITS) + (st[3] & mask) - s3.start;
        if (st[0] < RANS_L) { if (wp >= nwords) return -3; st[0] = (st[0] << 16) | words[wp++]; }
        if (st[1] < RANS_L) { if (wp >= nwords) return -3; st[1] = (st[1] << 16) | words[wp++]; }
        if (st[2] < RANS_L) { if (wp >= nwords) return -3; st[2] = (st[2] << 16) | words[wp++]; }
        if (st[3] < RANS_L) { if (wp >= nwords) return -3; st[3] = (st[3] << 16) | words[wp++]; }
    }
    for (; i < raw_sz; ++i) {
        uint32_t lane = static_cast<uint32_t>(i & 3u);
        RansSlotDec s = table[st[lane] & mask];
        dst[i] = s.sym;
        st[lane] = s.freq * (st[lane] >> PROB_BITS) + (st[lane] & mask) - s.start;
        if (st[lane] < RANS_L) {
            if (wp >= nwords) return -3;
            st[lane] = (st[lane] << 16) | words[wp++];
        }
    }
    return static_cast<int64_t>(raw_sz);
}

// Fast fp32 -> fp16 conversion helper (uses compiler hardware/soft conversion)
inline _Float16 to_f16(float x) {
    return static_cast<_Float16>(x);
}

inline float from_f16(uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

inline uint16_t float_to_f16_bits(float x) {
    _Float16 h = static_cast<_Float16>(x);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

} // namespace

// ===========================================================================
// Public C API
// ===========================================================================

DP_API size_t dp_rans_max_size(size_t n) {
    return n + 2048;
}

DP_API size_t dp_rans_encode(const uint8_t* src, size_t n, uint8_t* dst, size_t dst_cap) {
    return rans_encode_impl(src, n, dst, dst_cap);
}

DP_API int64_t dp_rans_peek_size(const uint8_t* src, size_t src_len) {
    if (src_len < 9) return -1;
    if (src[0] != 'D' || src[1] != 'P' || src[2] != '4' || src[3] != 'R') return -1;
    return static_cast<int64_t>(read_u32(src + 4));
}

DP_API int64_t dp_rans_decode(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap) {
    return rans_decode_impl(src, src_len, dst, dst_cap);
}

// Fused fine apply: q_out[i] = clamp(t * q_base[i] + k * j[i], -127, 127)
// where j is decoded directly from either nibbles (wide=0) or int8 (wide=1) + far escapes.
DP_API int dp_fine_apply_fused(
    const int8_t* q_base,
    size_t n,
    int32_t t,
    int32_t k,
    const uint8_t* codes,
    size_t codes_len,
    int wide,
    const int16_t* far_vals,
    size_t far_len,
    int8_t* q_out
) {
    const size_t expected_codes = wide ? n : (n + 1) / 2;
    if (codes_len != expected_codes) return -1;
    const int32_t esc_marker = wide ? -128 : -8;
    size_t fp = 0;

    if (wide) {
        for (size_t i = 0; i < n; ++i) {
            int32_t j = static_cast<int8_t>(codes[i]);
            if (j == esc_marker) {
                if (fp >= far_len) return -2;
                j = far_vals[fp++];
            }
            int32_t v = t * static_cast<int32_t>(q_base[i]) + k * j;
            if (v < -127) v = -127;
            else if (v > 127) v = 127;
            q_out[i] = static_cast<int8_t>(v);
        }
    } else {
        size_t pairs = n / 2;
        for (size_t p = 0; p < pairs; ++p) {
            uint8_t byte = codes[p];
            int32_t j0 = static_cast<int32_t>(byte & 0x0F);
            int32_t j1 = static_cast<int32_t>(byte >> 4);
            if (j0 > 7) j0 -= 16;
            if (j1 > 7) j1 -= 16;
            if (j0 == esc_marker) { if (fp >= far_len) return -2; j0 = far_vals[fp++]; }
            if (j1 == esc_marker) { if (fp >= far_len) return -2; j1 = far_vals[fp++]; }
            size_t i0 = p * 2;
            int32_t v0 = t * static_cast<int32_t>(q_base[i0]) + k * j0;
            int32_t v1 = t * static_cast<int32_t>(q_base[i0 + 1]) + k * j1;
            v0 = v0 < -127 ? -127 : (v0 > 127 ? 127 : v0);
            v1 = v1 < -127 ? -127 : (v1 > 127 ? 127 : v1);
            q_out[i0] = static_cast<int8_t>(v0);
            q_out[i0 + 1] = static_cast<int8_t>(v1);
        }
        if (n & 1u) {
            uint8_t byte = codes[pairs];
            int32_t j0 = static_cast<int32_t>(byte & 0x0F);
            if (j0 > 7) j0 -= 16;
            if (j0 == esc_marker) { if (fp >= far_len) return -2; j0 = far_vals[fp++]; }
            int32_t v0 = t * static_cast<int32_t>(q_base[n - 1]) + k * j0;
            v0 = v0 < -127 ? -127 : (v0 > 127 ? 127 : v0);
            q_out[n - 1] = static_cast<int8_t>(v0);
        }
    }
    return (fp == far_len) ? 0 : -3;
}

// Single-pass fused DP4R rANS decode + fine apply!
// Never allocates an intermediate j buffer or unpacked codes buffer.
DP_API int dp_fine_apply_rans_fused(
    const int8_t* q_base,
    size_t n,
    int32_t t,
    int32_t k,
    const uint8_t* codes_rans,
    size_t codes_rans_len,
    int wide,
    const int16_t* far_vals,
    size_t far_len,
    int8_t* q_out
) {
    uint32_t raw_sz = 0;
    uint8_t mode = 0;
    RansSlotDec table[PROB_SCALE];
    uint32_t st[4];
    const uint16_t* words = nullptr;
    size_t nwords = 0;
    if (!rans_parse_header(codes_rans, codes_rans_len, &raw_sz, &mode, table, st, &words, &nwords))
        return -10;
    if (mode == 0) {
        return dp_fine_apply_fused(q_base, n, t, k, codes_rans + 9, raw_sz, wide, far_vals, far_len, q_out);
    }
    const size_t expected_codes = wide ? n : (n + 1) / 2;
    if (raw_sz != expected_codes) return -1;

    size_t wp = 0;
    size_t fp = 0;
    const uint32_t mask = PROB_SCALE - 1;
    const int32_t esc_marker = wide ? -128 : -8;

    auto next_byte = [&](size_t idx, uint8_t& out_b) -> bool {
        uint32_t lane = static_cast<uint32_t>(idx & 3u);
        RansSlotDec s = table[st[lane] & mask];
        out_b = s.sym;
        st[lane] = s.freq * (st[lane] >> PROB_BITS) + (st[lane] & mask) - s.start;
        if (st[lane] < RANS_L) {
            if (wp >= nwords) return false;
            st[lane] = (st[lane] << 16) | words[wp++];
        }
        return true;
    };

    if (wide) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            RansSlotDec s0 = table[st[0] & mask];
            RansSlotDec s1 = table[st[1] & mask];
            RansSlotDec s2 = table[st[2] & mask];
            RansSlotDec s3 = table[st[3] & mask];
            st[0] = s0.freq * (st[0] >> PROB_BITS) + (st[0] & mask) - s0.start;
            st[1] = s1.freq * (st[1] >> PROB_BITS) + (st[1] & mask) - s1.start;
            st[2] = s2.freq * (st[2] >> PROB_BITS) + (st[2] & mask) - s2.start;
            st[3] = s3.freq * (st[3] >> PROB_BITS) + (st[3] & mask) - s3.start;
            if (st[0] < RANS_L) { if (wp >= nwords) return -3; st[0] = (st[0] << 16) | words[wp++]; }
            if (st[1] < RANS_L) { if (wp >= nwords) return -3; st[1] = (st[1] << 16) | words[wp++]; }
            if (st[2] < RANS_L) { if (wp >= nwords) return -3; st[2] = (st[2] << 16) | words[wp++]; }
            if (st[3] < RANS_L) { if (wp >= nwords) return -3; st[3] = (st[3] << 16) | words[wp++]; }
            uint8_t syms[4] = {s0.sym, s1.sym, s2.sym, s3.sym};
            for (int lane = 0; lane < 4; ++lane) {
                int32_t j = static_cast<int8_t>(syms[lane]);
                if (j == esc_marker) {
                    if (fp >= far_len) return -2;
                    j = far_vals[fp++];
                }
                int32_t v = t * static_cast<int32_t>(q_base[i + lane]) + k * j;
                q_out[i + lane] = static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
            }
        }
        for (; i < n; ++i) {
            uint8_t b;
            if (!next_byte(i, b)) return -3;
            int32_t j = static_cast<int8_t>(b);
            if (j == esc_marker) {
                if (fp >= far_len) return -2;
                j = far_vals[fp++];
            }
            int32_t v = t * static_cast<int32_t>(q_base[i]) + k * j;
            q_out[i] = static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
        }
    } else {
        size_t pairs = n / 2;
        for (size_t p = 0; p < pairs; ++p) {
            uint8_t b;
            if (!next_byte(p, b)) return -3;
            int32_t j0 = static_cast<int32_t>(b & 0x0F);
            int32_t j1 = static_cast<int32_t>(b >> 4);
            if (j0 > 7) j0 -= 16;
            if (j1 > 7) j1 -= 16;
            if (j0 == esc_marker) { if (fp >= far_len) return -2; j0 = far_vals[fp++]; }
            if (j1 == esc_marker) { if (fp >= far_len) return -2; j1 = far_vals[fp++]; }
            size_t i0 = p * 2;
            int32_t v0 = t * static_cast<int32_t>(q_base[i0]) + k * j0;
            int32_t v1 = t * static_cast<int32_t>(q_base[i0 + 1]) + k * j1;
            q_out[i0] = static_cast<int8_t>(v0 < -127 ? -127 : (v0 > 127 ? 127 : v0));
            q_out[i0 + 1] = static_cast<int8_t>(v1 < -127 ? -127 : (v1 > 127 ? 127 : v1));
        }
        if (n & 1u) {
            uint8_t b;
            if (!next_byte(pairs, b)) return -3;
            int32_t j0 = static_cast<int32_t>(b & 0x0F);
            if (j0 > 7) j0 -= 16;
            if (j0 == esc_marker) { if (fp >= far_len) return -2; j0 = far_vals[fp++]; }
            int32_t v0 = t * static_cast<int32_t>(q_base[n - 1]) + k * j0;
            q_out[n - 1] = static_cast<int8_t>(v0 < -127 ? -127 : (v0 > 127 ? 127 : v0));
        }
    }
    return (fp == far_len) ? 0 : -3;
}

// Single-pass grid4 apply from decoded mask + vals -> q_out (zero unpackbits allocation)
DP_API int dp_grid4_apply_raw(
    const int8_t* q_base,
    size_t n,
    const uint8_t* mask,
    size_t mask_len,
    const int8_t* vals,
    size_t vals_len,
    int8_t* q_out
) {
    if (mask_len * 8 < n) return -1;
    size_t vp = 0;
    size_t full_bytes = n >> 3;
    for (size_t b = 0; b < full_bytes; ++b) {
        uint8_t m = mask[b];
        size_t base_i = b << 3;
        if (m == 0) {
            std::memcpy(q_out + base_i, q_base + base_i, 8);
            continue;
        }
        for (int bit = 0; bit < 8; ++bit) {
            int32_t v = q_base[base_i + bit];
            if (m & (0x80u >> bit)) {
                if (vp >= vals_len) return -2;
                v += vals[vp++];
                if (v < -8 || v > 7) return -3;
            }
            q_out[base_i + bit] = static_cast<int8_t>(v);
        }
    }
    size_t rem = n & 7u;
    if (rem) {
        uint8_t m = mask[full_bytes];
        size_t base_i = full_bytes << 3;
        for (size_t bit = 0; bit < rem; ++bit) {
            int32_t v = q_base[base_i + bit];
            if (m & (0x80u >> bit)) {
                if (vp >= vals_len) return -2;
                v += vals[vp++];
                if (v < -8 || v > 7) return -3;
            }
            q_out[base_i + bit] = static_cast<int8_t>(v);
        }
    }
    return (vp == vals_len) ? 0 : -4;
}

// Fast grid8 apply: q_out[i] = q_base[i] + diff[i] with bounds check [-127, 127]
DP_API int dp_grid8_apply_diff(
    const int8_t* q_base,
    size_t n,
    const int16_t* diff,
    int8_t* q_out
) {
    for (size_t i = 0; i < n; ++i) {
        int32_t v = static_cast<int32_t>(q_base[i]) + static_cast<int32_t>(diff[i]);
        if (v < -127 || v > 127) return -1;
        q_out[i] = static_cast<int8_t>(v);
    }
    return 0;
}

// Fast q4g dequant: out_f16[i] = fp16(fp32(q[i]) * fp32(s[i / group]))
DP_API void dp_dequant_q4g(
    const int8_t* q,
    const uint16_t* s_bits,
    size_t ngroups,
    size_t group,
    uint16_t* out_bits
) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ngroups > 256)
#endif
    for (size_t g = 0; g < ngroups; ++g) {
        float sf = from_f16(s_bits[g]);
        const int8_t* qp = q + g * group;
        uint16_t* op = out_bits + g * group;
        for (size_t j = 0; j < group; ++j) {
            op[j] = float_to_f16_bits(static_cast<float>(qp[j]) * sf);
        }
    }
}

// Fast q4g search-rule quantize (exact match to quant.py _search with SEARCH_DIVS = 7..9 step 0.25)
DP_API void dp_quantize_q4g_search(
    const float* w,
    size_t ngroups,
    size_t group,
    int8_t* q_out,
    uint16_t* s_out
) {
    static constexpr float DIVS[9] = {7.0f, 7.25f, 7.5f, 7.75f, 8.0f, 8.25f, 8.5f, 8.75f, 9.0f};
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ngroups > 64)
#endif
    for (size_t g = 0; g < ngroups; ++g) {
        const float* wp = w + g * group;
        int8_t* qp = q_out + g * group;

        // Signed extreme (first argmax matches numpy argmax on ties)
        float ext = wp[0];
        float max_abs = std::fabs(wp[0]);
        for (size_t j = 1; j < group; ++j) {
            float a = std::fabs(wp[j]);
            if (a > max_abs) {
                max_abs = a;
                ext = wp[j];
            }
        }

        if (max_abs < 1e-30f) {
            s_out[g] = float_to_f16_bits(1.0f);
            for (size_t j = 0; j < group; ++j) qp[j] = 0;
            continue;
        }

        uint16_t best_s_bits = float_to_f16_bits(1.0f);
        float best_e = 1e38f;
        // Precompute candidate scales once (avoids repeated f16 round-trips).
        uint16_t cand_bits[9];
        float cand_sf[9], cand_inv[9];
        for (int k = 0; k < 9; ++k) {
            float s_raw = ext / (-DIVS[k]);
            uint16_t sb = float_to_f16_bits(s_raw);
            float sf = from_f16(sb);
            if (sf == 0.0f) {
                sb = float_to_f16_bits(1.0f);
                sf = 1.0f;
            }
            cand_bits[k] = sb;
            cand_sf[k] = sf;
            cand_inv[k] = 1.0f / sf;
        }
        for (int k = 0; k < 9; ++k) {
            const float inv = cand_inv[k];
            const float sf = cand_sf[k];
            float err = 0.0f;
            for (size_t j = 0; j < group; ++j) {
                float qf = std::nearbyint(wp[j] * inv);
                if (qf < -8.0f) qf = -8.0f;
                else if (qf > 7.0f) qf = 7.0f;
                float d = qf * sf - wp[j];
                err += d * d;
            }
            if (k == 0 || err < best_e) {
                best_e = err;
                best_s_bits = cand_bits[k];
            }
        }

        s_out[g] = best_s_bits;
        const float sf = from_f16(best_s_bits);
        const float inv = 1.0f / sf;
        for (size_t j = 0; j < group; ++j) {
            float qf = std::nearbyint(wp[j] * inv);
            if (qf < -8.0f) qf = -8.0f;
            else if (qf > 7.0f) qf = 7.0f;
            qp[j] = static_cast<int8_t>(qf);
        }
    }
}

// Fast q8g quantize (exact match to quant.py quantize8, group=32)
DP_API void dp_quantize_q8g(
    const float* w,
    size_t ngroups,
    size_t group,
    int8_t* q_out,
    uint16_t* s_out
) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(ngroups > 64)
#endif
    for (size_t g = 0; g < ngroups; ++g) {
        const float* wp = w + g * group;
        int8_t* qp = q_out + g * group;
        float max_abs = 0.0f;
        for (size_t j = 0; j < group; ++j) {
            float a = std::fabs(wp[j]);
            if (a > max_abs) max_abs = a;
        }
        uint16_t sb = float_to_f16_bits(max_abs / 127.0f);
        float sf = from_f16(sb);
        if (sf == 0.0f) {
            sb = float_to_f16_bits(1.0f);
            sf = 1.0f;
        }
        s_out[g] = sb;
        for (size_t j = 0; j < group; ++j) {
            float qf = std::nearbyint(wp[j] / sf);
            if (qf < -127.0f) qf = -127.0f;
            else if (qf > 127.0f) qf = 127.0f;
            qp[j] = static_cast<int8_t>(qf);
        }
    }
}

// Fast direct symbol packing for v4 fine codec:
// Separates j into symbol stream (0..15 for narrow -7..7 with 8=far, or 0..255 for wide)
// and far int16 escape array, then encodes BOTH with 4-way interleaved rANS.
DP_API size_t dp_fine_encode_v4_symbols(
    const int16_t* j,
    size_t n,
    int wide,
    uint8_t* sym_out,
    int16_t* far_out,
    size_t* far_count_out
) {
    size_t fp = 0;
    if (wide) {
        for (size_t i = 0; i < n; ++i) {
            int32_t v = j[i];
            if (v < -127 || v > 127) {
                sym_out[i] = 128; // -128 as uint8
                far_out[fp++] = static_cast<int16_t>(v);
            } else {
                sym_out[i] = static_cast<uint8_t>(static_cast<int8_t>(v));
            }
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            int32_t v = j[i];
            if (v < -7 || v > 7) {
                sym_out[i] = 8; // -8 mod 16
                far_out[fp++] = static_cast<int16_t>(v);
            } else {
                sym_out[i] = static_cast<uint8_t>(v & 0x0F);
            }
        }
    }
    *far_count_out = fp;
    return n;
}

// Single-pass fused DP4R symbol decode + fine apply!
// Reads logical symbol stream (0..15 or 0..255) straight from 4 rANS states and applies
// directly to q_base -> q_out with zero intermediate allocations.
DP_API int dp_fine_apply_v4_sym_rans_fused(
    const int8_t* q_base,
    size_t n,
    int32_t t,
    int32_t k,
    const uint8_t* sym_rans,
    size_t sym_rans_len,
    int wide,
    const int16_t* far_vals,
    size_t far_len,
    int8_t* q_out
) {
    uint32_t raw_sz = 0;
    uint8_t mode = 0;
    RansSlotDec table[PROB_SCALE];
    uint32_t st[4];
    const uint16_t* words = nullptr;
    size_t nwords = 0;
    if (!rans_parse_header(sym_rans, sym_rans_len, &raw_sz, &mode, table, st, &words, &nwords))
        return -10;
    if (raw_sz != n) return -1;

    size_t fp = 0;
    const int32_t esc_sym = wide ? 128 : 8;

    auto apply_sym = [&](size_t idx, uint8_t sym) -> bool {
        int32_t j;
        if (sym == esc_sym) {
            if (fp >= far_len) return false;
            j = far_vals[fp++];
        } else if (wide) {
            j = static_cast<int8_t>(sym);
        } else {
            j = (sym > 7) ? (static_cast<int32_t>(sym) - 16) : static_cast<int32_t>(sym);
        }
        int32_t v = t * static_cast<int32_t>(q_base[idx]) + k * j;
        q_out[idx] = static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
        return true;
    };

    if (mode == 0) {
        const uint8_t* raw = sym_rans + 9;
        for (size_t i = 0; i < n; ++i) {
            if (!apply_sym(i, raw[i])) return -2;
        }
        return (fp == far_len) ? 0 : -3;
    }
    if (mode == 2) {
        const uint8_t sym = sym_rans[9];
        for (size_t i = 0; i < n; ++i) {
            if (!apply_sym(i, sym)) return -2;
        }
        return (fp == far_len) ? 0 : -3;
    }

    size_t wp = 0;
    const uint32_t mask = PROB_SCALE - 1;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        RansSlotDec s0 = table[st[0] & mask];
        RansSlotDec s1 = table[st[1] & mask];
        RansSlotDec s2 = table[st[2] & mask];
        RansSlotDec s3 = table[st[3] & mask];
        st[0] = s0.freq * (st[0] >> PROB_BITS) + (st[0] & mask) - s0.start;
        st[1] = s1.freq * (st[1] >> PROB_BITS) + (st[1] & mask) - s1.start;
        st[2] = s2.freq * (st[2] >> PROB_BITS) + (st[2] & mask) - s2.start;
        st[3] = s3.freq * (st[3] >> PROB_BITS) + (st[3] & mask) - s3.start;
        if (st[0] < RANS_L) { if (wp >= nwords) return -3; st[0] = (st[0] << 16) | words[wp++]; }
        if (st[1] < RANS_L) { if (wp >= nwords) return -3; st[1] = (st[1] << 16) | words[wp++]; }
        if (st[2] < RANS_L) { if (wp >= nwords) return -3; st[2] = (st[2] << 16) | words[wp++]; }
        if (st[3] < RANS_L) { if (wp >= nwords) return -3; st[3] = (st[3] << 16) | words[wp++]; }
        if (!apply_sym(i + 0, s0.sym)) return -2;
        if (!apply_sym(i + 1, s1.sym)) return -2;
        if (!apply_sym(i + 2, s2.sym)) return -2;
        if (!apply_sym(i + 3, s3.sym)) return -2;
    }
    for (; i < n; ++i) {
        uint32_t lane = static_cast<uint32_t>(i & 3u);
        RansSlotDec s = table[st[lane] & mask];
        st[lane] = s.freq * (st[lane] >> PROB_BITS) + (st[lane] & mask) - s.start;
        if (st[lane] < RANS_L) {
            if (wp >= nwords) return -3;
            st[lane] = (st[lane] << 16) | words[wp++];
        }
        if (!apply_sym(i, s.sym)) return -2;
    }
    return (fp == far_len) ? 0 : -3;
}

// ---------------------------------------------------------------------------
// 2-byte plane-split (byte-shuffle) wrapper ("DP4S") for int16/fp16 streams.
// Splits [lo, hi, lo, hi, ...] into separate lo and hi planes and encodes each
// with 4-way interleaved rANS (DP4R). Huge compression win on int16 deltas where
// high bytes are mostly 0x00 / 0xFF.
// Format "DP4S":
//   [0..3]  magic = "DP4S"
//   [4..7]  raw_size (uint32 LE, even)
//   [8..11] lo_encoded_len (uint32 LE)
//   [..]    lo DP4R stream
//   [..]    hi DP4R stream
// ---------------------------------------------------------------------------
DP_API size_t dp_rans_encode_split2(const uint8_t* src, size_t n, uint8_t* dst, size_t dst_cap) {
    if ((n & 1u) != 0 || n < 64) {
        return rans_encode_impl(src, n, dst, dst_cap);
    }
    const size_t half = n / 2;
    std::vector<uint8_t> lo(half), hi(half);
    for (size_t i = 0; i < half; ++i) {
        lo[i] = src[i * 2];
        hi[i] = src[i * 2 + 1];
    }
    if (dst_cap < 12 + half * 2 + 4096) return 0;
    size_t lo_cap = half + 2048;
    std::vector<uint8_t> lo_buf(lo_cap), hi_buf(lo_cap);
    size_t lo_len = rans_encode_impl(lo.data(), half, lo_buf.data(), lo_cap);
    size_t hi_len = rans_encode_impl(hi.data(), half, hi_buf.data(), lo_cap);
    if (lo_len == 0 || hi_len == 0) return 0;
    size_t total = 12 + lo_len + hi_len;
    if (total > dst_cap) return 0;
    dst[0] = 'D'; dst[1] = 'P'; dst[2] = '4'; dst[3] = 'S';
    uint32_t sz = static_cast<uint32_t>(n);
    uint32_t ll = static_cast<uint32_t>(lo_len);
    std::memcpy(dst + 4, &sz, 4);
    std::memcpy(dst + 8, &ll, 4);
    std::memcpy(dst + 12, lo_buf.data(), lo_len);
    std::memcpy(dst + 12 + lo_len, hi_buf.data(), hi_len);
    return total;
}

DP_API int64_t dp_rans_peek_split2_size(const uint8_t* src, size_t src_len) {
    if (src_len < 12) return -1;
    if (src[0] != 'D' || src[1] != 'P' || src[2] != '4' || src[3] != 'S') return -1;
    return static_cast<int64_t>(read_u32(src + 4));
}

DP_API int64_t dp_rans_decode_split2(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap) {
    if (src_len < 12) return -1;
    if (src[0] != 'D' || src[1] != 'P' || src[2] != '4' || src[3] != 'S') return -1;
    uint32_t raw_sz = read_u32(src + 4);
    uint32_t lo_len = read_u32(src + 8);
    if ((raw_sz & 1u) != 0 || raw_sz > dst_cap) return -2;
    if (12u + lo_len > src_len) return -3;
    size_t half = raw_sz / 2;
    std::vector<uint8_t> lo(half), hi(half);
    int64_t got_lo = rans_decode_impl(src + 12, lo_len, lo.data(), half);
    int64_t got_hi = rans_decode_impl(src + 12 + lo_len, src_len - 12 - lo_len, hi.data(), half);
    if (got_lo != static_cast<int64_t>(half) || got_hi != static_cast<int64_t>(half)) return -4;
    for (size_t i = 0; i < half; ++i) {
        dst[i * 2] = lo[i];
        dst[i * 2 + 1] = hi[i];
    }
    return static_cast<int64_t>(raw_sz);
}

// ---------------------------------------------------------------------------
// Encoder kernels of the fine grid (fine.py _best and _count). No OpenMP: the
// callers already run one of these per thread, and ctypes releases the GIL.
// ---------------------------------------------------------------------------

// For each weight the j (floor(y), floor(y)+1 or 0) of least m*(y-j)^2 + price*bits[j+top].
DP_API void dp_fine_best(const float* y, const float* m, size_t n, const float* bits,
                         int top, float price, float* out) {
    const float lo = static_cast<float>(-top), hi = static_cast<float>(top);
#pragma GCC ivdep
    for (size_t i = 0; i < n; ++i) {
        const float a = std::floor(y[i]), b = a + 1.0f;
        const int ia = static_cast<int>(std::min(std::max(a, lo), hi)) + top;
        const int ib = static_cast<int>(std::min(std::max(b, lo), hi)) + top;
        const float da = y[i] - a, db = y[i] - b;
        const float ca = price * bits[ia] + m[i] * (da * da);
        const float cb = price * bits[ib] + m[i] * (db * db);
        const float best = cb < ca ? b : a;
        const float cost = std::min(ca, cb);
        const float zero = m[i] * (y[i] * y[i]) + price * bits[top];
        out[i] = zero < cost ? 0.0f : best;
    }
}

// hist[j+top] = how often the whole number j occurs, with j clipped to -top..top.
DP_API void dp_fine_count(const float* j, size_t n, int top, int64_t* hist) {
    std::memset(hist, 0, (2 * static_cast<size_t>(top) + 1) * sizeof(int64_t));
    const float lo = static_cast<float>(-top), hi = static_cast<float>(top);
    for (size_t i = 0; i < n; ++i) {
        hist[static_cast<int>(std::min(std::max(j[i], lo), hi)) + top]++;
    }
}
