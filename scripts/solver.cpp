#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;
using u128 = __uint128_t;

// Compact fixed-width 256-bit unsigned integer (supports squares up to 77 digits).
struct u256 {
    u128 hi, lo;
    constexpr u256() : hi(0), lo(0) {}
    constexpr u256(u128 h, u128 l) : hi(h), lo(l) {}
    constexpr u256(u64 l) : hi(0), lo(l) {}

    bool operator==(const u256& o) const { return hi == o.hi && lo == o.lo; }
    bool operator!=(const u256& o) const { return !(*this == o); }
    bool operator<(const u256& o) const { return hi < o.hi || (hi == o.hi && lo < o.lo); }
    bool operator<=(const u256& o) const { return !(o < *this); }
    bool operator>(const u256& o) const { return o < *this; }
    bool operator>=(const u256& o) const { return !(*this < o); }

    u256 operator+(const u256& o) const {
        u128 nlo = lo + o.lo;
        u128 nhi = hi + o.hi + (nlo < lo ? 1 : 0);
        return u256(nhi, nlo);
    }
    u256 operator-(const u256& o) const {
        u128 nlo = lo - o.lo;
        u128 nhi = hi - o.hi - (lo < o.lo ? 1 : 0);
        return u256(nhi, nlo);
    }
};

static inline u256 mul128(u128 a, u128 b) {
    u64 a_lo = (u64)a, a_hi = (u64)(a >> 64);
    u64 b_lo = (u64)b, b_hi = (u64)(b >> 64);

    u128 p0 = (u128)a_lo * b_lo;
    u128 p1 = (u128)a_lo * b_hi;
    u128 p2 = (u128)a_hi * b_lo;
    u128 p3 = (u128)a_hi * b_hi;

    u128 mid = (p0 >> 64) + (u64)p1 + (u64)p2;
    u128 lo = (p0 & 0xFFFFFFFFFFFFFFFFULL) | (mid << 64);
    u128 hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    return u256(hi, lo);
}

static inline u256 mul_u256_small(u256 a, u64 b) {
    u64 limbs[4] = {(u64)a.lo, (u64)(a.lo >> 64), (u64)a.hi, (u64)(a.hi >> 64)};
    u128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        u128 cur = (u128)limbs[i] * b + carry;
        limbs[i] = (u64)cur;
        carry = cur >> 64;
    }
    return u256(((u128)limbs[3] << 64) | limbs[2], ((u128)limbs[1] << 64) | limbs[0]);
}

static inline u256 mul_u256_u128(u256 a, u128 b) {
    u256 p_lo = mul128(a.lo, b);
    u256 p_hi = mul128(a.hi, b);
    return u256(p_hi.lo + p_lo.hi, p_lo.lo);
}

static inline u64 divmod_u256_small(u256& x, u64 d) {
    u64 limbs[4] = {(u64)x.lo, (u64)(x.lo >> 64), (u64)x.hi, (u64)(x.hi >> 64)};
    u128 rem = 0;
    for (int i = 3; i >= 0; --i) {
        u128 cur = (rem << 64) | limbs[i];
        limbs[i] = (u64)(cur / d);
        rem = cur % d;
    }
    x.lo = ((u128)limbs[1] << 64) | limbs[0];
    x.hi = ((u128)limbs[3] << 64) | limbs[2];
    return (u64)rem;
}

static uint8_t ok4_20k[20000];

static void init_ok4() {
    for (int i = 0; i < 10000; ++i) {
        int x = i;
        bool ok = true;
        for (int j = 0; j < 4; ++j) {
            int d = x % 10;
            if (d != 0 && d != 5 && d != 6) {
                ok = false;
                break;
            }
            x /= 10;
        }
        uint8_t v = ok ? 1 : 0;
        ok4_20k[i] = v;
        ok4_20k[i + 10000] = v;
    }
}

static inline bool digits_ok_u64(u64 x) {
    while (x > 0) {
        if (!ok4_20k[x % 10000]) return false;
        x /= 10000;
    }
    return true;
}

static inline bool digits_ok_u128(u128 x) {
    constexpr u64 BASE = 10000000000000000ULL; // 10^16
    while (x >= BASE) {
        u64 rem = (u64)(x % BASE);
        if (!digits_ok_u64(rem)) return false;
        x /= BASE;
    }
    return digits_ok_u64((u64)x);
}

static inline bool digits_ok_u256(u256 x) {
    constexpr u64 BASE = 10000000000000000ULL; // 10^16
    while (x.hi > 0) {
        u64 rem = divmod_u256_small(x, BASE);
        if (!digits_ok_u64(rem)) return false;
    }
    return digits_ok_u128(x.lo);
}

static std::string to_str_u256(u256 x) {
    if (x.hi == 0 && x.lo == 0) return "0";
    std::string s;
    while (x.hi > 0 || x.lo > 0) {
        u64 r = divmod_u256_small(x, 10);
        s.push_back(char('0' + r));
    }
    std::reverse(s.begin(), s.end());
    return s;
}

static std::string to_str_u128(u128 x) {
    return to_str_u256(u256(0, x));
}

// Inline float helpers (avoid libgcc u128<->double calls on the hot path).
static constexpr double TWO64 = 18446744073709551616.0;
static constexpr double INV_TWO64 = 1.0 / TWO64;
static constexpr double TWO128 = TWO64 * TWO64;

static inline double u128_to_double(u128 v) {
    return static_cast<double>((u64)(v >> 64)) * TWO64 + static_cast<double>((u64)v);
}

static inline u128 double_to_u128(double d) {
    if (d < TWO64) return (u128)(u64)d;
    u64 hi = (u64)(d * INV_TWO64);
    double rem = d - static_cast<double>(hi) * TWO64;
    u64 lo = (rem > 0.0) ? (u64)rem : 0ULL;
    return ((u128)hi << 64) | lo;
}

// Fast exact integer square root floor for u256 -> u128 (exact up to D <= 72).
static inline u128 isqrt_floor_u256(u256 x) {
    if (x.hi == 0) {
        if (x.lo == 0) return 0;
        double dr = std::sqrt(u128_to_double(x.lo));
        u128 r = double_to_u128(dr);
        u256 sq = mul128(r, r);
        if (sq <= x) {
            u128 diff = (x - sq).lo;
            if (diff > 0) r += double_to_u128(u128_to_double(diff) / (2.0 * dr));
        } else {
            u128 diff = (sq - x).lo;
            u128 corr = double_to_u128(u128_to_double(diff) / (2.0 * dr));
            r = (r > corr) ? (r - corr) : 0;
        }
        while (r < ~u128(0) && mul128(r + 1, r + 1) <= x) ++r;
        while (mul128(r, r) > x) --r;
        return r;
    }

    double dx = u128_to_double(x.hi) * TWO128 + u128_to_double(x.lo);
    double dr = std::sqrt(dx);
    u128 r = double_to_u128(dr);

    for (int iter = 0; iter < 3; ++iter) {
        u256 sq = mul128(r, r);
        if (sq <= x) {
            u256 diff = x - sq;
            double dd = u128_to_double(diff.hi) * TWO128 + u128_to_double(diff.lo);
            u128 corr = double_to_u128(dd / (2.0 * dr));
            if (corr == 0) {
                while (r < ~u128(0) && mul128(r + 1, r + 1) <= x) ++r;
                return r;
            }
            r += corr;
        } else {
            u256 diff = sq - x;
            double dd = u128_to_double(diff.hi) * TWO128 + u128_to_double(diff.lo);
            u128 corr = double_to_u128(dd / (2.0 * dr));
            if (corr == 0) {
                --r;
                while (mul128(r, r) > x) --r;
                return r;
            }
            r = (r > corr) ? (r - corr) : 0;
        }
        dr = u128_to_double(r);
    }

    while (r < ~u128(0) && mul128(r + 1, r + 1) <= x) ++r;
    while (mul128(r, r) > x) --r;
    return r;
}

static inline u128 isqrt_ceil_u256(u256 x) {
    u128 r = isqrt_floor_u256(x);
    return (mul128(r, r) == x) ? r : (r + 1);
}

// ============================================================================
// M = 17 suffix filter using exact quarter-period MOD_M = 2.5 * 10^16.
//
// Only 8 residues mod 2500 are valid (idx3 in 0..7).
// Each residue r = 2500 * h + REM2500[idx3] (with h < 10^13 < 2^44) is packed:
//   e = (h << 19) | (idx3 << 16) | c4
// where c4 = (r^2 / 10^17) % 10000.
// This preserves exact ascending order of r AND makes (r/2) % 10000 depend
// solely on the 6-bit tag ((e >> 16) & 0x3F) = ((h & 7) << 3) | idx3!
// ============================================================================
static constexpr int M_DIGITS = 17;
static constexpr u64 POW10_M = 100000000000000000ULL; // 10^17
static constexpr u64 MOD_M = 25000000000000000ULL;    // 2.5 * 10^16
static constexpr u64 MAX_H = 10000000000000ULL;       // MOD_M / 2500 = 10^13
static constexpr int BUCKET_H_SHIFT = 24;
static constexpr int BUCKET_KEY_SHIFT = 19 + BUCKET_H_SHIFT; // 43
static constexpr u32 NUM_BUCKETS = (u32)((MAX_H - 1) >> BUCKET_H_SHIFT) + 1; // 596,047
static constexpr int MAX_D = 70;
static constexpr u128 KNOWN_K = 2236081408416666ULL;

static u64 REM2500[8];
static uint8_t REM_TO_IDX3[2500];
static uint8_t REM_CEIL_IDX[2500];
static uint16_t rh_lut[64]; // (r / 2) % 10000 for 6-bit tag ((h & 7) << 3) | idx3

static std::vector<u256> pow10;
static std::vector<u64> suffix_packed; // terminated by sentinel ~0ULL
static std::vector<u32> bucket_start;
static std::array<std::vector<u32>, 7> DELTAS; // DELTAS[B] = sorted {0,5,6}^B
static std::mutex hit_mutex;

struct LocalStats {
    uint64_t leaves = 0;
    uint64_t fast_checks = 0;
    uint64_t stage2_checks = 0;
    uint64_t full_checks = 0;
    std::vector<u128> hits;
};

struct QState {
    u128 q = ~u128(0);
    u128 base = 0;
    u64 q_mod1e12 = 0;
    uint16_t q_rh[64];
};

static inline void init_q_state(QState& qs, u128 q) {
    qs.q = q;
    qs.base = q * MOD_M;
    qs.q_mod1e12 = (u64)(q % 1000000000000ULL);
    u32 qm = (u32)(qs.q_mod1e12 % 10000ULL);
    for (int i = 0; i < 64; ++i) {
        qs.q_rh[i] = (uint16_t)((qm * (u32)rh_lut[i]) % 10000U);
    }
}

static inline void advance_q_state(QState& qs) {
    ++qs.q;
    qs.base += MOD_M;
    if (++qs.q_mod1e12 == 1000000000000ULL) qs.q_mod1e12 = 0;
    for (int i = 0; i < 64; ++i) {
        uint16_t v = qs.q_rh[i] + rh_lut[i];
        if (v >= 10000) v -= 10000;
        qs.q_rh[i] = v;
    }
}

static inline void set_q_state(QState& qs, u128 q) {
    if (q == qs.q) return;
    if (qs.q != ~u128(0) && q == qs.q + 1) {
        advance_q_state(qs);
    } else {
        init_q_state(qs, q);
    }
}

static inline u64 r_to_key_lo(u64 r) {
    u64 h = r / 2500ULL;
    u32 rem = (u32)(r - h * 2500ULL);
    return ((h << 3) + (u64)REM_CEIL_IDX[rem]) << 16;
}

static void init_deltas() {
    DELTAS[0] = {0};
    for (int b = 1; b <= 6; ++b) {
        DELTAS[b].reserve(DELTAS[b - 1].size() * 3);
        for (u32 x : DELTAS[b - 1]) {
            DELTAS[b].push_back(x * 10 + 0);
            DELTAS[b].push_back(x * 10 + 5);
            DELTAS[b].push_back(x * 10 + 6);
        }
    }
}

static void build_suffix_table(unsigned num_threads) {
    // Base m = 4: find the 8 valid even residues mod 2500.
    std::vector<u64> res;
    int cnt = 0;
    for (u64 r = 0; r < 2500; r += 2) {
        u64 sq = r * r;
        if ((sq % 10) == 6 && digits_ok_u64(sq % 10000)) {
            res.push_back(r);
            REM2500[cnt] = r;
            REM_TO_IDX3[r] = (uint8_t)cnt;
            ++cnt;
        }
    }
    if (cnt != 8) {
        std::cerr << "Unexpected mod-2500 residue count: " << cnt << "\n";
        std::exit(1);
    }
    for (u32 rem = 0; rem < 2500; ++rem) {
        uint8_t idx = 8;
        for (uint8_t i = 0; i < 8; ++i) {
            if (REM2500[i] >= rem) {
                idx = i;
                break;
            }
        }
        REM_CEIL_IDX[rem] = idx;
    }
    for (u32 h3 = 0; h3 < 8; ++h3) {
        for (u32 idx3 = 0; idx3 < 8; ++idx3) {
            u64 r_half = 1250ULL * h3 + (REM2500[idx3] >> 1);
            rh_lut[(h3 << 3) | idx3] = (uint16_t)(r_half % 10000ULL);
        }
    }

    // Exact lifting for m = 5 .. 13 (~151,600 residues, takes ~25ms).
    u64 P = 2500;
    u64 pow10_prev = 10000; // 10^4
    for (int m = 5; m <= 13; ++m) {
        std::vector<u64> nres;
        nres.reserve(res.size() * 3 + 16);
        for (u64 r : res) {
            for (u64 t = 0; t < 10; ++t) {
                u64 c = r + t * P;
                u128 sq = (u128)c * c;
                u64 d = (u64)((sq / pow10_prev) % 10);
                if (d == 0 || d == 5 || d == 6) nres.push_back(c);
            }
        }
        res.swap(nres);
        P *= 10;
        pow10_prev *= 10;
    }

    // Parallel division-free lifting for m = 14 .. 17 (12.28M residues).
    // For m >= 14, P >= 2.5e12 => P^2 >= 6.25e24, zero effect on digits 13..20!
    unsigned workers = std::min<unsigned>(num_threads, (unsigned)std::max<size_t>(1, res.size() / 1024));
    std::vector<std::vector<u64>> chunks(workers);
    std::vector<std::thread> pool;
    pool.reserve(workers);

    constexpr u64 P13 = 2500000000000ULL;      // 2.5 * 10^12
    constexpr u64 P14 = 25000000000000ULL;     // 2.5 * 10^13
    constexpr u64 P15 = 250000000000000ULL;    // 2.5 * 10^14
    constexpr u64 P16 = 2500000000000000ULL;   // 2.5 * 10^15
    constexpr u64 POW10_13 = 10000000000000ULL;

    for (unsigned tid = 0; tid < workers; ++tid) {
        size_t lo = (res.size() * tid) / workers;
        size_t hi = (res.size() * (tid + 1)) / workers;
        pool.emplace_back([&, tid, lo, hi]() {
            auto& out = chunks[tid];
            out.reserve((hi - lo) * 84);
            for (size_t i = lo; i < hi; ++i) {
                u64 r13 = res[i];
                u64 idx3 = REM_TO_IDX3[r13 % 2500ULL];
                u64 w13 = (u64)((((u128)r13 * r13) / POW10_13) % 100000000ULL);
                u64 step13 = (r13 >> 1) % 100000000ULL;

                u64 nw14 = w13;
                for (u64 t14 = 0; t14 < 10; ++t14) {
                    u64 d14 = nw14 % 10;
                    if (d14 == 0 || d14 == 5 || d14 == 6) {
                        u64 r14 = r13 + t14 * P13;
                        u64 w14 = nw14 / 10;
                        u64 step14 = (r14 >> 1) % 10000000ULL;

                        u64 nw15 = w14;
                        for (u64 t15 = 0; t15 < 10; ++t15) {
                            u64 d15 = nw15 % 10;
                            if (d15 == 0 || d15 == 5 || d15 == 6) {
                                u64 r15 = r14 + t15 * P14;
                                u64 w15 = nw15 / 10;
                                u64 step15 = (r15 >> 1) % 1000000ULL;

                                u64 nw16 = w15;
                                for (u64 t16 = 0; t16 < 10; ++t16) {
                                    u64 d16 = nw16 % 10;
                                    if (d16 == 0 || d16 == 5 || d16 == 6) {
                                        u64 r16 = r15 + t16 * P15;
                                        u64 w16 = nw16 / 10;
                                        u64 step16 = (r16 >> 1) % 100000ULL;

                                        u64 nw17 = w16;
                                        for (u64 t17 = 0; t17 < 10; ++t17) {
                                            u64 d17 = nw17 % 10;
                                            if (d17 == 0 || d17 == 5 || d17 == 6) {
                                                u64 r17 = r16 + t17 * P16;
                                                u64 c4 = nw17 / 10;
                                                u64 h = r17 / 2500ULL;
                                                out.push_back((h << 19) | (idx3 << 16) | c4);
                                            }
                                            nw17 += step16;
                                            if (nw17 >= 100000ULL) nw17 -= 100000ULL;
                                        }
                                    }
                                    nw16 += step15;
                                    if (nw16 >= 1000000ULL) nw16 -= 1000000ULL;
                                }
                            }
                            nw15 += step14;
                            if (nw15 >= 10000000ULL) nw15 -= 10000000ULL;
                        }
                    }
                    nw14 += step13;
                    if (nw14 >= 100000000ULL) nw14 -= 100000000ULL;
                }
            }
            std::sort(out.begin(), out.end());
        });
    }
    for (auto& th : pool) th.join();

    size_t total = 0;
    for (const auto& c : chunks) total += c.size();
    suffix_packed.clear();
    suffix_packed.reserve(total + 1);

    // K-way merge of sorted chunks.
    if (workers == 1) {
        suffix_packed.swap(chunks[0]);
    } else {
        // Pairwise merge into suffix_packed.
        while (chunks.size() > 1) {
            std::vector<std::vector<u64>> next_chunks;
            next_chunks.reserve((chunks.size() + 1) / 2);
            for (size_t i = 0; i < chunks.size(); i += 2) {
                if (i + 1 < chunks.size()) {
                    std::vector<u64> merged;
                    merged.resize(chunks[i].size() + chunks[i + 1].size());
                    std::merge(chunks[i].begin(), chunks[i].end(),
                               chunks[i + 1].begin(), chunks[i + 1].end(),
                               merged.begin());
                    chunks[i].clear();
                    chunks[i].shrink_to_fit();
                    chunks[i + 1].clear();
                    chunks[i + 1].shrink_to_fit();
                    next_chunks.push_back(std::move(merged));
                } else {
                    next_chunks.push_back(std::move(chunks[i]));
                }
            }
            chunks.swap(next_chunks);
        }
        suffix_packed.swap(chunks[0]);
    }

    size_t real_size = suffix_packed.size();
    suffix_packed.push_back(~0ULL); // sentinel

    bucket_start.assign(NUM_BUCKETS + 2, (u32)real_size);
    size_t pos = 0;
    for (u32 b = 0; b < NUM_BUCKETS; ++b) {
        u64 threshold = (u64)b << BUCKET_KEY_SHIFT;
        while (pos < real_size && suffix_packed[pos] < threshold) ++pos;
        bucket_start[b] = (u32)pos;
    }
}

static __attribute__((noinline)) void verify_candidate(
    const QState& qs, u64 e, int D, bool print_hits, LocalStats& st
) {
    ++st.stage2_checks;
    u64 h = e >> 19;
    u64 r = h * 2500ULL + REM2500[(e >> 16) & 7];

    // Stage 2: check digits 21..28 of k^2 without full u256 division.
    // Since (q*P)^2 = 625*q^2*10^30, digits 17..28 equal:
    //   (floor(r^2 / 10^17) + (q % 10^12) * ((r/2) % 10^12)) % 10^12.
    u64 r2_hi = (u64)(((u128)r * r) / POW10_M);
    u128 mid = (u128)r2_hi + (u128)qs.q_mod1e12 * ((r >> 1) % 1000000000000ULL);
    u64 d8 = (u64)((mid % 1000000000000ULL) / 10000ULL);
    if (!ok4_20k[d8 % 10000ULL] || !ok4_20k[d8 / 10000ULL]) return;

    ++st.full_checks;
    u128 k = qs.base + r;
    u256 sq = mul128(k, k);
    if (digits_ok_u256(sq)) {
        st.hits.push_back(k);
        if (print_hits) {
            std::lock_guard<std::mutex> lock(hit_mutex);
            std::cout << "!!! HIT D=" << D << " k=" << to_str_u128(k)
                      << " k^2=" << to_str_u256(sq) << " !!!" << std::endl;
        }
    }
}

// Scan [r_lo, r_hi] within qs.q, advancing monotonic cursor idx.
static inline void scan_segment_cursor(
    const QState& qs, u64 r_lo, u64 r_hi, u32& idx, int D, bool print_hits, LocalStats& st
) {
    const u64* __restrict__ res_ptr = suffix_packed.data();
    const uint16_t* __restrict__ q_rh = qs.q_rh;

    u64 key_lo = r_to_key_lo(r_lo);
    u64 key_end = r_to_key_lo(r_hi + 1);

    u32 b = (u32)(key_lo >> BUCKET_KEY_SHIFT);
    u32 b_start = bucket_start[b];
    if (b_start > idx) idx = b_start;
    while (res_ptr[idx] < key_lo) ++idx;

    u32 i = idx;
    for (;; ++i) {
        u64 e = res_ptr[i];
        if (e >= key_end) break;
        ++st.fast_checks;
        u32 v = (u32)(e & 0xFFFFULL) + (u32)q_rh[(e >> 16) & 0x3F];
        if (__builtin_expect(ok4_20k[v], 0)) {
            verify_candidate(qs, e, D, print_hits, st);
        }
    }
    idx = i;
}

static inline void check_exact_range(
    u128 k_lo, u128 k_hi, int D, bool print_hits, QState& qs, LocalStats& st
) {
    u128 q_start = k_lo / MOD_M;
    u128 q_end = k_hi / MOD_M;
    for (u128 q = q_start; q <= q_end; ++q) {
        set_q_state(qs, q);
        u64 r_lo = (q == q_start) ? (u64)(k_lo - qs.base) : 0ULL;
        u64 r_hi = (q == q_end) ? (u64)(k_hi - qs.base) : (MOD_M - 1);
        u32 idx = 0;
        scan_segment_cursor(qs, r_lo, r_hi, idx, D, print_hits, st);
    }
}

static void dfs_exact_leaves(
    u128 prefix, int depth, int target_depth, int D, bool print_hits, QState& qs, LocalStats& st
) {
    if (depth == target_depth) {
        ++st.leaves;
        const u256& pow_rem = pow10[D - depth];
        u256 lo = mul_u256_u128(pow_rem, prefix);
        u256 hi = (lo + pow_rem) - u256(1);
        u128 k_lo = isqrt_ceil_u256(lo);
        u128 k_hi = isqrt_floor_u256(hi);
        if (k_lo <= k_hi) {
            check_exact_range(k_lo, k_hi, D, print_hits, qs, st);
        }
        return;
    }
    u128 base = prefix * 10;
    if (depth + 1 < D) dfs_exact_leaves(base, depth + 1, target_depth, D, print_hits, qs, st);
    dfs_exact_leaves(base + 5, depth + 1, target_depth, D, print_hits, qs, st);
    dfs_exact_leaves(base + 6, depth + 1, target_depth, D, print_hits, qs, st);
}

// Concavity-bounded block stepper for 3^B leaves at once (exact superset guarantee).
template <int B>
static void process_block(
    u128 prefix, int block_depth, int D, bool print_hits, QState& qs, LocalStats& st
) {
    static constexpr u64 MB = (B == 1) ? 10ULL :
                              (B == 2) ? 100ULL :
                              (B == 3) ? 1000ULL :
                              (B == 4) ? 10000ULL :
                              (B == 5) ? 100000ULL : 1000000ULL;

    const u256& L = pow10[D - block_depth];
    u256 X0 = mul_u256_u128(L, prefix);
    u256 X1 = X0 + L;

    u128 K0 = isqrt_floor_u256(X0);
    u128 K1 = isqrt_floor_u256(X1);
    u128 W_lo128 = K1 - K0;

    // Exact tangent upper slope W_hi satisfying 2 * K0 * W_hi >= L.
    double dL = u128_to_double(L.hi) * TWO128 + u128_to_double(L.lo);
    double dK0 = u128_to_double(K0);
    u128 W_hi128 = double_to_u128(dL / (2.0 * dK0));
    W_hi128 += (W_hi128 >> 48) + 4;
    while (mul128(K0 << 1, W_hi128) < L) W_hi128 += (W_hi128 >> 48) + 1;

    // Guard 64-bit arithmetic (never trips for D <= 70 with our B schedule).
    if (W_hi128 > 1000000000000000000ULL) {
        dfs_exact_leaves(prefix, block_depth, block_depth + B, D, print_hits, qs, st);
        return;
    }

    u64 W_lo = (u64)W_lo128;
    u64 W_hi = (u64)W_hi128;
    u64 q_lo = W_lo / MB, r_lo_w = W_lo - q_lo * MB;
    u64 q_hi = W_hi / MB, r_hi_w = W_hi - q_hi * MB;

    u128 q0 = K0 / MOD_M;
    u64 r0 = (u64)(K0 - q0 * MOD_M);
    set_q_state(qs, q0);
    u64 q_offset = 0;
    u32 idx = 0;

    const auto& deltas = DELTAS[B];
    st.leaves += deltas.size();

    for (u32 d : deltas) {
        u64 off_lo = (u64)d * q_lo + ((u64)d * r_lo_w) / MB;
        u64 d1 = (u64)d + 1;
        u64 off_hi = d1 * q_hi + (d1 * r_hi_w + (MB - 1)) / MB;

        u64 rel_lo = r0 + off_lo;
        u64 rel_hi = r0 + off_hi;

        while (rel_lo >= q_offset + MOD_M) {
            q_offset += MOD_M;
            advance_q_state(qs);
            idx = 0;
        }

        u64 seg_lo = rel_lo - q_offset;
        u64 seg_hi = rel_hi - q_offset;

        if (__builtin_expect(seg_hi < MOD_M, 1)) {
            scan_segment_cursor(qs, seg_lo, seg_hi, idx, D, print_hits, st);
        } else {
            // Leaf crosses one or more MOD_M boundaries.
            scan_segment_cursor(qs, seg_lo, MOD_M - 1, idx, D, print_hits, st);
            QState tmp = qs;
            u64 rem = seg_hi - MOD_M;
            while (true) {
                advance_q_state(tmp);
                u32 tmp_idx = 0;
                u64 sub_hi = (rem < MOD_M) ? rem : (MOD_M - 1);
                scan_segment_cursor(tmp, 0, sub_hi, tmp_idx, D, print_hits, st);
                if (rem < MOD_M) break;
                rem -= MOD_M;
            }
        }
    }
}

template <int B>
static void dfs_to_blocks(
    u128 prefix, int depth, int block_depth, int D, bool print_hits, QState& qs, LocalStats& st
) {
    if (depth == block_depth) {
        process_block<B>(prefix, block_depth, D, print_hits, qs, st);
        return;
    }
    u128 base = prefix * 10;
    dfs_to_blocks<B>(base, depth + 1, block_depth, D, print_hits, qs, st);
    dfs_to_blocks<B>(base + 5, depth + 1, block_depth, D, print_hits, qs, st);
    dfs_to_blocks<B>(base + 6, depth + 1, block_depth, D, print_hits, qs, st);
}

static void collect_tasks(u128 prefix, int depth, int split_depth, int D, std::vector<u128>& out) {
    if (depth == split_depth) {
        out.push_back(prefix);
        return;
    }
    u128 base = prefix * 10;
    if (depth + 1 < D) collect_tasks(base, depth + 1, split_depth, D, out);
    collect_tasks(base + 5, depth + 1, split_depth, D, out);
    collect_tasks(base + 6, depth + 1, split_depth, D, out);
}

static LocalStats search_D(int D, unsigned num_threads, bool print_hits) {
    int target_depth = std::clamp((D - 20) / 2, 1, D);

    // Choose block size B so curvature error E2 <= ~5e4 (negligible vs 2e9 residue spacing).
    int min_d0 = std::max(6, (D + 3) / 4 - 2);
    int B = (target_depth < D) ? std::clamp(target_depth - min_d0, 0, 6) : 0;
    int block_depth = target_depth - B;
    int split_depth = std::min(block_depth, 6);

    std::vector<u128> tasks;
    tasks.reserve(512);
    collect_tasks(5, 1, split_depth, D, tasks);
    collect_tasks(6, 1, split_depth, D, tasks);

    auto run_task = [&](u128 p, QState& qs, LocalStats& st) {
        switch (B) {
            case 0: dfs_exact_leaves(p, split_depth, target_depth, D, print_hits, qs, st); break;
            case 1: dfs_to_blocks<1>(p, split_depth, block_depth, D, print_hits, qs, st); break;
            case 2: dfs_to_blocks<2>(p, split_depth, block_depth, D, print_hits, qs, st); break;
            case 3: dfs_to_blocks<3>(p, split_depth, block_depth, D, print_hits, qs, st); break;
            case 4: dfs_to_blocks<4>(p, split_depth, block_depth, D, print_hits, qs, st); break;
            case 5: dfs_to_blocks<5>(p, split_depth, block_depth, D, print_hits, qs, st); break;
            case 6: dfs_to_blocks<6>(p, split_depth, block_depth, D, print_hits, qs, st); break;
        }
    };

    unsigned workers = std::min<unsigned>(num_threads, (unsigned)tasks.size());
    LocalStats total;

    if (workers <= 1) {
        QState qs;
        for (u128 p : tasks) run_task(p, qs, total);
    } else {
        std::atomic<size_t> next_idx{0};
        std::vector<LocalStats> thread_stats(workers);
        std::vector<std::thread> pool;
        pool.reserve(workers);

        for (unsigned t = 0; t < workers; ++t) {
            pool.emplace_back([&, t]() {
                QState qs;
                LocalStats& st = thread_stats[t];
                while (true) {
                    size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= tasks.size()) break;
                    run_task(tasks[i], qs, st);
                }
            });
        }
        for (auto& th : pool) th.join();

        for (const auto& st : thread_stats) {
            total.leaves += st.leaves;
            total.fast_checks += st.fast_checks;
            total.stage2_checks += st.stage2_checks;
            total.full_checks += st.full_checks;
            total.hits.insert(total.hits.end(), st.hits.begin(), st.hits.end());
        }
    }

    if (total.hits.size() > 1) {
        std::sort(total.hits.begin(), total.hits.end());
        total.hits.erase(std::unique(total.hits.begin(), total.hits.end()), total.hits.end());
    }
    return total;
}

static bool run_self_tests(unsigned num_threads) {
    // 1. Verify isqrt exactness up to k ~ 3.16e34 (D = 70).
    if (isqrt_floor_u256(u256(0)) != 0 || isqrt_ceil_u256(u256(0)) != 0 ||
        isqrt_floor_u256(u256(1)) != 1 || isqrt_ceil_u256(u256(1)) != 1) {
        std::cerr << "isqrt failed on 0 or 1\n";
        return false;
    }
    const u128 test_roots[] = {
        2, 3, 999999999ULL,
        1000000000000000000ULL,
        KNOWN_K,
        ((u128)1 << 64) - 1,
        ((u128)1 << 64),
        ((u128)1 << 64) + 1,
        (u128)1000000000000000ULL * 100000000000ULL,          // 10^26
        (u128)3162277660168379ULL * 1000000000000000ULL,      // ~3.16e30
        (u128)10000000000000000ULL * 10000000000000000ULL,    // 10^32
        (u128)31622776601683793ULL * 1000000000000000000ULL   // ~3.16e34
    };
    for (u128 r : test_roots) {
        u256 sq = mul128(r, r);
        if (isqrt_floor_u256(sq) != r || isqrt_ceil_u256(sq) != r ||
            isqrt_floor_u256(sq - u256(1)) != r - 1 || isqrt_ceil_u256(sq - u256(1)) != r ||
            isqrt_floor_u256(sq + u256(1)) != r || isqrt_ceil_u256(sq + u256(1)) != r + 1) {
            std::cerr << "isqrt failed for r=" << to_str_u128(r) << "\n";
            return false;
        }
    }

    // 2. Verify M=17 packed suffix entries and Stage-1/Stage-2 modular identities for large q.
    size_t real_size = suffix_packed.size() - 1;
    size_t step = std::max<size_t>(1, real_size / 2000);
    QState qs;
    u128 test_q = 123456789012345ULL;
    for (size_t i = 0; i < real_size; i += step) {
        u64 e = suffix_packed[i];
        u64 h = e >> 19;
        u32 idx3 = (u32)((e >> 16) & 7);
        u64 c4 = e & 0xFFFFULL;
        u64 r = h * 2500ULL + REM2500[idx3];

        u128 r2 = (u128)r * r;
        if ((r2 % 10) != 6 || !digits_ok_u128(r2 % POW10_M) || ((r2 / POW10_M) % 10000ULL) != c4) {
            std::cerr << "suffix entry mismatch at i=" << i << "\n";
            return false;
        }

        // Test Stage 1 + Stage 2 formulas against exact u256 square.
        test_q += 987654321ULL;
        init_q_state(qs, test_q);
        u128 k = qs.base + r;
        u256 sq = mul128(k, k);
        divmod_u256_small(sq, POW10_M); // sq = floor(k^2 / 10^17)
        u64 exact_d12 = divmod_u256_small(sq, 1000000000000ULL);
        u64 exact_c4 = exact_d12 % 10000ULL;
        u64 exact_d8 = exact_d12 / 10000ULL;

        u32 fast_v = (u32)(e & 0xFFFFULL) + (u32)qs.q_rh[(e >> 16) & 0x3F];
        if ((fast_v % 10000U) != exact_c4) {
            std::cerr << "Stage-1 identity mismatch at i=" << i << "\n";
            return false;
        }
        u64 r2_hi = (u64)(r2 / POW10_M);
        u128 mid = (u128)r2_hi + (u128)qs.q_mod1e12 * ((r >> 1) % 1000000000000ULL);
        u64 stage2_d8 = (u64)((mid % 1000000000000ULL) / 10000ULL);
        if (stage2_d8 != exact_d8) {
            std::cerr << "Stage-2 identity mismatch at i=" << i << "\n";
            return false;
        }
    }

    // 3. Verify concavity block bounds are exact supersets of exact isqrt intervals.
    for (int D : {44, 52, 60, 66}) {
        int B = 5;
        int d0 = std::max(6, D / 4);
        u64 MB = 100000ULL;
        const u256& L = pow10[D - d0];
        const u256& S = pow10[D - d0 - B];
        u128 p = 5;
        for (int j = 1; j < d0; ++j) p = p * 10 + ((j & 1) ? 6 : 5);
        u256 X0 = mul_u256_u128(L, p);
        u256 X1 = X0 + L;
        u128 K0 = isqrt_floor_u256(X0);
        u128 K1 = isqrt_floor_u256(X1);
        u64 W_lo = (u64)(K1 - K0);
        double dL = u128_to_double(L.hi) * TWO128 + u128_to_double(L.lo);
        u128 W_hi128 = double_to_u128(dL / (2.0 * u128_to_double(K0)));
        W_hi128 += (W_hi128 >> 48) + 4;
        while (mul128(K0 << 1, W_hi128) < L) W_hi128 += (W_hi128 >> 48) + 1;
        u64 W_hi = (u64)W_hi128;
        u64 q_lo = W_lo / MB, r_lo_w = W_lo - q_lo * MB;
        u64 q_hi = W_hi / MB, r_hi_w = W_hi - q_hi * MB;

        for (u32 d : DELTAS[B]) {
            u128 approx_lo = K0 + (u64)d * q_lo + ((u64)d * r_lo_w) / MB;
            u64 d1 = (u64)d + 1;
            u128 approx_hi = K0 + d1 * q_hi + (d1 * r_hi_w + (MB - 1)) / MB;
            u256 xlo = X0 + mul_u256_small(S, d);
            u256 xhi = (xlo + S) - u256(1);
            if (approx_lo > isqrt_ceil_u256(xlo) || approx_hi < isqrt_floor_u256(xhi)) {
                std::cerr << "Concavity bound failed for D=" << D << " d=" << d << "\n";
                return false;
            }
        }
    }

    // 4. Verify full D=1..37 search finds exclusively the known term 2236081408416666.
    std::vector<u128> found;
    for (int D = 1; D <= 37; ++D) {
        LocalStats st = search_D(D, num_threads, false);
        found.insert(found.end(), st.hits.begin(), st.hits.end());
    }
    if (found.size() != 1 || found[0] != KNOWN_K) {
        std::cerr << "D=1..37 scan found " << found.size() << " hits (expected 1)\n";
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    double time_limit = 90.0;
    if (argc >= 2) {
        double v = std::atof(argv[1]);
        if (v > 0.0) time_limit = v;
    }

    auto t0 = std::chrono::steady_clock::now();
    init_ok4();
    init_deltas();

    pow10.assign(MAX_D + 2, u256(0, 1));
    for (int i = 1; i <= MAX_D + 1; ++i) {
        pow10[i] = mul_u256_small(pow10[i - 1], 10);
    }

    unsigned num_threads = std::max(1u, std::thread::hardware_concurrency());
    build_suffix_table(num_threads);

    auto t1 = std::chrono::steady_clock::now();
    std::cout << "Threads=" << num_threads
              << " | Built M=" << M_DIGITS << " table (mod " << MOD_M << "): "
              << (suffix_packed.size() - 1) << " residues in "
              << std::fixed << std::setprecision(3)
              << std::chrono::duration<double>(t1 - t0).count() << "s\n";

    if (!run_self_tests(num_threads)) {
        std::cerr << "SELF-TEST FAILED! Aborting.\n";
        return 1;
    }
    auto t2 = std::chrono::steady_clock::now();
    std::cout << "Self-test PASSED (isqrt + M=17 + Stage1/2 + concavity + D=1..37) in "
              << std::chrono::duration<double>(t2 - t1).count() << "s\n";

    int max_completed_D = 37;

    for (int D = 38; D <= MAX_D; ++D) {
        auto td0 = std::chrono::steady_clock::now();
        LocalStats st = search_D(D, num_threads, true);
        auto td1 = std::chrono::steady_clock::now();

        double d_time = std::chrono::duration<double>(td1 - td0).count();
        double elapsed = std::chrono::duration<double>(td1 - t0).count();
        max_completed_D = D;

        std::cout << "D=" << std::setw(2) << D
                  << " (k<" << (D % 2 == 0 ? "1.00e" : "3.16e") << (D / 2) << ")"
                  << " leaves=" << st.leaves
                  << " fast=" << st.fast_checks
                  << " s2=" << st.stage2_checks
                  << " full=" << st.full_checks
                  << " dt=" << std::setprecision(3) << d_time << "s"
                  << " elapsed=" << elapsed << "s" << std::endl;

        if (elapsed >= time_limit) break;

        double est_next = d_time * 1.9;
        if (D >= 52 && elapsed + est_next > time_limit * 1.15) {
            std::cout << "Stopping before D=" << (D + 1)
                      << " (estimated ~" << std::setprecision(1) << est_next
                      << "s, would exceed " << time_limit << "s budget).\n";
            break;
        }
    }

    std::cout << "\nCompleted exhaustive check through D=" << max_completed_D
              << " (all k < " << (max_completed_D % 2 == 0 ? "10^" : "3.16227766e")
              << (max_completed_D / 2) << ").\n";
    return 0;
}
