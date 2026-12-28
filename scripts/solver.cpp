#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using u64 = uint64_t;
using u128 = __uint128_t;

// Compact fixed-width 256-bit unsigned integer (supports squares up to 77 digits, k up to ~3.4e38).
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

// Multiply two u128 values -> exact u256.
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

// Check if all decimal digits of a u256 are in {0, 5, 6}.
// Fast division by 10^19 on u256 using repeated 64-bit chunks.
static inline u64 divmod_u256_small(u256& x, u64 d) {
    // Divide 4x 64-bit limbs by d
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

static inline bool digits_ok_u64(u64 x) {
    while (x > 0) {
        u64 d = x % 10;
        if (d != 0 && d != 5 && d != 6) return false;
        x /= 10;
    }
    return true;
}

static inline bool digits_ok_u128(u128 x) {
    while (x > 0) {
        u128 d = x % 10;
        if (d != 0 && d != 5 && d != 6) return false;
        x /= 10;
    }
    return true;
}

static inline bool digits_ok_u256(u256 x) {
    const u64 BASE = 1000000000000000000ULL; // 10^18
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

// Fast integer square root floor for u256 -> u128 (for x < 2^256).
static inline u128 isqrt_floor_u256(u256 x) {
    if (x.hi == 0) {
        if (x.lo == 0) return 0;
        long double a = std::sqrt(static_cast<long double>(x.lo));
        u128 r = static_cast<u128>(a);
        while (mul128(r + 1, r + 1) <= x) ++r;
        while (mul128(r, r) > x) --r;
        return r;
    }
    // Initial guess from long double (~64 bits precision), then 2 Newton steps in u128/u256.
    long double ld = static_cast<long double>(x.hi) * std::ldexp(1.0L, 128) + static_cast<long double>(x.lo);
    u128 r = static_cast<u128>(std::sqrt(ld));
    if (r == 0) r = 1;
    // Correct via binary/step adjustment using Newton? To stay simple & exact, adjust bit-by-bit
    // from MSB if ld lost precision beyond 64 bits.
    // Find highest differing bit? Better: 1-2 steps of binary search around r if needed.
    u128 lo = r, hi = r;
    u128 delta = (r >> 50) + 16;
    while (mul128(hi, hi) <= x) {
        lo = hi;
        if (hi > (~u128(0)) - delta) { hi = ~u128(0); break; }
        hi += delta;
        delta <<= 1;
    }
    delta = (r >> 50) + 16;
    while (mul128(lo, lo) > x) {
        hi = lo;
        if (lo <= delta) { lo = 0; break; }
        lo -= delta;
        delta <<= 1;
    }
    while (lo < hi) {
        u128 mid = lo + ((hi - lo + 1) >> 1);
        if (mul128(mid, mid) <= x) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

static inline u128 isqrt_ceil_u256(u256 x) {
    u128 r = isqrt_floor_u256(x);
    return (mul128(r, r) == x) ? r : (r + 1);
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
    // Only used when a * b fits in u256
    u256 p_lo = mul128(a.lo, b);
    u256 p_hi = mul128(a.hi, b);
    return u256(p_hi.lo + p_lo.hi, p_lo.lo);
}

static std::vector<u256> pow10;
static std::vector<u64> suffix_residues;
static u64 MOD_M = 1;
static uint64_t nodes = 0;
static uint64_t leaf_checks = 0;
static const u128 KNOWN_K = 2236081408416666ULL;

static void check_range_with_suffixes(u128 k_lo, u128 k_hi, int D) {
    u128 q_start = k_lo / MOD_M;
    u128 q_end = k_hi / MOD_M;
    for (u128 q = q_start; q <= q_end; ++q) {
        u128 base = q * MOD_M;
        auto it_begin = suffix_residues.begin();
        auto it_end = suffix_residues.end();
        if (q == q_start) {
            u64 r_min = (u64)(k_lo - base);
            it_begin = std::lower_bound(it_begin, it_end, r_min);
        }
        if (q == q_end) {
            u64 r_max = (u64)(k_hi - base);
            it_end = std::upper_bound(it_begin, it_end, r_max);
        }
        for (auto it = it_begin; it != it_end; ++it) {
            ++leaf_checks;
            u128 k = base + *it;
            if (k == KNOWN_K) continue;
            u256 sq = mul128(k, k);
            if (digits_ok_u256(sq)) {
                std::cout << "!!! HIT D=" << D << " k=" << to_str_u128(k)
                          << " k^2=" << to_str_u256(sq) << " !!!" << std::endl;
            }
        }
    }
}

static void dfs_hybrid(u256 prefix, int depth, int D) {
    ++nodes;
    const u256& pow_rem = pow10[D - depth];
    u256 lo = mul_u256_u128(prefix, pow_rem.lo);
    if (pow_rem.hi > 0) {
        // prefix is small (< 10^25), use general product
        lo = mul_u256_u128(pow_rem, prefix.lo);
    }
    u256 hi = (lo + pow_rem) - u256(1);

    u128 k_lo = isqrt_ceil_u256(lo);
    u128 k_hi = isqrt_floor_u256(hi);
    if (k_lo > k_hi) return;

    u128 width = k_hi - k_lo;
    // With M = 12, |R| = 202,448 out of 10^12 (~2.02e-7 density).
    // Even width <= 2.5e7 only yields ~5 checks on average!
    if (width <= 25000000ULL || depth == D) {
        check_range_with_suffixes(k_lo, k_hi, D);
        return;
    }

    int allowed[3] = {0, 5, 6};
    for (int d : allowed) {
        if (depth == D - 1 && d == 0) continue;
        u256 np = mul_u256_small(prefix, 10) + u256(d);
        dfs_hybrid(np, depth + 1, D);
    }
}

int main() {
    auto t0 = std::chrono::steady_clock::now();

    pow10.assign(46, u256(0, 1));
    for (int i = 1; i < 46; ++i) pow10[i] = mul_u256_small(pow10[i - 1], 10);

    // Build M = 12 suffix residue table (10^12 -> 202,448 valid residues, ~4.94 million x reduction!)
    const int M = 12;
    MOD_M = (u64)pow10[M].lo;
    std::vector<u64> res;
    for (u64 r = 0; r < 10; ++r) {
        u64 sq = (r * r) % 10;
        if (sq == 5 || sq == 6) res.push_back(r);
    }
    u64 p = 10;
    for (int m = 2; m <= M; ++m) {
        u64 np = p * 10;
        std::vector<u64> nres;
        nres.reserve(res.size() * 3);
        for (u64 r : res) {
            for (u64 t = 0; t < 10; ++t) {
                u64 c = r + t * p;
                u128 sq = (u128)c * c;
                if (digits_ok_u64((u64)(sq % np))) nres.push_back(c);
            }
        }
        res.swap(nres);
        p = np;
    }
    std::sort(res.begin(), res.end());
    suffix_residues.swap(res);

    auto t1 = std::chrono::steady_clock::now();
    std::cout << "Built M=" << M << " suffix table: " << suffix_residues.size()
              << " residues in " << std::fixed << std::setprecision(3)
              << std::chrono::duration<double>(t1 - t0).count() << "s\n";

    // Push past the 2011 OEIS bound (k <= 2 * 10^19, D <= 39) up to D = 44 (k <= ~3.16 * 10^22)!
    for (int D = 38; D <= 44; ++D) {
        nodes = 0;
        leaf_checks = 0;
        dfs_hybrid(u256(5), 1, D);
        dfs_hybrid(u256(6), 1, D);

        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - t0).count();
        std::cout << "D=" << D << " (k<=~" << (D % 2 == 0 ? "1.00e" : "3.16e") << (D / 2)
                  << ") nodes=" << nodes
                  << " leaf_checks=" << leaf_checks
                  << " elapsed=" << elapsed << "s" << std::endl;
        if (elapsed > 25.0) break;
    }
    return 0;
}
