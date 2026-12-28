#include <algorithm>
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

static uint8_t ok4[10000];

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
        ok4[i] = ok ? 1 : 0;
    }
}

static inline bool digits_ok_u64(u64 x) {
    while (x > 0) {
        if (!ok4[x % 10000]) return false;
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

// Fast exact integer square root floor for u256 -> u128 (exact for all x < 2^254).
static inline u128 isqrt_floor_u256(u256 x) {
    if (x.hi == 0) {
        if (x.lo == 0) return 0;
        double dr = std::sqrt(u128_to_double(x.lo));
        u128 r = double_to_u128(dr);
        u256 sq = mul128(r, r);
        if (sq <= x) {
            u128 diff = (x - sq).lo;
            if (diff > 0) {
                r += double_to_u128(u128_to_double(diff) / (2.0 * dr));
            }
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

    // 1-2 residual Newton steps reach exact integer accuracy up to D <= 64 (k < 10^32).
    for (int iter = 0; iter < 2; ++iter) {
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

// M = 15 suffix filter using exact quarter-period MOD_M = 2.5 * 10^14.
// Each entry packs: (r << 16) | ((r^2 / 10^15) % 10000).
static constexpr int M_DIGITS = 15;
static constexpr u64 POW10_M = 1000000000000000ULL; // 10^15
static constexpr u64 MOD_M = 250000000000000ULL;    // 2.5 * 10^14 (< 2^48)
static constexpr int BUCKET_SHIFT = 30;
static constexpr u32 NUM_BUCKETS = (u32)((MOD_M - 1) >> BUCKET_SHIFT) + 1; // 232,831
static constexpr int MAX_D = 64;
static constexpr u128 KNOWN_K = 2236081408416666ULL;

static std::vector<u256> pow10;
static std::vector<u64> suffix_packed;
static std::vector<u32> bucket_start;
static std::mutex hit_mutex;

struct LocalStats {
    uint64_t leaves = 0;
    uint64_t fast_checks = 0;
    uint64_t full_checks = 0;
    std::vector<u128> hits;
};

static void build_suffix_table() {
    // Base m = 4, quarter-period P = 2500 (all valid k are even since k^2 == 6 mod 10).
    std::vector<u64> res;
    for (u64 r = 0; r < 2500; r += 2) {
        u64 sq = r * r;
        if ((sq % 10) == 6 && digits_ok_u64(sq % 10000)) {
            res.push_back(r);
        }
    }

    u64 P = 2500;
    u64 pow10_prev = 10000; // 10^4
    for (int m = 5; m <= M_DIGITS; ++m) {
        std::vector<u64> nres;
        nres.reserve(res.size() * 3 + 16);
        for (u64 r : res) {
            for (u64 t = 0; t < 10; ++t) {
                u64 c = r + t * P;
                u128 sq = (u128)c * c;
                u64 d = (u64)((sq / pow10_prev) % 10);
                if (d == 0 || d == 5 || d == 6) {
                    nres.push_back(c);
                }
            }
        }
        res.swap(nres);
        P *= 10;
        pow10_prev *= 10;
    }

    suffix_packed.clear();
    suffix_packed.reserve(res.size());
    for (u64 r : res) {
        u128 sq = (u128)r * r;
        u64 c4 = (u64)((sq / POW10_M) % 10000ULL);
        suffix_packed.push_back((r << 16) | c4);
    }
    std::sort(suffix_packed.begin(), suffix_packed.end());

    bucket_start.assign(NUM_BUCKETS + 1, 0);
    size_t pos = 0;
    for (u32 b = 0; b < NUM_BUCKETS; ++b) {
        u64 threshold = (u64)b << (BUCKET_SHIFT + 16);
        while (pos < suffix_packed.size() && suffix_packed[pos] < threshold) ++pos;
        bucket_start[b] = (u32)pos;
    }
    bucket_start[NUM_BUCKETS] = (u32)suffix_packed.size();
}

static inline void scan_residue_window(
    u128 q, u32 idx, u64 key_max, int D, bool print_hits, LocalStats& st
) {
    const u64* res_ptr = suffix_packed.data();
    const u32 total_res = (u32)suffix_packed.size();
    const u64 q_mod10000 = (u64)(q % 10000);
    const u128 base = q * MOD_M;

    for (; idx < total_res; ++idx) {
        u64 e = res_ptr[idx];
        if (e > key_max) break;
        ++st.fast_checks;

        // Digits 15..18 of k^2 equal (c4 + q * (r / 2)) mod 10000.
        u64 v = (e & 0xFFFFULL) + q_mod10000 * (e >> 17);
        if (!ok4[v % 10000]) continue;

        ++st.full_checks;
        u128 k = base + (e >> 16);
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
}

static inline void check_range_with_suffixes(
    u128 k_lo, u128 k_hi, int D, bool print_hits, LocalStats& st
) {
    u128 q_start = k_lo / MOD_M;
    u64 r_min = (u64)(k_lo - q_start * MOD_M);
    u128 width = k_hi - k_lo;

    auto find_idx = [](u64 r) -> u32 {
        u32 b = (u32)(r >> BUCKET_SHIFT);
        u32 idx = bucket_start[b];
        u32 bend = bucket_start[b + 1];
        u64 key = r << 16;
        const u64* ptr = suffix_packed.data();
        while (idx < bend && ptr[idx] < key) ++idx;
        return idx;
    };

    if (width < (u128)(MOD_M - r_min)) {
        // Common path: entire leaf lies inside one MOD_M block.
        u64 r_max = r_min + (u64)width;
        u32 idx = find_idx(r_min);
        scan_residue_window(q_start, idx, (r_max << 16) | 0xFFFFULL, D, print_hits, st);
        return;
    }

    u128 q_end = k_hi / MOD_M;
    for (u128 q = q_start; q <= q_end; ++q) {
        u32 idx = (q == q_start) ? find_idx(r_min) : 0;
        u64 key_max = ~0ULL;
        if (q == q_end) {
            u64 r_max = (u64)(k_hi - q * MOD_M);
            key_max = (r_max << 16) | 0xFFFFULL;
        }
        scan_residue_window(q, idx, key_max, D, print_hits, st);
    }
}

static void dfs_to_depth(
    u128 prefix, int depth, int target_depth, int D, bool print_hits, LocalStats& st
) {
    if (depth == target_depth) {
        ++st.leaves;
        const u256& pow_rem = pow10[D - depth];
        u256 lo = mul_u256_u128(pow_rem, prefix);
        u256 hi = (lo + pow_rem) - u256(1);

        u128 k_lo = isqrt_ceil_u256(lo);
        u128 k_hi = isqrt_floor_u256(hi);
        if (k_lo <= k_hi) {
            check_range_with_suffixes(k_lo, k_hi, D, print_hits, st);
        }
        return;
    }

    u128 base = prefix * 10;
    if (depth + 1 < D) {
        dfs_to_depth(base, depth + 1, target_depth, D, print_hits, st);
    }
    dfs_to_depth(base + 5, depth + 1, target_depth, D, print_hits, st);
    dfs_to_depth(base + 6, depth + 1, target_depth, D, print_hits, st);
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
    // Balances ~50ns leaf setup against ~4ns/candidate fast filter (~11-35 candidates/leaf).
    int target_depth = std::clamp((D - 19) / 2, 1, D);
    int split_depth = std::min(target_depth, 6);

    std::vector<u128> tasks;
    tasks.reserve(512);
    collect_tasks(5, 1, split_depth, D, tasks);
    collect_tasks(6, 1, split_depth, D, tasks);

    unsigned workers = std::min<unsigned>(num_threads, (unsigned)tasks.size());
    if (workers <= 1) {
        LocalStats st;
        for (u128 p : tasks) {
            dfs_to_depth(p, split_depth, target_depth, D, print_hits, st);
        }
        return st;
    }

    std::atomic<size_t> next_idx{0};
    std::vector<LocalStats> thread_stats(workers);
    std::vector<std::thread> pool;
    pool.reserve(workers);

    for (unsigned t = 0; t < workers; ++t) {
        pool.emplace_back([&, t]() {
            LocalStats& st = thread_stats[t];
            while (true) {
                size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= tasks.size()) break;
                dfs_to_depth(tasks[i], split_depth, target_depth, D, print_hits, st);
            }
        });
    }
    for (auto& th : pool) th.join();

    LocalStats total;
    for (const auto& st : thread_stats) {
        total.leaves += st.leaves;
        total.fast_checks += st.fast_checks;
        total.full_checks += st.full_checks;
        total.hits.insert(total.hits.end(), st.hits.begin(), st.hits.end());
    }
    return total;
}

static bool run_self_tests(unsigned num_threads) {
    // 0 and 1 handled separately since 1^2 - 1 = 0 is a perfect square.
    if (isqrt_floor_u256(u256(0)) != 0 || isqrt_ceil_u256(u256(0)) != 0 ||
        isqrt_floor_u256(u256(1)) != 1 || isqrt_ceil_u256(u256(1)) != 1) {
        std::cerr << "isqrt failed on 0 or 1\n";
        return false;
    }

    // 1. Verify isqrt exactness around exact squares across the full range up to k ~ 10^31.
    const u128 test_roots[] = {
        2, 3, 999999999ULL,
        1000000000000000000ULL,
        KNOWN_K,
        ((u128)1 << 64) - 1,
        ((u128)1 << 64),
        ((u128)1 << 64) + 1,
        (u128)1000000000000000ULL * 100000000000ULL,     // 10^26
        (u128)3162277660168379ULL * 1000000000000000ULL  // ~3.16e30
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

    // 2. Verify full D=1..37 search finds exclusively the known term 2236081408416666.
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

    pow10.assign(MAX_D + 2, u256(0, 1));
    for (int i = 1; i <= MAX_D + 1; ++i) {
        pow10[i] = mul_u256_small(pow10[i - 1], 10);
    }

    unsigned num_threads = std::max(1u, std::thread::hardware_concurrency());
    build_suffix_table();

    auto t1 = std::chrono::steady_clock::now();
    std::cout << "Threads=" << num_threads
              << " | Built M=" << M_DIGITS << " table (mod " << MOD_M << "): "
              << suffix_packed.size() << " residues in "
              << std::fixed << std::setprecision(3)
              << std::chrono::duration<double>(t1 - t0).count() << "s\n";

    if (!run_self_tests(num_threads)) {
        std::cerr << "SELF-TEST FAILED! Aborting.\n";
        return 1;
    }
    auto t2 = std::chrono::steady_clock::now();
    std::cout << "Self-test PASSED (isqrt exact + D=1..37 found k="
              << to_str_u128(KNOWN_K) << ") in "
              << std::chrono::duration<double>(t2 - t1).count() << "s\n";

    double prev_d_time = 0.0;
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
                  << " full=" << st.full_checks
                  << " dt=" << std::setprecision(3) << d_time << "s"
                  << " elapsed=" << elapsed << "s" << std::endl;

        if (elapsed >= time_limit) break;

        // Predict next D duration so we don't badly overshoot the time budget.
        double est_next = d_time * ((D + 1) % 2 == 0 ? 2.6 : 1.4);
        if (D >= 46 && elapsed + est_next > time_limit * 1.15) {
            std::cout << "Stopping before D=" << (D + 1)
                      << " (estimated ~" << std::setprecision(1) << est_next
                      << "s, would exceed " << time_limit << "s budget).\n";
            break;
        }
        prev_d_time = d_time;
        (void)prev_d_time;
    }

    std::cout << "\nCompleted exhaustive check through D=" << max_completed_D
              << " (all k < " << (max_completed_D % 2 == 0 ? "10^" : "3.16227766e")
              << (max_completed_D / 2) << ").\n";
    return 0;
}
