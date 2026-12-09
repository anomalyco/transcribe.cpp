// transcribe-rfft.h - pure-host real-input FFT power spectra for the
// log-mel frontends (transcribe-mel.cpp, transcribe-kaldi-fbank.cpp).
//
// PRIVATE header (src/, not exported). No ggml, no BLAS, no vDSP: feature
// extraction has to produce the same numbers on macOS, Linux and Windows,
// on x86_64 as well as arm64, so the whole transform is portable C++17 with
// an ARM NEON fast path and a scalar fallback.
//
// Shape of the transform
// ----------------------
//   * Half-size real-to-complex FFT. The n_fft real samples are packed as
//     m = n_fft / 2 complex points (z[k] = x[2k] + i*x[2k+1]), an m-point
//     complex FFT runs, and the Hermitian unpack folds that back into the
//     n_fft/2 + 1 real power bins. Half the size, half the work, and the
//     unpack is a handful of adds and one twiddle multiply per bin.
//
//   * Two frames per pass ("2-frame lockstep"). Every value in the FFT and
//     in the mel dot is a two-lane vector holding the same coefficient of
//     frame A (lane 0) and frame B (lane 1): one float64x2_t register and
//     one NEON FMLA on arm64, two plain doubles everywhere else (same
//     instruction mix, 2x ILP instead of 2x SIMD). Frame B is a duplicate
//     of frame A for an odd frame count; the caller ignores lane 1.
//
//   * Power-of-two n_fft (512: Parakeet, Cohere, SenseVoice) uses a
//     radix-4 decimation-in-time kernel: bit-reversed load, then
//     log4(m) passes (plus one radix-2 pass when log2(m) is odd).
//     This replaces vDSP on macOS: vDSP_DFT_zrop needs a length
//     f * 2^k with f in {1, 3, 5, 15}, so it returns NULL for
//     400 = 25 * 16 and the old code fell back to a slow DFT.
//
//   * Non-power-of-two n_fft (400: Whisper, Qwen3-ASR, Voxtral) uses an
//     out-of-place Stockham auto-sorting mixed-radix kernel. m = 200
//     factors as [4, 2, 5, 5]: four passes, branch-only twiddle indexing
//     (no hardware modulo), and a twiddle-free first radix-4 pass. The
//     old whisper.cpp-derived recursion bottomed out in sixteen 25-point
//     naive DFT leaves per frame, ~25x the arithmetic for the same bins.
//
// Twiddle conventions (identical for both kernels)
// ------------------------------------------------
//   tw_re[k]  =  cos(2*pi*k / m)    tw_im[k]  = -sin(2*pi*k / m)
//   rtw_re[k] =  cos(pi*k / m)      rtw_im[k] = -sin(pi*k / m)
//     (the second pair is the real-input unpack twiddle, k in [0, m/2])
//
// The kernels are accuracy-first: everything is double, the twiddle tables
// are precomputed in double, and the only rounding is the final store to
// float. That is well inside the frontend's parity budget and strictly
// tighter than the old fp32 mixed-radix path for n_fft = 400.

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#if defined(__ARM_NEON) && !defined(TRANSCRIBE_RFFT_SCALAR)
#    include <arm_neon.h>
#    define TRANSCRIBE_RFFT_NEON 1
#else
// Force-build the scalar path on arm64 with -DTRANSCRIBE_RFFT_SCALAR so the
// fallback used by x86_64 / Windows is covered by a test on CI's mac hosts.
#    define TRANSCRIBE_RFFT_NEON 0
#endif

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif

namespace transcribe {
namespace detail {

// ---------------------------------------------------------------------------
// Two-lane double vector (frame lockstep).
// ---------------------------------------------------------------------------

struct Vec2 {
#if TRANSCRIBE_RFFT_NEON
    float64x2_t v;
#else
    double v[2];
#endif
};

inline Vec2 v2_splat(double s) {
    Vec2 r;
#if TRANSCRIBE_RFFT_NEON
    r.v = vdupq_n_f64(s);
#else
    r.v[0] = s;
    r.v[1] = s;
#endif
    return r;
}

// Two adjacent doubles from two different frames (lane 0 / lane 1).
inline Vec2 v2_load2(const double * p0, const double * p1) {
    Vec2 r;
#if TRANSCRIBE_RFFT_NEON
    float64x2_t v = vld1q_lane_f64(p0, vdupq_n_f64(0.0), 0);
    r.v           = vld1q_lane_f64(p1, v, 1);
#else
    r.v[0] = p0[0];
    r.v[1] = p1[0];
#endif
    return r;
}

inline void v2_store(double * p, Vec2 a) {
#if TRANSCRIBE_RFFT_NEON
    vst1q_f64(p, a.v);
#else
    p[0] = a.v[0];
    p[1] = a.v[1];
#endif
}

inline Vec2 v2_add(Vec2 a, Vec2 b) {
    Vec2 r;
#if TRANSCRIBE_RFFT_NEON
    r.v = vaddq_f64(a.v, b.v);
#else
    r.v[0] = a.v[0] + b.v[0];
    r.v[1] = a.v[1] + b.v[1];
#endif
    return r;
}

inline Vec2 v2_sub(Vec2 a, Vec2 b) {
    Vec2 r;
#if TRANSCRIBE_RFFT_NEON
    r.v = vsubq_f64(a.v, b.v);
#else
    r.v[0] = a.v[0] - b.v[0];
    r.v[1] = a.v[1] - b.v[1];
#endif
    return r;
}

inline Vec2 v2_mul(Vec2 a, Vec2 b) {
    Vec2 r;
#if TRANSCRIBE_RFFT_NEON
    r.v = vmulq_f64(a.v, b.v);
#else
    r.v[0] = a.v[0] * b.v[0];
    r.v[1] = a.v[1] * b.v[1];
#endif
    return r;
}

// a * b + c, one fused multiply-add on arm64.
inline Vec2 v2_fma(Vec2 a, Vec2 b, Vec2 c) {
    Vec2 r;
#if TRANSCRIBE_RFFT_NEON
    r.v = vfmaq_f64(c.v, a.v, b.v);
#else
    r.v[0] = a.v[0] * b.v[0] + c.v[0];
    r.v[1] = a.v[1] * b.v[1] + c.v[1];
#endif
    return r;
}

inline Vec2 v2_neg(Vec2 a) {
    return v2_sub(v2_splat(0.0), a);
}

// ---------------------------------------------------------------------------
// Plan (twiddle tables, factor schedule, bit reversal) - built once.
// ---------------------------------------------------------------------------

struct RfftPlan {
    int                 n_fft  = 0;  // transform length (real samples)
    int                 m      = 0;  // n_fft / 2 complex points
    int                 n_freq = 0;  // m + 1 power bins
    bool                pow2   = false;
    std::vector<int>    factors;     // mixed-radix stage schedule (non-pow2)
    std::vector<int>    bitrev;      // binary bit reversal (pow2)
    std::vector<double> tw_re;
    std::vector<double> tw_im;
    std::vector<double> rtw_re;
    std::vector<double> rtw_im;
};

// Factors v into radix stages. 200 -> [4, 2, 5, 5]. Prefers 4 over 2 so the
// pass count is minimal; anything left over is an odd prime (7, 11, ...).
inline void factor_mixed_radix(int v, std::vector<int> & out) {
    int rem = v;
    while (rem > 1 && (rem & 3) == 0) {
        out.push_back(4);
        rem >>= 2;
    }
    while (rem > 1 && (rem & 1) == 0) {
        out.push_back(2);
        rem >>= 1;
    }
    while (rem > 1 && rem % 3 == 0) {
        out.push_back(3);
        rem /= 3;
    }
    while (rem > 1 && rem % 5 == 0) {
        out.push_back(5);
        rem /= 5;
    }
    for (int d = 7; static_cast<long long>(d) * d <= rem; d += 2) {
        while (rem > 1 && rem % d == 0) {
            out.push_back(d);
            rem /= d;
        }
    }
    if (rem > 1) {
        out.push_back(rem);
    }
}

inline void rfft_plan_init(RfftPlan & plan, int n_fft) {
    plan        = RfftPlan{};
    plan.n_fft  = n_fft;
    plan.m      = n_fft / 2;
    plan.n_freq = n_fft / 2 + 1;
    const int m = plan.m;
    if (m <= 0) {
        return;
    }

    if ((m & (m - 1)) == 0) {
        plan.pow2 = true;
        int log_m = 0;
        while ((1 << log_m) < m) {
            ++log_m;
        }
        plan.bitrev.resize(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) {
            int rev = 0;
            int x   = i;
            for (int b = 0; b < log_m; ++b) {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            plan.bitrev[static_cast<size_t>(i)] = rev;
        }
    } else {
        factor_mixed_radix(m, plan.factors);
    }

    plan.tw_re.resize(static_cast<size_t>(m));
    plan.tw_im.resize(static_cast<size_t>(m));
    for (int k = 0; k < m; ++k) {
        const double theta                 = 2.0 * M_PI * static_cast<double>(k) / static_cast<double>(m);
        plan.tw_re[static_cast<size_t>(k)] = std::cos(theta);
        plan.tw_im[static_cast<size_t>(k)] = -std::sin(theta);
    }
    const int q = m / 2 + 1;
    plan.rtw_re.resize(static_cast<size_t>(q));
    plan.rtw_im.resize(static_cast<size_t>(q));
    for (int k = 0; k < q; ++k) {
        const double theta                  = M_PI * static_cast<double>(k) / static_cast<double>(m);
        plan.rtw_re[static_cast<size_t>(k)] = std::cos(theta);
        plan.rtw_im[static_cast<size_t>(k)] = -std::sin(theta);
    }
}

// ---------------------------------------------------------------------------
// Per-thread scratch (reused across every frame pair / tile a worker takes).
// ---------------------------------------------------------------------------

struct RfftWorkspace {
    std::vector<Vec2> re;
    std::vector<Vec2> im;
    std::vector<Vec2> tre;
    std::vector<Vec2> tim;
    std::vector<Vec2> power;

    void reset(const RfftPlan & plan) {
        const size_t m      = static_cast<size_t>(plan.m);
        const size_t n_freq = static_cast<size_t>(plan.n_freq);
        if (re.size() != m) {
            re.resize(m);
            im.resize(m);
            power.resize(n_freq);
            // Mixed-radix ping-pong buffer; the pow2 kernel works in place.
            tre.resize(plan.pow2 ? 0 : m);
            tim.resize(plan.pow2 ? 0 : m);
        }
    }
};

// ---------------------------------------------------------------------------
// Kernels. Every buffer is indexed by complex sample / power bin; lanes are
// frames.
// ---------------------------------------------------------------------------

// One out-of-place Stockham auto-sorting stage for radix r, block length l.
// The twiddle index walks by n_rem per j (branch-only wrap, no `%`).
inline void stockham_stage(int            m,
                           int            r,
                           int            l,
                           const Vec2 *   in_re,
                           const Vec2 *   in_im,
                           const double * tw_re,
                           const double * tw_im,
                           Vec2 *         out_re,
                           Vec2 *         out_im) {
    const int  n_rem = m / (r * l);
    const int  r_l   = r * l;
    const int  step  = n_rem * l;
    const Vec2 zero  = v2_splat(0.0);

    if (r == 4) {
        const int step2 = step * 2;
        const int step3 = step2 + step;
        const int l2    = l * 2;
        const int l3    = l2 + l;
        if (l == 1) {
            // First pass: every twiddle is (1, 0), so skip the multiplies.
            int s0 = 0;
            int d0 = 0;
            for (int i = 0; i < n_rem; ++i) {
                const Vec2 z0r = in_re[s0];
                const Vec2 z0i = in_im[s0];
                const Vec2 z1r = in_re[s0 + step];
                const Vec2 z1i = in_im[s0 + step];
                const Vec2 z2r = in_re[s0 + step2];
                const Vec2 z2i = in_im[s0 + step2];
                const Vec2 z3r = in_re[s0 + step3];
                const Vec2 z3i = in_im[s0 + step3];
                const Vec2 p0r = v2_add(z0r, z2r);
                const Vec2 p0i = v2_add(z0i, z2i);
                const Vec2 p1r = v2_sub(z0r, z2r);
                const Vec2 p1i = v2_sub(z0i, z2i);
                const Vec2 p2r = v2_add(z1r, z3r);
                const Vec2 p2i = v2_add(z1i, z3i);
                const Vec2 p3r = v2_sub(z1r, z3r);
                const Vec2 p3i = v2_sub(z1i, z3i);
                out_re[d0]     = v2_add(p0r, p2r);
                out_im[d0]     = v2_add(p0i, p2i);
                out_re[d0 + 1] = v2_add(p1r, p3i);
                out_im[d0 + 1] = v2_sub(p1i, p3r);
                out_re[d0 + 2] = v2_sub(p0r, p2r);
                out_im[d0 + 2] = v2_sub(p0i, p2i);
                out_re[d0 + 3] = v2_sub(p1r, p3i);
                out_im[d0 + 3] = v2_add(p1i, p3r);
                s0 += 1;
                d0 += 4;
            }
            return;
        }
        int tw1 = 0;
        int tw2 = 0;
        int tw3 = 0;
        for (int j = 0; j < l; ++j) {
            const Vec2 w1r = v2_splat(tw_re[tw1]);
            const Vec2 w1i = v2_splat(tw_im[tw1]);
            const Vec2 w2r = v2_splat(tw_re[tw2]);
            const Vec2 w2i = v2_splat(tw_im[tw2]);
            const Vec2 w3r = v2_splat(tw_re[tw3]);
            const Vec2 w3i = v2_splat(tw_im[tw3]);
            int        s0  = j;
            int        d0  = j;
            for (int i = 0; i < n_rem; ++i) {
                const Vec2 z0r  = in_re[s0];
                const Vec2 z0i  = in_im[s0];
                const Vec2 b1r  = in_re[s0 + step];
                const Vec2 b1i  = in_im[s0 + step];
                const Vec2 b2r  = in_re[s0 + step2];
                const Vec2 b2i  = in_im[s0 + step2];
                const Vec2 b3r  = in_re[s0 + step3];
                const Vec2 b3i  = in_im[s0 + step3];
                const Vec2 z1r  = v2_fma(b1r, w1r, v2_neg(v2_mul(b1i, w1i)));
                const Vec2 z1i  = v2_fma(b1r, w1i, v2_mul(b1i, w1r));
                const Vec2 z2r  = v2_fma(b2r, w2r, v2_neg(v2_mul(b2i, w2i)));
                const Vec2 z2i  = v2_fma(b2r, w2i, v2_mul(b2i, w2r));
                const Vec2 z3r  = v2_fma(b3r, w3r, v2_neg(v2_mul(b3i, w3i)));
                const Vec2 z3i  = v2_fma(b3r, w3i, v2_mul(b3i, w3r));
                const Vec2 p0r  = v2_add(z0r, z2r);
                const Vec2 p0i  = v2_add(z0i, z2i);
                const Vec2 p1r  = v2_sub(z0r, z2r);
                const Vec2 p1i  = v2_sub(z0i, z2i);
                const Vec2 p2r  = v2_add(z1r, z3r);
                const Vec2 p2i  = v2_add(z1i, z3i);
                const Vec2 p3r  = v2_sub(z1r, z3r);
                const Vec2 p3i  = v2_sub(z1i, z3i);
                out_re[d0]      = v2_add(p0r, p2r);
                out_im[d0]      = v2_add(p0i, p2i);
                out_re[d0 + l]  = v2_add(p1r, p3i);
                out_im[d0 + l]  = v2_sub(p1i, p3r);
                out_re[d0 + l2] = v2_sub(p0r, p2r);
                out_im[d0 + l2] = v2_sub(p0i, p2i);
                out_re[d0 + l3] = v2_sub(p1r, p3i);
                out_im[d0 + l3] = v2_add(p1i, p3r);
                s0 += l;
                d0 += r_l;
            }
            tw1 += n_rem;
            tw2 += n_rem * 2;
            tw3 += n_rem * 3;
            if (tw1 >= m) {
                tw1 -= m;
            }
            if (tw2 >= m) {
                tw2 -= m;
            }
            if (tw3 >= m) {
                tw3 -= m;
            }
        }
    } else if (r == 2) {
        int tw = 0;
        for (int j = 0; j < l; ++j) {
            const Vec2 wr = v2_splat(tw_re[tw]);
            const Vec2 wi = v2_splat(tw_im[tw]);
            int        s0 = j;
            int        d0 = j;
            for (int i = 0; i < n_rem; ++i) {
                const Vec2 a_r = in_re[s0];
                const Vec2 a_i = in_im[s0];
                const Vec2 b_r = in_re[s0 + step];
                const Vec2 b_i = in_im[s0 + step];
                const Vec2 t_r = v2_fma(b_r, wr, v2_neg(v2_mul(b_i, wi)));
                const Vec2 t_i = v2_fma(b_r, wi, v2_mul(b_i, wr));
                out_re[d0]     = v2_add(a_r, t_r);
                out_im[d0]     = v2_add(a_i, t_i);
                out_re[d0 + l] = v2_sub(a_r, t_r);
                out_im[d0 + l] = v2_sub(a_i, t_i);
                s0 += l;
                d0 += r_l;
            }
            tw += n_rem;
            if (tw >= m) {
                tw -= m;
            }
        }
    } else if (r == 5) {
        constexpr double kC1   = 0.30901699437494742410;   // cos(2*pi/5)
        constexpr double kC2   = -0.80901699437494742410;  // cos(4*pi/5)
        constexpr double kS1   = 0.95105651629515357212;   // sin(2*pi/5)
        constexpr double kS2   = 0.58778525229247312917;   // sin(4*pi/5)
        const Vec2       c1v   = v2_splat(kC1);
        const Vec2       c2v   = v2_splat(kC2);
        const Vec2       s1v   = v2_splat(kS1);
        const Vec2       s2v   = v2_splat(kS2);
        const int        step2 = step * 2;
        const int        step3 = step2 + step;
        const int        step4 = step * 4;
        const int        l2    = l * 2;
        const int        l3    = l2 + l;
        const int        l4    = l * 4;
        int              tw1   = 0;
        int              tw2   = 0;
        int              tw3   = 0;
        int              tw4   = 0;
        for (int j = 0; j < l; ++j) {
            const Vec2 w1r = v2_splat(tw_re[tw1]);
            const Vec2 w1i = v2_splat(tw_im[tw1]);
            const Vec2 w2r = v2_splat(tw_re[tw2]);
            const Vec2 w2i = v2_splat(tw_im[tw2]);
            const Vec2 w3r = v2_splat(tw_re[tw3]);
            const Vec2 w3i = v2_splat(tw_im[tw3]);
            const Vec2 w4r = v2_splat(tw_re[tw4]);
            const Vec2 w4i = v2_splat(tw_im[tw4]);
            int        s0  = j;
            int        d0  = j;
            for (int i = 0; i < n_rem; ++i) {
                const Vec2 z0r = in_re[s0];
                const Vec2 z0i = in_im[s0];
                const Vec2 b1r = in_re[s0 + step];
                const Vec2 b1i = in_im[s0 + step];
                const Vec2 b2r = in_re[s0 + step2];
                const Vec2 b2i = in_im[s0 + step2];
                const Vec2 b3r = in_re[s0 + step3];
                const Vec2 b3i = in_im[s0 + step3];
                const Vec2 b4r = in_re[s0 + step4];
                const Vec2 b4i = in_im[s0 + step4];
                const Vec2 z1r = v2_fma(b1r, w1r, v2_neg(v2_mul(b1i, w1i)));
                const Vec2 z1i = v2_fma(b1r, w1i, v2_mul(b1i, w1r));
                const Vec2 z2r = v2_fma(b2r, w2r, v2_neg(v2_mul(b2i, w2i)));
                const Vec2 z2i = v2_fma(b2r, w2i, v2_mul(b2i, w2r));
                const Vec2 z3r = v2_fma(b3r, w3r, v2_neg(v2_mul(b3i, w3i)));
                const Vec2 z3i = v2_fma(b3r, w3i, v2_mul(b3i, w3r));
                const Vec2 z4r = v2_fma(b4r, w4r, v2_neg(v2_mul(b4i, w4i)));
                const Vec2 z4i = v2_fma(b4r, w4i, v2_mul(b4i, w4r));

                const Vec2 t1r = v2_add(z1r, z4r);
                const Vec2 t1i = v2_add(z1i, z4i);
                const Vec2 t2r = v2_add(z2r, z3r);
                const Vec2 t2i = v2_add(z2i, z3i);
                const Vec2 t3r = v2_sub(z1r, z4r);
                const Vec2 t3i = v2_sub(z1i, z4i);
                const Vec2 t4r = v2_sub(z2r, z3r);
                const Vec2 t4i = v2_sub(z2i, z3i);

                const Vec2 m1r = v2_fma(c2v, t2r, v2_fma(c1v, t1r, z0r));
                const Vec2 m1i = v2_fma(c2v, t2i, v2_fma(c1v, t1i, z0i));
                const Vec2 m2r = v2_fma(c1v, t2r, v2_fma(c2v, t1r, z0r));
                const Vec2 m2i = v2_fma(c1v, t2i, v2_fma(c2v, t1i, z0i));

                const Vec2 sr1 = v2_fma(s2v, t4r, v2_mul(s1v, t3r));
                const Vec2 si1 = v2_fma(s2v, t4i, v2_mul(s1v, t3i));
                const Vec2 sr2 = v2_fma(s2v, t3r, v2_neg(v2_mul(s1v, t4r)));
                const Vec2 si2 = v2_fma(s2v, t3i, v2_neg(v2_mul(s1v, t4i)));

                out_re[d0]      = v2_add(v2_add(z0r, t1r), t2r);
                out_im[d0]      = v2_add(v2_add(z0i, t1i), t2i);
                out_re[d0 + l]  = v2_add(m1r, si1);
                out_im[d0 + l]  = v2_sub(m1i, sr1);
                out_re[d0 + l2] = v2_add(m2r, si2);
                out_im[d0 + l2] = v2_sub(m2i, sr2);
                out_re[d0 + l3] = v2_sub(m2r, si2);
                out_im[d0 + l3] = v2_add(m2i, sr2);
                out_re[d0 + l4] = v2_sub(m1r, si1);
                out_im[d0 + l4] = v2_add(m1i, sr1);
                s0 += l;
                d0 += r_l;
            }
            tw1 += n_rem;
            tw2 += n_rem * 2;
            tw3 += n_rem * 3;
            tw4 += n_rem * 4;
            if (tw1 >= m) {
                tw1 -= m;
            }
            if (tw2 >= m) {
                tw2 -= m;
            }
            if (tw3 >= m) {
                tw3 -= m;
            }
            if (tw4 >= m) {
                tw4 -= m;
            }
        }
    } else if (r == 3) {
        constexpr double kS3   = 0.86602540378443864676;  // sin(2*pi/3)
        const Vec2       half  = v2_splat(0.5);
        const Vec2       s3v   = v2_splat(kS3);
        const int        step2 = step * 2;
        const int        l2    = l * 2;
        int              tw1   = 0;
        int              tw2   = 0;
        for (int j = 0; j < l; ++j) {
            const Vec2 w1r = v2_splat(tw_re[tw1]);
            const Vec2 w1i = v2_splat(tw_im[tw1]);
            const Vec2 w2r = v2_splat(tw_re[tw2]);
            const Vec2 w2i = v2_splat(tw_im[tw2]);
            int        s0  = j;
            int        d0  = j;
            for (int i = 0; i < n_rem; ++i) {
                const Vec2 z0r  = in_re[s0];
                const Vec2 z0i  = in_im[s0];
                const Vec2 b1r  = in_re[s0 + step];
                const Vec2 b1i  = in_im[s0 + step];
                const Vec2 b2r  = in_re[s0 + step2];
                const Vec2 b2i  = in_im[s0 + step2];
                const Vec2 z1r  = v2_fma(b1r, w1r, v2_neg(v2_mul(b1i, w1i)));
                const Vec2 z1i  = v2_fma(b1r, w1i, v2_mul(b1i, w1r));
                const Vec2 z2r  = v2_fma(b2r, w2r, v2_neg(v2_mul(b2i, w2i)));
                const Vec2 z2i  = v2_fma(b2r, w2i, v2_mul(b2i, w2r));
                const Vec2 t1r  = v2_add(z1r, z2r);
                const Vec2 t1i  = v2_add(z1i, z2i);
                const Vec2 mr   = v2_sub(z0r, v2_mul(half, t1r));
                const Vec2 mi   = v2_sub(z0i, v2_mul(half, t1i));
                const Vec2 sr   = v2_mul(s3v, v2_sub(z1r, z2r));
                const Vec2 si   = v2_mul(s3v, v2_sub(z1i, z2i));
                out_re[d0]      = v2_add(z0r, t1r);
                out_im[d0]      = v2_add(z0i, t1i);
                out_re[d0 + l]  = v2_add(mr, si);
                out_im[d0 + l]  = v2_sub(mi, sr);
                out_re[d0 + l2] = v2_sub(mr, si);
                out_im[d0 + l2] = v2_add(mi, sr);
                s0 += l;
                d0 += r_l;
            }
            tw1 += n_rem;
            tw2 += n_rem * 2;
            if (tw1 >= m) {
                tw1 -= m;
            }
            if (tw2 >= m) {
                tw2 -= m;
            }
        }
    } else {
        // Generic prime radix (only reached when n_fft has an odd prime
        // factor >= 7, e.g. m = 7 for n_fft = 14). Not a hot path.
        const int r_step = m / r;
        for (int j = 0; j < l; ++j) {
            for (int i = 0; i < n_rem; ++i) {
                const int s0 = i * l + j;
                const int d0 = i * r_l + j;
                for (int q = 0; q < r; ++q) {
                    Vec2 acc_r = zero;
                    Vec2 acc_i = zero;
                    for (int p = 0; p < r; ++p) {
                        const Vec2 xr   = in_re[s0 + p * step];
                        const Vec2 xi   = in_im[s0 + p * step];
                        const int  tw_i = (p * (j * n_rem + q * r_step)) % m;
                        const Vec2 wr   = v2_splat(tw_re[tw_i]);
                        const Vec2 wi   = v2_splat(tw_im[tw_i]);
                        acc_r           = v2_fma(xr, wr, v2_sub(acc_r, v2_mul(xi, wi)));
                        acc_i           = v2_fma(xr, wi, v2_fma(xi, wr, acc_i));
                    }
                    out_re[d0 + q * l] = acc_r;
                    out_im[d0 + q * l] = acc_i;
                }
            }
        }
    }
}

// Radix-4 decimation-in-time passes over bit-reversed input, plus the
// trailing radix-2 pass when log2(m) is odd.
inline void radix4_dit(const RfftPlan & plan, Vec2 * re, Vec2 * im, int s) {
    const int      m     = plan.m;
    const double * tw_re = plan.tw_re.data();
    const double * tw_im = plan.tw_im.data();
    while ((s << 2) <= m) {
        const int block = s << 2;
        const int step  = m / block;
        const int s2    = s << 1;
        const int s3    = s2 + s;
        const int step2 = step << 1;
        const int step3 = step2 + step;
        for (int bi = 0; bi < m; bi += block) {
            {
                // j == 0: twiddles are (1, 0).
                const Vec2 e0r = re[bi];
                const Vec2 e0i = im[bi];
                const Vec2 e2r = re[bi + s];
                const Vec2 e2i = im[bi + s];
                const Vec2 e1r = re[bi + s2];
                const Vec2 e1i = im[bi + s2];
                const Vec2 e3r = re[bi + s3];
                const Vec2 e3i = im[bi + s3];
                const Vec2 p0r = v2_add(e0r, e2r);
                const Vec2 p0i = v2_add(e0i, e2i);
                const Vec2 p1r = v2_sub(e0r, e2r);
                const Vec2 p1i = v2_sub(e0i, e2i);
                const Vec2 p2r = v2_add(e1r, e3r);
                const Vec2 p2i = v2_add(e1i, e3i);
                const Vec2 p3r = v2_sub(e1r, e3r);
                const Vec2 p3i = v2_sub(e1i, e3i);
                re[bi]         = v2_add(p0r, p2r);
                im[bi]         = v2_add(p0i, p2i);
                re[bi + s]     = v2_add(p1r, p3i);
                im[bi + s]     = v2_sub(p1i, p3r);
                re[bi + s2]    = v2_sub(p0r, p2r);
                im[bi + s2]    = v2_sub(p0i, p2i);
                re[bi + s3]    = v2_sub(p1r, p3i);
                im[bi + s3]    = v2_add(p1i, p3r);
            }
            int t1 = step;
            int t2 = step2;
            int t3 = step3;
            for (int j = 1; j < s; ++j) {
                const int  i0  = bi + j;
                const int  i1  = i0 + s;
                const int  i2  = i0 + s2;
                const int  i3  = i0 + s3;
                const Vec2 t0r = re[i0];
                const Vec2 t0i = im[i0];
                const Vec2 w2r = v2_splat(tw_re[t2]);
                const Vec2 w2i = v2_splat(tw_im[t2]);
                const Vec2 c_r = re[i1];
                const Vec2 c_i = im[i1];
                const Vec2 t2r = v2_fma(c_r, w2r, v2_neg(v2_mul(c_i, w2i)));
                const Vec2 t2i = v2_fma(c_r, w2i, v2_mul(c_i, w2r));
                const Vec2 w1r = v2_splat(tw_re[t1]);
                const Vec2 w1i = v2_splat(tw_im[t1]);
                const Vec2 b_r = re[i2];
                const Vec2 b_i = im[i2];
                const Vec2 t1r = v2_fma(b_r, w1r, v2_neg(v2_mul(b_i, w1i)));
                const Vec2 t1i = v2_fma(b_r, w1i, v2_mul(b_i, w1r));
                const Vec2 w3r = v2_splat(tw_re[t3]);
                const Vec2 w3i = v2_splat(tw_im[t3]);
                const Vec2 d_r = re[i3];
                const Vec2 d_i = im[i3];
                const Vec2 t3r = v2_fma(d_r, w3r, v2_neg(v2_mul(d_i, w3i)));
                const Vec2 t3i = v2_fma(d_r, w3i, v2_mul(d_i, w3r));

                const Vec2 p0r = v2_add(t0r, t2r);
                const Vec2 p0i = v2_add(t0i, t2i);
                const Vec2 p1r = v2_sub(t0r, t2r);
                const Vec2 p1i = v2_sub(t0i, t2i);
                const Vec2 p2r = v2_add(t1r, t3r);
                const Vec2 p2i = v2_add(t1i, t3i);
                const Vec2 p3r = v2_sub(t1r, t3r);
                const Vec2 p3i = v2_sub(t1i, t3i);
                re[i0]         = v2_add(p0r, p2r);
                im[i0]         = v2_add(p0i, p2i);
                re[i1]         = v2_add(p1r, p3i);
                im[i1]         = v2_sub(p1i, p3r);
                re[i2]         = v2_sub(p0r, p2r);
                im[i2]         = v2_sub(p0i, p2i);
                re[i3]         = v2_sub(p1r, p3i);
                im[i3]         = v2_add(p1i, p3r);
                t1 += step;
                t2 += step2;
                t3 += step3;
            }
        }
        s = block;
    }
    if (s < m) {
        const int half = s;
        {
            const Vec2 ur0 = re[0];
            const Vec2 ui0 = im[0];
            const Vec2 vr0 = re[half];
            const Vec2 vi0 = im[half];
            re[0]          = v2_add(ur0, vr0);
            im[0]          = v2_add(ui0, vi0);
            re[half]       = v2_sub(ur0, vr0);
            im[half]       = v2_sub(ui0, vi0);
        }
        for (int j = 1; j < half; ++j) {
            const Vec2 wr   = v2_splat(tw_re[j]);
            const Vec2 wi   = v2_splat(tw_im[j]);
            const Vec2 br   = re[j + half];
            const Vec2 bi_v = im[j + half];
            const Vec2 vr   = v2_fma(br, wr, v2_neg(v2_mul(bi_v, wi)));
            const Vec2 vi   = v2_fma(br, wi, v2_mul(bi_v, wr));
            const Vec2 ur   = re[j];
            const Vec2 ui   = im[j];
            re[j]           = v2_add(ur, vr);
            im[j]           = v2_add(ui, vi);
            re[j + half]    = v2_sub(ur, vr);
            im[j + half]    = v2_sub(ui, vi);
        }
    }
}

// Hermitian unpack: m complex bins -> m + 1 real power bins.
inline void unpack_power(const RfftPlan & plan, const Vec2 * re, const Vec2 * im, Vec2 * power) {
    const int      m      = plan.m;
    const double * rtw_re = plan.rtw_re.data();
    const double * rtw_im = plan.rtw_im.data();
    const Vec2     half   = v2_splat(0.5);

    const Vec2 dc = v2_add(re[0], im[0]);
    const Vec2 ny = v2_sub(re[0], im[0]);
    power[0]      = v2_mul(dc, dc);
    power[m]      = v2_mul(ny, ny);

    const int q = m / 2;
    for (int k = 1; k <= q; ++k) {
        const int  mk  = m - k;
        const Vec2 zkr = re[k];
        const Vec2 zki = im[k];
        const Vec2 zmr = re[mk];
        const Vec2 zmi = im[mk];
        const Vec2 er  = v2_mul(half, v2_add(zkr, zmr));
        const Vec2 ei  = v2_mul(half, v2_sub(zki, zmi));
        const Vec2 orv = v2_mul(half, v2_add(zki, zmi));
        const Vec2 oiv = v2_mul(half, v2_sub(zmr, zkr));
        const Vec2 wr  = v2_splat(rtw_re[k]);
        const Vec2 wi  = v2_splat(rtw_im[k]);
        const Vec2 tr  = v2_fma(wr, orv, v2_neg(v2_mul(wi, oiv)));
        const Vec2 ti  = v2_fma(wr, oiv, v2_mul(wi, orv));
        const Vec2 xkr = v2_add(er, tr);
        const Vec2 xki = v2_add(ei, ti);
        power[k]       = v2_fma(xkr, xkr, v2_mul(xki, xki));
        if (mk != k) {
            const Vec2 xmr = v2_sub(er, tr);
            const Vec2 xmi = v2_sub(ti, ei);
            power[mk]      = v2_fma(xmr, xmr, v2_mul(xmi, xmi));
        }
    }
}

// Windowed, bit-reversed load + first radix-4 butterfly for the pow2 kernel
// (the m points are already in the quarter-slot order the stages expect, so
// the caller's first pass starts at s = 4).
inline void load_pow2_windowed(const RfftPlan & plan,
                               const double *   pcm_padded,
                               int              base0,
                               int              base1,
                               const double *   win,
                               Vec2 *           re,
                               Vec2 *           im) {
    const int      m      = plan.m;
    const int *    bitrev = plan.bitrev.data();
    const double * p0     = pcm_padded + base0;
    const double * p1     = pcm_padded + base1;

    if (m < 4) {
        for (int i = 0; i < m; ++i) {
            const int q = bitrev[i] << 1;
            re[i]       = v2_mul(v2_load2(p0 + q, p1 + q), v2_splat(win[q]));
            im[i]       = v2_mul(v2_load2(p0 + q + 1, p1 + q + 1), v2_splat(win[q + 1]));
        }
        return;
    }
    for (int bi = 0; bi < m; bi += 4) {
        const int q0 = bitrev[bi] << 1;
        const int q2 = bitrev[bi + 1] << 1;
        const int q1 = bitrev[bi + 2] << 1;
        const int q3 = bitrev[bi + 3] << 1;

        const Vec2 a0r = v2_mul(v2_load2(p0 + q0, p1 + q0), v2_splat(win[q0]));
        const Vec2 a0i = v2_mul(v2_load2(p0 + q0 + 1, p1 + q0 + 1), v2_splat(win[q0 + 1]));
        const Vec2 a2r = v2_mul(v2_load2(p0 + q2, p1 + q2), v2_splat(win[q2]));
        const Vec2 a2i = v2_mul(v2_load2(p0 + q2 + 1, p1 + q2 + 1), v2_splat(win[q2 + 1]));
        const Vec2 a1r = v2_mul(v2_load2(p0 + q1, p1 + q1), v2_splat(win[q1]));
        const Vec2 a1i = v2_mul(v2_load2(p0 + q1 + 1, p1 + q1 + 1), v2_splat(win[q1 + 1]));
        const Vec2 a3r = v2_mul(v2_load2(p0 + q3, p1 + q3), v2_splat(win[q3]));
        const Vec2 a3i = v2_mul(v2_load2(p0 + q3 + 1, p1 + q3 + 1), v2_splat(win[q3 + 1]));

        const Vec2 r0 = v2_add(a0r, a2r);
        const Vec2 i0 = v2_add(a0i, a2i);
        const Vec2 r1 = v2_sub(a0r, a2r);
        const Vec2 i1 = v2_sub(a0i, a2i);
        const Vec2 r2 = v2_add(a1r, a3r);
        const Vec2 i2 = v2_add(a1i, a3i);
        const Vec2 r3 = v2_sub(a1r, a3r);
        const Vec2 i3 = v2_sub(a1i, a3i);

        re[bi]     = v2_add(r0, r2);
        im[bi]     = v2_add(i0, i2);
        re[bi + 1] = v2_add(r1, i3);
        im[bi + 1] = v2_sub(i1, r3);
        re[bi + 2] = v2_sub(r0, r2);
        im[bi + 2] = v2_sub(i0, i2);
        re[bi + 3] = v2_sub(r1, i3);
        im[bi + 3] = v2_add(i1, r3);
    }
}

// Runs the plan over the frame pair at pcm_padded[base0 ..] / [base1 ..],
// applying win[] (n_fft long, zero outside the active span) while loading,
// and leaves n_freq power bins in ws.power (lane 0 = frame A, lane 1 =
// frame B). Pass base1 == base0 for an unpaired trailing frame; lane 1 is
// then ignored.
inline void rfft_pair_power_windowed(const RfftPlan & plan,
                                     RfftWorkspace &  ws,
                                     const double *   pcm_padded,
                                     int              base0,
                                     int              base1,
                                     const double *   win) {
    const int m  = plan.m;
    Vec2 *    re = ws.re.data();
    Vec2 *    im = ws.im.data();

    if (plan.pow2) {
        load_pow2_windowed(plan, pcm_padded, base0, base1, win, re, im);
        radix4_dit(plan, re, im, 4);
        unpack_power(plan, re, im, ws.power.data());
        return;
    }

    const double * p0 = pcm_padded + base0;
    const double * p1 = pcm_padded + base1;
    for (int k = 0; k < m; ++k) {
        const int q = k << 1;
        re[k]       = v2_mul(v2_load2(p0 + q, p1 + q), v2_splat(win[q]));
        im[k]       = v2_mul(v2_load2(p0 + q + 1, p1 + q + 1), v2_splat(win[q + 1]));
    }
    Vec2 * cur_re = re;
    Vec2 * cur_im = im;
    Vec2 * dst_re = ws.tre.data();
    Vec2 * dst_im = ws.tim.data();
    int    l      = 1;
    for (size_t fi = 0; fi < plan.factors.size(); ++fi) {
        const int r = plan.factors[fi];
        stockham_stage(m, r, l, cur_re, cur_im, plan.tw_re.data(), plan.tw_im.data(), dst_re, dst_im);
        l *= r;
        Vec2 * tmp = cur_re;
        cur_re     = dst_re;
        dst_re     = tmp;
        tmp        = cur_im;
        cur_im     = dst_im;
        dst_im     = tmp;
    }
    unpack_power(plan, cur_re, cur_im, ws.power.data());
}

// Pre-emphasizes and pads the tile-local span [g_start, g_start + need) of the
// padded PCM into `local` (double). This is the per-tile L1 stage: each worker
// builds only the samples its own frames read, so there is no serial
// pre-emphasis pass over the whole utterance.
inline void fill_tile_padded(const float * pcm,
                             size_t        n,
                             double        alpha,
                             int           pad,
                             bool          use_reflect,
                             bool          no_pad,
                             int           g_start,
                             int           need,
                             double *      local) {
    const bool has_alpha = (alpha != 0.0);
    if (!no_pad && g_start >= pad + 1 &&
        static_cast<size_t>(g_start) + static_cast<size_t>(need) <= static_cast<size_t>(pad) + n) {
        // Interior fast path: no reflection, no bounds checks.
        const size_t p0   = static_cast<size_t>(g_start - pad);
        double       prev = has_alpha ? static_cast<double>(pcm[p0 - 1]) : 0.0;
        for (int i = 0; i < need; ++i) {
            const double cur = static_cast<double>(pcm[p0 + static_cast<size_t>(i)]);
            local[i]         = has_alpha ? cur - alpha * prev : cur;
            prev             = cur;
        }
        return;
    }
    if (no_pad) {
        for (int i = 0; i < need; ++i) {
            const size_t gi = static_cast<size_t>(g_start) + static_cast<size_t>(i);
            if (gi < n) {
                const double cur = static_cast<double>(pcm[gi]);
                local[i]         = (has_alpha && gi > 0) ? cur - alpha * static_cast<double>(pcm[gi - 1]) : cur;
            } else {
                local[i] = 0.0;
            }
        }
        return;
    }
    for (int i = 0; i < need; ++i) {
        const long long gi = static_cast<long long>(g_start) + i;
        long long       src;
        if (gi < pad) {
            if (!use_reflect) {
                local[i] = 0.0;
                continue;
            }
            src = static_cast<long long>(pad) - gi;
        } else if (gi < static_cast<long long>(pad) + static_cast<long long>(n)) {
            src = gi - pad;
        } else {
            if (!use_reflect) {
                local[i] = 0.0;
                continue;
            }
            src = static_cast<long long>(n) - 2 - (gi - static_cast<long long>(pad) - static_cast<long long>(n));
        }
        const double cur = static_cast<double>(pcm[src]);
        local[i]         = (has_alpha && src > 0) ? cur - alpha * static_cast<double>(pcm[src - 1]) : cur;
    }
}

}  // namespace detail
}  // namespace transcribe
