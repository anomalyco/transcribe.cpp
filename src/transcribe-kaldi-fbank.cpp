// transcribe-kaldi-fbank.cpp - kaldi HTK fbank + LFR (+ optional CMVN).
//
// Pure host code (no ggml). See transcribe-kaldi-fbank.h for the
// high-level contract.
//
// The STFT runs through the shared half-size radix-4 RFFT
// (transcribe-rfft.h): two frames per pass, in double, with the per-frame
// DC removal / pre-emphasis / Hamming window fused into the packed frame
// pair, and the sparse HTK filterbank dot fused into the log. Frames are cut
// into L1-resident tiles handed out through a lock-free atomic cursor, so a
// caller running a batch through parallel_for_all keeps n_threads = 1 and
// pays nothing, while a single-utterance caller can hand the frontend its
// whole thread budget.
//
// Per-frame values depend on nothing but that frame, so the mel output is
// bit-identical at any thread count and any tile split.

#include "transcribe-kaldi-fbank.h"

#include "transcribe-batch-util.h"
#include "transcribe-rfft.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif

namespace transcribe {

namespace {

constexpr double kPreemphasis = 0.97;  // kaldi default
constexpr double kMelLowFreq  = 20.0;  // kaldi default
constexpr double kMelHighFreq = 0.0;   // 0 -> use sample_rate / 2

// kaldi's hard-coded mel-energy floor when energy_floor == 0: FLT_EPSILON
// (2^-23). log of that floor is ~ -15.94.
constexpr double kMelEpsilon = 1.1920928955078125e-07;

int next_pow2(int n) {
    int p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

// HTK mel formula. The constant 1127.x = 1000 / log10(1 + 1000/700) up
// to ~ulp; using 1127.0 here matches kaldi's `mel-computations.h`.
double hz_to_mel(double f) {
    return 1127.0 * std::log(1.0 + f / 700.0);
}

double mel_to_hz(double m) {
    return 700.0 * (std::exp(m / 1127.0) - 1.0);
}

// HTK mel filterbank: [n_mels, n_freq] row-major f32, n_freq =
// padded_n_fft/2 + 1. Triangular bins peak at 1.0 with no area
// normalization (HTK semantics; differs from slaney).
std::vector<float> build_htk_mel_filterbank(int    sample_rate,
                                            int    padded_n_fft,
                                            int    n_mels,
                                            double low_freq,
                                            double high_freq) {
    const int n_freq = padded_n_fft / 2 + 1;
    if (high_freq <= 0.0) {
        high_freq = static_cast<double>(sample_rate) * 0.5;
    }
    const double mel_low  = hz_to_mel(low_freq);
    const double mel_high = hz_to_mel(high_freq);
    const double mel_step = (mel_high - mel_low) / (n_mels + 1);

    // kaldi-style fft_bin_width = sample_rate / padded_n_fft.
    const double fft_bin_width = static_cast<double>(sample_rate) / static_cast<double>(padded_n_fft);

    std::vector<float> fb(static_cast<size_t>(n_mels) * n_freq, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        const double left_mel   = mel_low + m * mel_step;
        const double center_mel = mel_low + (m + 1) * mel_step;
        const double right_mel  = mel_low + (m + 2) * mel_step;
        const double left_hz    = mel_to_hz(left_mel);
        const double center_hz  = mel_to_hz(center_mel);
        const double right_hz   = mel_to_hz(right_mel);

        for (int b = 0; b < n_freq; ++b) {
            const double bin_hz = b * fft_bin_width;
            double       w      = 0.0;
            if (bin_hz > left_hz && bin_hz < right_hz) {
                if (bin_hz <= center_hz) {
                    w = (bin_hz - left_hz) / (center_hz - left_hz);
                } else {
                    w = (right_hz - bin_hz) / (right_hz - center_hz);
                }
            }
            if (w < 0.0) {
                w = 0.0;
            }
            fb[static_cast<size_t>(m) * n_freq + b] = static_cast<float>(w);
        }
    }
    return fb;
}

// Symmetric kaldi hamming window: 0.54 - 0.46·cos(2πn/(N-1)).
std::vector<double> build_hamming_window(int N) {
    std::vector<double> w(static_cast<size_t>(N));
    if (N <= 1) {
        for (auto & v : w) {
            v = 1.0;
        }
        return w;
    }
    const double a = 2.0 * M_PI / (N - 1);
    for (int i = 0; i < N; ++i) {
        w[static_cast<size_t>(i)] = 0.54 - 0.46 * std::cos(a * i);
    }
    return w;
}

}  // namespace

KaldiFbankFrontend::KaldiFbankFrontend(KaldiFbankParams params) :
    params_(std::move(params)),
    padded_n_fft_(next_pow2(params_.win_length)) {
    const int          n_freq = padded_n_fft_ / 2 + 1;
    const int          n_mels = params_.n_mels;
    std::vector<float> fb =
        build_htk_mel_filterbank(params_.sample_rate, padded_n_fft_, n_mels, kMelLowFreq, kMelHighFreq);

    // Sparse banded copy: contiguous weights per row + the exact non-zero
    // span. HTK triangles are narrow (2-4 bins at the bottom of the bank),
    // so the fused dot touches a small fraction of the n_freq bins.
    fb_lo_.assign(static_cast<size_t>(n_mels), 0);
    fb_hi_.assign(static_cast<size_t>(n_mels), 0);
    fb_off_.assign(static_cast<size_t>(n_mels), 0);
    fb_w_.clear();
    for (int m = 0; m < n_mels; ++m) {
        const float * row = fb.data() + static_cast<size_t>(m) * n_freq;
        int           lo  = n_freq;
        int           hi  = 0;
        for (int k = 0; k < n_freq; ++k) {
            if (row[k] != 0.0f) {
                lo = std::min(lo, k);
                hi = k + 1;
            }
        }
        if (lo < hi) {
            fb_lo_[static_cast<size_t>(m)]  = lo;
            fb_hi_[static_cast<size_t>(m)]  = hi;
            fb_off_[static_cast<size_t>(m)] = static_cast<int>(fb_w_.size());
            for (int k = lo; k < hi; ++k) {
                fb_w_.push_back(static_cast<double>(row[k]));
            }
        } else {
            fb_off_[static_cast<size_t>(m)] = static_cast<int>(fb_w_.size());
        }
    }

    // kaldi multiplies the window into the frame in float, and the fbank
    // values the models trained on carry that product rounding (at the
    // x32768 sample scale it is ~1e-4 of a quiet FFT bin). So the window
    // stays a float multiply inside the frame prep, and the STFT loader gets
    // an all-ones window: x * 1.0 is exact.
    const std::vector<double> hamming = build_hamming_window(params_.win_length);
    window_f32_.resize(hamming.size());
    for (size_t i = 0; i < hamming.size(); ++i) {
        window_f32_[i] = static_cast<float>(hamming[i]);
    }
    ones_.assign(static_cast<size_t>(padded_n_fft_), 1.0);
    detail::rfft_plan_init(plan_, padded_n_fft_);
}

int KaldiFbankFrontend::compute(const float *        pcm,
                                size_t               n_samples,
                                std::vector<float> & out_features,
                                int                  n_threads) const {
    const int win_length = params_.win_length;
    const int hop_length = params_.hop_length;
    const int n_mels     = params_.n_mels;
    const int lfr_m      = params_.lfr_m;
    const int lfr_n      = params_.lfr_n;
    const int d_input    = params_.d_input;

    if (win_length <= 0 || hop_length <= 0 || n_mels <= 0 || d_input <= 0) {
        out_features.clear();
        return 0;
    }
    if (pcm == nullptr || n_samples < static_cast<size_t>(win_length)) {
        out_features.clear();
        return 0;
    }

    // Snip-edges framing: T_frames = 1 + floor((N - win_length) / hop).
    const int T_frames =
        1 + static_cast<int>((n_samples - static_cast<size_t>(win_length)) / static_cast<size_t>(hop_length));
    if (T_frames <= 0) {
        out_features.clear();
        return 0;
    }

    const int   n_fft   = padded_n_fft_;
    const float upscale = params_.upscale_samples ? 32768.0f : 1.0f;
    const int   win     = win_length;

    // Mel features [T_frames, n_mels] row-major.
    std::vector<float> mel(static_cast<size_t>(T_frames) * n_mels, 0.0f);

    int threads = n_threads <= 0 ? default_n_threads() : n_threads;
    threads     = std::max(1, threads);
    int n_tiles = std::min(threads * 4, std::max(1, T_frames / 16));
    n_tiles     = std::min(n_tiles, T_frames);
    n_tiles     = std::min(n_tiles, 72);
    if (n_tiles < 1) {
        n_tiles = 1;
    }
    const int        n_workers = std::min(threads, n_tiles);
    std::atomic<int> cursor{ 0 };

    auto worker = [&](int /*tid*/) {
        detail::RfftWorkspace ws;
        ws.reset(plan_);
        std::vector<float>  frame_f(static_cast<size_t>(win));
        // Frame A at [0, n_fft), frame B at [n_fft, 2*n_fft); the zero tail
        // past win_length is written once here and never touched again.
        std::vector<double> fbuf(static_cast<size_t>(2 * n_fft), 0.0);

        // Builds one DC-removed, pre-emphasized frame into lane `lane` of
        // the pair buffer (the Hamming window is applied by the STFT loader).
        // The per-sample arithmetic stays in float, in the same order kaldi /
        // torchaudio use it (frame scale, float-rounded mean, backward
        // pre-emphasis): the fbank values the models were trained on carry
        // that rounding, and doing the frame prep in double instead moves the
        // log-fbank output by ~3e-4.
        auto prepare_frame = [&](int frame, int lane) {
            const size_t base = static_cast<size_t>(frame) * static_cast<size_t>(hop_length);
            double *     dst  = fbuf.data() + static_cast<size_t>(lane) * n_fft;
            double       sum  = 0.0;
            for (int i = 0; i < win; ++i) {
                frame_f[static_cast<size_t>(i)] = pcm[base + static_cast<size_t>(i)] * upscale;
                sum += static_cast<double>(frame_f[static_cast<size_t>(i)]);
            }
            const float mean = static_cast<float>(sum / win);
            for (int i = 0; i < win; ++i) {
                frame_f[static_cast<size_t>(i)] -= mean;
            }
            for (int i = win - 1; i >= 1; --i) {
                frame_f[static_cast<size_t>(i)] -=
                    static_cast<float>(kPreemphasis) * frame_f[static_cast<size_t>(i - 1)];
            }
            frame_f[0] *= static_cast<float>(1.0 - kPreemphasis);
            for (int i = 0; i < win; ++i) {
                dst[i] = static_cast<double>(frame_f[static_cast<size_t>(i)] * window_f32_[static_cast<size_t>(i)]);
            }
        };

        for (;;) {
            const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
            if (tile >= n_tiles) {
                break;
            }
            const int t0 = static_cast<int>(static_cast<long long>(tile) * T_frames / n_tiles);
            const int t1 = static_cast<int>(static_cast<long long>(tile + 1) * T_frames / n_tiles);
            if (t1 <= t0) {
                continue;
            }
            int lt = t0;
            while (lt < t1) {
                const bool has_second = (lt + 1) < t1;
                prepare_frame(lt, 0);
                prepare_frame(has_second ? lt + 1 : lt, 1);
                detail::rfft_pair_power_windowed(plan_, ws, fbuf.data(), 0, has_second ? n_fft : 0, ones_.data());
                const detail::Vec2 * power = ws.power.data();

                for (int m = 0; m < n_mels; ++m) {
                    const int      lo  = fb_lo_[static_cast<size_t>(m)];
                    const int      hi  = fb_hi_[static_cast<size_t>(m)];
                    const double * w   = fb_w_.data() + fb_off_[static_cast<size_t>(m)];
                    detail::Vec2   acc = detail::v2_splat(0.0);
                    for (int b = lo, wi = 0; b < hi; ++b, ++wi) {
                        acc = detail::v2_fma(detail::v2_splat(w[wi]), power[b], acc);
                    }
                    double sums[2];
                    detail::v2_store(sums, acc);
                    const double s0 = sums[0] < kMelEpsilon ? kMelEpsilon : sums[0];
                    mel[static_cast<size_t>(lt) * n_mels + static_cast<size_t>(m)] = static_cast<float>(std::log(s0));
                    if (has_second) {
                        const double s1 = sums[1] < kMelEpsilon ? kMelEpsilon : sums[1];
                        mel[static_cast<size_t>(lt + 1) * n_mels + static_cast<size_t>(m)] =
                            static_cast<float>(std::log(s1));
                    }
                }
                lt += 2;
            }
        }
    };
    run_on_threads(n_workers, worker);

    // Step 9: LFR stacking. Mirrors funasr.frontends.wav_frontend.apply_lfr.
    // Left-pad mel by (lfr_m - 1) / 2 copies of mel frame 0 BEFORE
    // striding (so the first LFR row sees a centered context around
    // mel frame 0). Row i then covers padded[i·lfr_n : i·lfr_n + lfr_m];
    // when a row reads past the last real mel frame, the source index
    // is clamped to T_frames - 1 (right-edge replication).
    //
    // T_lfr = ceil(T_frames / lfr_n) — based on the ORIGINAL mel frame
    // count, NOT the left-padded count. This matches apply_lfr.
    const int left_pad = (lfr_m - 1) / 2;
    const int T_lfr    = (T_frames + lfr_n - 1) / lfr_n;
    out_features.assign(static_cast<size_t>(T_lfr) * d_input, 0.0f);
    for (int t_lfr = 0; t_lfr < T_lfr; ++t_lfr) {
        float * out_row = out_features.data() + static_cast<size_t>(t_lfr) * d_input;
        for (int k = 0; k < lfr_m; ++k) {
            const int padded_idx = t_lfr * lfr_n + k;
            // Map padded index back to real mel frame.
            int       src;
            if (padded_idx < left_pad) {
                src = 0;
            } else {
                src = padded_idx - left_pad;
                if (src >= T_frames) {
                    src = T_frames - 1;
                }
            }
            const float * src_row = mel.data() + static_cast<size_t>(src) * n_mels;
            std::memcpy(out_row + static_cast<size_t>(k) * n_mels, src_row, sizeof(float) * n_mels);
        }
        // Step 10: optional per-feature CMVN: (x + shift) * scale.
        if (params_.apply_cmvn) {
            const float * shift = params_.cmvn_shift.data();
            const float * scale = params_.cmvn_scale.data();
            for (int j = 0; j < d_input; ++j) {
                out_row[j] = (out_row[j] + shift[j]) * scale[j];
            }
        }
    }

    return T_lfr;
}

}  // namespace transcribe
