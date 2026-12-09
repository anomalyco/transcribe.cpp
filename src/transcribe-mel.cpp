// transcribe-mel.cpp - native C++ log-mel feature extractor.
//
// Matches NeMo's AudioToMelSpectrogramPreprocessor
// (FilterbankFeatures.forward in features.py) as exported in the
// Parakeet 0.6B nemo128.onnx preprocessor. Constants / ordering:
//
//   * Pre-emphasis alpha: MelConfig::pre_emphasis (0.97; 0.0 disables).
//   * Reflect padding by n_fft/2 on each side. The NeMo source says
//     pad_mode="constant" but the ONNX export (and the released
//     checkpoint) use reflect; trust the ONNX.
//   * STFT in fp64 for every n_fft (see transcribe-rfft.h: half-size
//     real-to-complex FFT, radix-4 DIT for powers of two, Stockham
//     mixed-radix [4, 2, 5, 5] for 400, two frames per pass).
//   * Window: symmetric Hann length win_length zero-padded to n_fft
//     (NeMo passes periodic=False, features.py:316).
//   * Power spectrum: re^2 + im^2 (mag_power=2.0 folded into squaring).
//   * Mel filterbank: Slaney-normalized librosa formula, ~3e-7 vs ONNX,
//     stored as a sparse banded CSR (only the ~504 non-zero weights of
//     the n_fft=512 / 128-bin bank are ever touched).
//   * Log epsilon: 2^-24 (NeMo log_zero_guard_value, features.py:256).
//   * Per-feature normalize: UNBIASED variance, divides by (n-1)
//     (NeMo normalize_batch, features.py:79); biased drifts ~1/n.
//   * Normalize epsilon: 1e-5 (NeMo CONSTANT).
//   * Dither: never applied (NeMo gates it on self.training).
//
// Threading: frames are cut into L1-resident tiles and handed out through a
// lock-free atomic cursor, so fast cores steal more tiles than slow ones and
// no thread waits on a fixed stride of the frame range. Each tile builds only
// the pre-emphasized, padded PCM its own frames read (no serial pass over the
// utterance), runs the 2-frame lockstep FFT, and fuses the sparse mel dot and
// the log into the frame's output slot. Nothing is summed across frames, so
// the output is bit-identical at any thread count.
//
// Output: [num_mels, n_frames] row-major float32; backend-free.

#include "transcribe-mel.h"

#include "transcribe-batch-util.h"
#include "transcribe-rfft.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif

namespace transcribe {

namespace {

// Hardcoded NeMo numerical constants. See file-level comment.
constexpr float kLogEps  = 5.9604644775390625e-08f;  // 2^-24
constexpr float kNormEps = 1.0e-05f;                 // NeMo CONSTANT

// ---------- Slaney mel scale (matches librosa.filters.mel) ----------

constexpr double kSlaneyFsp      = 200.0 / 3.0;
constexpr double kSlaneyMinLogHz = 1000.0;

// kSlaneyLogStep = log(6.4) / 27.0; not constexpr because std::log
// isn't constexpr in C++17. Computed inline below.

inline double slaney_hz_to_mel(double hz) {
    const double min_log_mel = kSlaneyMinLogHz / kSlaneyFsp;
    const double logstep     = std::log(6.4) / 27.0;
    if (hz < kSlaneyMinLogHz) {
        return hz / kSlaneyFsp;
    }
    return min_log_mel + std::log(hz / kSlaneyMinLogHz) / logstep;
}

inline double slaney_mel_to_hz(double mel) {
    const double min_log_mel = kSlaneyMinLogHz / kSlaneyFsp;
    const double logstep     = std::log(6.4) / 27.0;
    if (mel < min_log_mel) {
        return mel * kSlaneyFsp;
    }
    return kSlaneyMinLogHz * std::exp(logstep * (mel - min_log_mel));
}

// Build the librosa Slaney-normalized mel filterbank.
// Output: [num_mels * n_freq] row-major float32.
// Matches librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax,
//                              norm='slaney') to within ~3e-7 in
// fp32 (verified against the ONNX-baked filterbank in
// nemo128.onnx).
void build_mel_filterbank_slaney(int sr, int n_fft, int n_mels, double fmin, double fmax, std::vector<float> & out) {
    const int n_freq = n_fft / 2 + 1;
    out.assign(static_cast<size_t>(n_mels) * n_freq, 0.0f);

    // FFT bin frequencies in Hz: linspace(0, sr/2, n_freq) = k * sr / n_fft
    // (librosa uses np.linspace which gives identical values for this case).
    std::vector<double> fft_freqs(n_freq);
    for (int k = 0; k < n_freq; ++k) {
        fft_freqs[k] = static_cast<double>(sr) * k / static_cast<double>(n_fft);
    }

    // Mel boundary frequencies: n_mels + 2 points spaced uniformly in mel
    // scale. The first and last bound the entire bank; the middle n_mels
    // are the centers of the triangular filters.
    const double        mel_min = slaney_hz_to_mel(fmin);
    const double        mel_max = slaney_hz_to_mel(fmax);
    std::vector<double> hz_freqs(n_mels + 2);
    for (int m = 0; m < n_mels + 2; ++m) {
        const double mel = mel_min + (mel_max - mel_min) * m / static_cast<double>(n_mels + 1);
        hz_freqs[m]      = slaney_mel_to_hz(mel);
    }

    // Triangular filters with Slaney area normalization.
    // For mel bin m: rises linearly from hz_freqs[m] to hz_freqs[m+1],
    // then falls linearly to hz_freqs[m+2]. The Slaney enorm scales
    // by 2 / (right - left) so each filter has unit area.
    std::vector<double> fdiff(n_mels + 1);
    for (int m = 0; m < n_mels + 1; ++m) {
        fdiff[m] = hz_freqs[m + 1] - hz_freqs[m];
    }

    for (int m = 0; m < n_mels; ++m) {
        const double enorm = 2.0 / (hz_freqs[m + 2] - hz_freqs[m]);
        for (int k = 0; k < n_freq; ++k) {
            const double lower                       = (fft_freqs[k] - hz_freqs[m]) / fdiff[m];
            const double upper                       = (hz_freqs[m + 2] - fft_freqs[k]) / fdiff[m + 1];
            const double w                           = std::max(0.0, std::min(lower, upper));
            out[static_cast<size_t>(m) * n_freq + k] = static_cast<float>(w * enorm);
        }
    }
}

// Build a Hann window of length win_length, zero-padded to n_fft on
// both sides. `periodic` selects between torch.hann_window(N, periodic=
// False) (symmetric, default — cos(2πk/(N-1))) and periodic=True
// (Whisper — cos(2πk/N)).
void build_hann_window_symmetric_padded(int win_length, int n_fft, bool periodic, std::vector<double> & out) {
    out.assign(n_fft, 0.0);
    const int    pad_each = (n_fft - win_length) / 2;
    const double denom    = periodic ? static_cast<double>(win_length) : static_cast<double>(win_length - 1);
    for (int k = 0; k < win_length; ++k) {
        out[pad_each + k] = 0.5 - 0.5 * std::cos(2.0 * M_PI * k / denom);
    }
}

// Periodic Hamming of length win_length, zero-padded to n_fft on both
// sides: torch.hamming_window(N) with the default periodic=True,
// 0.54 - 0.46*cos(2πk/N). SpeechBrain (ecapa_tdnn).
void build_hamming_window_periodic_padded(int win_length, int n_fft, std::vector<double> & out) {
    out.assign(n_fft, 0.0);
    const int pad_each = (n_fft - win_length) / 2;
    for (int k = 0; k < win_length; ++k) {
        out[pad_each + k] = 0.54 - 0.46 * std::cos(2.0 * M_PI * k / static_cast<double>(win_length));
    }
}

}  // namespace

// ---------- MelFrontend ----------

MelFrontend::MelFrontend(const MelConfig & cfg) : cfg_(cfg) {
    n_freq_ = cfg.n_fft / 2 + 1;

    // Use checkpoint-provided window if available, else compute.
    if (!cfg.window.empty()) {
        // Convert f32 checkpoint window to f64 and zero-pad to n_fft.
        // pad_mode="none" left-aligns the window inside the n_fft buffer
        // (PyTorch center=False semantics: window applies to pcm[start..
        // start+win_length), remaining slots zero); the centered/symmetric
        // modes pad equally on both sides (NeMo/whisper default).
        window_.resize(cfg.n_fft, 0.0);
        const int total_pad = cfg.n_fft - cfg.win_length;
        const int left_pad  = (cfg.pad_mode == "none") ? 0 : (total_pad / 2);
        for (int i = 0; i < cfg.win_length && i < static_cast<int>(cfg.window.size()); ++i) {
            window_[left_pad + i] = static_cast<double>(cfg.window[i]);
        }
    } else if (cfg.window_type == "hamming_periodic") {
        build_hamming_window_periodic_padded(cfg.win_length, cfg.n_fft, window_);
    } else {
        const bool periodic = (cfg.window_type == "hann_periodic");
        build_hann_window_symmetric_padded(cfg.win_length, cfg.n_fft, periodic, window_);
    }

    // Use checkpoint-provided mel filterbank if available, else compute.
    if (!cfg.filterbank.empty()) {
        mel_fb_ = cfg.filterbank;
    } else {
        build_mel_filterbank_slaney(cfg.sample_rate, cfg.n_fft, cfg.num_mels, static_cast<double>(cfg.f_min),
                                    static_cast<double>(cfg.f_max), mel_fb_);
    }

    // Sparse banded filterbank: per mel row, the exact [lo, hi) span of
    // non-zero weights and a contiguous copy of those weights. The fused
    // per-frame dot walks only that band, so a 128-bin n_fft=512 bank costs
    // ~504 multiply-adds per frame instead of 32,896.
    const int n_rows = n_freq_ > 0 ? static_cast<int>(mel_fb_.size() / static_cast<size_t>(n_freq_)) : 0;
    fb_lo_.assign(static_cast<size_t>(n_rows), 0);
    fb_hi_.assign(static_cast<size_t>(n_rows), 0);
    fb_off_.assign(static_cast<size_t>(n_rows), 0);
    fb_w_.clear();
    for (int m = 0; m < n_rows; ++m) {
        const float * row = mel_fb_.data() + static_cast<size_t>(m) * n_freq_;
        int           lo  = n_freq_;
        int           hi  = 0;
        for (int k = 0; k < n_freq_; ++k) {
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

    // Twiddle tables + stage schedule for the STFT.
    detail::rfft_plan_init(plan_, cfg.n_fft);
}

int MelFrontend::n_frames_for(size_t n_samples) const {
    if (cfg_.pad_mode == "none") {
        // PyTorch center=False: n_frames = (n - win)/hop + 1.
        if (static_cast<int>(n_samples) < cfg_.win_length) {
            return 0;
        }
        return static_cast<int>((n_samples - static_cast<size_t>(cfg_.win_length)) /
                                static_cast<size_t>(cfg_.hop_length)) +
               1;
    }
    // Newer NeMo (e.g. Sortformer) computes ceil(n / hop); the legacy
    // families use floor(n / hop) + 1. They differ only when n is an exact
    // multiple of hop, where ceil drops the trailing center frame.
    if (cfg_.nemo_seq_len_ceil) {
        return static_cast<int>((n_samples + static_cast<size_t>(cfg_.hop_length) - 1) /
                                static_cast<size_t>(cfg_.hop_length));
    }
    // Matches NeMo features_lens = (waveforms_lens / hop_length) + 1.
    // The +1 accounts for the centered first frame.
    return static_cast<int>(n_samples / static_cast<size_t>(cfg_.hop_length)) + 1;
}

int MelFrontend::drop_nemo_padding_frame(std::vector<float> & mel, int n_frames, size_t n_samples) const {
    const int valid = static_cast<int>(n_samples / static_cast<size_t>(cfg_.hop_length));
    if (valid >= n_frames) {
        return n_frames;
    }
    const size_t n_mels = static_cast<size_t>(cfg_.num_mels);
    for (size_t m = 1; m < n_mels; ++m) {
        std::memmove(mel.data() + m * static_cast<size_t>(valid), mel.data() + m * static_cast<size_t>(n_frames),
                     static_cast<size_t>(valid) * sizeof(float));
    }
    mel.resize(n_mels * static_cast<size_t>(valid));
    return valid;
}

transcribe_status MelFrontend::compute(const float *        pcm,
                                       size_t               n_samples,
                                       std::vector<float> & out_mel,
                                       int &                out_n_mels,
                                       int &                out_n_frames,
                                       int                  n_threads,
                                       int                  out_frames) const {
    if (pcm == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const int n_fft  = cfg_.n_fft;
    const int hop    = cfg_.hop_length;
    const int n_mels = cfg_.num_mels;

    const int  win    = cfg_.win_length;
    const int  pad    = n_fft / 2;
    const bool no_pad = (cfg_.pad_mode == "none");

    const int n_frames = n_frames_for(n_samples);

    // Per-feature normalize divides by (n_frames - 1) and the
    // reflect pad needs at least pad+1 input samples to reflect
    // without going off the end. pad_mode="none" requires at least one
    // full window in the input.
    const bool use_reflect = (!no_pad && cfg_.pad_mode != "constant");
    if (n_frames < (no_pad ? 1 : 2) || (use_reflect && n_samples < static_cast<size_t>(pad + 1)) ||
        (no_pad && static_cast<int>(n_samples) < win)) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    // ---- 1. STFT + sparse mel filterbank matmul + log ----
    //
    // Output: log_mel[n_mels, n_frames] row-major float32. Frames are cut
    // into tiles; each tile builds its own pre-emphasized/padded PCM span,
    // runs 2-frame lockstep FFTs, and writes its frames straight into
    // log_mel. Every frame is independent, so the output does not depend on
    // the tile split or the thread count.
    std::vector<float> log_mel(static_cast<size_t>(n_mels) * static_cast<size_t>(n_frames));

    const bool whisper_mode = (cfg_.normalize == "per_utterance" || cfg_.normalize == "global");

    // SpeechBrain power-to-dB (normalize == "sentence_mean"):
    // 10*log10(max(x, amin)) in fp64, one rounding at storage.
    const bool   db_mode  = (cfg_.normalize == "sentence_mean");
    const double db_floor = static_cast<double>(cfg_.log_clamp_min > 0.0f ? cfg_.log_clamp_min : 1.0e-10f);

    // LASR / MedASR power clamp for the natural-log branch (0 disables).
    const double clamp_ln = (cfg_.log_clamp_min > 0.0f) ? static_cast<double>(cfg_.log_clamp_min) : 0.0;

    auto log_value = [&](double sum) -> float {
        if (db_mode) {
            if (sum < db_floor) {
                sum = db_floor;
            }
            return static_cast<float>(10.0 * std::log10(sum));
        }
        if (whisper_mode) {
            if (sum < 1.0e-10) {
                sum = 1.0e-10;
            }
            return static_cast<float>(std::log10(sum));
        }
        if (clamp_ln > 0.0) {
            if (sum < clamp_ln) {
                sum = clamp_ln;
            }
            return static_cast<float>(std::log(sum));
        }
        return static_cast<float>(std::log(sum + static_cast<double>(kLogEps)));
    };

    int stft_threads = n_threads;
    if (stft_threads <= 0) {
        stft_threads = default_n_threads();
    }
    stft_threads = std::max(1, stft_threads);

    // Dynamic tile queue: ~4 tiles per worker (fast cores steal more than
    // slow ones), never fewer than 16 frames per tile (tile setup - the
    // padded span + the plan's scratch - must stay amortized), and never
    // more tiles than there are frames.
    int n_tiles = std::min(stft_threads * 4, std::max(1, n_frames / 16));
    n_tiles     = std::min(n_tiles, n_frames);
    n_tiles     = std::min(n_tiles, 72);
    if (n_tiles < 1) {
        n_tiles = 1;
    }
    const int n_workers = std::min(stft_threads, n_tiles);

    const double     alpha = static_cast<double>(cfg_.pre_emphasis);
    std::atomic<int> cursor{ 0 };

    auto worker = [&](int /*tid*/) {
        detail::RfftWorkspace ws;
        ws.reset(plan_);
        std::vector<double> local;
        for (;;) {
            const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
            if (tile >= n_tiles) {
                break;
            }
            const int t0 = static_cast<int>(static_cast<long long>(tile) * n_frames / n_tiles);
            const int t1 = static_cast<int>(static_cast<long long>(tile + 1) * n_frames / n_tiles);
            if (t1 <= t0) {
                continue;
            }
            const int tlen = t1 - t0;
            const int need = (tlen - 1) * hop + n_fft;
            local.resize(static_cast<size_t>(need));
            detail::fill_tile_padded(pcm, n_samples, alpha, pad, use_reflect, no_pad, t0 * hop, need, local.data());

            int lt   = 0;
            int base = 0;
            while (lt < tlen) {
                const bool has_second = (lt + 1) < tlen;
                const int  base1      = has_second ? base + hop : base;
                detail::rfft_pair_power_windowed(plan_, ws, local.data(), base, base1, window_.data());
                const detail::Vec2 * power = ws.power.data();

                const size_t col = static_cast<size_t>(t0 + lt);
                for (int m = 0; m < n_mels; ++m) {
                    const int      lo  = fb_lo_[static_cast<size_t>(m)];
                    const int      hi  = fb_hi_[static_cast<size_t>(m)];
                    const double * w   = fb_w_.data() + fb_off_[static_cast<size_t>(m)];
                    detail::Vec2   acc = detail::v2_splat(0.0);
                    for (int k = lo, wi = 0; k < hi; ++k, ++wi) {
                        acc = detail::v2_fma(detail::v2_splat(w[wi]), power[k], acc);
                    }
                    double sums[2];
                    detail::v2_store(sums, acc);
                    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(n_frames) + col;
                    log_mel[idx]     = log_value(sums[0]);
                    if (has_second) {
                        log_mel[idx + 1] = log_value(sums[1]);
                    }
                }
                lt += 2;
                base += 2 * hop;
            }
        }
    };
    run_on_threads(n_workers, worker);

    // ---- 5s. SpeechBrain sentence-mean normalize ----
    // log_mel already holds 10*log10(max(x, amin)). Top-dB floor over time
    // AND frequency (SpeechBrain clamps inside Filterbank), then subtract
    // each mel bin's mean over ALL frames (InputNormalization, norm_type=
    // "sentence", std_norm=False). No frame is dropped or masked: torch
    // keeps the center-pad frames. fp64 accumulators, one rounding at
    // storage.
    if (db_mode) {
        const size_t total = static_cast<size_t>(n_mels) * static_cast<size_t>(n_frames);
        if (cfg_.top_db > 0.0f) {
            double max_all = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < total; ++i) {
                const double v = static_cast<double>(log_mel[i]);
                if (v > max_all) {
                    max_all = v;
                }
            }
            const double floor_val = max_all - static_cast<double>(cfg_.top_db);
            for (size_t i = 0; i < total; ++i) {
                if (static_cast<double>(log_mel[i]) < floor_val) {
                    log_mel[i] = static_cast<float>(floor_val);
                }
            }
        }
        for (int m = 0; m < n_mels; ++m) {
            float * row = log_mel.data() + static_cast<size_t>(m) * n_frames;
            double  sum = 0.0;
            for (int t = 0; t < n_frames; ++t) {
                sum += static_cast<double>(row[t]);
            }
            const double mean = sum / static_cast<double>(n_frames);
            for (int t = 0; t < n_frames; ++t) {
                row[t] = static_cast<float>(static_cast<double>(row[t]) - mean);
            }
        }
        out_mel      = std::move(log_mel);
        out_n_mels   = n_mels;
        out_n_frames = n_frames;
        return TRANSCRIBE_OK;
    }

    // ---- 5n. No-op normalize (NeMo "NA"/none) ----
    // Emit raw log-mel as-is: streaming Conformer variants (e.g.
    // nemotron-speech-streaming-en-0.6b) bake feature normalization into
    // the encoder weights, matching NeMo's normalize_batch fall-through.
    //
    // Trailing-frame masking (the canonical rationale): NeMo's
    // FilterbankFeatures.forward masks frames beyond get_seq_len =
    // floor(n_samples / hop_length) to pad_value (zero), after normalize,
    // regardless of normalize_type. The reflect-pad STFT emits one extra
    // frame (n_frames = floor(n/hop) + 1), so the last frame is a padding
    // artifact and we zero it to mirror NeMo. Without this the encoder
    // sees a real log-mel value there and the drift dominates the early
    // pre_encode output (max_abs ~13 on that single frame).
    if (cfg_.normalize == "none") {
        out_mel      = std::move(log_mel);
        out_n_mels   = n_mels;
        out_n_frames = n_frames;
        // pad_mode="none" emits exactly (n - win)/hop + 1 frames with no
        // padding artifact, so skip the trailing mask (it would zero a
        // legitimate final frame). NeMo-style reflect/constant padding
        // needs the mask — see the trailing-frame rationale above.
        if (!no_pad) {
            const int valid = static_cast<int>(n_samples / static_cast<size_t>(cfg_.hop_length));
            for (int m = 0; m < n_mels; ++m) {
                float * row = out_mel.data() + static_cast<size_t>(m) * n_frames;
                for (int t = valid; t < n_frames; ++t) {
                    row[t] = 0.0f;
                }
            }
        }
        return TRANSCRIBE_OK;
    }

    // ---- 5a. Whisper-style per-utterance normalization ----
    // log_mel already holds log10(max(x, 1e-10)). Find the global max,
    // clamp to max - 8.0, then scale (x + 4) / 4. Drops the trailing
    // center-pad STFT frame (output has n_samples / hop_length frames).
    if (cfg_.normalize == "per_utterance") {
        // out_frames (when > 0) overrides the default drop-the-last-frame
        // rule; see the header. The normalization max below is taken over
        // exactly the emitted frames either way.
        const int n_out = (out_frames > 0) ? out_frames : (n_frames - 1);
        if (n_out <= 0 || n_out > n_frames) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }

        double global_max = -std::numeric_limits<double>::infinity();
        for (int m = 0; m < n_mels; ++m) {
            const float * src = log_mel.data() + static_cast<size_t>(m) * n_frames;
            for (int t = 0; t < n_out; ++t) {
                const double v = static_cast<double>(src[t]);
                if (v > global_max) {
                    global_max = v;
                }
            }
        }
        const double floor_val = global_max - 8.0;

        out_mel.resize(static_cast<size_t>(n_mels) * static_cast<size_t>(n_out));
        for (int m = 0; m < n_mels; ++m) {
            const float * src = log_mel.data() + static_cast<size_t>(m) * n_frames;
            float *       dst = out_mel.data() + static_cast<size_t>(m) * n_out;
            for (int t = 0; t < n_out; ++t) {
                double v = static_cast<double>(src[t]);
                if (v < floor_val) {
                    v = floor_val;
                }
                dst[t] = static_cast<float>((v + 4.0) / 4.0);
            }
        }

        out_n_mels   = n_mels;
        out_n_frames = n_out;
        return TRANSCRIBE_OK;
    }

    // ---- 5b. Voxtral Realtime streaming log-mel (fixed global max) ----
    // Like per_utterance but the clamp floor uses a FIXED max
    // (global_log_mel_max), making per-frame normalization causal/
    // streaming-safe. Drops the trailing center-pad frame.
    if (cfg_.normalize == "global") {
        const int n_out = (out_frames > 0) ? out_frames : (n_frames - 1);
        if (n_out <= 0 || n_out > n_frames) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        const double floor_val = static_cast<double>(cfg_.global_log_mel_max) - 8.0;

        out_mel.resize(static_cast<size_t>(n_mels) * static_cast<size_t>(n_out));
        for (int m = 0; m < n_mels; ++m) {
            const float * src = log_mel.data() + static_cast<size_t>(m) * n_frames;
            float *       dst = out_mel.data() + static_cast<size_t>(m) * n_out;
            for (int t = 0; t < n_out; ++t) {
                double v = static_cast<double>(src[t]);
                if (v < floor_val) {
                    v = floor_val;
                }
                dst[t] = static_cast<float>((v + 4.0) / 4.0);
            }
        }
        out_n_mels   = n_mels;
        out_n_frames = n_out;
        return TRANSCRIBE_OK;
    }

    // ---- 5. Per-feature normalize, unbiased ----
    // For each mel bin m: subtract the time mean, divide by (std + 1e-5).
    // Variance uses (n_norm - 1) (Bessel's correction) to match NeMo's
    // normalize_batch. fp64 accumulators throughout, cast to fp32 at
    // storage.
    //
    // pad_mode "constant" (Cohere): the last STFT frame is a padding
    // artifact; stats are over the first seq_len = n/hop frames and the
    // last is zeroed after normalize (processing_cohere_asr.py
    // get_seq_len / normalize_batch).
    //
    // pad_mode "reflect" (Parakeet / Canary): all n_frames are valid.
    // Unconditionally masking the trailing frame regresses long-form
    // Canary decode (test-clean 672-122797-0008, 30.8s, falls into a "the
    // boy was a man of the world" loop): for reflect-padded single-segment
    // offline runs NeMo's seq_len == n_frames so it masks nothing — the
    // pad_mode gate preserves that.
    //
    // resize() not assign(): the loop writes every element once.
    const bool mask_last = (cfg_.pad_mode == "constant");
    const int  n_norm    = mask_last ? (n_frames - 1) : n_frames;

    out_mel.resize(static_cast<size_t>(n_mels) * static_cast<size_t>(n_frames));
    for (int m = 0; m < n_mels; ++m) {
        const float * src = log_mel.data() + static_cast<size_t>(m) * n_frames;
        float *       dst = out_mel.data() + static_cast<size_t>(m) * n_frames;

        double sum = 0.0;
        for (int t = 0; t < n_norm; ++t) {
            sum += static_cast<double>(src[t]);
        }
        const double mean = sum / static_cast<double>(n_norm);

        double sumsq = 0.0;
        for (int t = 0; t < n_norm; ++t) {
            const double d = static_cast<double>(src[t]) - mean;
            sumsq += d * d;
        }
        const double var    = sumsq / static_cast<double>(n_norm - 1);
        const double stddev = std::sqrt(var);
        const double inv    = 1.0 / (stddev + static_cast<double>(kNormEps));

        for (int t = 0; t < n_norm; ++t) {
            dst[t] = static_cast<float>((static_cast<double>(src[t]) - mean) * inv);
        }

        // Zero the last frame when it's a padding artifact.
        if (mask_last) {
            dst[n_norm] = 0.0f;
        }
    }

    out_n_mels   = n_mels;
    out_n_frames = n_frames;
    return TRANSCRIBE_OK;
}

}  // namespace transcribe
