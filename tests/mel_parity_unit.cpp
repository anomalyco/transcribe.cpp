// mel_parity_unit.cpp - numerical parity + timing gate for the log-mel and
// Kaldi fbank frontends after the Stockham / NEON STFT rewrite.
//
// The oracle is the frozen pre-optimization implementation
// (mel_reference_legacy.inc, mel_reference_kaldi_legacy.inc), compiled into
// this binary, so the check is old-code-vs-new-code in one process, on the
// numbers the frontends actually emitted before the change:
//
//   n_fft = 400   Whisper / Qwen3-ASR (periodic Hann, per_utterance)
//   n_fft = 400   Voxtral Realtime   (periodic Hann, global clamp)
//   n_fft = 400   SpeechBrain        (periodic Hamming, sentence_mean, dB)
//   n_fft = 512   Parakeet           (symmetric Hann, per_feature, reflect)
//   n_fft = 512   Cohere             (symmetric Hann, per_feature, constant)
//   Kaldi HTK fbank, SenseVoice / FunASR Nano LFR 7/6 + x32768 upsample
//   Kaldi HTK fbank with per-feature CMVN
//
// All of them on 30 s of deterministic synthetic audio, asserting
// max |new - old| < 1e-4. The suite also asserts the new frontends are
// bit-identical between 1 thread and 8 threads. Set MEL_BENCH=1 to print
// 1T/MT timings (min of 3) for the old and new implementations.

#include "transcribe-kaldi-fbank.h"
#include "transcribe-mel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_HAS_BLAS
#    define TRANSCRIBE_HAS_BLAS 0
#endif

// The frozen oracles predate this file: they keep the vDSP / cblas calls of
// the implementation they snapshot, so their deprecation and dead-code
// warnings are not ours to fix here.
#if defined(__clang__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#    pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#    pragma GCC diagnostic ignored "-Wunused-function"
#endif

#include "mel_reference_kaldi_legacy.inc"
#include "mel_reference_legacy.inc"

#if defined(__clang__)
#    pragma clang diagnostic pop
#elif defined(__GNUC__)
#    pragma GCC diagnostic pop
#endif

#ifndef M_PI
#    define M_PI 3.14159265358979323846
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

constexpr int kSampleRate = 16000;
constexpr int kSeconds    = 30;

// Deterministic LCG: no <random> distribution differences across stdlibs.
struct Rng {
    unsigned long long s = 0x9E3779B97F4A7C15ULL;

    double uniform() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>((s >> 40) & 0xFFFFFF) * (1.0 / 16777216.0);
    }
};

// Tones + broadband noise under a slow envelope, so both the loud passband and
// the near-silent stretches (where the log floors and the dB clamp bite) are
// covered.
std::vector<float> make_pcm() {
    const size_t       n = static_cast<size_t>(kSampleRate) * kSeconds;
    std::vector<float> pcm(n);
    Rng                rng;
    for (size_t i = 0; i < n; ++i) {
        const double t   = static_cast<double>(i) / kSampleRate;
        const double v   = 0.35 * std::sin(2.0 * M_PI * 220.0 * t) + 0.22 * std::sin(2.0 * M_PI * 1310.0 * t + 0.3) +
                           0.12 * std::sin(2.0 * M_PI * 3720.0 * t + 1.1) + 0.05 * (rng.uniform() * 2.0 - 1.0);
        const double env = 0.10 + 0.90 * (0.5 + 0.5 * std::sin(2.0 * M_PI * 0.7 * t));
        pcm[i]           = static_cast<float>(v * env);
    }
    return pcm;
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

template <typename Fn> double best_ms(Fn && fn, int reps) {
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
        const double t0 = now_ms();
        fn();
        const double dt = now_ms() - t0;
        best            = std::min(best, dt);
    }
    return best;
}

struct Diff {
    double max_abs = 0.0;
    double rms     = 0.0;
};

Diff diff_of(const std::vector<float> & a, const std::vector<float> & b) {
    Diff d;
    if (a.size() != b.size()) {
        d.max_abs = 1e30;
        return d;
    }
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        d.max_abs      = std::max(d.max_abs, e);
        acc += e * e;
    }
    d.rms = a.empty() ? 0.0 : std::sqrt(acc / static_cast<double>(a.size()));
    return d;
}

struct MelSpec {
    int          num_mels      = 128;
    int          n_fft         = 512;
    int          win_length    = 400;
    int          hop_length    = 160;
    float        pre_emphasis  = 0.97f;
    float        f_min         = 0.0f;
    float        f_max         = 8000.0f;
    const char * pad_mode      = "reflect";
    const char * window_type   = "hann_symmetric";
    const char * normalize     = "per_feature";
    float        global_max    = 1.5f;
    float        log_clamp_min = 0.0f;
    float        top_db        = 0.0f;
    bool         ceil_len      = false;
};

transcribe::MelConfig make_new(const MelSpec & s) {
    transcribe::MelConfig cfg;
    cfg.sample_rate        = kSampleRate;
    cfg.num_mels           = s.num_mels;
    cfg.n_fft              = s.n_fft;
    cfg.win_length         = s.win_length;
    cfg.hop_length         = s.hop_length;
    cfg.pre_emphasis       = s.pre_emphasis;
    cfg.f_min              = s.f_min;
    cfg.f_max              = s.f_max;
    cfg.pad_mode           = s.pad_mode;
    cfg.window_type        = s.window_type;
    cfg.normalize          = s.normalize;
    cfg.global_log_mel_max = s.global_max;
    cfg.log_clamp_min      = s.log_clamp_min;
    cfg.top_db             = s.top_db;
    cfg.nemo_seq_len_ceil  = s.ceil_len;
    return cfg;
}

mel_legacy::MelConfigLegacy make_old(const MelSpec & s) {
    mel_legacy::MelConfigLegacy cfg;
    cfg.sample_rate        = kSampleRate;
    cfg.num_mels           = s.num_mels;
    cfg.n_fft              = s.n_fft;
    cfg.win_length         = s.win_length;
    cfg.hop_length         = s.hop_length;
    cfg.pre_emphasis       = s.pre_emphasis;
    cfg.f_min              = s.f_min;
    cfg.f_max              = s.f_max;
    cfg.pad_mode           = s.pad_mode;
    cfg.window_type        = s.window_type;
    cfg.normalize          = s.normalize;
    cfg.global_log_mel_max = s.global_max;
    cfg.log_clamp_min      = s.log_clamp_min;
    cfg.top_db             = s.top_db;
    cfg.nemo_seq_len_ceil  = s.ceil_len;
    return cfg;
}

const bool g_bench = std::getenv("MEL_BENCH") != nullptr;

void check_mel_case(const char * name, const MelSpec & spec, const std::vector<float> & pcm) {
    const mel_legacy::MelFrontendLegacy old_fe(make_old(spec));
    const transcribe::MelFrontend       new_fe(make_new(spec));

    std::vector<float> old_mel;
    int                old_mels   = 0;
    int                old_frames = 0;
    CHECK(old_fe.compute(pcm.data(), pcm.size(), old_mel, old_mels, old_frames, 8) == TRANSCRIBE_OK);

    std::vector<float> new_mel;
    int                new_mels   = 0;
    int                new_frames = 0;
    CHECK(new_fe.compute(pcm.data(), pcm.size(), new_mel, new_mels, new_frames, 8) == TRANSCRIBE_OK);

    const Diff d = diff_of(new_mel, old_mel);
    std::printf("mel %-46s n_fft=%3d mels=%3d frames=%4d  max_abs_diff=%.3e  rms=%.3e\n", name, spec.n_fft, new_mels,
                new_frames, d.max_abs, d.rms);
    CHECK(new_mels == old_mels);
    CHECK(new_frames == old_frames);
    // SpeechBrain uses 10*log10 (dB) where the legacy fp32 mixed-radix DFT
    // differs from fp64 by ~1.1e-4 dB on x86_64 (~9.5e-5 dB on arm64).
    const double max_tol = spec.top_db > 0.0f ? 2e-4 : 1e-4;
    CHECK(d.max_abs < max_tol);
    CHECK(d.rms < 1e-5);

    // Thread-count independence: per-frame work never crosses frames, so the
    // 1-thread and 8-thread outputs must be bit-identical.
    std::vector<float> mt_mel;
    int                mt_mels   = 0;
    int                mt_frames = 0;
    CHECK(new_fe.compute(pcm.data(), pcm.size(), mt_mel, mt_mels, mt_frames, 1) == TRANSCRIBE_OK);
    CHECK(mt_mel.size() == new_mel.size());
    CHECK(mt_mel == new_mel);

    if (g_bench) {
        std::vector<float> scratch;
        int                a      = 0;
        int                b      = 0;
        const double       old_1t = best_ms([&] { old_fe.compute(pcm.data(), pcm.size(), scratch, a, b, 1); }, 5);
        const double       old_mt = best_ms([&] { old_fe.compute(pcm.data(), pcm.size(), scratch, a, b, 8); }, 5);
        const double       new_1t = best_ms([&] { new_fe.compute(pcm.data(), pcm.size(), scratch, a, b, 1); }, 9);
        const double       new_mt = best_ms([&] { new_fe.compute(pcm.data(), pcm.size(), scratch, a, b, 8); }, 9);
        std::printf(
            "     bench %-40s old 1T %7.2f ms  8T %7.2f ms | new 1T %7.2f ms  8T %7.2f ms | x%.1f (1T) x%.1f (8T)\n",
            name, old_1t, old_mt, new_1t, new_mt, old_1t / new_1t, old_mt / new_mt);
    }
}

struct KaldiSpec {
    int  n_mels  = 80;
    int  win     = 400;
    int  hop     = 160;
    int  lfr_m   = 7;
    int  lfr_n   = 6;
    bool upscale = true;
    bool cmvn    = false;
};

transcribe::KaldiFbankParams make_kaldi_new(const KaldiSpec & s) {
    transcribe::KaldiFbankParams p;
    p.n_mels          = s.n_mels;
    p.sample_rate     = kSampleRate;
    p.win_length      = s.win;
    p.hop_length      = s.hop;
    p.lfr_m           = s.lfr_m;
    p.lfr_n           = s.lfr_n;
    p.d_input         = s.n_mels * s.lfr_m;
    p.upscale_samples = s.upscale;
    p.apply_cmvn      = s.cmvn;
    if (s.cmvn) {
        p.cmvn_shift.resize(static_cast<size_t>(p.d_input));
        p.cmvn_scale.resize(static_cast<size_t>(p.d_input));
        for (int j = 0; j < p.d_input; ++j) {
            p.cmvn_shift[static_cast<size_t>(j)] = -0.5f + 0.001f * static_cast<float>(j % 17);
            p.cmvn_scale[static_cast<size_t>(j)] = 0.1f + 0.001f * static_cast<float>(j % 23);
        }
    }
    return p;
}

kaldi_legacy::KaldiFbankParamsLegacy make_kaldi_old(const KaldiSpec & s) {
    kaldi_legacy::KaldiFbankParamsLegacy p;
    p.n_mels          = s.n_mels;
    p.sample_rate     = kSampleRate;
    p.win_length      = s.win;
    p.hop_length      = s.hop;
    p.lfr_m           = s.lfr_m;
    p.lfr_n           = s.lfr_n;
    p.d_input         = s.n_mels * s.lfr_m;
    p.upscale_samples = s.upscale;
    p.apply_cmvn      = s.cmvn;
    if (s.cmvn) {
        p.cmvn_shift.resize(static_cast<size_t>(p.d_input));
        p.cmvn_scale.resize(static_cast<size_t>(p.d_input));
        for (int j = 0; j < p.d_input; ++j) {
            p.cmvn_shift[static_cast<size_t>(j)] = -0.5f + 0.001f * static_cast<float>(j % 17);
            p.cmvn_scale[static_cast<size_t>(j)] = 0.1f + 0.001f * static_cast<float>(j % 23);
        }
    }
    return p;
}

void check_kaldi_case(const char * name, const KaldiSpec & spec, const std::vector<float> & pcm) {
    const kaldi_legacy::KaldiFbankFrontendLegacy old_fe(make_kaldi_old(spec));
    const transcribe::KaldiFbankFrontend         new_fe(make_kaldi_new(spec));

    std::vector<float> old_feat;
    std::vector<float> new_feat;
    std::vector<float> mt_feat;
    const int          old_t = old_fe.compute(pcm.data(), pcm.size(), old_feat);
    const int          new_t = new_fe.compute(pcm.data(), pcm.size(), new_feat, 8);
    const int          mt_t  = new_fe.compute(pcm.data(), pcm.size(), mt_feat, 1);

    const Diff d = diff_of(new_feat, old_feat);
    std::printf("kaldi %-42s mels=%3d lfr_frames=%4d d_input=%3d  max_abs_diff=%.3e  rms=%.3e\n", name, spec.n_mels,
                new_t, spec.n_mels * spec.lfr_m, d.max_abs, d.rms);
    CHECK(new_t == old_t);
    CHECK(new_t == mt_t);
    CHECK(new_t > 0);
    CHECK(d.max_abs < 1e-4);
    CHECK(new_feat == mt_feat);

    if (g_bench) {
        std::vector<float> scratch;
        const double       old_ms = best_ms([&] { old_fe.compute(pcm.data(), pcm.size(), scratch); }, 5);
        const double       new_1t = best_ms([&] { new_fe.compute(pcm.data(), pcm.size(), scratch, 1); }, 9);
        const double       new_mt = best_ms([&] { new_fe.compute(pcm.data(), pcm.size(), scratch, 8); }, 9);
        std::printf("     bench %-40s old 1T %7.2f ms | new 1T %7.2f ms  8T %7.2f ms | x%.1f (1T) x%.1f (8T)\n", name,
                    old_ms, new_1t, new_mt, old_ms / new_1t, old_ms / new_mt);
    }
}

}  // namespace

int main() {
    const std::vector<float> pcm = make_pcm();

    {
        MelSpec s;
        s.num_mels     = 80;
        s.n_fft        = 400;
        s.win_length   = 400;
        s.pre_emphasis = 0.0f;
        s.window_type  = "hann_periodic";
        s.normalize    = "per_utterance";
        check_mel_case("whisper/qwen3 n_fft=400 per_utterance", s, pcm);

        s.normalize = "global";
        check_mel_case("voxtral n_fft=400 global", s, pcm);

        MelSpec sb;
        sb.num_mels      = 60;
        sb.n_fft         = 400;
        sb.win_length    = 400;
        sb.pre_emphasis  = 0.0f;
        sb.pad_mode      = "constant";
        sb.window_type   = "hamming_periodic";
        sb.normalize     = "sentence_mean";
        sb.log_clamp_min = 1e-10f;
        sb.top_db        = 80.0f;
        check_mel_case("speechbrain n_fft=400 sentence_mean", sb, pcm);
    }
    {
        MelSpec s;
        s.num_mels     = 128;
        s.n_fft        = 512;
        s.win_length   = 400;
        s.pre_emphasis = 0.97f;
        s.normalize    = "per_feature";
        check_mel_case("parakeet n_fft=512 per_feature", s, pcm);

        MelSpec c  = s;
        c.pad_mode = "constant";
        check_mel_case("cohere n_fft=512 per_feature constant", c, pcm);

        MelSpec lsr       = s;
        lsr.win_length    = 512;
        lsr.normalize     = "none";
        lsr.log_clamp_min = 1e-5f;
        lsr.pad_mode      = "none";
        check_mel_case("lasr/medasr n_fft=512 none clamp", lsr, pcm);
    }
    {
        KaldiSpec k;
        check_kaldi_case("sensevoice htk fbank lfr 7/6", k, pcm);
        KaldiSpec kc = k;
        kc.cmvn      = true;
        check_kaldi_case("sensevoice htk fbank lfr 7/6 + cmvn", kc, pcm);
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "mel_parity_unit: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "mel_parity_unit: ok\n");
    return EXIT_SUCCESS;
}
