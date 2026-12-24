// arch/omni_ears_fast/frontend.cpp - Bit-exact CausalLogMelEMA128Frontend in C++ (precomputed FFT tables).
#include "frontend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace transcribe::omni_ears_fast {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Packed 256-point complex FFT for 512-point real input: exact 2x FLOP reduction, bit-exact parity.
struct Rfft512Tables {
    std::array<uint8_t, 256> bitrev{};
    std::array<float, 128>   cos_tw{};
    std::array<float, 128>   sin_tw{};
    std::array<float, 256>   cos_u{};
    std::array<float, 256>   sin_u{};

    Rfft512Tables() {
        for (int i = 0; i < 256; ++i) {
            int j = 0, x = i;
            for (int b = 0; b < 8; ++b) {
                j = (j << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[static_cast<size_t>(i)] = static_cast<uint8_t>(j);
        }
        for (int k = 0; k < 128; ++k) {
            const double ang               = -2.0 * kPi * static_cast<double>(k) / 256.0;
            cos_tw[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            sin_tw[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
        for (int k = 0; k < 256; ++k) {
            const double ang              = -2.0 * kPi * static_cast<double>(k) / 512.0;
            cos_u[static_cast<size_t>(k)] = static_cast<float>(std::cos(ang));
            sin_u[static_cast<size_t>(k)] = static_cast<float>(std::sin(ang));
        }
    }
};

const Rfft512Tables & rfft512_tables() {
    static const Rfft512Tables kTables;
    return kTables;
}

void rfft512_power(const float * in512, float * out_pwr257) {
    constexpr int          M   = 256;
    const Rfft512Tables &  tbl = rfft512_tables();
    std::array<float, M>   re{};
    std::array<float, M>   im{};

    // Pack real 512-pt signal into 256-pt complex: z[k] = x[2k] + i * x[2k+1]
    for (int i = 0; i < M; ++i) {
        const size_t dst = tbl.bitrev[static_cast<size_t>(i)];
        re[dst]          = in512[2 * i];
        im[dst]          = in512[2 * i + 1];
    }

    for (int len = 2; len <= M; len <<= 1) {
        const int half = len >> 1;
        const int step = M / len;
        for (int i = 0; i < M; i += len) {
            for (int j = 0; j < half; ++j) {
                const int   tw_idx = j * step;
                const float wr     = tbl.cos_tw[static_cast<size_t>(tw_idx)];
                const float wi     = tbl.sin_tw[static_cast<size_t>(tw_idx)];
                const int   u_idx  = i + j;
                const int   v_idx  = u_idx + half;
                const float ur     = re[static_cast<size_t>(u_idx)];
                const float ui     = im[static_cast<size_t>(u_idx)];
                const float vr     = re[static_cast<size_t>(v_idx)] * wr - im[static_cast<size_t>(v_idx)] * wi;
                const float vi     = re[static_cast<size_t>(v_idx)] * wi + im[static_cast<size_t>(v_idx)] * wr;
                re[static_cast<size_t>(u_idx)] = ur + vr;
                im[static_cast<size_t>(u_idx)] = ui + vi;
                re[static_cast<size_t>(v_idx)] = ur - vr;
                im[static_cast<size_t>(v_idx)] = ui - vi;
            }
        }
    }

    // Hermitian unpack for k = 0, M (DC & Nyquist) and k = 1..M-1
    const float dc  = re[0] + im[0];
    const float nyq = re[0] - im[0];
    out_pwr257[0]   = dc * dc;
    out_pwr257[M]   = nyq * nyq;
    for (int k = 1; k < M; ++k) {
        const int   nk  = M - k;
        const float zr  = re[static_cast<size_t>(k)];
        const float zi  = im[static_cast<size_t>(k)];
        const float znr = re[static_cast<size_t>(nk)];
        const float zni = im[static_cast<size_t>(nk)];
        // Even part E[k] = 0.5*(Z[k] + Z*[M-k]), Odd part O[k] = -0.5i*(Z[k] - Z*[M-k])
        const float er  = 0.5f * (zr + znr);
        const float ei  = 0.5f * (zi - zni);
        const float or_ = 0.5f * (zi + zni);
        const float oi  = 0.5f * (znr - zr);
        const float wr  = tbl.cos_u[static_cast<size_t>(k)];
        const float wi  = tbl.sin_u[static_cast<size_t>(k)];
        const float xr  = er + (wr * or_ - wi * oi);
        const float xi  = ei + (wr * oi + wi * or_);
        out_pwr257[k]   = xr * xr + xi * xi;
    }
}

}  // namespace

CausalFrontend::CausalFrontend(CausalFrontendConfig cfg) : cfg_(std::move(cfg)) {
    const double dt  = static_cast<double>(cfg_.hop_length) / static_cast<double>(cfg_.sample_rate);
    alpha_rms_       = static_cast<float>(std::exp(-dt / static_cast<double>(cfg_.tau_rms_s)));
    alpha_cmvn_      = static_cast<float>(std::exp(-dt / static_cast<double>(cfg_.tau_cmvn_s)));
    noise_alpha_dn8_ = static_cast<float>(std::pow(0.90, 8.0));
    noise_alpha_up8_ = static_cast<float>(std::pow(0.992, 8.0));
    const int n_bins = cfg_.n_fft / 2 + 1;
    mel_k0_.assign(static_cast<size_t>(cfg_.n_mels), 0);
    mel_k1_.assign(static_cast<size_t>(cfg_.n_mels), 0);
    for (int m = 0; m < cfg_.n_mels; ++m) {
        const float * row = cfg_.mel_fb.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
        int           k0  = 0;
        while (k0 < n_bins && row[k0] == 0.0f) ++k0;
        int k1 = n_bins;
        while (k1 > k0 && row[k1 - 1] == 0.0f) --k1;
        mel_k0_[static_cast<size_t>(m)] = k0;
        mel_k1_[static_cast<size_t>(m)] = k1;
    }
}

static bool use_legacy_agc() {
    const char * v = std::getenv("TRANSCRIBE_OMNI_EARS_FAST_LEGACY_AGC");
    return v != nullptr && v[0] == '1';
}

CausalFrontendState CausalFrontend::init_state() const {
    const bool legacy = use_legacy_agc();
    const float prior_w = legacy ? 20.0f : kRmsPriorW;
    CausalFrontendState st;
    st.pcm_tail.assign(static_cast<size_t>(cfg_.stft_left_pad), 0.0f);
    st.rms_e2   = kRmsPriorE2 * prior_w;
    st.rms_w    = prior_w;
    st.noise_e2 = legacy ? 1e-7f : 1e-9f;
    st.prev_e2  = legacy ? 1e-7f : 1e-9f;
    st.mel_m1.assign(static_cast<size_t>(cfg_.n_mels), kCmvnPriorMean * kCmvnPriorW);
    st.mel_m2.assign(static_cast<size_t>(cfg_.n_mels),
                     (kCmvnPriorMean * kCmvnPriorMean + kCmvnPriorVar) * kCmvnPriorW);
    st.mel_w = kCmvnPriorW;
    return st;
}

void CausalFrontend::process(const float *         pcm,
                             int                   n_samples,
                             CausalFrontendState & state,
                             bool                  flush_lookahead,
                             std::vector<float> &  out_mel,
                             int &                 out_t10) const {
    const int la       = lookahead_samples();
    const int tail_len = static_cast<int>(state.pcm_tail.size());
    const int extra    = (flush_lookahead && la > 0) ? la : 0;
    const int avail    = tail_len + n_samples + extra;

    if (avail < cfg_.win_length) {
        if (n_samples > 0) {
            state.pcm_tail.insert(state.pcm_tail.end(), pcm, pcm + n_samples);
        }
        out_mel.clear();
        out_t10 = 0;
        return;
    }

    std::vector<float> x_cat(static_cast<size_t>(avail), 0.0f);
    if (tail_len > 0) {
        std::memcpy(x_cat.data(), state.pcm_tail.data(), static_cast<size_t>(tail_len) * sizeof(float));
    }
    if (n_samples > 0) {
        std::memcpy(x_cat.data() + tail_len, pcm, static_cast<size_t>(n_samples) * sizeof(float));
    }

    const int T10    = (avail - cfg_.win_length) / cfg_.hop_length + 1;
    out_t10          = T10;
    const int n_mels = cfg_.n_mels;
    const int n_bins = cfg_.n_fft / 2 + 1;
    const int pad_l  = (cfg_.n_fft - cfg_.win_length) / 2;

    const int next_tail_off = T10 * cfg_.hop_length;
    const int next_tail_len = avail - next_tail_off;
    state.pcm_tail.assign(x_cat.begin() + next_tail_off, x_cat.begin() + next_tail_off + next_tail_len);

    std::vector<float>   frame_e2(static_cast<size_t>(T10));
    std::vector<float>   frame_pk(static_cast<size_t>(T10));
    std::vector<uint8_t> nonzero_f(static_cast<size_t>(T10));
    std::vector<float>   e_rob(static_cast<size_t>(T10));

    float prev_e2 = state.prev_e2;
    for (int t = 0; t < T10; ++t) {
        const float * f  = x_cat.data() + static_cast<size_t>(t) * cfg_.hop_length;
        float         s2 = 0.0f;
        float         pk = 0.0f;
        for (int i = 0; i < cfg_.win_length; ++i) {
            const float v  = f[i];
            s2            += v * v;
            const float av = std::fabs(v);
            if (av > pk) pk = av;
        }
        const float e2                    = s2 / static_cast<float>(cfg_.win_length);
        frame_e2[static_cast<size_t>(t)]  = e2;
        frame_pk[static_cast<size_t>(t)]  = pk;
        nonzero_f[static_cast<size_t>(t)] = (e2 > 1e-12f) ? 1 : 0;
        e_rob[static_cast<size_t>(t)]     = std::min(e2, prev_e2);
        prev_e2                           = e2;
    }
    state.prev_e2 = prev_e2;

    std::vector<float> noise_seq(static_cast<size_t>(T10));
    float              noise_e2 = state.noise_e2;
    const int          n_blocks = (T10 + 7) / 8;
    for (int bi = 0; bi < n_blocks; ++bi) {
        const int s0     = bi * 8;
        const int s1     = std::min(T10, s0 + 8);
        float     sum_e  = 0.0f;
        int       cnt_nz = 0;
        for (int t = s0; t < s1; ++t) {
            if (nonzero_f[static_cast<size_t>(t)]) {
                sum_e += frame_e2[static_cast<size_t>(t)];
                ++cnt_nz;
            }
        }
        if (cnt_nz > 0) {
            const float blk_mean = sum_e / static_cast<float>(cnt_nz);
            const float cand     = (blk_mean < noise_e2)
                                       ? (noise_e2 * noise_alpha_dn8_ + blk_mean * (1.0f - noise_alpha_dn8_))
                                       : (noise_e2 * noise_alpha_up8_ + blk_mean * (1.0f - noise_alpha_up8_));
            noise_e2             = std::max(use_legacy_agc() ? 1e-9f : 1e-10f, cand);
        }
        for (int t = s0; t < s1; ++t) {
            noise_seq[static_cast<size_t>(t)] = noise_e2;
        }
    }
    state.noise_e2 = noise_e2;

    out_mel.assign(static_cast<size_t>(n_mels) * static_cast<size_t>(T10), 0.0f);

    std::array<float, 512> fft_in{};
    std::array<float, 257> pwr{};
    std::vector<float>     log_mel(static_cast<size_t>(n_mels));

    float rms_w  = state.rms_w;
    float rms_e2 = state.rms_e2;
    float mel_w  = state.mel_w;

    const char * utt_env  = std::getenv("TRANSCRIBE_OMNI_EARS_FAST_OFFLINE_UTT_CMVN");
    const bool   utt_cmvn = flush_lookahead && (utt_env != nullptr && utt_env[0] == '1');
    if (utt_cmvn) {
        std::vector<float>  all_lm(static_cast<size_t>(n_mels) * static_cast<size_t>(T10), 0.0f);
        std::vector<double> sum1(static_cast<size_t>(n_mels), 0.0);
        std::vector<double> sum2(static_cast<size_t>(n_mels), 0.0);
        int                 nz_cnt = 0;
        for (int t = 0; t < T10; ++t) {
            const size_t tu = static_cast<size_t>(t);
            fft_in.fill(0.0f);
            const float * f = x_cat.data() + tu * static_cast<size_t>(cfg_.hop_length);
            for (int i = 0; i < cfg_.win_length; ++i) {
                fft_in[static_cast<size_t>(pad_l + i)] = f[i] * cfg_.window[static_cast<size_t>(i)];
            }
            rfft512_power(fft_in.data(), pwr.data());
            for (int m = 0; m < n_mels; ++m) {
                const float * fb_row = cfg_.mel_fb.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
                float         acc    = 0.0f;
                for (int k = mel_k0_[static_cast<size_t>(m)]; k < mel_k1_[static_cast<size_t>(m)]; ++k) {
                    acc += pwr[static_cast<size_t>(k)] * fb_row[k];
                }
                const float lm                                                  = std::log(std::max(acc, 1e-6f));
                all_lm[static_cast<size_t>(m) * static_cast<size_t>(T10) + tu] = lm;
                if (nonzero_f[tu]) {
                    sum1[static_cast<size_t>(m)] += static_cast<double>(lm);
                    sum2[static_cast<size_t>(m)] += static_cast<double>(lm) * static_cast<double>(lm);
                }
            }
            if (nonzero_f[tu]) ++nz_cnt;
        }
        const double denom = static_cast<double>(std::max(nz_cnt, 1));
        for (int m = 0; m < n_mels; ++m) {
            const double mean = (nz_cnt > 0) ? (sum1[static_cast<size_t>(m)] / denom) : static_cast<double>(kCmvnPriorMean);
            const double var  = (nz_cnt > 0) ? std::max(sum2[static_cast<size_t>(m)] / denom - mean * mean, 0.25) : static_cast<double>(kCmvnPriorVar);
            const float  inv  = 1.0f / static_cast<float>(std::sqrt(var + 1e-5));
            const float  mf   = static_cast<float>(mean);
            for (int t = 0; t < T10; ++t) {
                if (nonzero_f[static_cast<size_t>(t)]) {
                    out_mel[static_cast<size_t>(m) * static_cast<size_t>(T10) + static_cast<size_t>(t)] =
                        (all_lm[static_cast<size_t>(m) * static_cast<size_t>(T10) + static_cast<size_t>(t)] - mf) * inv;
                }
            }
        }
        return;
    }

    const bool  legacy    = use_legacy_agc();
    const float min_sp_e2 = legacy ? 1e-7f : kMinSpeechE2;
    const float max_gain  = legacy ? 12.0f : kMaxAgcGain;
    for (int t = 0; t < T10; ++t) {
        const size_t tu       = static_cast<size_t>(t);
        const bool   speech_f = (e_rob[tu] >= min_sp_e2) && (e_rob[tu] >= kSnrGateRatio * noise_seq[tu]);
        if (speech_f) {
            rms_w  = alpha_rms_ * rms_w + 1.0f;
            rms_e2 = alpha_rms_ * rms_e2 + frame_e2[tu];
        }
        const float cur_rms = std::sqrt(std::max(rms_e2 / std::max(rms_w, 1.0f), 1e-10f));
        const float g_rms   = std::clamp(0.08f / std::max(cur_rms, 1e-5f), 1.0f, max_gain);
        const float g_pk    = std::max(0.95f / std::max(frame_pk[tu], 1e-6f), 1.0f);
        const float gain    = legacy ? (speech_f ? std::min(g_rms, g_pk) : 1.0f) : std::min(g_rms, g_pk);

        fft_in.fill(0.0f);
        const float * f = x_cat.data() + tu * static_cast<size_t>(cfg_.hop_length);
        for (int i = 0; i < cfg_.win_length; ++i) {
            fft_in[static_cast<size_t>(pad_l + i)] = f[i] * gain * cfg_.window[static_cast<size_t>(i)];
        }
        rfft512_power(fft_in.data(), pwr.data());

        for (int m = 0; m < n_mels; ++m) {
            const float * fb_row = cfg_.mel_fb.data() + static_cast<size_t>(m) * static_cast<size_t>(n_bins);
            const int     k0     = mel_k0_[static_cast<size_t>(m)];
            const int     k1     = mel_k1_[static_cast<size_t>(m)];
            float         acc    = 0.0f;
            for (int k = k0; k < k1; ++k) {
                acc += pwr[static_cast<size_t>(k)] * fb_row[k];
            }
            log_mel[static_cast<size_t>(m)] = std::log(std::max(acc, 1e-6f));
        }

        if (speech_f) {
            mel_w = alpha_cmvn_ * mel_w + 1.0f;
            for (int m = 0; m < n_mels; ++m) {
                const float lm                       = log_mel[static_cast<size_t>(m)];
                state.mel_m1[static_cast<size_t>(m)] = alpha_cmvn_ * state.mel_m1[static_cast<size_t>(m)] + lm;
                state.mel_m2[static_cast<size_t>(m)] = alpha_cmvn_ * state.mel_m2[static_cast<size_t>(m)] + lm * lm;
            }
        }

        const float mw = std::max(mel_w, 1.0f);
        if (nonzero_f[tu]) {
            for (int m = 0; m < n_mels; ++m) {
                const float mean = state.mel_m1[static_cast<size_t>(m)] / mw;
                const float var  = std::max(state.mel_m2[static_cast<size_t>(m)] / mw - mean * mean, 0.25f);
                const float val  = (log_mel[static_cast<size_t>(m)] - mean) / std::sqrt(var + 1e-5f);
                out_mel[static_cast<size_t>(m) * static_cast<size_t>(T10) + tu] = val;
            }
        }
    }

    state.rms_w  = rms_w;
    state.rms_e2 = rms_e2;
    state.mel_w  = mel_w;
}

}  // namespace transcribe::omni_ears_fast