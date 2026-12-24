// arch/omni_ears_fast/frontend.h - Exact Causal 128-Mel + SNR-Gated EMA AGC + EMA CMVN Frontend.
#pragma once

#include <cstdint>
#include <vector>

namespace transcribe::omni_ears_fast {

struct CausalFrontendConfig {
    int   sample_rate   = 16000;
    int   n_fft         = 512;
    int   win_length    = 400;
    int   hop_length    = 160;
    int   n_mels        = 128;
    int   stft_left_pad = 200;
    float tau_rms_s     = 1.0f;
    float tau_cmvn_s    = 2.0f;
    std::vector<float> window;      // [win_length]
    std::vector<float> mel_fb;      // [n_mels * (n_fft/2 + 1)] row-major [mel, bin]
};

struct CausalFrontendState {
    std::vector<float> pcm_tail;
    float              rms_e2   = 0.0f;
    float              rms_w    = 0.0f;
    float              noise_e2 = 1e-9f;
    float              prev_e2  = 1e-9f;
    std::vector<float> mel_m1;  // [n_mels]
    std::vector<float> mel_m2;  // [n_mels]
    float              mel_w    = 0.0f;
};

class CausalFrontend {
  public:
    explicit CausalFrontend(CausalFrontendConfig cfg);

    CausalFrontendState init_state() const;

    // Process PCM chunk with exact causal state parity vs CausalLogMelEMA128Frontend.forward_causal().
    // out_mel is written in ggml-ready [n_mels, T10] row-major layout (ne[0]=T10, ne[1]=n_mels)
    // so element (m, t) is at out_mel[m * T10 + t].
    void process(const float *         pcm,
                 int                   n_samples,
                 CausalFrontendState & state,
                 bool                  flush_lookahead,
                 std::vector<float> &  out_mel,
                 int &                 out_t10) const;

    int lookahead_samples() const { return (cfg_.win_length - cfg_.hop_length) - cfg_.stft_left_pad; }
    int n_mels() const { return cfg_.n_mels; }

  private:
    CausalFrontendConfig cfg_;
    std::vector<int>     mel_k0_;
    std::vector<int>     mel_k1_;
    float                alpha_rms_        = 0.0f;
    float                alpha_cmvn_       = 0.0f;
    float                noise_alpha_dn8_  = 0.0f;
    float                noise_alpha_up8_  = 0.0f;
    static constexpr float kSnrGateRatio   = 6.31f;
    static constexpr float kMinSpeechE2    = 1e-8f;
    static constexpr float kMaxAgcGain     = 100.0f;
    static constexpr float kRmsPriorW      = 2.0f;
    static constexpr float kRmsPriorE2     = 0.08f * 0.08f;
    static constexpr float kCmvnPriorW     = 25.0f;
    static constexpr float kCmvnPriorMean  = -4.0f;
    static constexpr float kCmvnPriorVar   = 4.0f;
};

}  // namespace transcribe::omni_ears_fast