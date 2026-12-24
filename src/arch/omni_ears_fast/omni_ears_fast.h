// arch/omni_ears_fast/omni_ears_fast.h - internal model & streaming session types.
#pragma once

#include "decoder.h"
#include "frontend.h"
#include "rescorer.h"
#include "transcribe-backend.h"
#include "transcribe-load-common.h"
#include "transcribe-model.h"
#include "transcribe-session.h"
#include "transcribe-tokenizer.h"
#include "weights.h"

#include <memory>
#include <optional>
#include <vector>

namespace transcribe::omni_ears_fast {

void apply_family_invariants(transcribe_model & model);

struct OmniEarsFastModel final : public transcribe_model {
    Tokenizer                   tok;
    OmniEarsFastHParams         hparams;
    OmniEarsFastWeights         weights;
    ggml_context *              ctx_meta = nullptr;
    BackendPlan                 plan;
    load_common::WeightStorage  weight_storage;
    std::optional<CausalFrontend> frontend;
    HostTdtDecoder              tdt_decoder;
    BatchedAedRescorer          aed_rescorer;
    float                       self_cond_scale_val = 0.0f;
    ggml_context *              ctc_wt_ctx          = nullptr;
    ggml_backend_buffer_t       ctc_wt_buf          = nullptr;

    ~OmniEarsFastModel() override;
    const Tokenizer * tokenizer() const override { return &tok; }
};

struct StreamEncoderCarry {
    CausalFrontendState             frontend;
    std::vector<float>              sub_c1;       // [n_mels]
    std::vector<float>              sub_c2;       // [conv_channels * f1]
    std::vector<std::vector<float>> conf_k;       // [n_conf][T_kv * kv_dim]
    std::vector<std::vector<float>> conf_v;       // [n_conf][T_kv * kv_dim]
    std::vector<int>                conf_kv_len;  // [n_conf]
    std::vector<std::vector<float>> conf_conv;    // [n_conf][(conv_k-1) * d_model]
    std::vector<float>              down_carry;   // [d_model]
    std::vector<std::vector<float>> tx_k;         // [n_stream_tx][T_kv * kv_dim]
    std::vector<std::vector<float>> tx_v;         // [n_stream_tx][T_kv * kv_dim]
    std::vector<int>                tx_kv_len;    // [n_stream_tx]
    std::vector<float>              lifter_prev;  // [d_model]
    bool                            has_lifter_prev = false;
    int                             pos40           = 0;
    int                             pos80           = 0;
    bool                            started         = false;
};

struct OmniEarsFastSession final : public transcribe_session {
    bool                 encoder_use_flash = true;
    DecodeHead           decode_head       = DecodeHead::TDT;
    std::vector<float>   mel_buf;
    std::vector<float>   tdt_feat_buf;
    std::vector<float>   ctc_logits_buf;
    std::vector<TdtToken> raw_tokens;

    // Streaming state
    StreamEncoderCarry   stream_enc;
    TdtStreamState       stream_tdt;
    std::vector<float>   stream_pending_pcm;
    std::vector<float>   stream_all_pcm;  // <= 30 s audio cache (~1.9 MB) for ~12ms GPU full-bidirectional PTT finalize!
    std::vector<float>   stream_all_tdt_feats;  // for optional end-of-utterance vocabulary rescoring
    // Cached streaming taps for zero-recompute cascaded 4-layer bidirectional refinement on PTT release!
    std::vector<float>   stream_h40_all;
    std::vector<float>   stream_tap_early_all;
    std::vector<float>   stream_tap_mid_all;
    std::vector<float>   stream_h80_all;
    int                  stream_total_t80 = 0;
    int                  stream_ctc_prev_id = -1;
    int                  stream_total_t40 = 0;
    int64_t              stream_total_samples = 0;
    std::vector<std::string> stream_vocab;
    float                stream_vocab_boost = 1.5f;
    std::string          stream_language;

    ~OmniEarsFastSession() override = default;
};

}  // namespace transcribe::omni_ears_fast