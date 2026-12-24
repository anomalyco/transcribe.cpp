// arch/omni_ears_fast/weights.h - Omni-Ears Fast tensor & hparam contract.
#pragma once

#include "transcribe.h"

#include <cstdint>
#include <string>
#include <vector>

struct gguf_context;
struct ggml_context;
struct ggml_tensor;

namespace transcribe::omni_ears_fast {

enum class TdtCtxMode {
    None,          // Stage-1: h_tdt_40ms = tdt_40ms_norm(h40)
    LinearRepeat,  // h_tdt_40ms = tdt_40ms_norm(h40 + tdt_40ms_ctx_proj(repeat_interleave(h_lifted, 2)))
    PairUnpack,    // Stage-2: h_tdt_40ms = tdt_40ms_norm(h40 + unpack_2x(tdt_40ms_ctx_proj(h_lifted)))
};

enum class DecodeHead {
    TDT,
    CTC,
};

struct OmniEarsFastHParams {
    int32_t vocab_size           = 32768;
    int32_t n_mels               = 128;
    int32_t d_model              = 1024;
    int32_t n_heads              = 16;
    int32_t n_kv_heads           = 4;
    int32_t head_dim             = 64;
    int32_t d_ff                 = 4096;
    float   act_cap              = 32.0f;
    int32_t conv_channels        = 256;
    int32_t conv_kernel          = 9;
    int32_t n_conformer_layers   = 8;
    int32_t n_transformer_layers = 16;
    int32_t n_offline_layers     = 4;
    int32_t inter_tx_idx         = 5;
    int32_t left_context_80ms    = 128;
    float   rms_norm_eps         = 1e-6f;
    float   rope_theta           = 10000.0f;

    // Causal frontend parameters
    int32_t fe_sample_rate       = 16000;
    int32_t fe_n_fft             = 512;
    int32_t fe_win_length        = 400;
    int32_t fe_hop_length        = 160;
    int32_t stft_left_pad        = 200;

    // Heads & modes
    bool       use_40ms_ctc       = true;
    bool       tie_self_cond_proj = true;
    bool       tdt_on_40ms        = true;
    TdtCtxMode tdt_ctx_mode       = TdtCtxMode::None;
    DecodeHead default_head       = DecodeHead::TDT;

    // TDT decoder parameters
    int32_t              tdt_pred_dim   = 640;
    int32_t              tdt_joint_dim  = 640;
    int32_t              tdt_n_layers   = 2;
    int32_t              tdt_vocab_size = 32768;  // defaults to vocab_size when the GGUF key is absent
    int32_t              tdt_n_special  = 23;     // defaults to n_special when the GGUF key is absent
    std::vector<int32_t> tdt_durations  = { 0, 1, 2, 3, 4, 8 };

    // Optional single-pass batched AED rescorer. n_layers == 0 keeps legacy GGUFs and decoding unchanged.
    int32_t rescorer_n_layers   = 0;
    int32_t rescorer_d_model    = 768;
    int32_t rescorer_n_heads    = 12;
    int32_t rescorer_n_kv_heads = 4;
    int32_t rescorer_d_ff       = 2048;
    int32_t rescorer_vocab_size = 32768;  // defaults to tdt_vocab_size when the GGUF key is absent
    float   rescorer_alpha      = 0.5f;
    float   rescorer_len_penalty = 0.6f;

    // Special token IDs
    int32_t blank_id  = 0;
    int32_t bos_id    = 1;
    int32_t eos_id    = 2;
    int32_t n_special = 23;

    int32_t n_stream_tx_layers() const {
        return n_transformer_layers - n_offline_layers;
    }

    int32_t lookahead_samples() const {
        return (fe_win_length - fe_hop_length) - stft_left_pad;
    }
};

struct SwiGLUWeights {
    ggml_tensor * w1_w = nullptr;  // [d_model, d_ff]
    ggml_tensor * w3_w = nullptr;  // [d_model, d_ff]
    ggml_tensor * w2_w = nullptr;  // [d_ff, d_model]
};

struct ConformerBlockWeights {
    ggml_tensor * norm_ff1_w  = nullptr;  // [d_model]
    SwiGLUWeights ff1;
    ggml_tensor * norm_attn_w = nullptr;  // [d_model]
    ggml_tensor * q_proj_w    = nullptr;  // [d_model, n_heads * head_dim]
    ggml_tensor * kv_proj_w   = nullptr;  // [d_model, 2 * n_kv_heads * head_dim]
    ggml_tensor * q_norm_w    = nullptr;  // [head_dim]
    ggml_tensor * k_norm_w    = nullptr;  // [head_dim]
    ggml_tensor * wo_w        = nullptr;  // [d_model, d_model]
    ggml_tensor * norm_conv_w = nullptr;  // [d_model]
    ggml_tensor * conv_pw1_w  = nullptr;  // [d_model, 2 * d_model]
    ggml_tensor * conv_dw_w   = nullptr;  // [conv_kernel, 1, d_model]
    ggml_tensor * conv_dw_b   = nullptr;  // [d_model]
    ggml_tensor * conv_norm_w = nullptr;  // [d_model]
    ggml_tensor * conv_pw2_w  = nullptr;  // [d_model, d_model]
    ggml_tensor * norm_ff2_w  = nullptr;  // [d_model]
    SwiGLUWeights ff2;
};

struct TransformerBlockWeights {
    ggml_tensor * norm_attn_w = nullptr;  // [d_model]
    ggml_tensor * q_proj_w    = nullptr;  // [d_model, n_heads * head_dim]
    ggml_tensor * kv_proj_w   = nullptr;  // [d_model, 2 * n_kv_heads * head_dim]
    ggml_tensor * q_norm_w    = nullptr;  // [head_dim]
    ggml_tensor * k_norm_w    = nullptr;  // [head_dim]
    ggml_tensor * wo_w        = nullptr;  // [d_model, d_model]
    ggml_tensor * norm_ff_w   = nullptr;  // [d_model]
    SwiGLUWeights ff;
};

struct LstmLayerWeights {
    ggml_tensor * wx_w = nullptr;  // [tdt_pred_dim, 4 * tdt_pred_dim]
    ggml_tensor * wh_w = nullptr;  // [tdt_pred_dim, 4 * tdt_pred_dim]
    ggml_tensor * bias = nullptr;  // [4 * tdt_pred_dim] (b_ih + b_hh)
};

struct RescorerLayerWeights {
    ggml_tensor * norm_sa_w   = nullptr;
    ggml_tensor * sa_q_w      = nullptr;  // [rescorer_d_model, n_heads * head_dim]
    ggml_tensor * sa_kv_w     = nullptr;  // [rescorer_d_model, 2 * n_kv_heads * head_dim]
    ggml_tensor * sa_q_norm_w = nullptr;  // [head_dim]
    ggml_tensor * sa_k_norm_w = nullptr;  // [head_dim]
    ggml_tensor * sa_wo_w     = nullptr;
    ggml_tensor * norm_ca_w   = nullptr;
    ggml_tensor * ca_q_w      = nullptr;
    ggml_tensor * ca_kv_w     = nullptr;  // [d_enc, 2 * n_kv_heads * head_dim]
    ggml_tensor * ca_q_norm_w = nullptr;  // [head_dim]
    ggml_tensor * ca_k_norm_w = nullptr;  // [head_dim]
    ggml_tensor * ca_wo_w     = nullptr;
    ggml_tensor * norm_ff_w   = nullptr;
    SwiGLUWeights ff;
};

struct AedRescorerWeights {
    ggml_tensor * tok_emb_w = nullptr;  // [rescorer_d_model, rescorer_vocab_size]
    std::vector<RescorerLayerWeights> layers;
    ggml_tensor * norm_w    = nullptr;
    ggml_tensor * lm_head_w = nullptr;  // optional; ties to tok_emb_w when absent
};

struct OmniEarsFastWeights {
    // Subsampling 4x
    ggml_tensor * sub_conv1_w    = nullptr;  // [3, 3, 1, conv_channels]
    ggml_tensor * sub_conv1_b    = nullptr;  // [conv_channels]
    ggml_tensor * sub_dw2_w      = nullptr;  // [3, 3, 1, conv_channels]
    ggml_tensor * sub_dw2_b      = nullptr;  // [conv_channels]
    ggml_tensor * sub_pw2_w      = nullptr;  // [1, 1, conv_channels, conv_channels]
    ggml_tensor * sub_pw2_b      = nullptr;  // [conv_channels]
    ggml_tensor * sub_out_proj_w = nullptr;  // [conv_channels * f_out, d_model]
    ggml_tensor * sub_norm_w     = nullptr;  // [d_model]

    // Conformer @ 40 ms
    std::vector<ConformerBlockWeights> conf_blocks;

    // Downsampler 40 ms -> 80 ms + LosslessPairPack80ms
    ggml_tensor * down80_conv_w      = nullptr;  // [3, d_model, d_model]
    ggml_tensor * down80_conv_b      = nullptr;  // [d_model]
    ggml_tensor * down80_pair_norm_w = nullptr;  // [2 * d_model]
    ggml_tensor * down80_pair_fc1_w  = nullptr;  // [2 * d_model, 2 * d_model]
    ggml_tensor * down80_pair_fc2_w  = nullptr;  // [2 * d_model, d_model]
    ggml_tensor * down80_norm_w      = nullptr;  // [d_model]

    // Transformer++ @ 80 ms
    std::vector<TransformerBlockWeights> tx_blocks;

    // Final norm, CTC head, self-cond, multi-tap lifter, 40ms CTC fuse, TDT 40ms norm/ctx
    ggml_tensor * final_norm_w      = nullptr;  // [d_model]
    ggml_tensor * ctc_head_w        = nullptr;  // [d_model, vocab_size]
    ggml_tensor * ctc_head_w_t      = nullptr;  // [vocab_size, d_model] pre-transposed at load for self-cond (0 scratch!)
    ggml_tensor * ctc_head_b        = nullptr;  // [vocab_size]
    ggml_tensor * self_cond_scale   = nullptr;  // [1] F32 (optional if tied)
    ggml_tensor * self_cond_proj_w  = nullptr;  // [vocab_size, d_model] (optional if untied)
    ggml_tensor * lifter_proj_w     = nullptr;  // [4 * d_model, d_model]
    ggml_tensor * lifter_norm_w     = nullptr;  // [d_model]
    ggml_tensor * ctc_40ms_linear_w = nullptr;  // [2 * d_model, d_model] (optional)
    ggml_tensor * ctc_40ms_norm_w   = nullptr;  // [d_model] (optional)
    ggml_tensor * tdt_40ms_norm_w   = nullptr;  // [d_model]
    ggml_tensor * tdt_40ms_ctx_w    = nullptr;  // [d_model, d_model] (LinearRepeat) or [d_model, 2*d_model] (PairUnpack)

    // FastTDTHead
    ggml_tensor *                 tdt_pred_emb_w  = nullptr;  // [tdt_pred_dim, tdt_vocab_size]
    std::vector<LstmLayerWeights> tdt_lstm;
    ggml_tensor *                 tdt_enc_proj_w  = nullptr;  // [d_model, tdt_joint_dim]
    ggml_tensor *                 tdt_enc_proj_b  = nullptr;  // [tdt_joint_dim]
    ggml_tensor *                 tdt_pred_proj_w = nullptr;  // [tdt_pred_dim, tdt_joint_dim]
    ggml_tensor *                 tdt_pred_proj_b = nullptr;  // [tdt_joint_dim]
    ggml_tensor *                 tdt_out_tok_w   = nullptr;  // [tdt_joint_dim, tdt_vocab_size]
    ggml_tensor *                 tdt_out_tok_b   = nullptr;  // [tdt_vocab_size]
    ggml_tensor *                 tdt_out_dur_w   = nullptr;  // [tdt_joint_dim, n_durations]
    ggml_tensor *                 tdt_out_dur_b   = nullptr;  // [n_durations]

    // Optional AED rescorer (empty when hp.rescorer_n_layers == 0).
    AedRescorerWeights rescorer;
};

transcribe_status read_omni_ears_fast_hparams(const gguf_context * gguf, OmniEarsFastHParams & hp);
transcribe_status build_omni_ears_fast_weights(ggml_context *              ctx_meta,
                                               const OmniEarsFastHParams & hp,
                                               OmniEarsFastWeights &       weights);

}  // namespace transcribe::omni_ears_fast