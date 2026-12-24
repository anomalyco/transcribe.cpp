// arch/omni_ears_fast/encoder.h - Unified causal streaming & offline encoder graph builder.
#pragma once

#include "ggml.h"
#include "weights.h"

#include <vector>

namespace transcribe::omni_ears_fast {

struct EncoderBuild {
    // Inputs
    ggml_tensor *              mel_in          = nullptr;  // [T10, n_mels, 1, 1] F32
    ggml_tensor *              sub_c1_in       = nullptr;  // [1, n_mels, 1, 1] F32
    ggml_tensor *              sub_c2_in       = nullptr;  // [1, f1, conv_ch, 1] F32
    ggml_tensor *              pos40_in        = nullptr;  // [T40] I32
    ggml_tensor *              pos80_in        = nullptr;  // [T80] I32
    ggml_tensor *              mask40_in       = nullptr;  // [T_k40, T40, 1, 1] F16 (nullable)
    ggml_tensor *              mask80_stream_in = nullptr; // [T_k80, T80, 1, 1] F16 (nullable)
    ggml_tensor *              down_carry_in   = nullptr;  // [1, d_model] F32
    ggml_tensor *              lifter_prev_in  = nullptr;  // [d_model, 1] F32
    std::vector<ggml_tensor *> conf_k_in;                  // [n_conf] [kv_dim, kv_len] F32 (nullable if len==0)
    std::vector<ggml_tensor *> conf_v_in;                  // [n_conf] [kv_dim, kv_len] F32
    std::vector<ggml_tensor *> conf_conv_in;               // [n_conf] [conv_k-1, d_model] F32
    std::vector<ggml_tensor *> tx_k_in;                    // [n_stream_tx] [kv_dim, kv_len] F32
    std::vector<ggml_tensor *> tx_v_in;                    // [n_stream_tx] [kv_dim, kv_len] F32

    // Outputs
    ggml_tensor *              h_tdt_40ms_out  = nullptr;  // [d_model, T40] F32
    ggml_tensor *              h_lifted_out    = nullptr;  // [d_model, T80] F32 (for CompactAEDRescorer4L)
    ggml_tensor *              ctc_logits_out  = nullptr;  // [vocab_size, T40 or T80] F32 (nullable)
    ggml_tensor *              new_sub_c1_out  = nullptr;  // [1, n_mels, 1, 1]
    ggml_tensor *              new_sub_c2_out  = nullptr;  // [1, f1, conv_ch, 1]
    ggml_tensor *              new_down_carry_out = nullptr;  // [1, d_model]
    ggml_tensor *              new_lifter_prev_out = nullptr; // [d_model, 1]
    // Cached stream taps for zero-recompute cascaded 4-layer bidirectional offline refinement on PTT release!
    ggml_tensor *              h40_out             = nullptr;  // [d_model, T40]
    ggml_tensor *              h_tap_early_out     = nullptr;  // [d_model, T80]
    ggml_tensor *              h_tap_mid_out       = nullptr;  // [d_model, T80]
    ggml_tensor *              h80_stream_out      = nullptr;  // [d_model, T80]
    std::vector<ggml_tensor *> new_conf_k_out;
    std::vector<ggml_tensor *> new_conf_v_out;
    std::vector<ggml_tensor *> new_conf_conv_out;
    std::vector<ggml_tensor *> new_tx_k_out;
    std::vector<ggml_tensor *> new_tx_v_out;

    ggml_cgraph * graph = nullptr;
    int           t40   = 0;
    int           t80   = 0;
    bool          ran_tx = false;
};

struct EncoderGraphOptions {
    int              t10              = 0;
    bool             streaming        = false;
    bool             run_offline_tail = false;
    bool             compute_ctc      = false;
    bool             use_flash        = true;
    bool             need_mask40      = false;
    bool             need_mask80      = false;
    float            self_cond_scale  = 0.0f;
    std::vector<int> conf_kv_lens;  // empty in offline mode; size n_conf in streaming
    std::vector<int> tx_kv_lens;    // empty in offline mode; size n_stream_tx in streaming
};

EncoderBuild build_encoder_graph(ggml_context *              ctx,
                                 const OmniEarsFastWeights & weights,
                                 const OmniEarsFastHParams & hp,
                                 const EncoderGraphOptions & opts);

// Fill block-causal sliding-window F16 attention mask [T_k, T_q] (row-major q * T_k + k).
void fill_block_causal_mask_f16(ggml_fp16_t * out,
                                int           t_len,
                                int           chunk_frames,
                                int           left_context_chunks);

struct OfflineRefineBuild {
    ggml_tensor * h40_in         = nullptr;  // [d_model, T40] F32
    ggml_tensor * tap_early_in   = nullptr;  // [d_model, T80] F32
    ggml_tensor * tap_mid_in     = nullptr;  // [d_model, T80] F32
    ggml_tensor * h80_stream_in  = nullptr;  // [d_model, T80] F32
    ggml_tensor * pos80_in       = nullptr;  // [T80] I32
    ggml_tensor * h_tdt_40ms_out = nullptr;  // [d_model, T40] F32
    ggml_cgraph * graph          = nullptr;
};

// Runs ONLY the top n_offline_layers bidirectional Transformer++ layers + Lifter + pair_unpack
// over cached streaming taps (~10 ms GPU / ~45 ms CPU on Hex push-to-talk release!).
OfflineRefineBuild build_offline_refine_graph(ggml_context *              ctx,
                                              const OmniEarsFastWeights & weights,
                                              const OmniEarsFastHParams & hp,
                                              int                         t40,
                                              int                         t80,
                                              bool                        use_flash);

// Fill rectangular streaming chunk-1 causal sliding-window F16 mask [kvl + t_q, t_q].
void fill_stream_causal_mask_f16(ggml_fp16_t * out,
                                 int           kv_len,
                                 int           t_q,
                                 int           chunk_frames,
                                 int           left_context_frames);

}  // namespace transcribe::omni_ears_fast