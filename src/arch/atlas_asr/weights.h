// arch/atlas_asr/weights.h - Atlas FastConformer tensor and hparam contract.
#pragma once

#include "transcribe.h"

#include <cstdint>
#include <string>
#include <vector>

struct gguf_context;
struct ggml_context;
struct ggml_tensor;

namespace transcribe::atlas_asr {

struct AtlasAsrHParams {
    int32_t vocab_size = 0;
    int32_t d_model = 0;
    int32_t enc_n_layers = 0;
    int32_t dec_n_layers = 0;
    int32_t n_heads = 0;
    int32_t head_dim = 0;
    int32_t d_ff = 0;
    int32_t conv_channels = 0;
    int32_t conv_kernel = 0;
    int32_t max_tokens = 0;
    float rms_norm_eps = 0.0f;
    float rope_theta = 0.0f;

    int32_t fe_num_mels = 0;
    int32_t fe_sample_rate = 0;
    int32_t fe_n_fft = 0;
    int32_t fe_win_length = 0;
    int32_t fe_hop_length = 0;
    float fe_log_clamp_min = 0.0f;
    std::string fe_window;
    std::string fe_normalize;
    std::string fe_pad_mode;

    int32_t blank_id = 0;
    int32_t bos_id = 1;
    int32_t eos_id = 2;
    int32_t lang_auto_id = 3;
    int32_t lang_en_id = 4;
    int32_t lang_zh_id = 5;
    int32_t pad_id = 6;
};

struct AtlasAsrFFN {
    ggml_tensor * norm_w = nullptr;
    ggml_tensor * w12_w = nullptr;
    ggml_tensor * w3_w = nullptr;
};

struct AtlasAsrEncBlock {
    ggml_tensor * norm_ff1_w = nullptr;
    AtlasAsrFFN ff1;
    ggml_tensor * norm_attn_w = nullptr;
    ggml_tensor * qkv_w = nullptr;
    ggml_tensor * q_norm_w = nullptr;
    ggml_tensor * k_norm_w = nullptr;
    ggml_tensor * wo_w = nullptr;
    ggml_tensor * norm_conv_w = nullptr;
    ggml_tensor * conv_pw1_w = nullptr;
    ggml_tensor * conv_dw_w = nullptr;
    ggml_tensor * conv_dw_b = nullptr;
    ggml_tensor * conv_norm_w = nullptr;
    ggml_tensor * conv_pw2_w = nullptr;
    ggml_tensor * norm_ff2_w = nullptr;
    AtlasAsrFFN ff2;
};

struct AtlasAsrDecBlock {
    ggml_tensor * norm_sa_w = nullptr;
    ggml_tensor * sa_qkv_w = nullptr;
    ggml_tensor * sa_wo_w = nullptr;
    ggml_tensor * norm_ca_w = nullptr;
    ggml_tensor * ca_q_w = nullptr;
    ggml_tensor * ca_kv_w = nullptr;
    ggml_tensor * ca_wo_w = nullptr;
    ggml_tensor * norm_ff_w = nullptr;
    AtlasAsrFFN ffn;
};

struct AtlasAsrWeights {
    ggml_tensor * mel_filterbank = nullptr;
    ggml_tensor * window = nullptr;

    ggml_tensor * sub_conv1_w = nullptr;
    ggml_tensor * sub_conv1_b = nullptr;
    ggml_tensor * sub_dw2_w = nullptr;
    ggml_tensor * sub_dw2_b = nullptr;
    ggml_tensor * sub_pw2_w = nullptr;
    ggml_tensor * sub_pw2_b = nullptr;
    ggml_tensor * sub_out_proj_w = nullptr;
    ggml_tensor * sub_norm_w = nullptr;

    std::vector<AtlasAsrEncBlock> enc_blocks;
    ggml_tensor * enc_norm_w = nullptr;
    ggml_tensor * ctc_head_w = nullptr;
    ggml_tensor * ctc_head_b = nullptr;

    ggml_tensor * tok_emb_w = nullptr;
    std::vector<AtlasAsrDecBlock> dec_blocks;
    ggml_tensor * dec_norm_w = nullptr;
};

transcribe_status read_atlas_asr_hparams(const gguf_context * gguf, AtlasAsrHParams & hp);
transcribe_status build_atlas_asr_weights(ggml_context * ctx_meta, const AtlasAsrHParams & hp, AtlasAsrWeights & weights);

}  // namespace transcribe::atlas_as
