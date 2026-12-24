// arch/omni_ears_fast/weights.cpp - GGUF KV and tensor validation for Omni-Ears Fast.
#include "weights.h"

#include "ggml.h"
#include "gguf.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-weights-util.h"

#include <cmath>
#include <string>

namespace transcribe::omni_ears_fast {
namespace {

constexpr const char * kTag = "omni_ears_fast";

#define GET_F32(slot, name, ...)                                                                         \
    do {                                                                                                 \
        ggml_tensor * t_ = weights::find_tensor(ctx_meta, (name), { GGML_TYPE_F32 }, { __VA_ARGS__ }, kTag); \
        if (t_ == nullptr) return TRANSCRIBE_ERR_GGUF;                                                   \
        (slot) = t_;                                                                                     \
    } while (0)

#define GET_LIN(slot, name, ...)                                                                                     \
    do {                                                                                                             \
        ggml_tensor * t_ =                                                                                           \
            weights::find_tensor(ctx_meta, (name), { TRANSCRIBE_QUANT_LINEAR_TYPES }, { __VA_ARGS__ }, kTag);        \
        if (t_ == nullptr) return TRANSCRIBE_ERR_GGUF;                                                               \
        (slot) = t_;                                                                                                 \
    } while (0)

#define GET_CONV(slot, name, ...)                                                                                   \
    do {                                                                                                            \
        ggml_tensor * t_ =                                                                                          \
            weights::find_tensor(ctx_meta, (name), { TRANSCRIBE_QUANT_CONV_TYPES }, { __VA_ARGS__ }, kTag);         \
        if (t_ == nullptr) return TRANSCRIBE_ERR_GGUF;                                                              \
        (slot) = t_;                                                                                                \
    } while (0)

transcribe_status load_swiglu(ggml_context * ctx_meta, const std::string & p, int d, int d_ff, SwiGLUWeights & w) {
    GET_LIN(w.w1_w, (p + ".w1.weight").c_str(), d, d_ff);
    GET_LIN(w.w3_w, (p + ".w3.weight").c_str(), d, d_ff);
    GET_LIN(w.w2_w, (p + ".w2.weight").c_str(), d_ff, d);
    return TRANSCRIBE_OK;
}

transcribe_status load_conf_block(ggml_context *              ctx_meta,
                                  int                         i,
                                  const OmniEarsFastHParams & hp,
                                  ConformerBlockWeights &     b) {
    const std::string p      = "conf." + std::to_string(i);
    const int         d      = hp.d_model;
    const int         q_dim  = hp.n_heads * hp.head_dim;
    const int         kv_dim = hp.n_kv_heads * hp.head_dim;

    GET_F32(b.norm_ff1_w, (p + ".norm_ff1.weight").c_str(), d);
    if (auto st = load_swiglu(ctx_meta, p + ".ff1", d, hp.d_ff, b.ff1); st != TRANSCRIBE_OK) return st;
    GET_F32(b.norm_attn_w, (p + ".norm_attn.weight").c_str(), d);
    GET_LIN(b.q_proj_w, (p + ".q_proj.weight").c_str(), d, q_dim);
    GET_LIN(b.kv_proj_w, (p + ".kv_proj.weight").c_str(), d, 2 * kv_dim);
    GET_F32(b.q_norm_w, (p + ".q_norm.weight").c_str(), hp.head_dim);
    GET_F32(b.k_norm_w, (p + ".k_norm.weight").c_str(), hp.head_dim);
    GET_LIN(b.wo_w, (p + ".wo.weight").c_str(), q_dim, d);

    GET_F32(b.norm_conv_w, (p + ".norm_conv.weight").c_str(), d);
    GET_LIN(b.conv_pw1_w, (p + ".conv_pw1.weight").c_str(), d, 2 * d);
    GET_CONV(b.conv_dw_w, (p + ".conv_dw.weight").c_str(), hp.conv_kernel, 1, d);
    GET_F32(b.conv_dw_b, (p + ".conv_dw.bias").c_str(), d);
    GET_F32(b.conv_norm_w, (p + ".conv_norm.weight").c_str(), d);
    GET_LIN(b.conv_pw2_w, (p + ".conv_pw2.weight").c_str(), d, d);

    GET_F32(b.norm_ff2_w, (p + ".norm_ff2.weight").c_str(), d);
    return load_swiglu(ctx_meta, p + ".ff2", d, hp.d_ff, b.ff2);
}

transcribe_status load_tx_block(ggml_context *              ctx_meta,
                                int                         i,
                                const OmniEarsFastHParams & hp,
                                TransformerBlockWeights &   b) {
    const std::string p      = "tx." + std::to_string(i);
    const int         d      = hp.d_model;
    const int         q_dim  = hp.n_heads * hp.head_dim;
    const int         kv_dim = hp.n_kv_heads * hp.head_dim;

    GET_F32(b.norm_attn_w, (p + ".norm_attn.weight").c_str(), d);
    GET_LIN(b.q_proj_w, (p + ".q_proj.weight").c_str(), d, q_dim);
    GET_LIN(b.kv_proj_w, (p + ".kv_proj.weight").c_str(), d, 2 * kv_dim);
    GET_F32(b.q_norm_w, (p + ".q_norm.weight").c_str(), hp.head_dim);
    GET_F32(b.k_norm_w, (p + ".k_norm.weight").c_str(), hp.head_dim);
    GET_LIN(b.wo_w, (p + ".wo.weight").c_str(), q_dim, d);

    GET_F32(b.norm_ff_w, (p + ".norm_ff.weight").c_str(), d);
    return load_swiglu(ctx_meta, p + ".ff", d, hp.d_ff, b.ff);
}

transcribe_status load_rescorer_weights(ggml_context *              ctx_meta,
                                        const OmniEarsFastHParams & hp,
                                        AedRescorerWeights &        w) {
    if (hp.rescorer_n_layers == 0) return TRANSCRIBE_OK;
    const int r      = hp.rescorer_d_model;
    const int hd     = r / hp.rescorer_n_heads;
    const int q_dim  = hp.rescorer_n_heads * hd;
    const int kv_dim = hp.rescorer_n_kv_heads * hd;
    GET_LIN(w.tok_emb_w, "rescorer.tok_emb.weight", r, hp.rescorer_vocab_size);
    w.layers.resize(static_cast<size_t>(hp.rescorer_n_layers));
    for (int l = 0; l < hp.rescorer_n_layers; ++l) {
        const std::string p = "rescorer.layers." + std::to_string(l);
        auto &              b = w.layers[static_cast<size_t>(l)];
        GET_F32(b.norm_sa_w, (p + ".norm_sa.weight").c_str(), r);
        GET_LIN(b.sa_q_w, (p + ".sa_q.weight").c_str(), r, q_dim);
        GET_LIN(b.sa_kv_w, (p + ".sa_kv.weight").c_str(), r, 2 * kv_dim);
        GET_F32(b.sa_q_norm_w, (p + ".sa_q_norm.weight").c_str(), hd);
        GET_F32(b.sa_k_norm_w, (p + ".sa_k_norm.weight").c_str(), hd);
        GET_LIN(b.sa_wo_w, (p + ".sa_wo.weight").c_str(), q_dim, r);
        GET_F32(b.norm_ca_w, (p + ".norm_ca.weight").c_str(), r);
        GET_LIN(b.ca_q_w, (p + ".ca_q.weight").c_str(), r, q_dim);
        GET_LIN(b.ca_kv_w, (p + ".ca_kv.weight").c_str(), hp.d_model, 2 * kv_dim);
        GET_F32(b.ca_q_norm_w, (p + ".ca_q_norm.weight").c_str(), hd);
        GET_F32(b.ca_k_norm_w, (p + ".ca_k_norm.weight").c_str(), hd);
        GET_LIN(b.ca_wo_w, (p + ".ca_wo.weight").c_str(), q_dim, r);
        GET_F32(b.norm_ff_w, (p + ".norm_ff.weight").c_str(), r);
        if (auto st = load_swiglu(ctx_meta, p + ".ff", r, hp.rescorer_d_ff, b.ff); st != TRANSCRIBE_OK) return st;
    }
    GET_F32(w.norm_w, "rescorer.norm.weight", r);
    if (ggml_get_tensor(ctx_meta, "rescorer.lm_head.weight") != nullptr) {
        GET_LIN(w.lm_head_w, "rescorer.lm_head.weight", r, hp.rescorer_vocab_size);
    }
    return TRANSCRIBE_OK;
}

}  // namespace

namespace {
transcribe_status read_optional_dim_kv(const gguf_context * g,
                                       const char *         key,
                                       const char *         error_tag,
                                       int32_t              default_value,
                                       int32_t &            out) {
    int32_t value = default_value;
    auto r = read_int32_kv(g, key, value);
    if (r == KvResult::Ok || r == KvResult::Absent) {
        out = value;
        return TRANSCRIBE_OK;
    }
    // Dimension KVs are written as uint32 by gguf.Writer, while older converters used int32.
    uint32_t uvalue = 0;
    r = read_uint32_kv(g, key, uvalue);
    if (r == KvResult::BadType || (r == KvResult::Ok && uvalue > 0x7fffffffu)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: optional KV \"%s\" has wrong type or is out of range", error_tag, key);
        return TRANSCRIBE_ERR_GGUF;
    }
    out = (r == KvResult::Ok) ? static_cast<int32_t>(uvalue) : default_value;
    return TRANSCRIBE_OK;
}

transcribe_status read_optional_f32_kv(const gguf_context * g,
                                       const char *         key,
                                       float                default_value,
                                       float &              out) {
    float value = default_value;
    const auto r = read_float32_kv(g, key, value);
    if (r == KvResult::BadType) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s has wrong type", kTag, key);
        return TRANSCRIBE_ERR_GGUF;
    }
    out = value;
    return TRANSCRIBE_OK;
}
}  // namespace

transcribe_status read_omni_ears_fast_hparams(const gguf_context * g, OmniEarsFastHParams & h) {
    if (g == nullptr) return TRANSCRIBE_ERR_INVALID_ARG;

    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.vocab_size", kTag, h.vocab_size); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.d_model", kTag, h.d_model); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.n_heads", kTag, h.n_heads); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.n_kv_heads", kTag, h.n_kv_heads); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.d_ff", kTag, h.d_ff); st != TRANSCRIBE_OK) return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.conv_channels", kTag, h.conv_channels);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.conv_kernel", kTag, h.conv_kernel); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.n_conformer_layers", kTag, h.n_conformer_layers);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.n_transformer_layers", kTag, h.n_transformer_layers);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.n_offline_layers", kTag, h.n_offline_layers);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.left_context_80ms", kTag, h.left_context_80ms);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_f32_kv(g, "stt.omni_ears_fast.rms_norm_eps", kTag, h.rms_norm_eps);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_f32_kv(g, "stt.omni_ears_fast.rope_theta", kTag, h.rope_theta); st != TRANSCRIBE_OK)
        return st;

    {
        float cap = 32.0f;
        const auto r = read_float32_kv(g, "stt.omni_ears_fast.act_cap", cap);
        if (r == KvResult::BadType) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: stt.omni_ears_fast.act_cap has wrong type", kTag);
            return TRANSCRIBE_ERR_GGUF;
        }
        h.act_cap = cap;
    }

    if (auto st = read_required_u32_kv(g, "stt.frontend.num_mels", kTag, h.n_mels); st != TRANSCRIBE_OK) return st;
    if (auto st = read_required_u32_kv(g, "stt.frontend.sample_rate", kTag, h.fe_sample_rate); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.frontend.n_fft", kTag, h.fe_n_fft); st != TRANSCRIBE_OK) return st;
    if (auto st = read_required_u32_kv(g, "stt.frontend.win_length", kTag, h.fe_win_length); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.frontend.hop_length", kTag, h.fe_hop_length); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.frontend.stft_left_pad", kTag, h.stft_left_pad); st != TRANSCRIBE_OK)
        return st;

    if (auto st = read_optional_bool_kv(g, "stt.omni_ears_fast.use_40ms_ctc", kTag, true, h.use_40ms_ctc);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_bool_kv(g, "stt.omni_ears_fast.tie_self_cond_proj", kTag, true, h.tie_self_cond_proj);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_bool_kv(g, "stt.omni_ears_fast.tdt_on_40ms", kTag, true, h.tdt_on_40ms);
        st != TRANSCRIBE_OK)
        return st;

    std::string ctx_mode_s;
    if (auto st = read_optional_string_kv(g, "stt.omni_ears_fast.tdt_ctx_mode", kTag, "none", ctx_mode_s);
        st != TRANSCRIBE_OK)
        return st;
    if (ctx_mode_s == "none") {
        h.tdt_ctx_mode = TdtCtxMode::None;
    } else if (ctx_mode_s == "linear_repeat") {
        h.tdt_ctx_mode = TdtCtxMode::LinearRepeat;
    } else if (ctx_mode_s == "pair_unpack") {
        h.tdt_ctx_mode = TdtCtxMode::PairUnpack;
    } else {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: unknown tdt_ctx_mode '%s'", kTag, ctx_mode_s.c_str());
        return TRANSCRIBE_ERR_GGUF;
    }

    std::string head_s;
    if (auto st = read_optional_string_kv(g, "stt.omni_ears_fast.decode_head", kTag, "tdt", head_s);
        st != TRANSCRIBE_OK)
        return st;
    if (head_s == "tdt") {
        h.default_head = DecodeHead::TDT;
    } else if (head_s == "ctc") {
        h.default_head = DecodeHead::CTC;
    } else {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: unknown decode_head '%s'", kTag, head_s.c_str());
        return TRANSCRIBE_ERR_GGUF;
    }

    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.tdt.pred_dim", kTag, h.tdt_pred_dim);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.tdt.joint_dim", kTag, h.tdt_joint_dim);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_required_u32_kv(g, "stt.omni_ears_fast.tdt.n_layers", kTag, h.tdt_n_layers);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_dim_kv(g, "stt.omni_ears_fast.rescorer_n_layers", kTag, 0,
                                         h.rescorer_n_layers);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_dim_kv(g, "stt.omni_ears_fast.rescorer_d_model", kTag, 768,
                                         h.rescorer_d_model);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_dim_kv(g, "stt.omni_ears_fast.rescorer_n_heads", kTag, 12,
                                         h.rescorer_n_heads);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_dim_kv(g, "stt.omni_ears_fast.rescorer_n_kv_heads", kTag, 4,
                                         h.rescorer_n_kv_heads);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_dim_kv(g, "stt.omni_ears_fast.rescorer_d_ff", kTag, 2048,
                                         h.rescorer_d_ff);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_f32_kv(g, "stt.omni_ears_fast.rescorer_alpha", 0.5f, h.rescorer_alpha);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_f32_kv(g, "stt.omni_ears_fast.rescorer_len_penalty", 0.6f, h.rescorer_len_penalty);
        st != TRANSCRIBE_OK)
        return st;

    {
        std::vector<int32_t> durs;
        const auto           r = read_int32_array_kv(g, "stt.omni_ears_fast.tdt.durations", durs);
        if (r == KvResult::BadType || (r == KvResult::Ok && durs.size() < 2)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: invalid stt.omni_ears_fast.tdt.durations", kTag);
            return TRANSCRIBE_ERR_GGUF;
        }
        if (r == KvResult::Ok) h.tdt_durations = std::move(durs);
    }

    if (auto st = read_optional_int32_kv(g, "stt.omni_ears_fast.special.blank", kTag, 0, h.blank_id);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_int32_kv(g, "stt.omni_ears_fast.special.bos", kTag, 1, h.bos_id); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_int32_kv(g, "stt.omni_ears_fast.special.eos", kTag, 2, h.eos_id); st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_int32_kv(g, "stt.omni_ears_fast.special.n_special", kTag, 23, h.n_special);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_dim_kv(g, "stt.omni_ears_fast.tdt_vocab_size", kTag, h.vocab_size,
                                         h.tdt_vocab_size);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_dim_kv(g, "stt.omni_ears_fast.tdt_n_special", kTag, h.n_special,
                                         h.tdt_n_special);
        st != TRANSCRIBE_OK)
        return st;
    if (auto st = read_optional_dim_kv(g, "stt.omni_ears_fast.rescorer_vocab_size", kTag, h.tdt_vocab_size,
                                         h.rescorer_vocab_size);
        st != TRANSCRIBE_OK)
        return st;

    // Sanity validation
    if (h.vocab_size <= 0 || h.d_model <= 0 || h.n_heads <= 0 || h.n_kv_heads <= 0 || (h.d_model % h.n_heads) != 0 ||
        (h.n_heads % h.n_kv_heads) != 0 || h.n_conformer_layers <= 0 || h.n_transformer_layers <= 0 ||
        h.n_offline_layers < 0 || h.n_offline_layers >= h.n_transformer_layers || h.conv_kernel < 1 ||
        h.fe_n_fft != 512 || h.fe_win_length != 400 || h.fe_hop_length != 160 || h.stft_left_pad < 0 ||
        h.stft_left_pad > (h.fe_win_length - h.fe_hop_length) || h.tdt_vocab_size <= 0 ||
        h.tdt_vocab_size > h.vocab_size || h.tdt_n_special < 0 || h.tdt_n_special > h.tdt_vocab_size ||
        h.rescorer_n_layers < 0 || h.rescorer_d_model <= 0 || h.rescorer_n_heads <= 0 ||
        h.rescorer_n_kv_heads <= 0 || h.rescorer_d_ff <= 0 || h.rescorer_vocab_size <= 0 ||
        (h.rescorer_d_model % h.rescorer_n_heads) != 0 ||
        (h.rescorer_n_heads % h.rescorer_n_kv_heads) != 0 || !std::isfinite(h.rescorer_alpha) ||
        h.rescorer_alpha < 0.0f || h.rescorer_alpha > 1.0f || !std::isfinite(h.rescorer_len_penalty)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: invalid hparams", kTag);
        return TRANSCRIBE_ERR_GGUF;
    }

    h.head_dim = h.d_model / h.n_heads;
    const int n_stream_tx = h.n_transformer_layers - h.n_offline_layers;
    h.inter_tx_idx = (n_stream_tx / 2 > 0) ? (n_stream_tx / 2 - 1) : 0;
    {
        int32_t ov = -1;
        if (auto st = read_optional_int32_kv(g, "stt.omni_ears_fast.inter_tx_idx", kTag, -1, ov);
            st != TRANSCRIBE_OK)
            return st;
        if (ov >= 0) h.inter_tx_idx = ov;
    }

    return TRANSCRIBE_OK;
}

transcribe_status build_omni_ears_fast_weights(ggml_context *              ctx_meta,
                                               const OmniEarsFastHParams & hp,
                                               OmniEarsFastWeights &       w) {
    if (ctx_meta == nullptr) return TRANSCRIBE_ERR_INVALID_ARG;
    const int d     = hp.d_model;
    const int f_out = ((hp.n_mels + 1) / 2 + 1) / 2;

    GET_CONV(w.sub_conv1_w, "sub.conv1.weight", 3, 3, 1, hp.conv_channels);
    GET_F32(w.sub_conv1_b, "sub.conv1.bias", hp.conv_channels);
    GET_CONV(w.sub_dw2_w, "sub.dw2.weight", 3, 3, 1, hp.conv_channels);
    GET_F32(w.sub_dw2_b, "sub.dw2.bias", hp.conv_channels);
    GET_CONV(w.sub_pw2_w, "sub.pw2.weight", 1, 1, hp.conv_channels, hp.conv_channels);
    GET_F32(w.sub_pw2_b, "sub.pw2.bias", hp.conv_channels);
    GET_LIN(w.sub_out_proj_w, "sub.out_proj.weight", hp.conv_channels * f_out, d);
    GET_F32(w.sub_norm_w, "sub.norm.weight", d);

    w.conf_blocks.resize(static_cast<size_t>(hp.n_conformer_layers));
    for (int i = 0; i < hp.n_conformer_layers; ++i) {
        if (auto st = load_conf_block(ctx_meta, i, hp, w.conf_blocks[static_cast<size_t>(i)]); st != TRANSCRIBE_OK)
            return st;
    }

    GET_CONV(w.down80_conv_w, "down80.conv.weight", 3, d, d);
    GET_F32(w.down80_conv_b, "down80.conv.bias", d);
    GET_F32(w.down80_pair_norm_w, "down80.pair.norm.weight", 2 * d);
    GET_LIN(w.down80_pair_fc1_w, "down80.pair.fc1.weight", 2 * d, 2 * d);
    GET_LIN(w.down80_pair_fc2_w, "down80.pair.fc2.weight", 2 * d, d);
    GET_F32(w.down80_norm_w, "down80.norm.weight", d);

    w.tx_blocks.resize(static_cast<size_t>(hp.n_transformer_layers));
    for (int i = 0; i < hp.n_transformer_layers; ++i) {
        if (auto st = load_tx_block(ctx_meta, i, hp, w.tx_blocks[static_cast<size_t>(i)]); st != TRANSCRIBE_OK)
            return st;
    }

    GET_F32(w.final_norm_w, "final_norm.weight", d);
    GET_LIN(w.ctc_head_w, "ctc_head.weight", d, hp.vocab_size);
    GET_F32(w.ctc_head_b, "ctc_head.bias", hp.vocab_size);
    if (hp.tie_self_cond_proj) {
        GET_F32(w.self_cond_scale, "self_cond_scale", 1);
    } else {
        GET_LIN(w.self_cond_proj_w, "self_cond_proj.weight", hp.vocab_size, d);
    }
    GET_LIN(w.lifter_proj_w, "lifter.proj.weight", 4 * d, d);
    GET_F32(w.lifter_norm_w, "lifter.norm.weight", d);
    if (hp.use_40ms_ctc) {
        GET_LIN(w.ctc_40ms_linear_w, "ctc_40ms_fuse.0.weight", 2 * d, d);
        GET_F32(w.ctc_40ms_norm_w, "ctc_40ms_fuse.1.weight", d);
    }
    if (hp.tdt_on_40ms) {
        GET_F32(w.tdt_40ms_norm_w, "tdt_40ms_norm.weight", d);
    }
    if (hp.tdt_ctx_mode == TdtCtxMode::LinearRepeat) {
        GET_LIN(w.tdt_40ms_ctx_w, "tdt_40ms_ctx_proj.weight", d, d);
    } else if (hp.tdt_ctx_mode == TdtCtxMode::PairUnpack) {
        GET_LIN(w.tdt_40ms_ctx_w, "tdt_40ms_ctx_proj.weight", d, 2 * d);
    }

    // FastTDTHead
    GET_LIN(w.tdt_pred_emb_w, "tdt.pred_emb.weight", hp.tdt_pred_dim, hp.tdt_vocab_size);
    w.tdt_lstm.resize(static_cast<size_t>(hp.tdt_n_layers));
    for (int l = 0; l < hp.tdt_n_layers; ++l) {
        const std::string p = "tdt.lstm." + std::to_string(l);
        auto &            lw = w.tdt_lstm[static_cast<size_t>(l)];
        GET_LIN(lw.wx_w, (p + ".wx.weight").c_str(), hp.tdt_pred_dim, 4 * hp.tdt_pred_dim);
        GET_LIN(lw.wh_w, (p + ".wh.weight").c_str(), hp.tdt_pred_dim, 4 * hp.tdt_pred_dim);
        GET_F32(lw.bias, (p + ".bias").c_str(), 4 * hp.tdt_pred_dim);
    }
    GET_LIN(w.tdt_enc_proj_w, "tdt.enc_proj.weight", d, hp.tdt_joint_dim);
    GET_F32(w.tdt_enc_proj_b, "tdt.enc_proj.bias", hp.tdt_joint_dim);
    GET_LIN(w.tdt_pred_proj_w, "tdt.pred_proj.weight", hp.tdt_pred_dim, hp.tdt_joint_dim);
    GET_F32(w.tdt_pred_proj_b, "tdt.pred_proj.bias", hp.tdt_joint_dim);
    GET_LIN(w.tdt_out_tok_w, "tdt.out_tok.weight", hp.tdt_joint_dim, hp.tdt_vocab_size);
    GET_F32(w.tdt_out_tok_b, "tdt.out_tok.bias", hp.tdt_vocab_size);
    GET_LIN(w.tdt_out_dur_w, "tdt.out_dur.weight", hp.tdt_joint_dim, static_cast<int64_t>(hp.tdt_durations.size()));
    GET_F32(w.tdt_out_dur_b, "tdt.out_dur.bias", static_cast<int64_t>(hp.tdt_durations.size()));

    return load_rescorer_weights(ctx_meta, hp, w.rescorer);
}

}  // namespace transcribe::omni_ears_fast