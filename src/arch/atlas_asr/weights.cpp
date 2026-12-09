// arch/atlas_asr/weights.cpp - GGUF KV and tensor validation.
#include "weights.h"

#include "ggml.h"
#include "gguf.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-weights-util.h"

#include <string>

namespace transcribe::atlas_asr {
namespace {
constexpr const char * kTag = "atlas_asr";

#define GET_F32(slot, name, ...) \
    do { \
        ggml_tensor * t_ = weights::find_tensor(ctx_meta, name, { GGML_TYPE_F32 }, { __VA_ARGS__ }, kTag); \
        if (t_ == nullptr) return TRANSCRIBE_ERR_GGUF; \
        slot = t_; \
    } while (0)

#define GET_W(slot, name, ...) \
    do { \
        ggml_tensor * t_ = weights::find_tensor( \
            ctx_meta, name, { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0 }, { __VA_ARGS__ }, kTag); \
        if (t_ == nullptr) return TRANSCRIBE_ERR_GGUF; \
        slot = t_; \
    } while (0)

transcribe_status read_u32(const gguf_context * g, const char * key, int32_t & out) {
    return read_required_u32_kv(g, key, kTag, out);
}

transcribe_status load_ffn(ggml_context * ctx_meta, const std::string & p, int d, int dff, AtlasAsrFFN & f) {
    GET_F32(f.norm_w, (p + ".norm.weight").c_str(), d);
    GET_W(f.w12_w, (p + ".w12.weight").c_str(), d, 2 * dff);
    GET_W(f.w3_w, (p + ".w3.weight").c_str(), dff, d);
    return TRANSCRIBE_OK;
}

transcribe_status load_enc(ggml_context * ctx_meta, int i, const AtlasAsrHParams & hp, AtlasAsrEncBlock & b) {
    const std::string p = "enc_layers." + std::to_string(i);
    const int d = hp.d_model;
    GET_F32(b.norm_ff1_w, (p + ".norm_ff1.weight").c_str(), d);
    if (auto st = load_ffn(ctx_meta, p + ".ff1", d, hp.d_ff, b.ff1); st != TRANSCRIBE_OK) return st;
    GET_F32(b.norm_attn_w, (p + ".norm_attn.weight").c_str(), d);
    GET_W(b.qkv_w, (p + ".qkv.weight").c_str(), d, 3 * d);
    GET_F32(b.q_norm_w, (p + ".q_norm.weight").c_str(), hp.head_dim);
    GET_F32(b.k_norm_w, (p + ".k_norm.weight").c_str(), hp.head_dim);
    GET_W(b.wo_w, (p + ".wo.weight").c_str(), d, d);
    GET_F32(b.norm_conv_w, (p + ".norm_conv.weight").c_str(), d);
    GET_W(b.conv_pw1_w, (p + ".conv_pw1.weight").c_str(), d, 2 * d);
    GET_W(b.conv_dw_w, (p + ".conv_dw.weight").c_str(), hp.conv_kernel, 1, d);
    GET_F32(b.conv_dw_b, (p + ".conv_dw.bias").c_str(), d);
    GET_F32(b.conv_norm_w, (p + ".conv_norm.weight").c_str(), d);
    GET_W(b.conv_pw2_w, (p + ".conv_pw2.weight").c_str(), d, d);
    GET_F32(b.norm_ff2_w, (p + ".norm_ff2.weight").c_str(), d);
    return load_ffn(ctx_meta, p + ".ff2", d, hp.d_ff, b.ff2);
}

transcribe_status load_dec(ggml_context * ctx_meta, int i, const AtlasAsrHParams & hp, AtlasAsrDecBlock & b) {
    const std::string p = "dec_layers." + std::to_string(i);
    const int d = hp.d_model;
    GET_F32(b.norm_sa_w, (p + ".norm_sa.weight").c_str(), d);
    GET_W(b.sa_qkv_w, (p + ".sa_qkv.weight").c_str(), d, 3 * d);
    GET_W(b.sa_wo_w, (p + ".sa_wo.weight").c_str(), d, d);
    GET_F32(b.norm_ca_w, (p + ".norm_ca.weight").c_str(), d);
    GET_W(b.ca_q_w, (p + ".ca_q.weight").c_str(), d, d);
    GET_W(b.ca_kv_w, (p + ".ca_kv.weight").c_str(), d, 2 * d);
    GET_W(b.ca_wo_w, (p + ".ca_wo.weight").c_str(), d, d);
    GET_F32(b.norm_ff_w, (p + ".norm_ff.weight").c_str(), d);
    return load_ffn(ctx_meta, p + ".ffn", d, hp.d_ff, b.ffn);
}
}  // namespace

transcribe_status read_atlas_asr_hparams(const gguf_context * g, AtlasAsrHParams & h) {
    if (g == nullptr) return TRANSCRIBE_ERR_INVALID_ARG;
    if (auto st = read_u32(g, "stt.atlas_asr.vocab_size", h.vocab_size); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.d_model", h.d_model); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.encoder.n_layers", h.enc_n_layers); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.decoder.n_layers", h.dec_n_layers); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.n_heads", h.n_heads); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.head_dim", h.head_dim); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.d_ff", h.d_ff); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.conv_channels", h.conv_channels); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.conv_kernel", h.conv_kernel); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.max_tokens", h.max_tokens); st != TRANSCRIBE_OK) return st;
    if (auto st = read_required_f32_kv(g, "stt.atlas_asr.rms_norm_eps", kTag, h.rms_norm_eps); st != TRANSCRIBE_OK) return st;
    if (auto st = read_required_f32_kv(g, "stt.atlas_asr.rope_theta", kTag, h.rope_theta); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.frontend.num_mels", h.fe_num_mels); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.frontend.sample_rate", h.fe_sample_rate); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.frontend.n_fft", h.fe_n_fft); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.frontend.win_length", h.fe_win_length); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.frontend.hop_length", h.fe_hop_length); st != TRANSCRIBE_OK) return st;
    if (auto st = read_required_f32_kv(g, "stt.frontend.log_clamp_min", kTag, h.fe_log_clamp_min); st != TRANSCRIBE_OK) return st;
    if (auto st = read_required_string_kv(g, "stt.frontend.window", kTag, h.fe_window); st != TRANSCRIBE_OK) return st;
    if (auto st = read_required_string_kv(g, "stt.frontend.normalize", kTag, h.fe_normalize); st != TRANSCRIBE_OK) return st;
    if (auto st = read_required_string_kv(g, "stt.frontend.pad_mode", kTag, h.fe_pad_mode); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.special.blank", h.blank_id); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.special.bos", h.bos_id); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.special.eos", h.eos_id); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.special.lang_auto", h.lang_auto_id); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.special.lang_en", h.lang_en_id); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.special.lang_zh", h.lang_zh_id); st != TRANSCRIBE_OK) return st;
    if (auto st = read_u32(g, "stt.atlas_asr.special.pad", h.pad_id); st != TRANSCRIBE_OK) return st;

    if (h.d_model <= 0 || h.n_heads <= 0 || h.head_dim <= 0 || h.d_model != h.n_heads * h.head_dim ||
        h.enc_n_layers <= 0 || h.dec_n_layers <= 0 || h.fe_num_mels != 80 || h.fe_sample_rate != 16000 ||
        h.fe_n_fft != 400 || h.fe_hop_length != 160 || h.conv_kernel != 9 || h.fe_normalize != "atlas_cmvn") {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "atlas_asr: unsupported or inconsistent GGUF hparams");
        return TRANSCRIBE_ERR_GGUF;
    }
    return TRANSCRIBE_OK;
}

transcribe_status build_atlas_asr_weights(ggml_context * ctx_meta, const AtlasAsrHParams & hp, AtlasAsrWeights & w) {
    if (ctx_meta == nullptr) return TRANSCRIBE_ERR_INVALID_ARG;
    const int d = hp.d_model;
    const int c = hp.conv_channels;
    GET_F32(w.mel_filterbank, "frontend.mel_filterbank", hp.fe_n_fft / 2 + 1, hp.fe_num_mels);
    GET_F32(w.window, "frontend.window", hp.fe_win_length);
    GET_W(w.sub_conv1_w, "subsampling.conv1.weight", 3, 3, 1, c);
    GET_F32(w.sub_conv1_b, "subsampling.conv1.bias", c);
    GET_W(w.sub_dw2_w, "subsampling.dw2.weight", 3, 3, 1, c);
    GET_F32(w.sub_dw2_b, "subsampling.dw2.bias", c);
    GET_W(w.sub_pw2_w, "subsampling.pw2.weight", 1, 1, c, c);
    GET_F32(w.sub_pw2_b, "subsampling.pw2.bias", c);
    GET_W(w.sub_out_proj_w, "subsampling.out_proj.weight", c * 20, d);
    GET_F32(w.sub_norm_w, "subsampling.norm.weight", d);

    w.enc_blocks.resize(hp.enc_n_layers);
    for (int i = 0; i < hp.enc_n_layers; ++i) {
        if (auto st = load_enc(ctx_meta, i, hp, w.enc_blocks[i]); st != TRANSCRIBE_OK) return st;
    }
    GET_F32(w.enc_norm_w, "enc_norm.weight", d);
    GET_F32(w.ctc_head_w, "ctc_head.weight", d, hp.vocab_size);
    GET_F32(w.ctc_head_b, "ctc_head.bias", hp.vocab_size);
    GET_W(w.tok_emb_w, "tok_emb.weight", d, hp.vocab_size);
    w.dec_blocks.resize(hp.dec_n_layers);
    for (int i = 0; i < hp.dec_n_layers; ++i) {
        if (auto st = load_dec(ctx_meta, i, hp, w.dec_blocks[i]); st != TRANSCRIBE_OK) return st;
    }
    GET_F32(w.dec_norm_w, "dec_norm.weight", d);
    return TRANSCRIBE_OK;
}

#undef GET_F32
#undef GET_W
}  // namespace transcribe::atlas_as
