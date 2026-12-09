// arch/atlas_asr/encoder.cpp - exact offline Atlas FastConformer encoder.
#include "encoder.h"

#include "conformer/conformer.h"
#include "transcribe-debug.h"
#include "transcribe-log.h"

#include <cmath>

namespace transcribe::atlas_asr {
namespace {

ggml_tensor * f32_weight(ggml_context * ctx, ggml_tensor * w) {
    return w->type == GGML_TYPE_F32 ? w : ggml_cast(ctx, w, GGML_TYPE_F32);
}

ggml_tensor * sub_conv_weight(ggml_context * ctx, ggml_tensor * w) {
    // Atlas Conv2d is [B, C, time, freq], so PyTorch's last two kernel
    // axes are (time, freq). ggml receives [W=time, H=freq] here and
    // therefore needs the spatial kernel axes exchanged.
    return ggml_cont(ctx, ggml_permute(ctx, w, 1, 0, 2, 3));
}

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b = nullptr) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    return b == nullptr ? y : ggml_add(ctx, y, b);
}

ggml_tensor * add_conv_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * b) {
    return ggml_add(ctx, x, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
}

ggml_tensor * split_qkv(ggml_context * ctx, ggml_tensor * qkv, int part, int d) {
    const size_t off = static_cast<size_t>(part) * d * ggml_element_size(qkv);
    return ggml_cont(ctx, ggml_view_2d(ctx, qkv, d, qkv->ne[1], qkv->nb[1], off));
}

ggml_tensor * swiglu_ffn(ggml_context * ctx, ggml_tensor * x, ggml_tensor * outer_norm,
                         const AtlasAsrFFN & f, float eps) {
    // The reference intentionally has both norm_ff* and SwiGLUFFN.norm.
    x = rms_norm(ctx, x, outer_norm, eps);
    x = rms_norm(ctx, x, f.norm_w, eps);
    ggml_tensor * ab = linear(ctx, x, f.w12_w);
    const int64_t half = ab->ne[0] / 2;
    ggml_tensor * a = ggml_view_2d(ctx, ab, half, ab->ne[1], ab->nb[1], 0);
    ggml_tensor * b = ggml_view_2d(ctx, ab, half, ab->ne[1], ab->nb[1], half * ggml_element_size(ab));
    return linear(ctx, ggml_mul(ctx, ggml_silu(ctx, a), b), f.w3_w);
}

ggml_tensor * attention(ggml_context * ctx, ggml_tensor * x, const AtlasAsrEncBlock & w,
                        const AtlasAsrHParams & hp, ggml_tensor * positions, bool use_flash) {
    const int d = hp.d_model;
    const int hd = hp.head_dim;
    const int nh = hp.n_heads;
    const int64_t T = x->ne[1];
    ggml_tensor * h = rms_norm(ctx, x, w.norm_attn_w, hp.rms_norm_eps);
    ggml_tensor * qkv = linear(ctx, h, w.qkv_w);
    ggml_tensor * q = split_qkv(ctx, qkv, 0, d);
    ggml_tensor * k = split_qkv(ctx, qkv, 1, d);
    ggml_tensor * v = split_qkv(ctx, qkv, 2, d);
    q = ggml_reshape_4d(ctx, q, hd, nh, T, 1);
    k = ggml_reshape_4d(ctx, k, hd, nh, T, 1);
    v = ggml_reshape_4d(ctx, v, hd, nh, T, 1);
    q = rms_norm(ctx, q, w.q_norm_w, hp.rms_norm_eps);
    k = rms_norm(ctx, k, w.k_norm_w, hp.rms_norm_eps);
    q = ggml_rope_ext(ctx, q, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, 4096,
                      hp.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_ext(ctx, k, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, 4096,
                      hp.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    ggml_tensor * o;
    if (use_flash) {
        o = ggml_flash_attn_ext(ctx, q, k, v, nullptr, scale, 0.0f, 0.0f);
        o = ggml_reshape_2d(ctx, o, d, T);
    } else {
        ggml_tensor * scores = ggml_mul_mat(ctx, k, q);
        ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, nullptr, scale, 0.0f);
        ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));
        o = ggml_mul_mat(ctx, vt, probs);
        o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));
        o = ggml_reshape_2d(ctx, o, d, T);
    }
    return ggml_add(ctx, x, linear(ctx, o, w.wo_w));
}

ggml_tensor * enc_block(ggml_context * ctx, ggml_tensor * x, const AtlasAsrEncBlock & w,
                        const AtlasAsrHParams & hp, ggml_tensor * positions, bool use_flash) {
    const int d = hp.d_model;
    x = ggml_add(ctx, x, ggml_scale(ctx, swiglu_ffn(ctx, x, w.norm_ff1_w, w.ff1, hp.rms_norm_eps), 0.5f));
    x = attention(ctx, x, w, hp, positions, use_flash);

    ggml_tensor * c = rms_norm(ctx, x, w.norm_conv_w, hp.rms_norm_eps);
    c = linear(ctx, c, w.conv_pw1_w);
    ggml_tensor * u = ggml_view_2d(ctx, c, d, c->ne[1], c->nb[1], 0);
    ggml_tensor * g = ggml_view_2d(ctx, c, d, c->ne[1], c->nb[1], d * ggml_element_size(c));
    c = ggml_mul(ctx, u, ggml_sigmoid(ctx, g));
    c = ggml_cont(ctx, ggml_permute(ctx, c, 1, 0, 2, 3));
    c = conformer::conv_1d_dw_f32(ctx, f32_weight(ctx, w.conv_dw_w), c, 1, hp.conv_kernel / 2, 1);
    c = ggml_add(ctx, c, ggml_reshape_2d(ctx, w.conv_dw_b, 1, d));
    c = ggml_cont(ctx, ggml_permute(ctx, c, 1, 0, 2, 3));
    c = rms_norm(ctx, c, w.conv_norm_w, hp.rms_norm_eps);
    c = linear(ctx, ggml_silu(ctx, c), w.conv_pw2_w);
    x = ggml_add(ctx, x, c);
    return ggml_add(ctx, x, ggml_scale(ctx, swiglu_ffn(ctx, x, w.norm_ff2_w, w.ff2, hp.rms_norm_eps), 0.5f));
}

void mark_dump(ggml_tensor * t, const char * name) {
    ggml_set_name(t, name);
    transcribe::debug::mark_tensor_for_dump(t);
}

}  // namespace

EncoderBuild build_encoder_graph(ggml_context * ctx, const AtlasAsrWeights & w,
                                 const AtlasAsrHParams & hp, int t10, bool use_flash) {
    EncoderBuild eb{};
    if (ctx == nullptr || t10 <= 0) return eb;
    eb.t40 = (t10 + 3) / 4;
    eb.mel_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, t10, hp.fe_num_mels, 1, 1);
    ggml_set_input(eb.mel_in);
    mark_dump(eb.mel_in, "frontend.mel_cmvn");
    eb.positions_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, eb.t40);
    ggml_set_name(eb.positions_in, "enc.positions");
    ggml_set_input(eb.positions_in);

    ggml_tensor * x = ggml_conv_2d(ctx, sub_conv_weight(ctx, w.sub_conv1_w), eb.mel_in, 2, 2, 1, 1, 1, 1);
    x = ggml_silu(ctx, add_conv_bias(ctx, x, w.sub_conv1_b));
    eb.sub_conv1_out = x;
    mark_dump(x, "enc.sub.conv1.out");
    x = conformer::conv_2d_dw_direct_f32(ctx, f32_weight(ctx, sub_conv_weight(ctx, w.sub_dw2_w)), x, 2, 2, 1, 1, 1, 1);
    x = add_conv_bias(ctx, x, w.sub_dw2_b);
    eb.sub_dw2_out = x;
    mark_dump(x, "enc.sub.dw2.out");
    x = conformer::conv_2d_f32(ctx, f32_weight(ctx, w.sub_pw2_w), x, 1, 1, 0, 0, 1, 1);
    x = ggml_silu(ctx, add_conv_bias(ctx, x, w.sub_pw2_b));
    eb.sub_pw2_out = x;
    mark_dump(x, "enc.sub.pw2.out");
    if (x->ne[0] != eb.t40 || x->ne[1] != 20) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "atlas_asr: unexpected subsampling shape [%lld,%lld]",
                static_cast<long long>(x->ne[0]), static_cast<long long>(x->ne[1]));
        return eb;
    }
    x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
    x = ggml_reshape_2d(ctx, x, hp.conv_channels * 20, eb.t40);
    x = linear(ctx, x, w.sub_out_proj_w);
    x = rms_norm(ctx, x, w.sub_norm_w, hp.rms_norm_eps);
    eb.subsampling_out = x;
    mark_dump(x, "enc.subsampling.out");

    for (int i = 0; i < hp.enc_n_layers; ++i) {
        x = enc_block(ctx, x, w.enc_blocks[i], hp, eb.positions_in, use_flash);
    }
    x = rms_norm(ctx, x, w.enc_norm_w, hp.rms_norm_eps);
    eb.enc_out = x;
    mark_dump(x, "enc.final.out");
    eb.ctc_logits = ggml_add(ctx, ggml_mul_mat(ctx, w.ctc_head_w, x), w.ctc_head_b);
    mark_dump(eb.ctc_logits, "ctc.logits.raw");
    ggml_set_output(eb.ctc_logits);
    eb.graph = ggml_new_graph_custom(ctx, 8192, false);
    if (eb.graph == nullptr) return eb;
    ggml_build_forward_expand(eb.graph, eb.ctc_logits);
    ggml_build_forward_expand(eb.graph, eb.subsampling_out);
    ggml_build_forward_expand(eb.graph, eb.enc_out);
    return eb;
}

}  // namespace transcribe::atlas_as
