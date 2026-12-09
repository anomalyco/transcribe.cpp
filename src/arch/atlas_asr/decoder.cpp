// arch/atlas_asr/decoder.cpp - exact cross-attention decoder with persistent KV.
#include "decoder.h"

#include "transcribe-log.h"

#include <cmath>

namespace transcribe::atlas_asr {
namespace {

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w) {
    return ggml_mul_mat(ctx, w, x);
}

ggml_tensor * split_qkv(ggml_context * ctx, ggml_tensor * qkv, int part, int d) {
    const size_t off = static_cast<size_t>(part) * d * ggml_element_size(qkv);
    return ggml_cont(ctx, ggml_view_2d(ctx, qkv, d, qkv->ne[1], qkv->nb[1], off));
}

ggml_tensor * attend(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                     ggml_tensor * mask, int d, int hd, int64_t tq, bool use_flash) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    ggml_tensor * o;
    if (use_flash) {
        o = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    } else {
        ggml_tensor * scores = ggml_mul_mat(ctx, k, q);
        ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);
        ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 0, 2, 3));
        o = ggml_mul_mat(ctx, vt, probs);
        o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));
    }
    return ggml_reshape_2d(ctx, o, d, tq);
}

ggml_tensor * cross_attention(ggml_context * ctx, ggml_tensor * x, ggml_tensor * ck, ggml_tensor * cv,
                              const AtlasAsrDecBlock & w, const AtlasAsrHParams & hp, bool use_flash) {
    const int d = hp.d_model;
    const int hd = hp.head_dim;
    const int nh = hp.n_heads;
    const int64_t tq = x->ne[1];
    const int64_t tk = ck->ne[1];
    ggml_tensor * h = rms_norm(ctx, x, w.norm_ca_w, hp.rms_norm_eps);
    ggml_tensor * q = linear(ctx, h, w.ca_q_w);
    q = ggml_reshape_4d(ctx, q, hd, nh, tq, 1);
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    ggml_tensor * k = ggml_reshape_4d(ctx, ck, hd, nh, tk, 1);
    ggml_tensor * v = ggml_reshape_4d(ctx, cv, hd, nh, tk, 1);
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    ggml_tensor * o = attend(ctx, q, k, v, nullptr, d, hd, tq, use_flash);
    return ggml_add(ctx, x, linear(ctx, o, w.ca_wo_w));
}

ggml_tensor * dec_ffn(ggml_context * ctx, ggml_tensor * x, const AtlasAsrDecBlock & w,
                      const AtlasAsrHParams & hp) {
    const int d = hp.d_model;
    ggml_tensor * residual = x;
    x = rms_norm(ctx, x, w.norm_ff_w, hp.rms_norm_eps);
    x = rms_norm(ctx, x, w.ffn.norm_w, hp.rms_norm_eps);
    ggml_tensor * ab = linear(ctx, x, w.ffn.w12_w);
    ggml_tensor * a = ggml_view_2d(ctx, ab, d * 4, ab->ne[1], ab->nb[1], 0);
    ggml_tensor * b = ggml_view_2d(ctx, ab, d * 4, ab->ne[1], ab->nb[1], d * 4 * ggml_element_size(ab));
    ggml_tensor * y = ggml_mul(ctx, ggml_silu(ctx, a), b);
    return ggml_add(ctx, residual, linear(ctx, y, w.ffn.w3_w));
}

void make_cross_kv(ggml_context * ctx, ggml_tensor * enc, const AtlasAsrDecBlock & w, int d,
                   ggml_tensor *& ck, ggml_tensor *& cv) {
    ggml_tensor * kv = linear(ctx, enc, w.ca_kv_w);
    ck = split_qkv(ctx, kv, 0, d);
    cv = split_qkv(ctx, kv, 1, d);
}

ggml_tensor * self_prefill(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x,
        const AtlasAsrDecBlock & w, const AtlasAsrHParams & hp, causal_lm::KvCache & kv,
        int layer, ggml_tensor * positions, ggml_tensor * kv_idx, ggml_tensor * mask, bool use_flash) {
    const int d = hp.d_model;
    const int hd = hp.head_dim;
    const int nh = hp.n_heads;
    const int64_t T = x->ne[1];
    ggml_tensor * h = rms_norm(ctx, x, w.norm_sa_w, hp.rms_norm_eps);
    ggml_tensor * qkv = linear(ctx, h, w.sa_qkv_w);
    ggml_tensor * q = split_qkv(ctx, qkv, 0, d);
    ggml_tensor * k = split_qkv(ctx, qkv, 1, d);
    ggml_tensor * v = split_qkv(ctx, qkv, 2, d);
    q = ggml_reshape_4d(ctx, q, hd, nh, T, 1);
    k = ggml_reshape_4d(ctx, k, hd, nh, T, 1);
    v = ggml_reshape_4d(ctx, v, hd, nh, T, 1);
    q = ggml_rope_ext(ctx, q, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, kv.n_ctx,
                      hp.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_ext(ctx, k, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, kv.n_ctx,
                      hp.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    const size_t elem = ggml_element_size(kv.self_k);
    const size_t off = elem * static_cast<size_t>(layer) * kv.n_ctx * d;
    ggml_tensor * k_layer = ggml_view_2d(ctx, kv.self_k, d, kv.n_ctx, elem * d, off);
    ggml_tensor * v_layer = ggml_view_2d(ctx, kv.self_v, d, kv.n_ctx, elem * d, off);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_layer, ggml_reshape_2d(ctx, k, d, T), kv_idx));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_layer, ggml_reshape_2d(ctx, v, d, T), kv_idx));
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    ggml_tensor * o = attend(ctx, q, k, v, mask, d, hd, T, use_flash);
    return ggml_add(ctx, x, linear(ctx, o, w.sa_wo_w));
}

ggml_tensor * self_step(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x,
        const AtlasAsrDecBlock & w, const AtlasAsrHParams & hp, causal_lm::KvCache & kv,
        int layer, int max_n_kv, ggml_tensor * position, ggml_tensor * kv_idx,
        ggml_tensor * mask, bool use_flash) {
    const int d = hp.d_model;
    const int hd = hp.head_dim;
    const int nh = hp.n_heads;
    ggml_tensor * h = rms_norm(ctx, x, w.norm_sa_w, hp.rms_norm_eps);
    ggml_tensor * qkv = linear(ctx, h, w.sa_qkv_w);
    ggml_tensor * q = split_qkv(ctx, qkv, 0, d);
    ggml_tensor * k = split_qkv(ctx, qkv, 1, d);
    ggml_tensor * v = split_qkv(ctx, qkv, 2, d);
    q = ggml_reshape_4d(ctx, q, hd, nh, 1, 1);
    k = ggml_reshape_4d(ctx, k, hd, nh, 1, 1);
    v = ggml_reshape_4d(ctx, v, hd, nh, 1, 1);
    q = ggml_rope_ext(ctx, q, position, nullptr, hd, GGML_ROPE_TYPE_NEOX, kv.n_ctx,
                      hp.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_ext(ctx, k, position, nullptr, hd, GGML_ROPE_TYPE_NEOX, kv.n_ctx,
                      hp.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    const size_t elem = ggml_element_size(kv.self_k);
    const size_t off = elem * static_cast<size_t>(layer) * kv.n_ctx * d;
    ggml_tensor * k_layer = ggml_view_2d(ctx, kv.self_k, d, kv.n_ctx, elem * d, off);
    ggml_tensor * v_layer = ggml_view_2d(ctx, kv.self_v, d, kv.n_ctx, elem * d, off);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_layer, ggml_reshape_2d(ctx, k, d, 1), kv_idx));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_layer, ggml_reshape_2d(ctx, v, d, 1), kv_idx));
    ggml_tensor * ka = ggml_view_3d(ctx, kv.self_k, hd, max_n_kv, nh, elem * d, elem * hd, off);
    ggml_tensor * va = ggml_view_3d(ctx, kv.self_v, hd, max_n_kv, nh, elem * d, elem * hd, off);
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    ggml_tensor * o = attend(ctx, q, ka, va, mask, d, hd, 1, use_flash);
    return ggml_add(ctx, x, linear(ctx, o, w.sa_wo_w));
}

}  // namespace

DecoderPrefillBuild build_decoder_prefill(ggml_context * ctx, const AtlasAsrWeights & w,
        const AtlasAsrHParams & hp, causal_lm::KvCache & kv, int t_enc, int max_n_kv, bool use_flash) {
    DecoderPrefillBuild pb{};
    if (ctx == nullptr || t_enc <= 0 || kv.self_k == nullptr) return pb;
    pb.input_ids_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    pb.positions_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    pb.kv_idx_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 2);
    pb.mask_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2, 2);
    pb.enc_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.d_model, t_enc);
    ggml_set_input(pb.input_ids_in);
    ggml_set_input(pb.positions_in);
    ggml_set_input(pb.kv_idx_in);
    ggml_set_input(pb.mask_in);
    ggml_set_input(pb.enc_in);
    pb.graph = ggml_new_graph_custom(ctx, 8192, false);
    if (pb.graph == nullptr) return pb;
    ggml_tensor * x = ggml_get_rows(ctx, w.tok_emb_w, pb.input_ids_in);
    for (int i = 0; i < hp.dec_n_layers; ++i) {
        ggml_tensor * ck;
        ggml_tensor * cv;
        make_cross_kv(ctx, pb.enc_in, w.dec_blocks[i], hp.d_model, ck, cv);
        pb.cross_k.push_back(ck);
        pb.cross_v.push_back(cv);
        ggml_set_output(ck);
        ggml_set_output(cv);
        x = self_prefill(ctx, pb.graph, x, w.dec_blocks[i], hp, kv, i,
                         pb.positions_in, pb.kv_idx_in, pb.mask_in, use_flash);
        x = cross_attention(ctx, x, ck, cv, w.dec_blocks[i], hp, use_flash);
        x = dec_ffn(ctx, x, w.dec_blocks[i], hp);
    }
    x = ggml_view_2d(ctx, x, hp.d_model, 1, x->nb[1], x->nb[1]);
    x = ggml_cont(ctx, x);
    x = rms_norm(ctx, x, w.dec_norm_w, hp.rms_norm_eps);
    pb.out = ggml_reshape_1d(ctx, linear(ctx, x, w.tok_emb_w), hp.vocab_size);
    ggml_set_output(pb.out);
    ggml_build_forward_expand(pb.graph, pb.out);
    for (ggml_tensor * t : pb.cross_k) ggml_build_forward_expand(pb.graph, t);
    for (ggml_tensor * t : pb.cross_v) ggml_build_forward_expand(pb.graph, t);
    return pb;
}

DecoderStepBuild build_decoder_step(ggml_context * ctx, const AtlasAsrWeights & w,
        const AtlasAsrHParams & hp, causal_lm::KvCache & kv, int t_enc, int max_n_kv, bool use_flash) {
    DecoderStepBuild sb{};
    if (ctx == nullptr || t_enc <= 0 || max_n_kv <= 0 || kv.self_k == nullptr) return sb;
    sb.input_id_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    sb.position_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    sb.kv_idx_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    sb.mask_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_n_kv, 1);
    ggml_set_input(sb.input_id_in);
    ggml_set_input(sb.position_in);
    ggml_set_input(sb.kv_idx_in);
    ggml_set_input(sb.mask_in);
    for (int i = 0; i < hp.dec_n_layers; ++i) {
        ggml_tensor * ck = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.d_model, t_enc);
        ggml_tensor * cv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.d_model, t_enc);
        ggml_set_input(ck);
        ggml_set_input(cv);
        sb.cross_k.push_back(ck);
        sb.cross_v.push_back(cv);
    }
    sb.graph = ggml_new_graph_custom(ctx, 8192, false);
    if (sb.graph == nullptr) return sb;
    ggml_tensor * x = ggml_get_rows(ctx, w.tok_emb_w, sb.input_id_in);
    for (int i = 0; i < hp.dec_n_layers; ++i) {
        x = self_step(ctx, sb.graph, x, w.dec_blocks[i], hp, kv, i, max_n_kv,
                      sb.position_in, sb.kv_idx_in, sb.mask_in, use_flash);
        x = cross_attention(ctx, x, sb.cross_k[i], sb.cross_v[i], w.dec_blocks[i], hp, use_flash);
        x = dec_ffn(ctx, x, w.dec_blocks[i], hp);
    }
    x = rms_norm(ctx, x, w.dec_norm_w, hp.rms_norm_eps);
    sb.out = ggml_reshape_1d(ctx, linear(ctx, x, w.tok_emb_w), hp.vocab_size);
    ggml_set_output(sb.out);
    ggml_build_forward_expand(sb.graph, sb.out);
    return sb;
}

}  // namespace transcribe::atlas_as
