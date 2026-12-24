// arch/omni_ears_fast/encoder.cpp - Causal FastConformer + 80ms Transformer++ ggml graph.
#include "encoder.h"

#include "conformer/conformer.h"
#include "transcribe-debug.h"
#include "transcribe-log.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace transcribe::omni_ears_fast {
namespace {

ggml_tensor * f32_weight(ggml_context * ctx, ggml_tensor * w) {
    return w->type == GGML_TYPE_F32 ? w : ggml_cast(ctx, w, GGML_TYPE_F32);
}

ggml_tensor * sub_conv_weight(ggml_context * ctx, ggml_tensor * w) {
    // PyTorch Conv2d is [OC, IC, k_time, k_freq]; ggml sees ne=[k_freq, k_time, IC, OC].
    // Exchange spatial axes so ne=[k_time, k_freq, IC, OC] matches mel_in [W=time, H=freq].
    return ggml_cont(ctx, ggml_permute(ctx, w, 1, 0, 2, 3));
}

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b = nullptr) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    return b == nullptr ? y : ggml_add(ctx, y, b);
}

ggml_tensor * add_conv2d_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * b) {
    return ggml_add(ctx, x, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
}

ggml_tensor * slice_dim0(ggml_context * ctx, ggml_tensor * x, int64_t offset_elems, int64_t len) {
    const size_t off = static_cast<size_t>(offset_elems) * ggml_element_size(x);
    return ggml_cont(ctx, ggml_view_2d(ctx, x, len, x->ne[1], x->nb[1], off));
}

ggml_tensor * slice_dim1(ggml_context * ctx, ggml_tensor * x, int64_t offset_rows, int64_t rows) {
    const size_t off = static_cast<size_t>(offset_rows) * x->nb[1];
    return ggml_cont(ctx, ggml_view_2d(ctx, x, x->ne[0], rows, x->nb[1], off));
}

ggml_tensor * swiglu_ffn(ggml_context *        ctx,
                         ggml_tensor *         x,
                         ggml_tensor *         norm_w,
                         const SwiGLUWeights & w,
                         float                 eps,
                         float                 act_cap) {
    ggml_tensor * h = rms_norm(ctx, x, norm_w, eps);
    ggml_tensor * g = ggml_silu(ctx, linear(ctx, h, w.w1_w));
    ggml_tensor * u = linear(ctx, h, w.w3_w);
    ggml_tensor * m = ggml_mul(ctx, g, u);
    if (act_cap > 0.0f) {
        m = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, m, 1.0f / act_cap)), act_cap);
    }
    return linear(ctx, m, w.w2_w);
}

ggml_tensor * gqa_attention(ggml_context *              ctx,
                            ggml_tensor *               x,
                            ggml_tensor *               norm_attn_w,
                            ggml_tensor *               q_proj_w,
                            ggml_tensor *               kv_proj_w,
                            ggml_tensor *               q_norm_w,
                            ggml_tensor *               k_norm_w,
                            ggml_tensor *               wo_w,
                            const OmniEarsFastHParams & hp,
                            ggml_tensor *               positions,
                            ggml_tensor *               mask_f16,
                            ggml_tensor *               k_cache_in,
                            ggml_tensor *               v_cache_in,
                            int                         max_kv_len,
                            bool                        use_flash,
                            ggml_tensor *&              new_k_out,
                            ggml_tensor *&              new_v_out) {
    const int     d        = hp.d_model;
    const int     nh       = hp.n_heads;
    const int     nkv      = hp.n_kv_heads;
    const int     hd       = hp.head_dim;
    const int     kv_dim   = nkv * hd;
    const int     n_groups = nh / nkv;
    const int64_t T_q      = x->ne[1];

    ggml_tensor * h  = rms_norm(ctx, x, norm_attn_w, hp.rms_norm_eps);
    ggml_tensor * q  = linear(ctx, h, q_proj_w);   // [nh*hd, T_q]
    ggml_tensor * kv = linear(ctx, h, kv_proj_w);  // [2*kv_dim, T_q]
    ggml_tensor * k  = slice_dim0(ctx, kv, 0, kv_dim);
    ggml_tensor * v  = slice_dim0(ctx, kv, kv_dim, kv_dim);

    q = ggml_reshape_4d(ctx, q, hd, nh, T_q, 1);
    k = ggml_reshape_4d(ctx, k, hd, nkv, T_q, 1);
    q = rms_norm(ctx, q, q_norm_w, hp.rms_norm_eps);
    k = rms_norm(ctx, k, k_norm_w, hp.rms_norm_eps);

    q = ggml_rope_ext(ctx, q, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f,
                      1.0f);
    k = ggml_rope_ext(ctx, k, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f, 0.0f, 1.0f, 32.0f,
                      1.0f);

    ggml_tensor * k_4d = k;
    ggml_tensor * v_4d = nullptr;
    int64_t       T_k  = T_q;
    if (k_cache_in != nullptr || max_kv_len > 0) {
        ggml_tensor * k_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, k), kv_dim, T_q);
        ggml_tensor * v_2d = v;  // already contiguous [kv_dim, T_q]
        if (k_cache_in != nullptr && v_cache_in != nullptr) {
            k_2d = ggml_concat(ctx, k_cache_in, k_2d, 1);
            v_2d = ggml_concat(ctx, v_cache_in, v_2d, 1);
        }
        T_k = k_2d->ne[1];
        if (max_kv_len > 0 && T_k > max_kv_len) {
            const int64_t drop = T_k - max_kv_len;
            new_k_out          = slice_dim1(ctx, k_2d, drop, max_kv_len);
            new_v_out          = slice_dim1(ctx, v_2d, drop, max_kv_len);
        } else {
            new_k_out = k_2d;
            new_v_out = v_2d;
        }
        k_4d = ggml_reshape_4d(ctx, k_2d, hd, nkv, T_k, 1);
        v_4d = ggml_reshape_4d(ctx, v_2d, hd, nkv, T_k, 1);
    } else {
        new_k_out = nullptr;
        new_v_out = nullptr;
        v_4d      = ggml_reshape_4d(ctx, v, hd, nkv, T_q, 1);
    }

    const float   scale = 1.0f / std::sqrt(static_cast<float>(hd));
    ggml_tensor * o     = nullptr;
    if (use_flash) {
        // Contiguous Q/K/V keeps CPU flash_attn fast (680 ms vs 1240 ms) while still 15 ms (380x+) on GPU!
        ggml_tensor * Q_att = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        ggml_tensor * K_att = ggml_cont(ctx, ggml_permute(ctx, k_4d, 0, 2, 1, 3));
        ggml_tensor * V_att = ggml_cont(ctx, ggml_permute(ctx, v_4d, 0, 2, 1, 3));
        o                   = ggml_flash_attn_ext(ctx, Q_att, K_att, V_att, mask_f16, scale, 0.0f, 0.0f);
        o                   = ggml_reshape_2d(ctx, o, d, T_q);
    } else {
        ggml_tensor * Q_att = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        ggml_tensor * K_att = ggml_cont(ctx, ggml_permute(ctx, k_4d, 0, 2, 1, 3));
        ggml_tensor * V_att = ggml_cont(ctx, ggml_permute(ctx, v_4d, 0, 2, 1, 3));
        ggml_tensor * K_exp = K_att;
        ggml_tensor * V_exp = V_att;
        if (n_groups > 1) {
            ggml_tensor * K_4d = ggml_reshape_4d(ctx, K_att, hd, T_k, 1, nkv);
            ggml_tensor * V_4d = ggml_reshape_4d(ctx, V_att, hd, T_k, 1, nkv);
            ggml_tensor * Kt   = ggml_new_tensor_4d(ctx, K_att->type, hd, T_k, n_groups, nkv);
            ggml_tensor * Vt   = ggml_new_tensor_4d(ctx, V_att->type, hd, T_k, n_groups, nkv);
            K_exp              = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_repeat(ctx, K_4d, Kt)), hd, T_k, nh, 1);
            V_exp              = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_repeat(ctx, V_4d, Vt)), hd, T_k, nh, 1);
        }
        ggml_tensor * scores = ggml_mul_mat(ctx, K_exp, Q_att);
        ggml_tensor * mask32 = (mask_f16 != nullptr) ? ggml_cast(ctx, mask_f16, GGML_TYPE_F32) : nullptr;
        ggml_tensor * probs  = ggml_soft_max_ext(ctx, scores, mask32, scale, 0.0f);
        ggml_tensor * vt     = ggml_cont(ctx, ggml_permute(ctx, V_exp, 1, 0, 2, 3));
        o                    = ggml_mul_mat(ctx, vt, probs);
        o                    = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));
        o                    = ggml_reshape_2d(ctx, o, d, T_q);
    }

    return ggml_add(ctx, x, linear(ctx, o, wo_w));
}

ggml_tensor * repeat_interleave_2x(ggml_context * ctx, ggml_tensor * h80, int t40) {
    // h80: [D, T80] -> [D, 1, T80] -> repeat to [D, 2, T80] -> reshape [D, 2*T80] -> slice [D, t40]
    const int64_t D   = h80->ne[0];
    const int64_t T80 = h80->ne[1];
    ggml_tensor * h3  = ggml_reshape_3d(ctx, h80, D, 1, T80);
    ggml_tensor * rep = ggml_new_tensor_3d(ctx, h80->type, D, 2, T80);
    ggml_tensor * up  = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_repeat(ctx, h3, rep)), D, 2 * T80);
    if (up->ne[1] > t40) {
        up = slice_dim1(ctx, up, 0, t40);
    }
    return up;
}

void mark_dump(ggml_tensor * t, const char * name) {
    if (t == nullptr) return;
    ggml_set_name(t, name);
    transcribe::debug::mark_tensor_for_dump(t);
}

}  // namespace

void fill_stream_causal_mask_f16(ggml_fp16_t * out, int kv_len, int t_q, int chunk_frames, int left_context_frames) {
    const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf_f16 = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    const int         t_k      = kv_len + t_q;
    for (int q = 0; q < t_q; ++q) {
        const int c_end   = kv_len + ((q / chunk_frames) + 1) * chunk_frames;
        const int c_start = (left_context_frames > 0) ? (kv_len + (q / chunk_frames) * chunk_frames - left_context_frames) : 0;
        for (int k = 0; k < t_k; ++k) {
            const bool allowed = (k < c_end) && (k >= c_start);
            out[static_cast<size_t>(q) * static_cast<size_t>(t_k) + static_cast<size_t>(k)] =
                allowed ? zero_f16 : ninf_f16;
        }
    }
}

void fill_block_causal_mask_f16(ggml_fp16_t * out, int t_len, int chunk_frames, int left_context_chunks) {
    const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf_f16 = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    for (int q = 0; q < t_len; ++q) {
        const int cq = (chunk_frames > 0) ? (q / chunk_frames) : 0;
        for (int k = 0; k < t_len; ++k) {
            bool allowed = true;
            if (chunk_frames > 0) {
                const int ck = k / chunk_frames;
                allowed      = (ck <= cq);
                if (left_context_chunks > 0) {
                    allowed = allowed && (ck >= cq - left_context_chunks);
                }
            }
            out[static_cast<size_t>(q) * static_cast<size_t>(t_len) + static_cast<size_t>(k)] =
                allowed ? zero_f16 : ninf_f16;
        }
    }
}

EncoderBuild build_encoder_graph(ggml_context *              ctx,
                                 const OmniEarsFastWeights & w,
                                 const OmniEarsFastHParams & hp,
                                 const EncoderGraphOptions & opts) {
    EncoderBuild eb{};
    if (ctx == nullptr || opts.t10 < 4) return eb;

    const int T10   = opts.t10;
    const int T20   = T10 / 2;
    const int T40   = T20 / 2;
    const int T80   = T40 / 2;
    const int d     = hp.d_model;
    const int f1    = (hp.n_mels + 1) / 2;
    const int f_out = (f1 + 1) / 2;
    const int kv_dim = hp.n_kv_heads * hp.head_dim;
    const int pad_l  = hp.conv_kernel - 1;

    if (T40 <= 0) return eb;
    eb.t40 = T40;
    eb.t80 = T80;

    // Decide whether top Transformer++ stack must execute
    const bool run_tx = opts.compute_ctc || (hp.tdt_ctx_mode != TdtCtxMode::None) || (!hp.tdt_on_40ms);
    eb.ran_tx         = run_tx;
    if (run_tx && T80 <= 0) return eb;

    // 1. Causal 4x Subsampling
    eb.mel_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T10, hp.n_mels, 1, 1);
    ggml_set_input(eb.mel_in);
    mark_dump(eb.mel_in, "frontend.mel_cmvn");

    eb.sub_c1_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hp.n_mels, 1, 1);
    ggml_set_input(eb.sub_c1_in);

    ggml_tensor * x_in = ggml_concat(ctx, eb.sub_c1_in, eb.mel_in, 0);  // [1+T10, n_mels, 1, 1]
    eb.new_sub_c1_out  = ggml_cont(
        ctx, ggml_view_4d(ctx, x_in, 1, hp.n_mels, 1, 1, x_in->nb[1], x_in->nb[2], x_in->nb[3],
                          static_cast<size_t>(T10) * ggml_element_size(x_in)));

    ggml_tensor * h =
        conformer::conv_2d_f32(ctx, f32_weight(ctx, sub_conv_weight(ctx, w.sub_conv1_w)), x_in, 2, 2, 0, 1, 1, 1);
    h = ggml_silu(ctx, add_conv2d_bias(ctx, h, w.sub_conv1_b));  // [T20, f1, C, 1]

    eb.sub_c2_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, f1, hp.conv_channels, 1);
    ggml_set_input(eb.sub_c2_in);

    ggml_tensor * h_in = ggml_concat(ctx, eb.sub_c2_in, h, 0);  // [1+T20, f1, C, 1]
    eb.new_sub_c2_out  = ggml_cont(
        ctx, ggml_view_4d(ctx, h_in, 1, f1, hp.conv_channels, 1, h_in->nb[1], h_in->nb[2], h_in->nb[3],
                          static_cast<size_t>(T20) * ggml_element_size(h_in)));

    h = conformer::conv_2d_dw_direct_f32(ctx, f32_weight(ctx, sub_conv_weight(ctx, w.sub_dw2_w)), h_in, 2, 2, 0, 1, 1,
                                         1);
    h = add_conv2d_bias(ctx, h, w.sub_dw2_b);
    h = conformer::conv_2d_f32(ctx, f32_weight(ctx, w.sub_pw2_w), h, 1, 1, 0, 0, 1, 1);
    h = ggml_silu(ctx, add_conv2d_bias(ctx, h, w.sub_pw2_b));  // [T40, f_out, C, 1]

    if (h->ne[0] != T40 || h->ne[1] != f_out) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "omni_ears_fast: subsampling shape mismatch [%lld,%lld] vs [%d,%d]",
                static_cast<long long>(h->ne[0]), static_cast<long long>(h->ne[1]), T40, f_out);
        return eb;
    }

    // Permute [W=T40, H=f_out, C] -> [f_out, C, T40] -> reshape [C*f_out, T40]
    h = ggml_cont(ctx, ggml_permute(ctx, h, 2, 0, 1, 3));
    h = ggml_reshape_2d(ctx, h, hp.conv_channels * f_out, T40);
    h = rms_norm(ctx, linear(ctx, h, w.sub_out_proj_w), w.sub_norm_w, hp.rms_norm_eps);
    mark_dump(h, "enc.subsampling.out");

    // 2. Bottom Conformer layers @ 40 ms
    eb.pos40_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T40);
    ggml_set_input(eb.pos40_in);
    const int kvl40_0 = (opts.streaming && !opts.conf_kv_lens.empty()) ? opts.conf_kv_lens[0] : 0;
    if (opts.need_mask40) {
        eb.mask40_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kvl40_0 + T40, T40, 1, 1);
        ggml_set_input(eb.mask40_in);
    }

    const int n_conf = hp.n_conformer_layers;
    eb.conf_k_in.assign(static_cast<size_t>(n_conf), nullptr);
    eb.conf_v_in.assign(static_cast<size_t>(n_conf), nullptr);
    eb.conf_conv_in.assign(static_cast<size_t>(n_conf), nullptr);
    eb.new_conf_k_out.assign(static_cast<size_t>(n_conf), nullptr);
    eb.new_conf_v_out.assign(static_cast<size_t>(n_conf), nullptr);
    eb.new_conf_conv_out.assign(static_cast<size_t>(n_conf), nullptr);

    const int max_kv40 = opts.streaming ? (hp.left_context_80ms * 2) : 0;

    for (int li = 0; li < n_conf; ++li) {
        const auto & blk = w.conf_blocks[static_cast<size_t>(li)];
        const int    kvl = (opts.streaming && li < static_cast<int>(opts.conf_kv_lens.size()))
                               ? opts.conf_kv_lens[static_cast<size_t>(li)]
                               : 0;
        if (kvl > 0) {
            eb.conf_k_in[static_cast<size_t>(li)] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_dim, kvl);
            eb.conf_v_in[static_cast<size_t>(li)] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_dim, kvl);
            ggml_set_input(eb.conf_k_in[static_cast<size_t>(li)]);
            ggml_set_input(eb.conf_v_in[static_cast<size_t>(li)]);
        }
        eb.conf_conv_in[static_cast<size_t>(li)] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, pad_l, d);
        ggml_set_input(eb.conf_conv_in[static_cast<size_t>(li)]);

        // FF1 (0.5x)
        h = ggml_add(ctx, h, ggml_scale(ctx, swiglu_ffn(ctx, h, blk.norm_ff1_w, blk.ff1, hp.rms_norm_eps, hp.act_cap), 0.5f));

        // GQA RoPE QK-Norm Attention
        ggml_tensor * nk = nullptr;
        ggml_tensor * nv = nullptr;
        h = gqa_attention(ctx, h, blk.norm_attn_w, blk.q_proj_w, blk.kv_proj_w, blk.q_norm_w, blk.k_norm_w, blk.wo_w,
                          hp, eb.pos40_in, eb.mask40_in, eb.conf_k_in[static_cast<size_t>(li)],
                          eb.conf_v_in[static_cast<size_t>(li)], max_kv40, opts.use_flash, nk, nv);
        eb.new_conf_k_out[static_cast<size_t>(li)] = nk;
        eb.new_conf_v_out[static_cast<size_t>(li)] = nv;

        // Causal k=9 Depthwise Conv with explicit carry cache
        ggml_tensor * c   = rms_norm(ctx, h, blk.norm_conv_w, hp.rms_norm_eps);
        c                 = linear(ctx, c, blk.conv_pw1_w);
        ggml_tensor * u   = slice_dim0(ctx, c, 0, d);
        ggml_tensor * g   = slice_dim0(ctx, c, d, d);
        c                 = ggml_mul(ctx, u, ggml_sigmoid(ctx, g));         // [d, T40]
        ggml_tensor * ct  = ggml_cont(ctx, ggml_permute(ctx, c, 1, 0, 2, 3));  // [T40, d]
        ggml_tensor * cp  = ggml_concat(ctx, eb.conf_conv_in[static_cast<size_t>(li)], ct, 0);  // [pad_l+T40, d]
        eb.new_conf_conv_out[static_cast<size_t>(li)] =
            slice_dim0(ctx, cp, T40, pad_l);  // last pad_l frames along axis 0
        ggml_tensor * cdw = conformer::conv_1d_dw_f32(ctx, f32_weight(ctx, blk.conv_dw_w), cp, 1, 0, 1);  // [T40, d]
        cdw               = ggml_add(ctx, cdw, ggml_reshape_2d(ctx, blk.conv_dw_b, 1, d));
        c                 = ggml_cont(ctx, ggml_permute(ctx, cdw, 1, 0, 2, 3));  // [d, T40]
        c                 = ggml_silu(ctx, rms_norm(ctx, c, blk.conv_norm_w, hp.rms_norm_eps));
        h                 = ggml_add(ctx, h, linear(ctx, c, blk.conv_pw2_w));

        // FF2 (0.5x)
        h = ggml_add(ctx, h, ggml_scale(ctx, swiglu_ffn(ctx, h, blk.norm_ff2_w, blk.ff2, hp.rms_norm_eps, hp.act_cap), 0.5f));
    }

    ggml_tensor * h40 = h;  // [d, T40]
    eb.h40_out        = h40;
    mark_dump(h40, "enc.h40.out");

    ggml_tensor * h_lifted = nullptr;

    // 3. Optional 40 ms -> 80 ms Downsampler + Transformer++ + Lifter
    if (run_tx) {
        // 3a. Causal stride-2 Conv1d + LosslessPairPack80ms
        eb.down_carry_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, d);
        ggml_set_input(eb.down_carry_in);

        ggml_tensor * h40_t  = ggml_cont(ctx, ggml_permute(ctx, h40, 1, 0, 2, 3));  // [T40, d]
        ggml_tensor * h40_p  = ggml_concat(ctx, eb.down_carry_in, h40_t, 0);        // [1+T40, d]
        eb.new_down_carry_out = slice_dim0(ctx, h40_p, T40, 1);                     // [1, d]

        ggml_tensor * conv80 = conformer::conv_1d_f32(ctx, f32_weight(ctx, w.down80_conv_w), h40_p, 2, 0, 1);  // [T80, d]
        conv80               = ggml_silu(ctx, ggml_add(ctx, conv80, ggml_reshape_2d(ctx, w.down80_conv_b, 1, d)));
        conv80               = ggml_cont(ctx, ggml_permute(ctx, conv80, 1, 0, 2, 3));  // [d, T80]

        // PairPack80ms: [d, 2*T80] -> [2*d, T80]
        ggml_tensor * h40_even = (T40 == 2 * T80) ? h40 : slice_dim1(ctx, h40, 0, 2 * T80);
        ggml_tensor * pairs    = ggml_reshape_2d(ctx, ggml_cont(ctx, h40_even), 2 * d, T80);
        ggml_tensor * p_h      = rms_norm(ctx, pairs, w.down80_pair_norm_w, hp.rms_norm_eps);
        ggml_tensor * pair80   = linear(ctx, ggml_silu(ctx, linear(ctx, p_h, w.down80_pair_fc1_w)), w.down80_pair_fc2_w);

        ggml_tensor * h80 = rms_norm(ctx, ggml_add(ctx, conv80, pair80), w.down80_norm_w, hp.rms_norm_eps);

        // 3b. Transformer++ @ 80 ms
        eb.pos80_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T80);
        ggml_set_input(eb.pos80_in);
        const int kvl80_0 = (opts.streaming && !opts.tx_kv_lens.empty()) ? opts.tx_kv_lens[0] : 0;
        if (opts.need_mask80) {
            eb.mask80_stream_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kvl80_0 + T80, T80, 1, 1);
            ggml_set_input(eb.mask80_stream_in);
        }

        const int n_stream_tx = hp.n_stream_tx_layers();
        const int n_run       = (opts.run_offline_tail && !opts.streaming) ? hp.n_transformer_layers : n_stream_tx;
        const int mid_tap_idx = (n_stream_tx / 2 > 0) ? (n_stream_tx / 2 - 1) : 0;
        const int max_kv80    = opts.streaming ? hp.left_context_80ms : 0;

        eb.tx_k_in.assign(static_cast<size_t>(n_stream_tx), nullptr);
        eb.tx_v_in.assign(static_cast<size_t>(n_stream_tx), nullptr);
        eb.new_tx_k_out.assign(static_cast<size_t>(n_stream_tx), nullptr);
        eb.new_tx_v_out.assign(static_cast<size_t>(n_stream_tx), nullptr);

        ggml_tensor * h_tap_early = h80;
        ggml_tensor * h_tap_mid   = h80;
        const bool    do_self_cond =
            opts.compute_ctc || (!hp.tie_self_cond_proj) || (std::fabs(opts.self_cond_scale) > 0.0f);

        for (int li = 0; li < n_run; ++li) {
            const auto & blk         = w.tx_blocks[static_cast<size_t>(li)];
            const bool   is_st_layer = (li < n_stream_tx);
            ggml_tensor * kin        = nullptr;
            ggml_tensor * vin        = nullptr;
            if (opts.streaming && is_st_layer && li < static_cast<int>(opts.tx_kv_lens.size()) &&
                opts.tx_kv_lens[static_cast<size_t>(li)] > 0) {
                const int kvl                        = opts.tx_kv_lens[static_cast<size_t>(li)];
                kin                                  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_dim, kvl);
                vin                                  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_dim, kvl);
                eb.tx_k_in[static_cast<size_t>(li)]  = kin;
                eb.tx_v_in[static_cast<size_t>(li)]  = vin;
                ggml_set_input(kin);
                ggml_set_input(vin);
            }
            ggml_tensor * amask = is_st_layer ? eb.mask80_stream_in : nullptr;
            ggml_tensor * nk    = nullptr;
            ggml_tensor * nv    = nullptr;
            h80 = gqa_attention(ctx, h80, blk.norm_attn_w, blk.q_proj_w, blk.kv_proj_w, blk.q_norm_w, blk.k_norm_w,
                                blk.wo_w, hp, eb.pos80_in, amask, kin, vin, is_st_layer ? max_kv80 : 0, opts.use_flash,
                                nk, nv);
            if (is_st_layer) {
                eb.new_tx_k_out[static_cast<size_t>(li)] = nk;
                eb.new_tx_v_out[static_cast<size_t>(li)] = nv;
            }
            h80 = ggml_add(ctx, h80, swiglu_ffn(ctx, h80, blk.norm_ff_w, blk.ff, hp.rms_norm_eps, hp.act_cap));

            if (li == hp.inter_tx_idx && do_self_cond) {
                ggml_tensor * inter_logits =
                    linear(ctx, rms_norm(ctx, h80, w.final_norm_w, hp.rms_norm_eps), w.ctc_head_w, w.ctc_head_b);
                ggml_tensor * probs = ggml_soft_max(ctx, inter_logits);
                if (hp.tie_self_cond_proj) {
                    if (std::fabs(opts.self_cond_scale) > 0.0f) {
                        ggml_tensor * wt = (w.ctc_head_w_t != nullptr)
                                               ? w.ctc_head_w_t
                                               : ggml_cont(ctx, ggml_transpose(ctx, f32_weight(ctx, w.ctc_head_w)));
                        ggml_tensor * sc = ggml_scale(ctx, ggml_mul_mat(ctx, wt, probs), opts.self_cond_scale);
                        h80              = ggml_add(ctx, h80, sc);
                    }
                } else if (w.self_cond_proj_w != nullptr) {
                    h80 = ggml_add(ctx, h80, linear(ctx, probs, w.self_cond_proj_w));
                }
            }
            if (li == mid_tap_idx) {
                h_tap_mid = h80;
            }
            if (li == n_stream_tx - 1) {
                eb.h80_stream_out = h80;
            }
        }
        eb.h_tap_early_out = h_tap_early;
        eb.h_tap_mid_out   = h_tap_mid;

        // 3c. CausalMultiTapLifter
        ggml_tensor * h_last = rms_norm(ctx, h80, w.final_norm_w, hp.rms_norm_eps);
        eb.lifter_prev_in    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 1);
        ggml_set_input(eb.lifter_prev_in);
        eb.new_lifter_prev_out = slice_dim1(ctx, h_last, T80 - 1, 1);

        ggml_tensor * h_prev =
            (T80 > 1) ? ggml_concat(ctx, eb.lifter_prev_in, slice_dim1(ctx, h_last, 0, T80 - 1), 1) : eb.lifter_prev_in;
        ggml_tensor * vel    = ggml_sub(ctx, h_last, h_prev);
        ggml_tensor * cat4   = ggml_concat(ctx, ggml_concat(ctx, h_tap_early, h_tap_mid, 0),
                                           ggml_concat(ctx, h_last, vel, 0), 0);  // [4*d, T80]
        h_lifted             = rms_norm(ctx, ggml_add(ctx, h_last, linear(ctx, cat4, w.lifter_proj_w)), w.lifter_norm_w,
                                        hp.rms_norm_eps);
        eb.h_lifted_out      = h_lifted;
        mark_dump(h_lifted, "enc.h_lifted.out");
    }

    // 4. 40 ms TDT Feature Stream
    ggml_tensor * h_tdt = h40;
    if (hp.tdt_on_40ms) {
        ggml_tensor * h_tdt_raw = h40;
        if (hp.tdt_ctx_mode == TdtCtxMode::LinearRepeat && h_lifted != nullptr && w.tdt_40ms_ctx_w != nullptr) {
            ggml_tensor * h_up40 = repeat_interleave_2x(ctx, h_lifted, T40);
            h_tdt_raw            = ggml_add(ctx, h40, linear(ctx, h_up40, w.tdt_40ms_ctx_w));
        } else if (hp.tdt_ctx_mode == TdtCtxMode::PairUnpack && h_lifted != nullptr && w.tdt_40ms_ctx_w != nullptr) {
            // Lossless causal 80ms -> 40ms pair-unpack: [d, T80] -> [2*d, T80] -> [d, 2*T80]
            ggml_tensor * unpacked = linear(ctx, h_lifted, w.tdt_40ms_ctx_w);  // [2*d, T80]
            unpacked               = ggml_reshape_2d(ctx, ggml_cont(ctx, unpacked), d, 2 * T80);
            if (unpacked->ne[1] > T40) unpacked = slice_dim1(ctx, unpacked, 0, T40);
            h_tdt_raw = ggml_add(ctx, h40, unpacked);
        }
        h_tdt = rms_norm(ctx, h_tdt_raw, w.tdt_40ms_norm_w, hp.rms_norm_eps);
    } else if (h_lifted != nullptr) {
        h_tdt = h_lifted;
    }
    eb.h_tdt_40ms_out = h_tdt;
    mark_dump(eb.h_tdt_40ms_out, "enc.h_tdt_40ms.out");
    ggml_set_output(eb.h_tdt_40ms_out);

    // 5. Optional 40 ms / 80 ms CTC Head
    if (opts.compute_ctc && h_lifted != nullptr) {
        if (hp.use_40ms_ctc && w.ctc_40ms_linear_w != nullptr && w.ctc_40ms_norm_w != nullptr) {
            ggml_tensor * h_up40   = repeat_interleave_2x(ctx, h_lifted, T40);
            ggml_tensor * h_ctc_in = rms_norm(ctx, linear(ctx, ggml_concat(ctx, h40, h_up40, 0), w.ctc_40ms_linear_w),
                                              w.ctc_40ms_norm_w, hp.rms_norm_eps);
            eb.ctc_logits_out      = linear(ctx, h_ctc_in, w.ctc_head_w, w.ctc_head_b);
        } else {
            eb.ctc_logits_out = linear(ctx, h_lifted, w.ctc_head_w, w.ctc_head_b);
        }
        mark_dump(eb.ctc_logits_out, "ctc.logits.raw");
        ggml_set_output(eb.ctc_logits_out);
    }

    // 6. Build graph & expand outputs + streaming carry side-outputs
    eb.graph = ggml_new_graph_custom(ctx, 32768, false);
    if (eb.graph == nullptr) return eb;
    ggml_build_forward_expand(eb.graph, eb.h_tdt_40ms_out);
    if (eb.h_lifted_out != nullptr) {
        ggml_set_output(eb.h_lifted_out);
        ggml_build_forward_expand(eb.graph, eb.h_lifted_out);
    }
    if (eb.ctc_logits_out != nullptr) ggml_build_forward_expand(eb.graph, eb.ctc_logits_out);

    if (opts.streaming) {
        ggml_set_output(eb.new_sub_c1_out);
        ggml_set_output(eb.new_sub_c2_out);
        ggml_build_forward_expand(eb.graph, eb.new_sub_c1_out);
        ggml_build_forward_expand(eb.graph, eb.new_sub_c2_out);
        for (int li = 0; li < n_conf; ++li) {
            ggml_set_output(eb.new_conf_k_out[static_cast<size_t>(li)]);
            ggml_set_output(eb.new_conf_v_out[static_cast<size_t>(li)]);
            ggml_set_output(eb.new_conf_conv_out[static_cast<size_t>(li)]);
            ggml_build_forward_expand(eb.graph, eb.new_conf_k_out[static_cast<size_t>(li)]);
            ggml_build_forward_expand(eb.graph, eb.new_conf_v_out[static_cast<size_t>(li)]);
            ggml_build_forward_expand(eb.graph, eb.new_conf_conv_out[static_cast<size_t>(li)]);
        }
        if (run_tx) {
            ggml_set_output(eb.new_down_carry_out);
            ggml_set_output(eb.new_lifter_prev_out);
            ggml_build_forward_expand(eb.graph, eb.new_down_carry_out);
            ggml_build_forward_expand(eb.graph, eb.new_lifter_prev_out);
            if (hp.n_offline_layers > 0 && hp.tdt_ctx_mode != TdtCtxMode::None) {
                ggml_set_output(eb.h40_out);
                ggml_set_output(eb.h_tap_early_out);
                ggml_set_output(eb.h_tap_mid_out);
                ggml_set_output(eb.h80_stream_out);
                ggml_build_forward_expand(eb.graph, eb.h40_out);
                ggml_build_forward_expand(eb.graph, eb.h_tap_early_out);
                ggml_build_forward_expand(eb.graph, eb.h_tap_mid_out);
                ggml_build_forward_expand(eb.graph, eb.h80_stream_out);
            }
            for (size_t li = 0; li < eb.new_tx_k_out.size(); ++li) {
                if (eb.new_tx_k_out[li] != nullptr) {
                    ggml_set_output(eb.new_tx_k_out[li]);
                    ggml_set_output(eb.new_tx_v_out[li]);
                    ggml_build_forward_expand(eb.graph, eb.new_tx_k_out[li]);
                    ggml_build_forward_expand(eb.graph, eb.new_tx_v_out[li]);
                }
            }
        }
    }

    return eb;
}

OfflineRefineBuild build_offline_refine_graph(ggml_context *              ctx,
                                              const OmniEarsFastWeights & w,
                                              const OmniEarsFastHParams & hp,
                                              int                         t40,
                                              int                         t80,
                                              bool                        use_flash) {
    OfflineRefineBuild rb{};
    if (ctx == nullptr || t40 <= 0 || t80 <= 0 || hp.n_offline_layers <= 0) return rb;
    const int d           = hp.d_model;
    const int n_stream_tx = hp.n_stream_tx_layers();

    rb.h40_in        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t40);
    rb.tap_early_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t80);
    rb.tap_mid_in    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t80);
    rb.h80_stream_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, t80);
    rb.pos80_in      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, t80);
    ggml_set_input(rb.h40_in);
    ggml_set_input(rb.tap_early_in);
    ggml_set_input(rb.tap_mid_in);
    ggml_set_input(rb.h80_stream_in);
    ggml_set_input(rb.pos80_in);

    ggml_tensor * h80 = rb.h80_stream_in;
    for (int li = n_stream_tx; li < hp.n_transformer_layers; ++li) {
        const auto &  blk = w.tx_blocks[static_cast<size_t>(li)];
        ggml_tensor * nk  = nullptr;
        ggml_tensor * nv  = nullptr;
        // Bidirectional full-utterance refinement over cached streaming h80!
        h80 = gqa_attention(ctx, h80, blk.norm_attn_w, blk.q_proj_w, blk.kv_proj_w, blk.q_norm_w, blk.k_norm_w,
                            blk.wo_w, hp, rb.pos80_in, nullptr, nullptr, nullptr, 0, use_flash, nk, nv);
        h80 = ggml_add(ctx, h80, swiglu_ffn(ctx, h80, blk.norm_ff_w, blk.ff, hp.rms_norm_eps, hp.act_cap));
    }

    ggml_tensor * h_last = rms_norm(ctx, h80, w.final_norm_w, hp.rms_norm_eps);
    ggml_tensor * z0     = ggml_scale(ctx, slice_dim1(ctx, h_last, 0, 1), 0.0f);
    ggml_tensor * h_prev = (t80 > 1) ? ggml_concat(ctx, z0, slice_dim1(ctx, h_last, 0, t80 - 1), 1) : z0;
    ggml_tensor * vel    = ggml_sub(ctx, h_last, h_prev);
    ggml_tensor * cat4   = ggml_concat(ctx, ggml_concat(ctx, rb.tap_early_in, rb.tap_mid_in, 0),
                                       ggml_concat(ctx, h_last, vel, 0), 0);
    ggml_tensor * h_lifted =
        rms_norm(ctx, ggml_add(ctx, h_last, linear(ctx, cat4, w.lifter_proj_w)), w.lifter_norm_w, hp.rms_norm_eps);

    ggml_tensor * h_tdt_raw = rb.h40_in;
    if (hp.tdt_ctx_mode == TdtCtxMode::LinearRepeat && w.tdt_40ms_ctx_w != nullptr) {
        ggml_tensor * h_up40 = repeat_interleave_2x(ctx, h_lifted, t40);
        h_tdt_raw            = ggml_add(ctx, rb.h40_in, linear(ctx, h_up40, w.tdt_40ms_ctx_w));
    } else if (hp.tdt_ctx_mode == TdtCtxMode::PairUnpack && w.tdt_40ms_ctx_w != nullptr) {
        ggml_tensor * unpacked = linear(ctx, h_lifted, w.tdt_40ms_ctx_w);
        unpacked               = ggml_reshape_2d(ctx, ggml_cont(ctx, unpacked), d, 2 * t80);
        if (unpacked->ne[1] > t40) unpacked = slice_dim1(ctx, unpacked, 0, t40);
        h_tdt_raw = ggml_add(ctx, rb.h40_in, unpacked);
    }
    rb.h_tdt_40ms_out = rms_norm(ctx, h_tdt_raw, w.tdt_40ms_norm_w, hp.rms_norm_eps);
    ggml_set_output(rb.h_tdt_40ms_out);

    rb.graph = ggml_new_graph_custom(ctx, 8192, false);
    if (rb.graph == nullptr) return rb;
    ggml_build_forward_expand(rb.graph, rb.h_tdt_40ms_out);
    return rb;
}

}  // namespace transcribe::omni_ears_fast