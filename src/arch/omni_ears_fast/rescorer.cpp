// arch/omni_ears_fast/rescorer.cpp - bit-exact CompactAEDRescorer4L-compatible batched AED rescoring.
#include "rescorer.h"

#include "ggml-alloc.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace transcribe::omni_ears_fast {
namespace {

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    return y;
}

ggml_tensor * rms(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps = 1e-6f) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

struct SplitKv {
    ggml_tensor * k;
    ggml_tensor * v;
};

SplitKv split_kv(ggml_context * ctx,
                 ggml_tensor *  fused,
                 int            head_dim,
                 int            n_kv_heads,
                 int64_t        length,
                 int64_t        batch) {
    const int    kv_dim = head_dim * n_kv_heads;
    const size_t es     = ggml_element_size(fused);
    ggml_tensor * k = ggml_view_4d(ctx, fused, head_dim, n_kv_heads, length, batch,
                                   /*nb1=*/head_dim * es,
                                   /*nb2=*/2 * kv_dim * es,
                                   /*nb3=*/2 * kv_dim * length * es,
                                   /*offset=*/0);
    ggml_tensor * v = ggml_view_4d(ctx, fused, head_dim, n_kv_heads, length, batch,
                                   /*nb1=*/head_dim * es,
                                   /*nb2=*/2 * kv_dim * es,
                                   /*nb3=*/2 * kv_dim * length * es,
                                   /*offset=*/static_cast<size_t>(kv_dim) * es);
    return { ggml_cont(ctx, k), ggml_cont(ctx, v) };
}

SplitKv repeat_kv_batch(ggml_context * ctx, const SplitKv & one, int head_dim, int n_kv_heads, int64_t length, int batch) {
    ggml_tensor * kt = ggml_new_tensor_4d(ctx, one.k->type, head_dim, n_kv_heads, length, batch);
    ggml_tensor * vt = ggml_new_tensor_4d(ctx, one.v->type, head_dim, n_kv_heads, length, batch);
    return { ggml_cont(ctx, ggml_repeat(ctx, one.k, kt)), ggml_cont(ctx, ggml_repeat(ctx, one.v, vt)) };
}

ggml_tensor * attention_output(ggml_context * ctx,
                               ggml_tensor *  q,
                               ggml_tensor *  k,
                               ggml_tensor *  v,
                               ggml_tensor *  mask,
                               int            head_dim,
                               int            n_heads,
                               int64_t        length,
                               int64_t        batch) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    return ggml_reshape_3d(ctx, o, head_dim * n_heads, length, batch);
}

}  // namespace

transcribe_status BatchedAedRescorer::init(const OmniEarsFastWeights & weights,
                                           const OmniEarsFastHParams & hp,
                                           ggml_backend_t              primary_be) {
    free();
    if (hp.rescorer_n_layers == 0) return TRANSCRIBE_OK;
    if (primary_be == nullptr || weights.rescorer.tok_emb_w == nullptr || weights.rescorer.norm_w == nullptr ||
        static_cast<int>(weights.rescorer.layers.size()) != hp.rescorer_n_layers) {
        return TRANSCRIBE_ERR_GGUF;
    }
    weights_     = &weights;
    backend_     = primary_be;
    d_enc_       = hp.d_model;
    d_model_     = hp.rescorer_d_model;
    n_heads_     = hp.rescorer_n_heads;
    n_kv_heads_  = hp.rescorer_n_kv_heads;
    d_ff_        = hp.rescorer_d_ff;
    vocab_       = hp.rescorer_vocab_size;
    n_layers_    = hp.rescorer_n_layers;
    bos_id_      = hp.bos_id;
    eos_id_      = hp.eos_id;
    alpha_       = hp.rescorer_alpha;
    len_penalty_ = hp.rescorer_len_penalty;
    enabled_     = true;
    return TRANSCRIBE_OK;
}

void BatchedAedRescorer::free() noexcept {
    weights_       = nullptr;
    backend_       = nullptr;
    enabled_       = false;
    last_graph_ms_ = 0.0;
}

transcribe_status BatchedAedRescorer::score_hypotheses(const float *                     enc_h,
                                                       int                               t_enc,
                                                       const std::vector<TdtHypothesis> & hyps,
                                                       std::vector<float> &              out_log_probs) const {
    out_log_probs.clear();
    if (!enabled_) return TRANSCRIBE_OK;
    if (enc_h == nullptr || t_enc <= 0 || backend_ == nullptr || weights_ == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const int B = static_cast<int>(hyps.size());
    if (B <= 0) return TRANSCRIBE_OK;
    if (B > 64) return TRANSCRIBE_ERR_INVALID_ARG;

    int L = 1;
    for (const auto & h : hyps) {
        if (h.tokens.size() > 4096) return TRANSCRIBE_ERR_INVALID_ARG;
        L = std::max(L, static_cast<int>(h.tokens.size()) + 1);
        for (const auto & t : h.tokens) {
            if (t.id < 0 || t.id >= vocab_) return TRANSCRIBE_ERR_INVALID_ARG;
        }
    }
    if (bos_id_ < 0 || bos_id_ >= vocab_ || eos_id_ < 0 || eos_id_ >= vocab_) return TRANSCRIBE_ERR_GGUF;

    const int64_t hd       = d_model_ / n_heads_;
    const size_t  n_logits = static_cast<size_t>(vocab_) * static_cast<size_t>(L) * static_cast<size_t>(B);
    if (n_logits > (size_t{ 1 } << 31)) return TRANSCRIBE_ERR_OOM;

    ggml_init_params ip{};
    ip.mem_size = 96 * 1024 * 1024 + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) return TRANSCRIBE_ERR_OOM;
    ggml_gallocr_t       alloc  = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    auto cleanup = [&]() {
        if (alloc != nullptr) ggml_gallocr_free(alloc);
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    };

    // Native d_enc input, exactly CompactAEDRescorer4L: no enc_proj or encoder norm.
    ggml_tensor * enc_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_enc_, t_enc);
    ggml_tensor * ids_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, L, B);
    ggml_tensor * pos_in  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
    ggml_tensor * mask_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, L, L, 1, B);
    ggml_set_input(enc_in);
    ggml_set_input(ids_in);
    ggml_set_input(pos_in);
    ggml_set_input(mask_in);

    const auto & w        = weights_->rescorer;
    ggml_tensor * ids_flat = ggml_reshape_1d(ctx, ids_in, static_cast<int64_t>(L) * B);
    ggml_tensor * x        = ggml_get_rows(ctx, w.tok_emb_w, ids_flat);
    x                      = ggml_reshape_3d(ctx, x, d_model_, L, B);
    ggml_cgraph * gf       = ggml_new_graph(ctx);

    for (int li = 0; li < n_layers_; ++li) {
        const auto & lw = w.layers[static_cast<size_t>(li)];

        // GQACrossAttnDecoderBlock: norm_sa -> Q/K RMSNorm(Dh) -> NeoX RoPE -> causal GQA.
        ggml_tensor * xn    = rms(ctx, x, lw.norm_sa_w);
        ggml_tensor * q     = linear(ctx, lw.sa_q_w, xn);
        ggml_tensor * fused = linear(ctx, lw.sa_kv_w, xn);
        q                   = ggml_reshape_4d(ctx, q, hd, n_heads_, L, B);
        SplitKv kv          = split_kv(ctx, fused, static_cast<int>(hd), n_kv_heads_, L, B);
        q                   = rms(ctx, q, lw.sa_q_norm_w);
        kv.k                = rms(ctx, kv.k, lw.sa_k_norm_w);
        q = ggml_rope_ext(ctx, q, pos_in, nullptr, static_cast<int>(hd), GGML_ROPE_TYPE_NEOX,
                          L, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        kv.k = ggml_rope_ext(ctx, kv.k, pos_in, nullptr, static_cast<int>(hd), GGML_ROPE_TYPE_NEOX,
                             L, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * attn = attention_output(ctx, q, kv.k, kv.v, mask_in, static_cast<int>(hd), n_heads_, L, B);
        x                  = ggml_add(ctx, x, linear(ctx, lw.sa_wo_w, attn));

        // Precompute this layer's cross K/V ONCE on [1,S,d_enc], Q/K-norm, then expand to K beams.
        xn     = rms(ctx, x, lw.norm_ca_w);
        q      = linear(ctx, lw.ca_q_w, xn);
        q      = ggml_reshape_4d(ctx, q, hd, n_heads_, L, B);
        q      = rms(ctx, q, lw.ca_q_norm_w);
        fused  = linear(ctx, lw.ca_kv_w, enc_in);
        SplitKv cross_1 = split_kv(ctx, fused, static_cast<int>(hd), n_kv_heads_, t_enc, 1);
        cross_1.k       = rms(ctx, cross_1.k, lw.ca_k_norm_w);
        kv              = repeat_kv_batch(ctx, cross_1, static_cast<int>(hd), n_kv_heads_, t_enc, B);
        attn            = attention_output(ctx, q, kv.k, kv.v, nullptr, static_cast<int>(hd), n_heads_, L, B);
        x               = ggml_add(ctx, x, linear(ctx, lw.ca_wo_w, attn));

        // SwiGLUFFN defaults act_cap=32 in omniears_v3_arch.py (required for numerical parity).
        ggml_tensor * ff   = rms(ctx, x, lw.norm_ff_w);
        ggml_tensor * gate = ggml_silu(ctx, linear(ctx, lw.ff.w1_w, ff));
        ggml_tensor * up   = linear(ctx, lw.ff.w3_w, ff);
        ggml_tensor * h    = ggml_mul(ctx, gate, up);
        h                  = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, h, 1.0f / 32.0f)), 32.0f);
        x                  = ggml_add(ctx, x, linear(ctx, lw.ff.w2_w, h));
    }
    x = rms(ctx, x, w.norm_w);
    ggml_tensor * logits = linear(ctx, w.lm_head_w != nullptr ? w.lm_head_w : w.tok_emb_w, x);
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);

    buffer = ggml_backend_alloc_ctx_tensors(ctx, backend_);
    if (buffer == nullptr) {
        cleanup();
        return TRANSCRIBE_ERR_OOM;
    }
    alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (alloc == nullptr || !ggml_gallocr_alloc_graph(alloc, gf)) {
        cleanup();
        return TRANSCRIBE_ERR_OOM;
    }

    std::vector<int32_t> ids(static_cast<size_t>(L) * static_cast<size_t>(B), eos_id_);
    std::vector<int32_t> pos(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) pos[static_cast<size_t>(i)] = i;
    for (int b = 0; b < B; ++b) {
        int32_t * dst = ids.data() + static_cast<size_t>(b) * static_cast<size_t>(L);
        dst[0]        = bos_id_;
        for (size_t i = 0; i < hyps[static_cast<size_t>(b)].tokens.size(); ++i) {
            dst[i + 1] = hyps[static_cast<size_t>(b)].tokens[i].id;
        }
    }
    // Pure causal mask, including padded queries, exactly PyTorch is_causal=True.
    std::vector<ggml_fp16_t> mask(static_cast<size_t>(L) * static_cast<size_t>(L) * static_cast<size_t>(B));
    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    for (int b = 0; b < B; ++b) {
        ggml_fp16_t * mb = mask.data() + static_cast<size_t>(b) * static_cast<size_t>(L) * static_cast<size_t>(L);
        for (int qi = 0; qi < L; ++qi) {
            for (int ki = 0; ki < L; ++ki) {
                mb[static_cast<size_t>(qi) * static_cast<size_t>(L) + static_cast<size_t>(ki)] = ki <= qi ? keep : drop;
            }
        }
    }
    ggml_backend_tensor_set(enc_in, enc_h, 0, static_cast<size_t>(d_enc_) * static_cast<size_t>(t_enc) * sizeof(float));
    ggml_backend_tensor_set(ids_in, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(pos_in, pos.data(), 0, pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask_in, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));

    const int64_t graph_t0 = ggml_time_us();
    const ggml_status graph_status = ggml_backend_graph_compute(backend_, gf);
    last_graph_ms_ = static_cast<double>(ggml_time_us() - graph_t0) / 1000.0;
    if (graph_status != GGML_STATUS_SUCCESS) {
        cleanup();
        return TRANSCRIBE_ERR_BACKEND;
    }
    std::vector<float> all_logits(n_logits);
    ggml_backend_tensor_get(logits, all_logits.data(), 0, all_logits.size() * sizeof(float));
    cleanup();

    out_log_probs.assign(static_cast<size_t>(B), 0.0f);
    for (int b = 0; b < B; ++b) {
        const auto & tokens = hyps[static_cast<size_t>(b)].tokens;
        double lp_sum = 0.0;
        for (size_t i = 0; i <= tokens.size(); ++i) {
            const int target = i < tokens.size() ? tokens[i].id : eos_id_;
            const float * row = all_logits.data() +
                (static_cast<size_t>(b) * static_cast<size_t>(L) + i) * static_cast<size_t>(vocab_);
            float mx = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < vocab_; ++v) mx = std::max(mx, row[v]);
            double sum = 0.0;
            for (int v = 0; v < vocab_; ++v) sum += std::exp(static_cast<double>(row[v] - mx));
            const double lp = static_cast<double>(row[target]) - static_cast<double>(mx) - std::log(sum);
            if (!std::isfinite(lp)) {
                out_log_probs.clear();
                return TRANSCRIBE_ERR_BACKEND;
            }
            lp_sum += lp;
        }
        out_log_probs[static_cast<size_t>(b)] = static_cast<float>(lp_sum);
    }
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::omni_ears_fast
