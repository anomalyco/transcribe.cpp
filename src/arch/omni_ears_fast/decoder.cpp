// arch/omni_ears_fast/decoder.cpp - FastTDTHead (2-layer LSTM + SiLU joint) + CTC + vocab rescoring.
#include "decoder.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "transcribe-backend.h"
#include "transcribe-log.h"
#include "transcribe-tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <thread>

namespace transcribe::omni_ears_fast {
namespace {

bool read_tensor_to_f32(const ggml_tensor * t, std::vector<float> & out) {
    if (t == nullptr) {
        return false;
    }
    const size_t  nbytes = ggml_nbytes(t);
    const int64_t nelem  = ggml_nelements(t);
    if (nbytes == 0 || nelem <= 0) {
        return false;
    }
    out.resize(static_cast<size_t>(nelem));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, nbytes);
        return true;
    }
    const auto * tt = ggml_get_type_traits(t->type);
    if (tt == nullptr || tt->to_float == nullptr) {
        return false;
    }
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    tt->to_float(raw.data(), out.data(), nelem);
    return true;
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

void matvec_add(const float * W, const float * x, const float * b, float * y, int out_dim, int in_dim) {
    for (int r = 0; r < out_dim; ++r) {
        const float * row = W + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        float         acc = (b != nullptr) ? b[r] : 0.0f;
        for (int c = 0; c < in_dim; ++c) {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
}

std::string ascii_letters_lower(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char ch : s) {
        if (std::isalnum(ch)) {
            out.push_back(static_cast<char>(std::tolower(ch)));
        }
    }
    return out;
}

int edit_distance(const std::string & a, const std::string & b) {
    const size_t     n = a.size(), m = b.size();
    std::vector<int> dp(m + 1);
    for (size_t j = 0; j <= m; ++j) {
        dp[j] = static_cast<int>(j);
    }
    for (size_t i = 1; i <= n; ++i) {
        int prev = dp[0];
        dp[0]    = static_cast<int>(i);
        for (size_t j = 1; j <= m; ++j) {
            const int tmp = dp[j];
            dp[j]         = (a[i - 1] == b[j - 1]) ? prev : (1 + std::min({ prev, dp[j], dp[j - 1] }));
            prev          = tmp;
        }
    }
    return dp[m];
}

float log_sum_exp(const float * x, int n) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        mx = std::max(mx, x[i]);
    }
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += std::exp(static_cast<double>(x[i] - mx));
    }
    return mx + static_cast<float>(std::log(s));
}

float log_add(float a, float b) {
    if (a <= -1e20f) {
        return b;
    }
    if (b <= -1e20f) {
        return a;
    }
    const float hi = std::max(a, b);
    return hi + std::log(std::exp(a - hi) + std::exp(b - hi));
}

// Persistent single-step out_tok ggml graph on CPU backend (supports Q8_0/Q6_K/Q4_K/F16/F32 SIMD!)
struct OutTokRunner {
    ggml_backend_t be     = nullptr;
    ggml_context * ctx    = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_cgraph *  gf     = nullptr;
    ggml_tensor *  j_in   = nullptr;
    ggml_tensor *  y_out  = nullptr;

    ~OutTokRunner() {
        if (galloc != nullptr) {
            ggml_gallocr_free(galloc);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
        if (be != nullptr) {
            transcribe::safe_backend_free(be);
        }
    }

    bool init(ggml_tensor * out_tok_w, int joint_dim, int n_threads) {
        be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (be == nullptr) {
            return false;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(be);
        if (dev != nullptr) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (reg != nullptr) {
                auto fn = reinterpret_cast<void (*)(ggml_backend_t, int)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_n_threads"));
                const int hw = static_cast<int>(std::thread::hardware_concurrency());
                const int nt = (n_threads > 0) ? n_threads : std::max(4, std::min(16, hw > 0 ? hw : 8));
                if (fn != nullptr) {
                    fn(be, nt);
                }
            }
        }
        ggml_init_params ip{};
        ip.mem_size = 2 * 1024 * 1024;
        ip.no_alloc = true;
        ctx         = ggml_init(ip);
        if (ctx == nullptr) {
            return false;
        }
        j_in  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, joint_dim);
        y_out = ggml_mul_mat(ctx, out_tok_w, j_in);
        gf    = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y_out);
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        if (galloc == nullptr) {
            return false;
        }
        return ggml_gallocr_alloc_graph(galloc, gf);
    }

    bool eval(const float * j_vec, int joint_dim, const float * bias, int vocab, float * out_logits) {
        ggml_backend_tensor_set(j_in, j_vec, 0, static_cast<size_t>(joint_dim) * sizeof(float));
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(y_out, out_logits, 0, static_cast<size_t>(vocab) * sizeof(float));
        for (int i = 0; i < vocab; ++i) {
            out_logits[i] += bias[i];
        }
        return true;
    }
};

}  // namespace

HostTdtDecoder::~HostTdtDecoder() {
    free();
}

namespace {
using pfn_tp_new  = ggml_threadpool_t (*)(ggml_threadpool_params *);
using pfn_tp_free = void (*)(ggml_threadpool_t);
using pfn_tp_set  = void (*)(ggml_backend_t, ggml_threadpool_t);

void * cpu_proc(ggml_backend_t be, const char * name) {
    ggml_backend_dev_t dev = (be != nullptr) ? ggml_backend_get_device(be) : nullptr;
    ggml_backend_reg_t reg = (dev != nullptr) ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return (reg != nullptr) ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}
}  // namespace

void HostTdtDecoder::free() noexcept {
    if (lstm_g_buf_ != nullptr) {
        transcribe::safe_buffer_free(lstm_g_buf_);
        lstm_g_buf_ = nullptr;
    }
    if (lstm_g_ctx_ != nullptr) {
        ggml_free(lstm_g_ctx_);
        lstm_g_ctx_ = nullptr;
    }
    lstm_gf_           = nullptr;
    lstm_x_in_         = nullptr;
    lstm_pj_out_       = nullptr;
    lstm_batch_gf_     = nullptr;
    lstm_batch_x_in_   = nullptr;
    lstm_batch_pj_out_ = nullptr;
    lstm_batch_h_in_.clear();
    lstm_batch_c_in_.clear();
    lstm_batch_h_out_.clear();
    lstm_batch_c_out_.clear();
    lstm_h_in_.clear();
    lstm_c_in_.clear();
    lstm_h_out_.clear();
    lstm_c_out_.clear();
    lstm_wx_g_.clear();
    lstm_wh_g_.clear();
    lstm_b_g_.clear();
    if (tok_g_buf_ != nullptr) {
        transcribe::safe_buffer_free(tok_g_buf_);
        tok_g_buf_ = nullptr;
    }
    if (tok_g_ctx_ != nullptr) {
        ggml_free(tok_g_ctx_);
        tok_g_ctx_ = nullptr;
    }
    tok_gf_          = nullptr;
    tok_j_in_        = nullptr;
    tok_b_in_        = nullptr;
    tok_y_out_       = nullptr;
    tok_arg_out_     = nullptr;
    tok_prob_gf_     = nullptr;
    tok_prob_out_    = nullptr;
    tok_b4_gf_       = nullptr;
    tok_b4_j_in_     = nullptr;
    tok_b4_y_out_    = nullptr;
    tok_b4_prob_out_ = nullptr;
    active_lang_mask_.clear();
    joint_be_     = nullptr;
    joint_is_gpu_ = false;
    if (tok_tp_ != nullptr && tok_w_be_ != nullptr) {
        if (auto tp_set = reinterpret_cast<pfn_tp_set>(cpu_proc(tok_w_be_, "ggml_backend_cpu_set_threadpool"))) {
            tp_set(tok_w_be_, nullptr);
        }
        if (auto tp_free = reinterpret_cast<pfn_tp_free>(cpu_proc(tok_w_be_, "ggml_threadpool_free"))) {
            tp_free(tok_tp_);
        }
        tok_tp_ = nullptr;
    }
    tok_threads_ = 0;
    if (tok_w_buf_ != nullptr) {
        transcribe::safe_buffer_free(tok_w_buf_);
        tok_w_buf_ = nullptr;
    }
    if (tok_w_ctx_ != nullptr) {
        ggml_free(tok_w_ctx_);
        tok_w_ctx_ = nullptr;
    }
    if (tok_w_be_ != nullptr) {
        transcribe::safe_backend_free(tok_w_be_);
        tok_w_be_ = nullptr;
    }
    out_tok_w_    = nullptr;
    enc_proj_g_w_ = nullptr;
}

void HostTdtDecoder::ensure_threadpool(int n_threads) const {
    if (tok_w_be_ == nullptr) {
        return;
    }
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int nt = (n_threads > 0) ? n_threads : std::max(4, std::min(6, hw > 0 ? hw : 6));
    if (nt == tok_threads_ && tok_tp_ != nullptr) {
        return;
    }

    if (tok_tp_ != nullptr) {
        if (auto tp_set = reinterpret_cast<pfn_tp_set>(cpu_proc(tok_w_be_, "ggml_backend_cpu_set_threadpool"))) {
            tp_set(tok_w_be_, nullptr);
        }
        if (auto tp_free = reinterpret_cast<pfn_tp_free>(cpu_proc(tok_w_be_, "ggml_threadpool_free"))) {
            tp_free(tok_tp_);
        }
        tok_tp_ = nullptr;
    }
    if (auto set_nt =
            reinterpret_cast<void (*)(ggml_backend_t, int)>(cpu_proc(tok_w_be_, "ggml_backend_cpu_set_n_threads"))) {
        set_nt(tok_w_be_, nt);
    }
    auto tp_new = reinterpret_cast<pfn_tp_new>(cpu_proc(tok_w_be_, "ggml_threadpool_new"));
    auto tp_set = reinterpret_cast<pfn_tp_set>(cpu_proc(tok_w_be_, "ggml_backend_cpu_set_threadpool"));
    if (tp_new != nullptr && tp_set != nullptr) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(nt);
        tok_tp_                    = tp_new(&tpp);
        if (tok_tp_ != nullptr) {
            tp_set(tok_w_be_, tok_tp_);
        }
    }
    tok_threads_ = nt;
}

bool HostTdtDecoder::eval_out_tok_argmax(const float * j_vec, int n_threads, int32_t & out_tid) const {
    if (joint_be_ == nullptr || tok_gf_ == nullptr || tok_j_in_ == nullptr || tok_arg_out_ == nullptr) {
        return false;
    }
    if (!joint_is_gpu_) {
        ensure_threadpool(n_threads);
    }
    ggml_backend_tensor_set(tok_j_in_, j_vec, 0, static_cast<size_t>(joint_dim_) * sizeof(float));
    if (ggml_backend_graph_compute(joint_be_, tok_gf_) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(tok_arg_out_, &out_tid, 0, sizeof(int32_t));
    return true;
}

bool HostTdtDecoder::eval_out_tok_persistent(const float * j_vec, int n_threads, float * out_logits) const {
    if (joint_be_ == nullptr || tok_gf_ == nullptr || tok_j_in_ == nullptr || tok_y_out_ == nullptr) {
        return false;
    }
    if (!joint_is_gpu_) {
        ensure_threadpool(n_threads);
    }
    ggml_backend_tensor_set(tok_j_in_, j_vec, 0, static_cast<size_t>(joint_dim_) * sizeof(float));
    if (ggml_backend_graph_compute(joint_be_, tok_gf_) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(tok_y_out_, out_logits, 0, static_cast<size_t>(vocab_) * sizeof(float));
    return true;
}

bool HostTdtDecoder::eval_out_tok_probs_persistent(const float * j_vec, int n_threads, float * out_probs) const {
    if (joint_be_ == nullptr || tok_prob_gf_ == nullptr || tok_j_in_ == nullptr || tok_prob_out_ == nullptr) {
        return false;
    }
    if (!joint_is_gpu_) {
        ensure_threadpool(n_threads);
    }
    ggml_backend_tensor_set(tok_j_in_, j_vec, 0, static_cast<size_t>(joint_dim_) * sizeof(float));
    if (ggml_backend_graph_compute(joint_be_, tok_prob_gf_) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(tok_prob_out_, out_probs, 0, static_cast<size_t>(vocab_) * sizeof(float));
    return true;
}

bool HostTdtDecoder::eval_out_tok_probs_batch_persistent(const float * j_vecs,
                                                         int           n_batch,
                                                         int           n_threads,
                                                         float *       out_probs) const {
    if (joint_be_ == nullptr || tok_b4_gf_ == nullptr || tok_b4_j_in_ == nullptr || tok_b4_prob_out_ == nullptr ||
        n_batch <= 0 || n_batch > kTokBatchSize) {
        return false;
    }
    if (!joint_is_gpu_) {
        ensure_threadpool(n_threads);
    }
    ggml_backend_tensor_set(tok_b4_j_in_, j_vecs, 0, static_cast<size_t>(joint_dim_) * kTokBatchSize * sizeof(float));
    if (ggml_backend_graph_compute(joint_be_, tok_b4_gf_) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(tok_b4_prob_out_, out_probs, 0, static_cast<size_t>(vocab_) * n_batch * sizeof(float));
    return true;
}

transcribe_status HostTdtDecoder::init(const OmniEarsFastWeights & w,
                                       const OmniEarsFastHParams & hp,
                                       ggml_backend_t              primary_be) {
    free();
    d_model_   = hp.d_model;
    pred_dim_  = hp.tdt_pred_dim;
    joint_dim_ = hp.tdt_joint_dim;
    vocab_     = hp.tdt_vocab_size;
    n_layers_  = hp.tdt_n_layers;
    blank_id_  = hp.blank_id;
    bos_id_    = hp.bos_id;
    n_special_ = hp.tdt_n_special;
    durations_ = hp.tdt_durations;

    if (!read_tensor_to_f32(w.tdt_pred_emb_w, pred_emb_)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    lstm_.resize(static_cast<size_t>(n_layers_));
    for (int l = 0; l < n_layers_; ++l) {
        const auto & src = w.tdt_lstm[static_cast<size_t>(l)];
        auto &       dst = lstm_[static_cast<size_t>(l)];
        if (!read_tensor_to_f32(src.wx_w, dst.Wx)) {
            return TRANSCRIBE_ERR_GGUF;
        }
        if (!read_tensor_to_f32(src.wh_w, dst.Wh)) {
            return TRANSCRIBE_ERR_GGUF;
        }
        if (!read_tensor_to_f32(src.bias, dst.b)) {
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    if (!read_tensor_to_f32(w.tdt_enc_proj_w, enc_proj_w_)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.tdt_enc_proj_b, enc_proj_b_)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.tdt_pred_proj_w, pred_proj_w_)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.tdt_pred_proj_b, pred_proj_b_)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.tdt_out_tok_b, out_tok_b_)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.tdt_out_dur_w, out_dur_w_)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.tdt_out_dur_b, out_dur_b_)) {
        return TRANSCRIBE_ERR_GGUF;
    }

    // Mirror out_tok_w on CPU backend in its native GGUF dtype (Q8_0/Q6_K/F16/F32)
    tok_w_be_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (tok_w_be_ == nullptr) {
        return TRANSCRIBE_ERR_BACKEND;
    }

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * static_cast<size_t>(16 + n_layers_ * 4);
    ip.no_alloc = true;
    tok_w_ctx_  = ggml_init(ip);
    if (tok_w_ctx_ == nullptr) {
        free();
        return TRANSCRIBE_ERR_OOM;
    }
    out_tok_w_ = ggml_new_tensor_2d(tok_w_ctx_, w.tdt_out_tok_w->type, w.tdt_out_tok_w->ne[0], w.tdt_out_tok_w->ne[1]);
    enc_proj_g_w_ =
        ggml_new_tensor_2d(tok_w_ctx_, w.tdt_enc_proj_w->type, w.tdt_enc_proj_w->ne[0], w.tdt_enc_proj_w->ne[1]);
    pred_proj_g_w_ =
        ggml_new_tensor_2d(tok_w_ctx_, w.tdt_pred_proj_w->type, w.tdt_pred_proj_w->ne[0], w.tdt_pred_proj_w->ne[1]);
    pred_proj_g_b_ = ggml_new_tensor_1d(tok_w_ctx_, GGML_TYPE_F32, joint_dim_);
    lstm_wx_g_.resize(static_cast<size_t>(n_layers_));
    lstm_wh_g_.resize(static_cast<size_t>(n_layers_));
    lstm_b_g_.resize(static_cast<size_t>(n_layers_));
    for (int l = 0; l < n_layers_; ++l) {
        const auto & src = w.tdt_lstm[static_cast<size_t>(l)];
        lstm_wx_g_[static_cast<size_t>(l)] =
            ggml_new_tensor_2d(tok_w_ctx_, src.wx_w->type, src.wx_w->ne[0], src.wx_w->ne[1]);
        lstm_wh_g_[static_cast<size_t>(l)] =
            ggml_new_tensor_2d(tok_w_ctx_, src.wh_w->type, src.wh_w->ne[0], src.wh_w->ne[1]);
        lstm_b_g_[static_cast<size_t>(l)] = ggml_new_tensor_1d(tok_w_ctx_, GGML_TYPE_F32, 4 * pred_dim_);
    }
    tok_w_buf_ = ggml_backend_alloc_ctx_tensors(tok_w_ctx_, tok_w_be_);
    if (tok_w_buf_ == nullptr) {
        free();
        return TRANSCRIBE_ERR_OOM;
    }
    auto copy_raw = [](ggml_tensor * dst, const ggml_tensor * src) {
        const size_t         nb = ggml_nbytes(src);
        std::vector<uint8_t> raw(nb);
        ggml_backend_tensor_get(src, raw.data(), 0, nb);
        ggml_backend_tensor_set(dst, raw.data(), 0, nb);
    };
    copy_raw(out_tok_w_, w.tdt_out_tok_w);
    copy_raw(enc_proj_g_w_, w.tdt_enc_proj_w);
    copy_raw(pred_proj_g_w_, w.tdt_pred_proj_w);
    ggml_backend_tensor_set(pred_proj_g_b_, pred_proj_b_.data(), 0, pred_proj_b_.size() * sizeof(float));
    for (int l = 0; l < n_layers_; ++l) {
        const auto & src = w.tdt_lstm[static_cast<size_t>(l)];
        copy_raw(lstm_wx_g_[static_cast<size_t>(l)], src.wx_w);
        copy_raw(lstm_wh_g_[static_cast<size_t>(l)], src.wh_w);
        ggml_backend_tensor_set(lstm_b_g_[static_cast<size_t>(l)], lstm_[static_cast<size_t>(l)].b.data(), 0,
                                lstm_[static_cast<size_t>(l)].b.size() * sizeof(float));
    }

    // Build ONE persistent single-step out_tok + bias + argmax graph directly on primary_be (GPU if available -> 25x faster, 4-byte readback!)
    {
        ggml_backend_dev_t pdev    = (primary_be != nullptr) ? ggml_backend_get_device(primary_be) : nullptr;
        const bool         use_gpu = (pdev != nullptr && ggml_backend_dev_type(pdev) != GGML_BACKEND_DEVICE_TYPE_CPU);
        joint_be_                  = use_gpu ? primary_be : tok_w_be_;
        joint_is_gpu_              = use_gpu;

        ggml_init_params gip{};
        gip.mem_size = 2 * 1024 * 1024;
        gip.no_alloc = true;
        tok_g_ctx_   = ggml_init(gip);
        if (tok_g_ctx_ == nullptr) {
            free();
            return TRANSCRIBE_ERR_OOM;
        }
        tok_j_in_ = ggml_new_tensor_1d(tok_g_ctx_, GGML_TYPE_F32, joint_dim_);
        ggml_set_input(tok_j_in_);
        tok_b_in_ = ggml_new_tensor_1d(tok_g_ctx_, GGML_TYPE_F32, vocab_);
        ggml_set_input(tok_b_in_);
        ggml_tensor * w_tok = use_gpu ? w.tdt_out_tok_w : out_tok_w_;
        ggml_tensor * mm    = ggml_mul_mat(tok_g_ctx_, w_tok, tok_j_in_);
        tok_y_out_          = ggml_add(tok_g_ctx_, mm, tok_b_in_);
        tok_arg_out_        = ggml_argmax(tok_g_ctx_, tok_y_out_);
        tok_prob_out_       = ggml_soft_max(tok_g_ctx_, tok_y_out_);
        ggml_set_output(tok_y_out_);
        ggml_set_output(tok_arg_out_);
        ggml_set_output(tok_prob_out_);
        tok_gf_ = ggml_new_graph(tok_g_ctx_);
        ggml_build_forward_expand(tok_gf_, tok_arg_out_);
        tok_prob_gf_ = ggml_new_graph(tok_g_ctx_);
        ggml_build_forward_expand(tok_prob_gf_, tok_prob_out_);

        // Beam-4 out_tok graph: one GPU launch/readback for all active hypotheses.
        // tok_b_in_ is shared with the B=1 graphs so language masking updates both paths.
        tok_b4_j_in_ = ggml_new_tensor_2d(tok_g_ctx_, GGML_TYPE_F32, joint_dim_, kTokBatchSize);
        ggml_set_input(tok_b4_j_in_);
        ggml_tensor * b4_mm = ggml_mul_mat(tok_g_ctx_, w_tok, tok_b4_j_in_);
        tok_b4_y_out_       = ggml_add(tok_g_ctx_, b4_mm, tok_b_in_);
        tok_b4_prob_out_    = ggml_soft_max(tok_g_ctx_, tok_b4_y_out_);
        ggml_set_output(tok_b4_y_out_);
        ggml_set_output(tok_b4_prob_out_);
        tok_b4_gf_ = ggml_new_graph(tok_g_ctx_);
        ggml_build_forward_expand(tok_b4_gf_, tok_b4_prob_out_);

        tok_g_buf_ = ggml_backend_alloc_ctx_tensors(tok_g_ctx_, joint_be_);
        if (tok_g_buf_ == nullptr) {
            free();
            return TRANSCRIBE_ERR_OOM;
        }
        ggml_backend_tensor_set(tok_b_in_, out_tok_b_.data(), 0, out_tok_b_.size() * sizeof(float));
        active_lang_mask_ = "__uninit__";
    }

    // Build ONE persistent multi-layer LSTM + pred_proj ggml graph on tok_w_be_ (AVX2/SIMD accelerated!)
    {
        ggml_init_params lip{};
        lip.mem_size = ggml_tensor_overhead() * static_cast<size_t>(84 * n_layers_ + 64) + 2 * ggml_graph_overhead();
        lip.no_alloc = true;
        lstm_g_ctx_  = ggml_init(lip);
        if (lstm_g_ctx_ == nullptr) {
            free();
            return TRANSCRIBE_ERR_OOM;
        }
        lstm_x_in_ = ggml_new_tensor_1d(lstm_g_ctx_, GGML_TYPE_F32, pred_dim_);
        ggml_set_input(lstm_x_in_);
        lstm_h_in_.assign(static_cast<size_t>(n_layers_), nullptr);
        lstm_c_in_.assign(static_cast<size_t>(n_layers_), nullptr);
        lstm_h_out_.assign(static_cast<size_t>(n_layers_), nullptr);
        lstm_c_out_.assign(static_cast<size_t>(n_layers_), nullptr);
        ggml_tensor * cur = lstm_x_in_;
        for (int l = 0; l < n_layers_; ++l) {
            const size_t lu = static_cast<size_t>(l);
            lstm_h_in_[lu]  = ggml_new_tensor_1d(lstm_g_ctx_, GGML_TYPE_F32, pred_dim_);
            lstm_c_in_[lu]  = ggml_new_tensor_1d(lstm_g_ctx_, GGML_TYPE_F32, pred_dim_);
            ggml_set_input(lstm_h_in_[lu]);
            ggml_set_input(lstm_c_in_[lu]);
            ggml_tensor * g  = ggml_add(lstm_g_ctx_,
                                        ggml_add(lstm_g_ctx_, ggml_mul_mat(lstm_g_ctx_, lstm_wx_g_[lu], cur),
                                                 ggml_mul_mat(lstm_g_ctx_, lstm_wh_g_[lu], lstm_h_in_[lu])),
                                        lstm_b_g_[lu]);
            const size_t  eb = sizeof(float);
            ggml_tensor * gi = ggml_sigmoid(lstm_g_ctx_, ggml_view_1d(lstm_g_ctx_, g, pred_dim_, 0));
            ggml_tensor * gf =
                ggml_sigmoid(lstm_g_ctx_, ggml_view_1d(lstm_g_ctx_, g, pred_dim_, static_cast<size_t>(pred_dim_) * eb));
            ggml_tensor * gg = ggml_tanh(
                lstm_g_ctx_, ggml_view_1d(lstm_g_ctx_, g, pred_dim_, static_cast<size_t>(2 * pred_dim_) * eb));
            ggml_tensor * go = ggml_sigmoid(
                lstm_g_ctx_, ggml_view_1d(lstm_g_ctx_, g, pred_dim_, static_cast<size_t>(3 * pred_dim_) * eb));
            ggml_tensor * nc =
                ggml_add(lstm_g_ctx_, ggml_mul(lstm_g_ctx_, gf, lstm_c_in_[lu]), ggml_mul(lstm_g_ctx_, gi, gg));
            ggml_tensor * nh = ggml_mul(lstm_g_ctx_, go, ggml_tanh(lstm_g_ctx_, nc));
            lstm_c_out_[lu]  = nc;
            lstm_h_out_[lu]  = nh;
            ggml_set_output(nc);
            ggml_set_output(nh);
            cur = nh;
        }
        lstm_pj_out_ = ggml_add(lstm_g_ctx_, ggml_mul_mat(lstm_g_ctx_, pred_proj_g_w_, cur), pred_proj_g_b_);
        ggml_set_output(lstm_pj_out_);
        lstm_gf_ = ggml_new_graph(lstm_g_ctx_);
        ggml_build_forward_expand(lstm_gf_, lstm_pj_out_);
        for (int l = 0; l < n_layers_; ++l) {
            ggml_build_forward_expand(lstm_gf_, lstm_c_out_[static_cast<size_t>(l)]);
            ggml_build_forward_expand(lstm_gf_, lstm_h_out_[static_cast<size_t>(l)]);
        }

        lstm_batch_x_in_ = ggml_new_tensor_2d(lstm_g_ctx_, GGML_TYPE_F32, pred_dim_, kLstmBatchSize);
        ggml_set_input(lstm_batch_x_in_);
        lstm_batch_h_in_.assign(static_cast<size_t>(n_layers_), nullptr);
        lstm_batch_c_in_.assign(static_cast<size_t>(n_layers_), nullptr);
        lstm_batch_h_out_.assign(static_cast<size_t>(n_layers_), nullptr);
        lstm_batch_c_out_.assign(static_cast<size_t>(n_layers_), nullptr);
        cur = lstm_batch_x_in_;
        for (int l = 0; l < n_layers_; ++l) {
            const size_t lu      = static_cast<size_t>(l);
            lstm_batch_h_in_[lu] = ggml_new_tensor_2d(lstm_g_ctx_, GGML_TYPE_F32, pred_dim_, kLstmBatchSize);
            lstm_batch_c_in_[lu] = ggml_new_tensor_2d(lstm_g_ctx_, GGML_TYPE_F32, pred_dim_, kLstmBatchSize);
            ggml_set_input(lstm_batch_h_in_[lu]);
            ggml_set_input(lstm_batch_c_in_[lu]);
            ggml_tensor * g  = ggml_add(lstm_g_ctx_,
                                        ggml_add(lstm_g_ctx_, ggml_mul_mat(lstm_g_ctx_, lstm_wx_g_[lu], cur),
                                                 ggml_mul_mat(lstm_g_ctx_, lstm_wh_g_[lu], lstm_batch_h_in_[lu])),
                                        lstm_b_g_[lu]);
            const size_t  eb = sizeof(float);
            ggml_tensor * gi =
                ggml_sigmoid(lstm_g_ctx_, ggml_view_2d(lstm_g_ctx_, g, pred_dim_, kLstmBatchSize, g->nb[1], 0));
            ggml_tensor * gf = ggml_sigmoid(lstm_g_ctx_, ggml_view_2d(lstm_g_ctx_, g, pred_dim_, kLstmBatchSize,
                                                                      g->nb[1], static_cast<size_t>(pred_dim_) * eb));
            ggml_tensor * gg = ggml_tanh(lstm_g_ctx_, ggml_view_2d(lstm_g_ctx_, g, pred_dim_, kLstmBatchSize, g->nb[1],
                                                                   static_cast<size_t>(2 * pred_dim_) * eb));
            ggml_tensor * go =
                ggml_sigmoid(lstm_g_ctx_, ggml_view_2d(lstm_g_ctx_, g, pred_dim_, kLstmBatchSize, g->nb[1],
                                                       static_cast<size_t>(3 * pred_dim_) * eb));
            ggml_tensor * nc =
                ggml_add(lstm_g_ctx_, ggml_mul(lstm_g_ctx_, gf, lstm_batch_c_in_[lu]), ggml_mul(lstm_g_ctx_, gi, gg));
            ggml_tensor * nh      = ggml_mul(lstm_g_ctx_, go, ggml_tanh(lstm_g_ctx_, nc));
            lstm_batch_c_out_[lu] = nc;
            lstm_batch_h_out_[lu] = nh;
            ggml_set_output(nc);
            ggml_set_output(nh);
            cur = nh;
        }
        lstm_batch_pj_out_ = ggml_add(lstm_g_ctx_, ggml_mul_mat(lstm_g_ctx_, pred_proj_g_w_, cur), pred_proj_g_b_);
        ggml_set_output(lstm_batch_pj_out_);
        lstm_batch_gf_ = ggml_new_graph(lstm_g_ctx_);
        ggml_build_forward_expand(lstm_batch_gf_, lstm_batch_pj_out_);
        for (int l = 0; l < n_layers_; ++l) {
            ggml_build_forward_expand(lstm_batch_gf_, lstm_batch_c_out_[static_cast<size_t>(l)]);
            ggml_build_forward_expand(lstm_batch_gf_, lstm_batch_h_out_[static_cast<size_t>(l)]);
        }
        lstm_g_buf_ = ggml_backend_alloc_ctx_tensors(lstm_g_ctx_, tok_w_be_);
        if (lstm_g_buf_ == nullptr) {
            free();
            return TRANSCRIBE_ERR_OOM;
        }
    }

    return TRANSCRIBE_OK;
}

static bool is_latin_language(const std::string & l) {
    return l == "en" || l == "de" || l == "fr" || l == "es" || l == "it" || l == "pt" || l == "nl" || l == "pl" ||
           l == "sv" || l == "da" || l == "no" || l == "fi" || l == "cs" || l == "ro" || l == "hu" || l == "tr";
}

static bool has_non_latin_script_utf8(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c  = static_cast<unsigned char>(s[i]);
        uint32_t            cp = 0;
        if (c < 0x80) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
            i += 4;
        } else {
            // Reject split/incomplete UTF-8 lead bytes that exclusively start non-Latin scripts:
            // 0xD0..0xE0 (Cyrillic/Hebrew/Arabic/Devanagari/etc.) and 0xE3..0xFF (CJK/Kana/Hangul/Emoji).
            // Keeps 0xC2..0xCF (Latin-1/Ext), 0xE1 (Latin-Ext-Add), 0xE2 (punctuation/currency e.g. '€'/'’'/'—'),
            // and 0x80..0xBF continuation bytes (e.g. second half of split '€' / accented Latin) intact.
            if ((c >= 0xD0u && c <= 0xE0u) || c >= 0xE3u) {
                return true;
            }
            i += 1;
            continue;
        }
        // Reject CJK, Hiragana, Katakana, Hangul, Cyrillic, Arabic, Hebrew, Devanagari, Thai, etc.
        // Allow Basic Latin + Latin-1/Ext (<=0x024F), General Punctuation (0x2000..0x206F), Currency (0x20A0..0x20CF).
        if (cp >= 0x0400 && !(cp >= 0x2000 && cp <= 0x20CF)) {
            return true;
        }
    }
    return false;
}

void HostTdtDecoder::set_language_mask(const Tokenizer & tok, const char * lang) const {
    if (tok_b_in_ == nullptr || out_tok_b_.empty()) {
        return;
    }
    std::string norm;
    if (lang != nullptr) {
        for (const char * p = lang; *p != '\0' && *p != '-' && *p != '_'; ++p) {
            unsigned char c = static_cast<unsigned char>(*p);
            if (c >= 'A' && c <= 'Z') {
                norm.push_back(static_cast<char>(c - 'A' + 'a'));
            } else if (c >= 'a' && c <= 'z') {
                norm.push_back(static_cast<char>(c));
            }
        }
    }
    if (norm == "auto") {
        norm.clear();
    }
    const std::string key = is_latin_language(norm) ? "latin" : "all";
    if (key == active_lang_mask_) {
        return;
    }

    std::vector<float> b        = out_tok_b_;
    const bool         latin    = (key == "latin");
    for (int v = n_special_; v < vocab_; ++v) {
        if (v != blank_id_ && tok.is_strippable_special(v)) {
            b[static_cast<size_t>(v)] = -1e9f;
            continue;
        }
        if (latin) {
            const int32_t     id  = v;
            const std::string dec = tok.decode(&id, 1);
            if (has_non_latin_script_utf8(dec)) {
                b[static_cast<size_t>(v)] = -1e9f;
            }
        }
    }
    ggml_backend_tensor_set(tok_b_in_, b.data(), 0, b.size() * sizeof(float));
    active_lang_mask_ = key;
}

void HostTdtDecoder::reset_state(TdtStreamState & st) const {
    st.h.assign(static_cast<size_t>(n_layers_), std::vector<float>(static_cast<size_t>(pred_dim_), 0.0f));
    st.c.assign(static_cast<size_t>(n_layers_), std::vector<float>(static_cast<size_t>(pred_dim_), 0.0f));
    st.pred_j.assign(static_cast<size_t>(joint_dim_), 0.0f);
    st.skip_rem    = 0;
    st.frame_base  = 0;
    st.initialized = false;
}

void HostTdtDecoder::advance_lstm(int32_t tok_id, TdtStreamState & st) const {
    const int32_t tid = (tok_id >= 0 && tok_id < vocab_) ? tok_id : blank_id_;
    const float * inp = pred_emb_.data() + static_cast<size_t>(tid) * static_cast<size_t>(pred_dim_);

    std::vector<float> cur_in(inp, inp + pred_dim_);
    std::vector<float> gates(static_cast<size_t>(4 * pred_dim_));
    std::vector<float> gates_h(static_cast<size_t>(4 * pred_dim_));

    for (int l = 0; l < n_layers_; ++l) {
        const auto & lw = lstm_[static_cast<size_t>(l)];
        auto &       h  = st.h[static_cast<size_t>(l)];
        auto &       c  = st.c[static_cast<size_t>(l)];

        matvec_add(lw.Wx.data(), cur_in.data(), lw.b.data(), gates.data(), 4 * pred_dim_, pred_dim_);
        matvec_add(lw.Wh.data(), h.data(), nullptr, gates_h.data(), 4 * pred_dim_, pred_dim_);

        // PyTorch LSTM gate ordering: [i, f, g, o]
        for (int k = 0; k < pred_dim_; ++k) {
            const float gi = sigmoid_f(gates[static_cast<size_t>(k)] + gates_h[static_cast<size_t>(k)]);
            const float gf =
                sigmoid_f(gates[static_cast<size_t>(pred_dim_ + k)] + gates_h[static_cast<size_t>(pred_dim_ + k)]);
            const float gg            = std::tanh(gates[static_cast<size_t>(2 * pred_dim_ + k)] +
                                                  gates_h[static_cast<size_t>(2 * pred_dim_ + k)]);
            const float go            = sigmoid_f(gates[static_cast<size_t>(3 * pred_dim_ + k)] +
                                                  gates_h[static_cast<size_t>(3 * pred_dim_ + k)]);
            const float nc            = gf * c[static_cast<size_t>(k)] + gi * gg;
            c[static_cast<size_t>(k)] = nc;
            h[static_cast<size_t>(k)] = go * std::tanh(nc);
        }
        cur_in = h;
    }

    matvec_add(pred_proj_w_.data(), cur_in.data(), pred_proj_b_.data(), st.pred_j.data(), joint_dim_, pred_dim_);
}

void HostTdtDecoder::advance_lstm_ggml(int32_t tok_id, int n_threads, TdtStreamState & st) const {
    if (lstm_gf_ == nullptr || tok_w_be_ == nullptr) {
        advance_lstm(tok_id, st);
        return;
    }
    ensure_threadpool(n_threads);
    const int32_t tid = (tok_id >= 0 && tok_id < vocab_) ? tok_id : blank_id_;
    const float * inp = pred_emb_.data() + static_cast<size_t>(tid) * static_cast<size_t>(pred_dim_);
    ggml_backend_tensor_set(lstm_x_in_, inp, 0, static_cast<size_t>(pred_dim_) * sizeof(float));
    for (int l = 0; l < n_layers_; ++l) {
        const size_t lu = static_cast<size_t>(l);
        ggml_backend_tensor_set(lstm_h_in_[lu], st.h[lu].data(), 0, static_cast<size_t>(pred_dim_) * sizeof(float));
        ggml_backend_tensor_set(lstm_c_in_[lu], st.c[lu].data(), 0, static_cast<size_t>(pred_dim_) * sizeof(float));
    }
    if (ggml_backend_graph_compute(tok_w_be_, lstm_gf_) != GGML_STATUS_SUCCESS) {
        advance_lstm(tok_id, st);
        return;
    }
    for (int l = 0; l < n_layers_; ++l) {
        const size_t lu = static_cast<size_t>(l);
        ggml_backend_tensor_get(lstm_h_out_[lu], st.h[lu].data(), 0, static_cast<size_t>(pred_dim_) * sizeof(float));
        ggml_backend_tensor_get(lstm_c_out_[lu], st.c[lu].data(), 0, static_cast<size_t>(pred_dim_) * sizeof(float));
    }
    ggml_backend_tensor_get(lstm_pj_out_, st.pred_j.data(), 0, static_cast<size_t>(joint_dim_) * sizeof(float));
}

void HostTdtDecoder::advance_lstm_ggml_batch(const std::vector<int32_t> &    token_ids,
                                             int                             n_threads,
                                             std::vector<TdtStreamState *> & states) const {
    const size_t n = token_ids.size();
    if (n == 0 || n != states.size()) {
        return;
    }
    if (lstm_batch_gf_ == nullptr || tok_w_be_ == nullptr || n > kLstmBatchSize) {
        for (size_t b = 0; b < n; ++b) {
            advance_lstm_ggml(token_ids[b], n_threads, *states[b]);
        }
        return;
    }
    ensure_threadpool(n_threads);
    const size_t       batch_stride = static_cast<size_t>(pred_dim_);
    std::vector<float> x(batch_stride * kLstmBatchSize, 0.0f);
    for (size_t b = 0; b < n; ++b) {
        const int32_t tid = (token_ids[b] >= 0 && token_ids[b] < vocab_) ? token_ids[b] : blank_id_;
        const float * inp = pred_emb_.data() + static_cast<size_t>(tid) * batch_stride;
        std::copy(inp, inp + pred_dim_, x.data() + b * batch_stride);
    }
    ggml_backend_tensor_set(lstm_batch_x_in_, x.data(), 0, x.size() * sizeof(float));
    std::vector<float> hc(batch_stride * kLstmBatchSize);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t lu = static_cast<size_t>(l);
        std::fill(hc.begin(), hc.end(), 0.0f);
        for (size_t b = 0; b < n; ++b) {
            const auto & h = states[b]->h[lu];
            std::copy(h.begin(), h.end(), hc.data() + b * batch_stride);
        }
        ggml_backend_tensor_set(lstm_batch_h_in_[lu], hc.data(), 0, hc.size() * sizeof(float));
        std::fill(hc.begin(), hc.end(), 0.0f);
        for (size_t b = 0; b < n; ++b) {
            const auto & c = states[b]->c[lu];
            std::copy(c.begin(), c.end(), hc.data() + b * batch_stride);
        }
        ggml_backend_tensor_set(lstm_batch_c_in_[lu], hc.data(), 0, hc.size() * sizeof(float));
    }
    if (ggml_backend_graph_compute(tok_w_be_, lstm_batch_gf_) != GGML_STATUS_SUCCESS) {
        for (size_t b = 0; b < n; ++b) {
            advance_lstm_ggml(token_ids[b], n_threads, *states[b]);
        }
        return;
    }
    for (int l = 0; l < n_layers_; ++l) {
        const size_t lu = static_cast<size_t>(l);
        ggml_backend_tensor_get(lstm_batch_h_out_[lu], hc.data(), 0, hc.size() * sizeof(float));
        for (size_t b = 0; b < n; ++b) {
            auto & h = states[b]->h[lu];
            std::copy(hc.data() + b * batch_stride, hc.data() + (b + 1) * batch_stride, h.begin());
        }
        ggml_backend_tensor_get(lstm_batch_c_out_[lu], hc.data(), 0, hc.size() * sizeof(float));
        for (size_t b = 0; b < n; ++b) {
            auto & c = states[b]->c[lu];
            std::copy(hc.data() + b * batch_stride, hc.data() + (b + 1) * batch_stride, c.begin());
        }
    }
    std::vector<float> pj(static_cast<size_t>(joint_dim_) * kLstmBatchSize);
    ggml_backend_tensor_get(lstm_batch_pj_out_, pj.data(), 0, pj.size() * sizeof(float));
    for (size_t b = 0; b < n; ++b) {
        std::copy(pj.data() + b * static_cast<size_t>(joint_dim_),
                  pj.data() + (b + 1) * static_cast<size_t>(joint_dim_), states[b]->pred_j.begin());
    }
}

void HostTdtDecoder::project_enc_frames(const float * h_chunk, int t_chunk, std::vector<float> & enc_p) const {
    enc_p.resize(static_cast<size_t>(t_chunk) * static_cast<size_t>(joint_dim_));
    if (enc_proj_g_w_ != nullptr && tok_w_be_ != nullptr && t_chunk >= 4) {
        ggml_init_params ip{};
        ip.mem_size        = 2 * 1024 * 1024;
        ip.no_alloc        = true;
        ggml_context * ctx = ggml_init(ip);
        if (ctx != nullptr) {
            ggml_tensor * h_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_model_, t_chunk);
            ggml_tensor * y    = ggml_mul_mat(ctx, enc_proj_g_w_, h_in);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(tok_w_be_));
            bool           ok = (ga != nullptr && ggml_gallocr_alloc_graph(ga, gf));
            if (ok) {
                ggml_backend_tensor_set(h_in, h_chunk, 0,
                                        static_cast<size_t>(t_chunk) * static_cast<size_t>(d_model_) * sizeof(float));
                ok = (ggml_backend_graph_compute(tok_w_be_, gf) == GGML_STATUS_SUCCESS);
                if (ok) {
                    ggml_backend_tensor_get(y, enc_p.data(), 0, enc_p.size() * sizeof(float));
                    for (int t = 0; t < t_chunk; ++t) {
                        float * e_t = enc_p.data() + static_cast<size_t>(t) * static_cast<size_t>(joint_dim_);
                        for (int k = 0; k < joint_dim_; ++k) {
                            e_t[k] += enc_proj_b_[static_cast<size_t>(k)];
                        }
                    }
                }
            }
            if (ga != nullptr) {
                ggml_gallocr_free(ga);
            }
            ggml_free(ctx);
            if (ok) {
                return;
            }
        }
    }
    for (int t = 0; t < t_chunk; ++t) {
        const float * h_t = h_chunk + static_cast<size_t>(t) * static_cast<size_t>(d_model_);
        float *       e_t = enc_p.data() + static_cast<size_t>(t) * static_cast<size_t>(joint_dim_);
        matvec_add(enc_proj_w_.data(), h_t, enc_proj_b_.data(), e_t, joint_dim_, d_model_);
    }
}

transcribe_status HostTdtDecoder::step_stream_tdt(const float *           h_chunk,
                                                  int                     t_chunk,
                                                  TdtStreamState &        st,
                                                  int                     n_threads,
                                                  std::vector<TdtToken> & out_emitted) const {
    if (out_tok_w_ == nullptr) {
        return TRANSCRIBE_ERR_BACKEND;
    }
    if (t_chunk <= 0) {
        return TRANSCRIBE_OK;
    }

    if (!st.initialized) {
        reset_state(st);
        advance_lstm_ggml(bos_id_, n_threads, st);
        st.initialized = true;
    }

    std::vector<float> enc_p;
    project_enc_frames(h_chunk, t_chunk, enc_p);

    const int          n_dur = static_cast<int>(durations_.size());
    std::vector<float> j_vec(static_cast<size_t>(joint_dim_));
    std::vector<float> tok_logits(static_cast<size_t>(vocab_));
    std::vector<float> dur_logits(static_cast<size_t>(n_dur));

    constexpr int kMaxSymPerStep = 6;
    const int     cap_sym        = std::max(320, t_chunk * 4);
    int           emitted_here   = 0;
    int           t              = st.skip_rem;
    int           sym_at_t       = 0;

    while (t < t_chunk && emitted_here < cap_sym) {
        const float * e_t = enc_p.data() + static_cast<size_t>(t) * static_cast<size_t>(joint_dim_);
        for (int k = 0; k < joint_dim_; ++k) {
            j_vec[static_cast<size_t>(k)] = silu_f(e_t[k] + st.pred_j[static_cast<size_t>(k)]);
        }

        int32_t best_tid = 0;
        if (!eval_out_tok_argmax(j_vec.data(), n_threads, best_tid)) {
            return TRANSCRIBE_ERR_BACKEND;
        }
        matvec_add(out_dur_w_.data(), j_vec.data(), out_dur_b_.data(), dur_logits.data(), n_dur, joint_dim_);

        if (best_tid == blank_id_) {
            int   best_di = 1;
            float best_dv = dur_logits[1];
            for (int di = 2; di < n_dur; ++di) {
                if (dur_logits[static_cast<size_t>(di)] > best_dv) {
                    best_dv = dur_logits[static_cast<size_t>(di)];
                    best_di = di;
                }
            }
            t += durations_[static_cast<size_t>(best_di)];
            sym_at_t = 0;
        } else {
            int   best_di = 0;
            float best_dv = dur_logits[0];
            for (int di = 1; di < n_dur; ++di) {
                if (dur_logits[static_cast<size_t>(di)] > best_dv) {
                    best_dv = dur_logits[static_cast<size_t>(di)];
                    best_di = di;
                }
            }
            const int step_d = durations_[static_cast<size_t>(best_di)];

            // Only read back logits for emitted non-blank tokens (~15% of steps) to compute exact token confidence!
            ggml_backend_tensor_get(tok_y_out_, tok_logits.data(), 0, static_cast<size_t>(vocab_) * sizeof(float));
            const float best_val = tok_logits[static_cast<size_t>(best_tid)];
            float       sum_exp  = 0.0f;
            for (int v = 0; v < vocab_; ++v) {
                const float diff = tok_logits[static_cast<size_t>(v)] - best_val;
                if (diff > -12.0f) {
                    sum_exp += std::exp(diff);
                }
            }
            TdtToken tk;
            tk.id              = best_tid;
            tk.step_at_emit    = st.frame_base + t;
            tk.duration_frames = step_d;
            tk.p               = 1.0f / std::max(1.0f, sum_exp);
            out_emitted.push_back(tk);
            ++emitted_here;

            advance_lstm_ggml(best_tid, n_threads, st);
            if (step_d == 0) {
                ++sym_at_t;
                if (sym_at_t >= kMaxSymPerStep) {
                    t += 1;
                    sym_at_t = 0;
                }
            } else {
                t += step_d;
                sym_at_t = 0;
            }
        }
    }

    st.skip_rem = std::max(0, t - t_chunk);
    st.frame_base += t_chunk;
    return TRANSCRIBE_OK;
}

transcribe_status HostTdtDecoder::decode_tdt_beam(const float *                h_all,
                                                  int                          t_total,
                                                  int                          beam_width,
                                                  int                          n_threads,
                                                  std::vector<TdtHypothesis> & out_hyps) const {
    out_hyps.clear();
    if (out_tok_w_ == nullptr || h_all == nullptr || beam_width <= 0 || t_total < 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (t_total == 0) {
        return TRANSCRIBE_OK;
    }

    struct BeamHyp {
        TdtStreamState        state;
        int                   frame_t = 0;
        std::vector<TdtToken> tokens;
        float                 log_prob = 0.0f;
    };

    struct NonBlankCandidate {
        int     hyp_index = 0;
        int32_t token_id  = 0;
        int     duration  = 0;
        float   token_lp  = 0.0f;
        float   score     = 0.0f;
    };

    auto same_tokens = [](const std::vector<TdtToken> & a, const std::vector<TdtToken> & b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].id != b[i].id) {
                return false;
            }
        }
        return true;
    };
    auto prune = [&](std::vector<BeamHyp> & hs) {
        std::stable_sort(hs.begin(), hs.end(),
                         [](const BeamHyp & a, const BeamHyp & b) { return a.log_prob > b.log_prob; });
        if (static_cast<int>(hs.size()) > beam_width) {
            hs.resize(static_cast<size_t>(beam_width));
        }
    };
    auto merge_add = [&](std::vector<BeamHyp> & dst, BeamHyp && cand) {
        for (auto & old : dst) {
            if (old.frame_t == cand.frame_t && same_tokens(old.tokens, cand.tokens)) {
                // Recombine alignments, retaining the predictor state from the better path.
                if (cand.log_prob > old.log_prob) {
                    const float merged = log_add(old.log_prob, cand.log_prob);
                    old                = std::move(cand);
                    old.log_prob       = merged;
                } else {
                    old.log_prob = log_add(old.log_prob, cand.log_prob);
                }
                return;
            }
        }
        dst.push_back(std::move(cand));
        if (static_cast<int>(dst.size()) > 4 * beam_width) {
            prune(dst);
        }
    };
    auto merge_same_frame = [&](std::vector<BeamHyp> & dst, BeamHyp && cand) {
        // tdt_beam_search_nbest keeps only the best duration-0 path in same_t_pool.
        for (auto & old : dst) {
            if (same_tokens(old.tokens, cand.tokens)) {
                if (cand.log_prob > old.log_prob) {
                    old = std::move(cand);
                }
                return;
            }
        }
        dst.push_back(std::move(cand));
    };

    std::vector<float> enc_p;
    project_enc_frames(h_all, t_total, enc_p);

    BeamHyp initial;
    reset_state(initial.state);
    advance_lstm_ggml(bos_id_, n_threads, initial.state);
    initial.state.initialized = true;

    std::map<int, std::vector<BeamHyp>> by_frame;
    by_frame[0].push_back(std::move(initial));

    constexpr int                  kMaxSymPerStep = 4;
    const int                      k_top_tokens   = beam_width + 1;
    const int                      n_dur          = static_cast<int>(durations_.size());
    const int                      batch_capacity = std::max(kTokBatchSize, beam_width);
    std::vector<float>             j_batch(static_cast<size_t>(joint_dim_) * batch_capacity);
    std::vector<float>             tok_logits_batch(static_cast<size_t>(vocab_) * batch_capacity);
    std::vector<float>             dur_logits(static_cast<size_t>(n_dur) * batch_capacity);
    std::vector<float>             blank_scores(static_cast<size_t>(batch_capacity));
    std::vector<int32_t>           top_id(static_cast<size_t>(k_top_tokens));
    std::vector<float>             top_lp(static_cast<size_t>(k_top_tokens));
    std::vector<NonBlankCandidate> nb_cands;
    nb_cands.reserve(static_cast<size_t>(beam_width * k_top_tokens));
    std::vector<BeamHyp> same_t_pool;
    same_t_pool.reserve(static_cast<size_t>(beam_width));
    std::vector<BeamHyp> advanced;
    advanced.reserve(static_cast<size_t>(beam_width * 2));
    std::vector<int32_t> advance_ids;
    advance_ids.reserve(static_cast<size_t>(beam_width * 2));
    std::vector<TdtStreamState *> advance_states;
    advance_states.reserve(static_cast<size_t>(beam_width * 2));
    int64_t prof_eval_us = 0, prof_lse_us = 0, prof_advance_us = 0;
    int     prof_evals = 0, prof_advances = 0;

    for (int t = 0; t < t_total; ++t) {
        auto active_it = by_frame.find(t);
        if (active_it == by_frame.end()) {
            continue;
        }
        std::vector<BeamHyp> active = std::move(active_it->second);
        by_frame.erase(active_it);
        prune(active);

        for (int step = 0; step < kMaxSymPerStep && !active.empty(); ++step) {
            same_t_pool.clear();
            nb_cands.clear();
            const int  n_active = static_cast<int>(active.size());
            const bool use_b4   = n_active > 1 && n_active <= kTokBatchSize && tok_b4_gf_ != nullptr;
            if (use_b4) {
                std::fill(j_batch.begin(), j_batch.end(), 0.0f);
            }

            const float * e_t = enc_p.data() + static_cast<size_t>(t) * static_cast<size_t>(joint_dim_);
            for (int hi = 0; hi < n_active; ++hi) {
                const auto & hyp   = active[static_cast<size_t>(hi)];
                float *      j_vec = j_batch.data() + static_cast<size_t>(hi) * joint_dim_;
                for (int k = 0; k < joint_dim_; ++k) {
                    j_vec[k] = silu_f(e_t[k] + hyp.state.pred_j[static_cast<size_t>(k)]);
                }
            }

            const int64_t prof_t0 = ggml_time_us();
            if (use_b4) {
                if (!eval_out_tok_probs_batch_persistent(j_batch.data(), n_active, n_threads,
                                                         tok_logits_batch.data())) {
                    return TRANSCRIBE_ERR_BACKEND;
                }
                ++prof_evals;
            } else {
                for (int hi = 0; hi < n_active; ++hi) {
                    if (!eval_out_tok_probs_persistent(j_batch.data() + static_cast<size_t>(hi) * joint_dim_, n_threads,
                                                       tok_logits_batch.data() + static_cast<size_t>(hi) * vocab_)) {
                        return TRANSCRIBE_ERR_BACKEND;
                    }
                    ++prof_evals;
                }
            }
            const int64_t prof_t1 = ggml_time_us();
            prof_eval_us += prof_t1 - prof_t0;

            // Blank transitions are always cheap. Defer all non-blank vocabulary work until
            // we know whether every BEAM=4 hypothesis is a high-confidence blank.
            bool all_high_conf_blank = beam_width == 4;
            for (int hi = 0; hi < n_active; ++hi) {
                const auto &  hyp            = active[static_cast<size_t>(hi)];
                const float * j_vec          = j_batch.data() + static_cast<size_t>(hi) * joint_dim_;
                const float * tok_logits     = tok_logits_batch.data() + static_cast<size_t>(hi) * vocab_;
                float *       hyp_dur_logits = dur_logits.data() + static_cast<size_t>(hi) * n_dur;
                matvec_add(out_dur_w_.data(), j_vec, out_dur_b_.data(), hyp_dur_logits, n_dur, joint_dim_);

                // ONE best positive-duration blank transition: no predictor/LSTM work.
                int   best_blk_di = -1;
                float best_blk_dv = -std::numeric_limits<float>::infinity();
                float dblk_lse    = -std::numeric_limits<float>::infinity();
                for (int di = 0; di < n_dur; ++di) {
                    if (durations_[static_cast<size_t>(di)] <= 0) {
                        continue;
                    }
                    const float dv = hyp_dur_logits[di];
                    dblk_lse       = log_add(dblk_lse, dv);
                    if (dv > best_blk_dv) {
                        best_blk_dv = dv;
                        best_blk_di = di;
                    }
                }
                if (best_blk_di < 0) {
                    return TRANSCRIBE_ERR_GGUF;
                }
                const float blank_lp                  = std::log(std::max(tok_logits[blank_id_], 1e-30f));
                all_high_conf_blank                   = all_high_conf_blank && blank_lp > -0.015f;
                const float blank_dur_lp              = best_blk_dv - dblk_lse;
                const float best_blank_sc             = hyp.log_prob + blank_lp + blank_dur_lp;
                blank_scores[static_cast<size_t>(hi)] = best_blank_sc;
                const int d_blk                       = durations_[static_cast<size_t>(best_blk_di)];
                BeamHyp   blank                       = hyp;
                blank.log_prob                        = best_blank_sc;
                blank.frame_t                         = std::min(t_total, t + d_blk);
                merge_add(by_frame[blank.frame_t], std::move(blank));
            }
            prof_lse_us += ggml_time_us() - prof_t1;

            if (!all_high_conf_blank) {
                for (int hi = 0; hi < n_active; ++hi) {
                    const auto &  hyp            = active[static_cast<size_t>(hi)];
                    const float * tok_logits     = tok_logits_batch.data() + static_cast<size_t>(hi) * vocab_;
                    const float * hyp_dur_logits = dur_logits.data() + static_cast<size_t>(hi) * n_dur;
                    const float   dur_lse        = log_sum_exp(hyp_dur_logits, n_dur);

                    // ONE best emission duration, shared by this beam's top non-special tokens.
                    int   best_emit_di = 0;
                    float best_emit_dv = hyp_dur_logits[0];
                    for (int di = 1; di < n_dur; ++di) {
                        if (hyp_dur_logits[di] > best_emit_dv) {
                            best_emit_dv = hyp_dur_logits[di];
                            best_emit_di = di;
                        }
                    }
                    const int   d_emit      = durations_[static_cast<size_t>(best_emit_di)];
                    const float best_dur_lp = best_emit_dv - dur_lse;
                    const float neg_inf     = -std::numeric_limits<float>::infinity();
                    std::fill(top_id.begin(), top_id.end(), -1);
                    std::fill(top_lp.begin(), top_lp.end(), neg_inf);
                    for (int v = std::max(0, n_special_); v < vocab_; ++v) {
                        if (v == blank_id_) {
                            continue;
                        }
                        const float prob = tok_logits[v];
                        if (prob <= top_lp.back()) {
                            continue;
                        }
                        int pos = k_top_tokens - 1;
                        while (pos > 0 && prob > top_lp[static_cast<size_t>(pos - 1)]) {
                            top_lp[static_cast<size_t>(pos)] = top_lp[static_cast<size_t>(pos - 1)];
                            top_id[static_cast<size_t>(pos)] = top_id[static_cast<size_t>(pos - 1)];
                            --pos;
                        }
                        top_lp[static_cast<size_t>(pos)] = prob;
                        top_id[static_cast<size_t>(pos)] = static_cast<int32_t>(v);
                    }
                    for (int k = 0; k < k_top_tokens && top_id[static_cast<size_t>(k)] >= 0; ++k) {
                        const float lp    = std::log(std::max(top_lp[static_cast<size_t>(k)], 1e-30f));
                        const float score = hyp.log_prob + lp + best_dur_lp;
                        if (score < blank_scores[static_cast<size_t>(hi)] - 6.0f) {
                            continue;
                        }
                        nb_cands.push_back({ hi, top_id[static_cast<size_t>(k)], d_emit, lp, score });
                    }
                }
            }

            // The hot-path optimization: rank globally, then run SIMD ggml LSTM on at most 2*beam_width.
            std::stable_sort(
                nb_cands.begin(), nb_cands.end(),
                [](const NonBlankCandidate & a, const NonBlankCandidate & b) { return a.score > b.score; });
            const size_t n_advance = std::min(nb_cands.size(), static_cast<size_t>(beam_width * 2));
            advanced.clear();
            advance_ids.clear();
            for (size_t ci = 0; ci < n_advance; ++ci) {
                const auto & cand = nb_cands[ci];
                BeamHyp      next = active[static_cast<size_t>(cand.hyp_index)];
                TdtToken     tk;
                tk.id              = cand.token_id;
                tk.step_at_emit    = t;
                tk.duration_frames = cand.duration;
                tk.p               = std::exp(cand.token_lp);
                next.tokens.push_back(tk);
                next.log_prob = cand.score;
                advanced.push_back(std::move(next));
                advance_ids.push_back(cand.token_id);
            }
            advance_states.clear();
            for (auto & hyp : advanced) {
                advance_states.push_back(&hyp.state);
            }
            const int64_t prof_a0 = ggml_time_us();
            advance_lstm_ggml_batch(advance_ids, n_threads, advance_states);
            prof_advance_us += ggml_time_us() - prof_a0;
            prof_advances += static_cast<int>(n_advance);
            for (size_t ci = 0; ci < n_advance; ++ci) {
                BeamHyp & next     = advanced[ci];
                const int duration = nb_cands[ci].duration;
                if (duration == 0 && step + 1 < kMaxSymPerStep) {
                    next.frame_t = t;
                    merge_same_frame(same_t_pool, std::move(next));
                } else {
                    next.frame_t = std::min(t_total, t + std::max(1, duration));
                    merge_add(by_frame[next.frame_t], std::move(next));
                }
            }
            prune(same_t_pool);
            active.clear();
            active.swap(same_t_pool);
            // step > 0 is skipped automatically for the >90% of frames with no duration-0 pool.
        }
    }

    if (std::getenv("TRANSCRIBE_OMNI_EARS_FAST_PROFILE") != nullptr) {
        std::fprintf(stderr, "BEAM_PROFILE eval=%lldus/%d lse=%lldus advance=%lldus/%d\n",
                     static_cast<long long>(prof_eval_us), prof_evals, static_cast<long long>(prof_lse_us),
                     static_cast<long long>(prof_advance_us), prof_advances);
    }
    auto final_it = by_frame.find(t_total);
    if (final_it != by_frame.end()) {
        prune(final_it->second);
        out_hyps.reserve(final_it->second.size());
        for (const auto & h : final_it->second) {
            out_hyps.push_back({ h.tokens, h.log_prob });
        }
    }
    return TRANSCRIBE_OK;
}

void HostTdtDecoder::greedy_decode_ctc(const float *           ctc_logits,
                                       int                     t_len,
                                       int                     vocab_size,
                                       int                     blank_id,
                                       int                     n_special,
                                       int &                   prev_id,
                                       int                     frame_offset,
                                       std::vector<TdtToken> & out_tokens) {
    for (int t = 0; t < t_len; ++t) {
        const float * row      = ctc_logits + static_cast<size_t>(t) * static_cast<size_t>(vocab_size);
        int           best_tid = 0;
        float         best_val = row[0];
        for (int v = 1; v < vocab_size; ++v) {
            if (row[v] > best_val) {
                best_val = row[v];
                best_tid = v;
            }
        }
        if (best_tid != prev_id && best_tid != blank_id && best_tid >= n_special) {
            const float lse = log_sum_exp(row, vocab_size);
            TdtToken    tk;
            tk.id              = best_tid;
            tk.step_at_emit    = frame_offset + t;
            tk.duration_frames = 1;
            tk.p               = std::exp(best_val - lse);
            out_tokens.push_back(tk);
        }
        prev_id = best_tid;
    }
}

transcribe_status HostTdtDecoder::rescore_vocabulary(const float *                    h_all,
                                                     int                              t_total,
                                                     const Tokenizer &                tok,
                                                     const std::vector<std::string> & vocab_terms,
                                                     float                            boost,
                                                     int                              n_threads,
                                                     std::vector<TdtToken> &          tokens) const {
    if (vocab_terms.empty() || tokens.empty() || t_total <= 0 || !tok.has_encoder() || boost <= 0.0f) {
        return TRANSCRIBE_OK;
    }

    auto ascii_alnum_lower = [](const std::string & s) -> std::string {
        std::string out;
        out.reserve(s.size());
        for (unsigned char c : s) {
            if (c >= 'A' && c <= 'Z') {
                out.push_back(static_cast<char>(c - 'A' + 'a'));
            } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                out.push_back(static_cast<char>(c));
            }
        }
        return out;
    };

    struct Term {
        std::string          text;
        std::string          letters;
        std::vector<int32_t> ids_mid;
        std::vector<int32_t> ids_bos;
    };

    std::vector<Term> terms;
    for (const auto & raw : vocab_terms) {
        if (raw.empty() || terms.size() >= 128) {
            continue;
        }
        std::string letters = ascii_alnum_lower(raw);
        if (letters.size() < 3) {
            continue;
        }
        std::vector<int32_t> ids_mid;
        std::vector<int32_t> ids_bos;
        if (tok.encode(" " + raw, ids_mid) != TRANSCRIBE_OK || ids_mid.empty() || ids_mid.size() > 12) {
            continue;
        }
        if (tok.encode(raw, ids_bos) != TRANSCRIBE_OK || ids_bos.empty() || ids_bos.size() > 12) {
            ids_bos = ids_mid;
        }
        terms.push_back({ raw, std::move(letters), std::move(ids_mid), std::move(ids_bos) });
    }
    if (terms.empty()) {
        return TRANSCRIBE_OK;
    }

    // Group tokens into word spans (GPT-2 ByteLevel word opener starts with Ġ = 0xC4 0xA0)
    struct WordSpan {
        int         first_tok = 0;
        int         end_tok   = 0;
        std::string text;
        std::string letters;
    };

    std::vector<WordSpan> words;
    for (int i = 0; i < static_cast<int>(tokens.size()); ++i) {
        const std::string & piece = tok.token(tokens[static_cast<size_t>(i)].id);
        const bool          opens = (i == 0) || (piece.size() >= 2 && static_cast<unsigned char>(piece[0]) == 0xC4 &&
                                                 static_cast<unsigned char>(piece[1]) == 0xA0);
        if (opens) {
            if (!words.empty()) {
                words.back().end_tok = i;
            }
            words.push_back({ i, i + 1, "", "" });
        }
    }
    if (!words.empty()) {
        words.back().end_tok = static_cast<int>(tokens.size());
    }

    for (auto & w : words) {
        std::vector<int> ids;
        for (int k = w.first_tok; k < w.end_tok; ++k) {
            ids.push_back(tokens[static_cast<size_t>(k)].id);
        }
        w.text    = tok.decode(ids.data(), static_cast<int>(ids.size()));
        w.letters = ascii_alnum_lower(w.text);
    }

    // Fast pre-scan: zero work (0.00 ms) when no edit-distance candidates exist!
    struct Candidate {
        size_t wi;
        size_t span;
        size_t term_idx;
        int    first_tok;
        int    end_tok;
        int    f0;
        int    f1;
    };

    std::vector<Candidate> cands;
    auto                   trim_ascii = [](const std::string & s) -> std::string {
        size_t a = 0;
        while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) {
            ++a;
        }
        size_t b = s.size();
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) {
            --b;
        }
        return s.substr(a, b - a);
    };

    for (size_t wi = 0; wi < words.size() && cands.size() < 16; ++wi) {
        std::string cat_letters;
        std::string cat_surface;
        for (size_t span = 1; span <= 3 && wi + span <= words.size() && cands.size() < 16; ++span) {
            cat_letters += words[wi + span - 1].letters;
            cat_surface += words[wi + span - 1].text;
            if (cat_letters.empty()) {
                continue;
            }
            const std::string surf_trim = trim_ascii(cat_surface);
            for (size_t ti = 0; ti < terms.size() && cands.size() < 16; ++ti) {
                const auto & term = terms[ti];
                if (surf_trim == term.text) {
                    continue;
                }
                const int max_ed =
                    (term.letters.size() <= 4) ? 1 : std::max(1, static_cast<int>(term.letters.size()) / 3);
                if (std::abs(static_cast<int>(cat_letters.size()) - static_cast<int>(term.letters.size())) > max_ed) {
                    continue;
                }
                if (edit_distance(cat_letters, term.letters) > max_ed) {
                    continue;
                }
                const int first_t = words[wi].first_tok;
                const int end_t   = words[wi + span - 1].end_tok;
                const int f0      = std::max(0, tokens[static_cast<size_t>(first_t)].step_at_emit - 4);
                const int f1 =
                    std::min(t_total, tokens[static_cast<size_t>(end_t - 1)].step_at_emit +
                                          std::max(1, tokens[static_cast<size_t>(end_t - 1)].duration_frames) + 6);
                if (f1 - f0 <= 0 || f1 - f0 > 96) {
                    continue;
                }
                cands.push_back({ wi, span, ti, first_t, end_t, f0, f1 });
            }
        }
    }
    if (cands.empty()) {
        return TRANSCRIBE_OK;
    }

    // Lazy projection + persistent GPU/CPU out_tok graph (zero per-call OutTokRunner rebuild!)
    std::vector<float> enc_p;
    project_enc_frames(h_all, t_total, enc_p);

    const int          n_dur = static_cast<int>(durations_.size());
    std::vector<float> j_vec(static_cast<size_t>(joint_dim_));
    std::vector<float> tok_logits(static_cast<size_t>(vocab_));
    std::vector<float> dur_logits(static_cast<size_t>(n_dur));

    auto score_seq = [&](const TdtStreamState & base_st, int f0, int f1, const std::vector<int32_t> & seq) -> float {
        const int Tw = f1 - f0;
        const int U  = static_cast<int>(seq.size());
        if (Tw <= 0 || U <= 0) {
            return -1e20f;
        }
        // Precompute pred_j for u = 0..U
        std::vector<std::vector<float>> pred_js(static_cast<size_t>(U + 1));
        TdtStreamState                  st = base_st;
        pred_js[0]                         = st.pred_j;
        for (int u = 0; u < U; ++u) {
            advance_lstm(seq[static_cast<size_t>(u)], st);
            pred_js[static_cast<size_t>(u + 1)] = st.pred_j;
        }
        const int                       max_d = *std::max_element(durations_.begin(), durations_.end());
        std::vector<std::vector<float>> alpha(static_cast<size_t>(Tw + max_d + 2),
                                              std::vector<float>(static_cast<size_t>(U + 1), -1e20f));
        alpha[0][0] = 0.0f;
        for (int t = 0; t < Tw; ++t) {
            const float * e_t = enc_p.data() + static_cast<size_t>(f0 + t) * static_cast<size_t>(joint_dim_);
            for (int u = 0; u <= U; ++u) {
                const float a_tu = alpha[static_cast<size_t>(t)][static_cast<size_t>(u)];
                if (a_tu <= -1e19f) {
                    continue;
                }
                for (int k = 0; k < joint_dim_; ++k) {
                    j_vec[static_cast<size_t>(k)] =
                        silu_f(e_t[k] + pred_js[static_cast<size_t>(u)][static_cast<size_t>(k)]);
                }
                if (!eval_out_tok_persistent(j_vec.data(), n_threads, tok_logits.data())) {
                    return -1e20f;
                }
                matvec_add(out_dur_w_.data(), j_vec.data(), out_dur_b_.data(), dur_logits.data(), n_dur, joint_dim_);
                const float tok_lse  = log_sum_exp(tok_logits.data(), vocab_);
                const float dur_lse  = log_sum_exp(dur_logits.data(), n_dur);
                const float dblk_lse = log_sum_exp(dur_logits.data() + 1, n_dur - 1);
                const float blk_lp   = tok_logits[static_cast<size_t>(blank_id_)] - tok_lse;
                for (int di = 1; di < n_dur; ++di) {
                    const int d  = durations_[static_cast<size_t>(di)];
                    const int tn = std::min(Tw, t + d);
                    alpha[static_cast<size_t>(tn)][static_cast<size_t>(u)] =
                        log_add(alpha[static_cast<size_t>(tn)][static_cast<size_t>(u)],
                                a_tu + blk_lp + (dur_logits[static_cast<size_t>(di)] - dblk_lse));
                }
                if (u < U) {
                    const int32_t tid     = seq[static_cast<size_t>(u)];
                    const float   emit_lp = tok_logits[static_cast<size_t>(tid)] - tok_lse;
                    for (int di = 0; di < n_dur; ++di) {
                        const int d  = durations_[static_cast<size_t>(di)];
                        const int tn = std::min(Tw, t + d);
                        alpha[static_cast<size_t>(tn)][static_cast<size_t>(u + 1)] =
                            log_add(alpha[static_cast<size_t>(tn)][static_cast<size_t>(u + 1)],
                                    a_tu + emit_lp + (dur_logits[static_cast<size_t>(di)] - dur_lse));
                    }
                }
            }
        }
        return alpha[static_cast<size_t>(Tw)][static_cast<size_t>(U)];
    };

    struct Replacement {
        int                  first_tok;
        int                  end_tok;
        std::vector<int32_t> ids;
    };

    std::vector<Replacement> reps;
    int                      last_end_tok = -1;
    for (const auto & cand : cands) {
        if (cand.first_tok < last_end_tok) {
            continue;
        }
        const auto & term     = terms[cand.term_idx];
        const auto & term_ids = (cand.wi == 0) ? term.ids_bos : term.ids_mid;

        TdtStreamState base_st;
        reset_state(base_st);
        advance_lstm(bos_id_, base_st);
        for (int k = 0; k < cand.first_tok; ++k) {
            advance_lstm(tokens[static_cast<size_t>(k)].id, base_st);
        }

        std::vector<int32_t> orig_ids;
        for (int k = cand.first_tok; k < cand.end_tok; ++k) {
            orig_ids.push_back(tokens[static_cast<size_t>(k)].id);
        }

        const float sc_orig = score_seq(base_st, cand.f0, cand.f1, orig_ids);
        const float sc_term = score_seq(base_st, cand.f0, cand.f1, term_ids);
        const float bonus   = (boost / 1.5f) * (2.8f + 1.0f * static_cast<float>(term_ids.size() - 1));
        if (sc_term + bonus >= sc_orig) {
            reps.push_back({ cand.first_tok, cand.end_tok, term_ids });
            last_end_tok = cand.end_tok;
        }
    }

    if (reps.empty()) {
        return TRANSCRIBE_OK;
    }

    std::vector<TdtToken> spliced;
    int                   cur = 0;
    for (const auto & rep : reps) {
        while (cur < rep.first_tok) {
            spliced.push_back(tokens[static_cast<size_t>(cur++)]);
        }
        const int t0_step = tokens[static_cast<size_t>(rep.first_tok)].step_at_emit;
        for (int32_t id : rep.ids) {
            TdtToken tk;
            tk.id              = id;
            tk.step_at_emit    = t0_step;
            tk.duration_frames = 1;
            tk.p               = 1.0f;
            spliced.push_back(tk);
        }
        cur = rep.end_tok;
    }
    while (cur < static_cast<int>(tokens.size())) {
        spliced.push_back(tokens[static_cast<size_t>(cur++)]);
    }
    tokens = std::move(spliced);
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::omni_ears_fast
