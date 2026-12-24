// arch/omni_ears_fast/decoder.h - Stateful FastTDTHead (2-layer LSTM + SiLU joint) & 40ms CTC decoder.
#pragma once

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "transcribe.h"
#include "weights.h"

#include <cstdint>
#include <string>
#include <vector>

namespace transcribe {
class Tokenizer;
}

namespace transcribe::omni_ears_fast {

struct TdtToken {
    int32_t id              = 0;
    int32_t step_at_emit    = 0;
    int32_t duration_frames = 1;
    float   p               = 1.0f;
};

struct TdtHypothesis {
    std::vector<TdtToken> tokens;
    float                 score = 0.0f;
};

struct HostLstmLayer {
    std::vector<float> Wx;  // [4*H, H] row-major
    std::vector<float> Wh;  // [4*H, H] row-major
    std::vector<float> b;   // [4*H]
};

struct TdtStreamState {
    std::vector<std::vector<float>> h;  // [n_layers][pred_dim]
    std::vector<std::vector<float>> c;  // [n_layers][pred_dim]
    std::vector<float>              pred_j;
    int                             skip_rem    = 0;
    int                             frame_base  = 0;
    bool                            initialized = false;
};

class HostTdtDecoder {
  public:
    HostTdtDecoder() = default;
    ~HostTdtDecoder();

    HostTdtDecoder(const HostTdtDecoder &)             = delete;
    HostTdtDecoder & operator=(const HostTdtDecoder &) = delete;

    // Load host FP32 mirrors for small predictor/joint tensors AND keep out_tok_w in native
    // GGUF dtype on a resident CPU buffer for fast quantized SIMD GEMV (no 84 MB FP32 bloat!).
    transcribe_status init(const OmniEarsFastWeights & weights,
                           const OmniEarsFastHParams & hp,
                           ggml_backend_t              primary_be);
    void              free() noexcept;

    void reset_state(TdtStreamState & st) const;
    void set_language_mask(const Tokenizer & tok, const char * lang) const;

    // Bit-exact stateful streaming greedy TDT step matching FastTDTHead.step_stream_tdt().
    // h_chunk: [T_chunk, d_model] (i.e. ggml [d_model, T_chunk] transposed contiguous per frame!).
    transcribe_status step_stream_tdt(const float *           h_chunk,
                                      int                     t_chunk,
                                      TdtStreamState &        st,
                                      int                     n_threads,
                                      std::vector<TdtToken> & out_emitted) const;

    // Exact duration-aware TDT beam search over a complete offline utterance.
    // The encoder projection is shared by all hypotheses; token logits are evaluated on the primary backend.
    transcribe_status decode_tdt_beam(const float *                h_all,
                                      int                          t_total,
                                      int                          beam_width,
                                      int                          n_threads,
                                      std::vector<TdtHypothesis> & out_hyps) const;

    // Exact greedy CTC collapse on [T, vocab_size] carrying prev_id across streaming chunk boundaries.
    static void greedy_decode_ctc(const float *           ctc_logits,
                                  int                     t_len,
                                  int                     vocab_size,
                                  int                     blank_id,
                                  int                     n_special,
                                  int &                   prev_id,
                                  int                     frame_offset,
                                  std::vector<TdtToken> & out_tokens);

    // Optional Hex custom vocabulary rescoring over full-utterance encoder features [T, d_model].
    transcribe_status rescore_vocabulary(const float *                    h_all,
                                         int                              t_total,
                                         const Tokenizer &                tok,
                                         const std::vector<std::string> & vocab_terms,
                                         float                            boost,
                                         int                              n_threads,
                                         std::vector<TdtToken> &          tokens) const;

  private:
    void advance_lstm(int32_t tok_id, TdtStreamState & st) const;
    void project_enc_frames(const float * h_chunk, int t_chunk, std::vector<float> & enc_p) const;
    void eval_joint_tok_dur(const float *        j_vec,
                            ggml_backend_t       cpu_be,
                            std::vector<float> & tok_logits,
                            std::vector<float> & dur_logits) const;

    int                  d_model_   = 0;
    int                  pred_dim_  = 0;
    int                  joint_dim_ = 0;
    int                  vocab_     = 0;
    int                  n_layers_  = 0;
    int                  blank_id_  = 0;
    int                  bos_id_    = 1;
    int                  n_special_ = 23;
    std::vector<int32_t> durations_;

    std::vector<float>         pred_emb_;     // [tdt_vocab_size, pred_dim]
    std::vector<HostLstmLayer> lstm_;
    std::vector<float>         enc_proj_w_;   // [joint_dim, d_model]
    std::vector<float>         enc_proj_b_;   // [joint_dim]
    std::vector<float>         pred_proj_w_;  // [joint_dim, pred_dim]
    std::vector<float>         pred_proj_b_;  // [joint_dim]
    std::vector<float>         out_tok_b_;    // [tdt_vocab_size]
    std::vector<float>         out_dur_w_;    // [n_dur, joint_dim]
    std::vector<float>         out_dur_b_;    // [n_dur]

    // Resident CPU ggml mirror of out_tok_w + enc_proj + LSTM on ONE persistent ggml_threadpool (hot poll=50!)
    ggml_context *             tok_w_ctx_     = nullptr;
    ggml_backend_t             tok_w_be_      = nullptr;
    ggml_backend_buffer_t      tok_w_buf_     = nullptr;
    ggml_tensor *              out_tok_w_     = nullptr;
    ggml_tensor *              enc_proj_g_w_  = nullptr;
    ggml_tensor *              pred_proj_g_w_ = nullptr;
    ggml_tensor *              pred_proj_g_b_ = nullptr;
    std::vector<ggml_tensor *> lstm_wx_g_;
    std::vector<ggml_tensor *> lstm_wh_g_;
    std::vector<ggml_tensor *> lstm_b_g_;

    // Primary-backend (GPU or CPU) joint out_tok + bias + argmax graph (zero 131KB PCIe readback per step!)
    ggml_backend_t        joint_be_        = nullptr;  // borrowed primary backend (NOT owned)
    bool                  joint_is_gpu_    = false;
    ggml_context *        tok_g_ctx_       = nullptr;
    ggml_backend_buffer_t tok_g_buf_       = nullptr;
    ggml_cgraph *         tok_gf_          = nullptr;
    ggml_cgraph *         tok_prob_gf_     = nullptr;
    ggml_tensor *         tok_j_in_        = nullptr;
    ggml_tensor *         tok_b_in_        = nullptr;
    ggml_tensor *         tok_y_out_       = nullptr;
    ggml_tensor *         tok_arg_out_     = nullptr;
    ggml_tensor *         tok_prob_out_    = nullptr;
    static constexpr int  kTokBatchSize    = 4;
    ggml_cgraph *         tok_b4_gf_       = nullptr;
    ggml_tensor *         tok_b4_j_in_     = nullptr;
    ggml_tensor *         tok_b4_y_out_    = nullptr;
    ggml_tensor *         tok_b4_prob_out_ = nullptr;
    mutable std::string   active_lang_mask_;

    ggml_context *             lstm_g_ctx_ = nullptr;
    ggml_backend_buffer_t      lstm_g_buf_ = nullptr;
    ggml_cgraph *              lstm_gf_    = nullptr;
    ggml_tensor *              lstm_x_in_  = nullptr;
    std::vector<ggml_tensor *> lstm_h_in_;
    std::vector<ggml_tensor *> lstm_c_in_;
    std::vector<ggml_tensor *> lstm_h_out_;
    std::vector<ggml_tensor *> lstm_c_out_;
    ggml_tensor *              lstm_pj_out_ = nullptr;

    // Beam-4 batch: one SIMD graph advances up to eight predictor states per frame.
    static constexpr int       kLstmBatchSize   = 8;
    ggml_cgraph *              lstm_batch_gf_   = nullptr;
    ggml_tensor *              lstm_batch_x_in_ = nullptr;
    std::vector<ggml_tensor *> lstm_batch_h_in_;
    std::vector<ggml_tensor *> lstm_batch_c_in_;
    std::vector<ggml_tensor *> lstm_batch_h_out_;
    std::vector<ggml_tensor *> lstm_batch_c_out_;
    ggml_tensor *              lstm_batch_pj_out_ = nullptr;

    mutable ggml_threadpool_t tok_tp_      = nullptr;
    mutable int               tok_threads_ = 0;

    void ensure_threadpool(int n_threads) const;
    bool eval_out_tok_argmax(const float * j_vec, int n_threads, int32_t & out_tid) const;
    bool eval_out_tok_persistent(const float * j_vec, int n_threads, float * out_logits) const;
    bool eval_out_tok_probs_persistent(const float * j_vec, int n_threads, float * out_probs) const;
    bool eval_out_tok_probs_batch_persistent(const float * j_vecs, int n_batch, int n_threads, float * out_probs) const;
    void advance_lstm_ggml(int32_t tok_id, int n_threads, TdtStreamState & st) const;
    void advance_lstm_ggml_batch(const std::vector<int32_t> &    token_ids,
                                 int                             n_threads,
                                 std::vector<TdtStreamState *> & states) const;
};

}  // namespace transcribe::omni_ears_fast
