// arch/omni_ears_fast/rescorer.h - optional single-pass batched AED hypothesis rescorer.
#pragma once

#include "decoder.h"
#include "ggml-backend.h"
#include "transcribe.h"
#include "weights.h"

#include <vector>

namespace transcribe::omni_ears_fast {

class BatchedAedRescorer {
  public:
    BatchedAedRescorer() = default;

    // Borrows model-owned weights and the primary backend. No persistent graph or activation memory is retained.
    transcribe_status init(const OmniEarsFastWeights & weights,
                           const OmniEarsFastHParams & hp,
                           ggml_backend_t              primary_be);
    void free() noexcept;
    bool enabled() const noexcept { return enabled_; }
    float alpha() const noexcept { return alpha_; }
    float len_penalty() const noexcept { return len_penalty_; }
    double last_graph_ms() const noexcept { return last_graph_ms_; }

    // Runs one [B, L_max] teacher-forced graph and returns sum log P(y, eos | encoder) per hypothesis.
    transcribe_status score_hypotheses(const float *                   enc_h,
                                       int                             t_enc,
                                       const std::vector<TdtHypothesis> & hyps,
                                       std::vector<float> &            out_log_probs) const;

  private:
    const OmniEarsFastWeights * weights_ = nullptr;
    ggml_backend_t              backend_ = nullptr;  // borrowed
    int                         d_enc_   = 0;
    int                         d_model_ = 0;
    int                         n_heads_ = 0;
    int                         n_kv_heads_ = 0;
    int                         d_ff_    = 0;
    int                         vocab_   = 0;
    int                         n_layers_ = 0;
    int                         bos_id_  = 1;
    int                         eos_id_  = 2;
    float                       alpha_   = 0.5f;
    float                       len_penalty_ = 0.6f;
    bool                        enabled_ = false;
    mutable double              last_graph_ms_ = 0.0;
};

}  // namespace transcribe::omni_ears_fast
