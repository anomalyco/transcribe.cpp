// arch/atlas_asr/atlas_asr.h - internal offline model/session types.
#pragma once

#include "causal_lm/causal_lm.h"
#include "transcribe-backend.h"
#include "transcribe-load-common.h"
#include "transcribe-mel.h"
#include "transcribe-model.h"
#include "transcribe-session.h"
#include "transcribe-tokenizer.h"
#include "weights.h"

#include <memory>
#include <optional>
#include <vector>

namespace transcribe::atlas_asr {

void apply_family_invariants(transcribe_model & model);

struct AtlasAsrModel final : public transcribe_model {
    Tokenizer tok;
    AtlasAsrHParams hparams;
    AtlasAsrWeights weights;
    ggml_context * ctx_meta = nullptr;
    BackendPlan plan;
    load_common::WeightStorage weight_storage;
    std::optional<MelFrontend> mel;

    ~AtlasAsrModel() override;
    const Tokenizer * tokenizer() const override { return &tok; }
};

struct AtlasAsrSession final : public transcribe_session {
    causal_lm::KvCache kv_cache;
    std::vector<float> pcm_buf;
    std::vector<float> mel_buf;
    std::vector<float> enc_buf;
    std::vector<float> logits_buf;
    std::vector<float> ctc_logits_buf;
    std::vector<float> cross_k_buf;
    std::vector<float> cross_v_buf;
    std::vector<int32_t> ctc_ids;
    std::vector<int32_t> token_ids;
    bool encoder_use_flash = true;
    bool decoder_use_flash = true;

    ~AtlasAsrSession() override;
};

}  // namespace transcribe::atlas_as
