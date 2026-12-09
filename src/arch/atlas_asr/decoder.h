// arch/atlas_asr/decoder.h - cross-attention AED prefill and KV-cached step.
#pragma once

#include "causal_lm/causal_lm.h"
#include "ggml.h"
#include "weights.h"

#include <vector>

namespace transcribe::atlas_asr {

struct DecoderPrefillBuild {
    ggml_tensor * input_ids_in = nullptr;
    ggml_tensor * positions_in = nullptr;
    ggml_tensor * kv_idx_in = nullptr;
    ggml_tensor * mask_in = nullptr;
    ggml_tensor * enc_in = nullptr;
    ggml_tensor * out = nullptr;
    std::vector<ggml_tensor *> cross_k;
    std::vector<ggml_tensor *> cross_v;
    ggml_cgraph * graph = nullptr;
};

struct DecoderStepBuild {
    ggml_tensor * input_id_in = nullptr;
    ggml_tensor * position_in = nullptr;
    ggml_tensor * kv_idx_in = nullptr;
    ggml_tensor * mask_in = nullptr;
    std::vector<ggml_tensor *> cross_k;
    std::vector<ggml_tensor *> cross_v;
    ggml_tensor * out = nullptr;
    ggml_cgraph * graph = nullptr;
};

DecoderPrefillBuild build_decoder_prefill(ggml_context * ctx, const AtlasAsrWeights & weights,
        const AtlasAsrHParams & hp, causal_lm::KvCache & kv_cache, int t_enc, int max_n_kv, bool use_flash);
DecoderStepBuild build_decoder_step(ggml_context * ctx, const AtlasAsrWeights & weights,
        const AtlasAsrHParams & hp, causal_lm::KvCache & kv_cache, int t_enc, int max_n_kv, bool use_flash);

}  // namespace transcribe::atlas_as
