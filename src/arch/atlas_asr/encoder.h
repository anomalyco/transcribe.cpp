// arch/atlas_asr/encoder.h - mel subsampling + bidirectional Conformer graph.
#pragma once

#include "ggml.h"
#include "weights.h"

namespace transcribe::atlas_asr {

struct EncoderBuild {
    ggml_tensor * mel_in = nullptr;
    ggml_tensor * positions_in = nullptr;
    ggml_tensor * sub_conv1_out = nullptr;
    ggml_tensor * sub_dw2_out = nullptr;
    ggml_tensor * sub_pw2_out = nullptr;
    ggml_tensor * subsampling_out = nullptr;
    ggml_tensor * enc_out = nullptr;
    ggml_tensor * ctc_logits = nullptr;
    ggml_cgraph * graph = nullptr;
    int t40 = 0;
};

EncoderBuild build_encoder_graph(ggml_context * ctx, const AtlasAsrWeights & weights,
                                 const AtlasAsrHParams & hp, int t10, bool use_flash);

}  // namespace transcribe::atlas_as
