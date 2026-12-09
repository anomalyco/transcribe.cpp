// arch/atlas_asr/capabilities.cpp - offline-only family defaults.
#include "atlas_asr.h"

namespace transcribe::atlas_asr {

void apply_family_invariants(transcribe_model & model) {
    model.caps.native_sample_rate = 16000;
    model.caps.max_timestamp_kind = TRANSCRIBE_TIMESTAMPS_NONE;
    model.caps.supports_translate = false;
    model.caps.supports_streaming = false;
    model.caps.max_audio_ms = 28000;
    set_feature(&model, TRANSCRIBE_FEATURE_CANCELLATION, true);
}

}  // namespace transcribe::atlas_as
