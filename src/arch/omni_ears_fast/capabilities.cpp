// arch/omni_ears_fast/capabilities.cpp - family defaults for Omni-Ears Fast.
#include "omni_ears_fast.h"

namespace transcribe::omni_ears_fast {

void apply_family_invariants(transcribe_model & model) {
    model.caps.native_sample_rate = 16000;
    model.caps.max_timestamp_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;
    model.caps.supports_translate  = false;
    model.caps.supports_language_detect = true;
    model.caps.supports_streaming   = true;
    model.caps.max_audio_ms       = 0;  // unbounded via sliding KV window
    set_feature(&model, TRANSCRIBE_FEATURE_CANCELLATION, true);
    set_feature(&model, TRANSCRIBE_FEATURE_VOCABULARY, true);
}

}  // namespace transcribe::omni_ears_fast