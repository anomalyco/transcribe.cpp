// transcribe-ext-init.cpp - public C initializers for per-family extension structs.
//
// Kept outside src/arch/<family>/model.cpp so every TRANSCRIBE_API *_ext_init
// symbol remains exported with a single source of truth for its defaults even
// when a subset build (-DTRANSCRIBE_MODELS=...) omits that family's backend.
// Whisper's public entry points (including chunk-trace accessors) live in
// src/arch/whisper/public.cpp, which is likewise always compiled.

#include "transcribe/moonshine_streaming.h"
#include "transcribe/nemotron3_diar.h"
#include "transcribe/parakeet.h"
#include "transcribe/sortformer.h"
#include "transcribe/voxtral_realtime.h"

#include <cstring>

extern "C" void transcribe_parakeet_stream_ext_init(struct transcribe_parakeet_stream_ext * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->ext.size          = sizeof(*p);
    p->ext.kind          = TRANSCRIBE_EXT_KIND_PARAKEET_STREAM;
    p->att_context_right = -1;  // model default (max accuracy / max latency)
}

extern "C" void transcribe_parakeet_vocabulary_ext_init(struct transcribe_parakeet_vocabulary_ext * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->ext.size = sizeof(*p);
    p->ext.kind = TRANSCRIBE_EXT_KIND_PARAKEET_VOCABULARY;
    p->boost    = -1.0f;  // family default
}

extern "C" void transcribe_parakeet_buffered_stream_ext_init(struct transcribe_parakeet_buffered_stream_ext * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->ext.size = sizeof(*p);
    p->ext.kind = TRANSCRIBE_EXT_KIND_PARAKEET_BUFFERED_STREAM;
    p->left_ms  = -1;  // model default
    p->chunk_ms = -1;
    p->right_ms = -1;
}

extern "C" void transcribe_moonshine_streaming_stream_ext_init(struct transcribe_moonshine_streaming_stream_ext * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->ext.size               = sizeof(*p);
    p->ext.kind               = TRANSCRIBE_EXT_KIND_MOONSHINE_STREAMING_STREAM;
    p->min_decode_interval_ms = -1;  // family default
}

extern "C" void transcribe_voxtral_realtime_stream_ext_init(struct transcribe_voxtral_realtime_stream_ext * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->ext.size               = sizeof(*p);
    p->ext.kind               = TRANSCRIBE_EXT_KIND_VOXTRAL_REALTIME_STREAM;
    p->num_delay_tokens       = -1;
    p->min_decode_interval_ms = -1;
}

extern "C" void transcribe_sortformer_diarize_ext_init(struct transcribe_sortformer_diarize_ext * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->ext.size = sizeof(*p);
    p->ext.kind = TRANSCRIBE_EXT_KIND_SORTFORMER_DIARIZE;
    p->preset   = TRANSCRIBE_SORTFORMER_PRESET_DEFAULT;
}

extern "C" void transcribe_nemotron3_diar_diarize_ext_init(struct transcribe_nemotron3_diar_diarize_ext * p) {
    if (p == nullptr) {
        return;
    }
    std::memset(p, 0, sizeof(*p));
    p->ext.size = sizeof(*p);
    p->ext.kind = TRANSCRIBE_EXT_KIND_NEMOTRON3_DIAR_DIARIZE;
    p->preset   = TRANSCRIBE_NEMOTRON3_DIAR_PRESET_DEFAULT;
}
