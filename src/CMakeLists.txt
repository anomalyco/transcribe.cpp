# transcribe library.
#
# Sources are listed explicitly. Per-family code lives under arch/<fam>/;
# shared scaffolding (loader, mel frontend, tokenizer, load-common,
# backend classification, flash-policy, ...) lives alongside the
# dispatcher at the top level of src/.
#
# Backend libraries (Metal, Vulkan, ...) are compiled into ggml by the
# top-level CMake via GGML_METAL / GGML_VULKAN. This target discovers
# them at runtime via the ggml device registry; no per-backend compile
# defs are needed on libtranscribe itself.

# -----------------------------------------------------------------------------
# Model family selection (TRANSCRIBE_MODELS)
# -----------------------------------------------------------------------------
#
# silero_vad is always compiled alongside the shared DSP/tokenizer/GGUF core;
# listing it explicitly in TRANSCRIBE_MODELS is accepted as a no-op.
set(_transcribe_optional_models
    parakeet
    cohere
    cohere_v2
    canary
    qwen3_asr
    moss
    sortformer
    nemotron3_diar
    ecapa_tdnn
    smart_turn
    sava
    voxtral
    voxtral_realtime
    canary_qwen
    whisper
    moonshine
    moonshine_streaming
    sensevoice
    funasr_nano
    gigaam
    granite
    granite5_ctc
    granite_nar
    medasr
)
set(_transcribe_known_models ${_transcribe_optional_models} silero_vad)

if(TRANSCRIBE_MODELS STREQUAL "")
    message(FATAL_ERROR
        "TRANSCRIBE_MODELS must not be empty. Pass ALL or a semicolon-separated "
        "subset of: ${_transcribe_known_models}")
elseif(TRANSCRIBE_MODELS STREQUAL "ALL")
    set(_transcribe_enabled_models ${_transcribe_optional_models})
else()
    set(_transcribe_enabled_models "")
    foreach(_m IN LISTS TRANSCRIBE_MODELS)
        string(STRIP "${_m}" _m)
        if(NOT _m IN_LIST _transcribe_known_models)
            message(FATAL_ERROR
                "Unknown model family '${_m}' in TRANSCRIBE_MODELS. "
                "Valid values: ALL;${_transcribe_known_models}")
        endif()
        if(NOT _m STREQUAL "silero_vad")
            list(APPEND _transcribe_enabled_models "${_m}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES _transcribe_enabled_models)
endif()

list(LENGTH _transcribe_optional_models _transcribe_n_optional)
list(LENGTH _transcribe_enabled_models _transcribe_n_enabled)
if(_transcribe_n_enabled EQUAL _transcribe_n_optional)
    set(TRANSCRIBE_ALL_MODELS_ENABLED ON PARENT_SCOPE)
    message(STATUS "transcribe: models = ALL (${_transcribe_n_optional} families + silero_vad)")
else()
    set(TRANSCRIBE_ALL_MODELS_ENABLED OFF PARENT_SCOPE)
    message(STATUS "transcribe: models = ${_transcribe_enabled_models} (+ silero_vad)")
endif()

set(_transcribe_model_defs "")
foreach(_m IN LISTS _transcribe_enabled_models)
    string(TOUPPER "${_m}" _m_upper)
    list(APPEND _transcribe_model_defs "TRANSCRIBE_ENABLE_MODEL_${_m_upper}")
endforeach()

set(_transcribe_model_sources "")
if("parakeet" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/parakeet/model.cpp
        arch/parakeet/longform.cpp
        arch/parakeet/capabilities.cpp
        arch/parakeet/weights.cpp
        arch/parakeet/encoder.cpp
        arch/parakeet/decoder.cpp
        arch/parakeet/vocabulary.cpp
    )
    if("sortformer" IN_LIST _transcribe_enabled_models)
        list(APPEND _transcribe_model_sources arch/parakeet/multitalker.cpp)
    endif()
endif()
if("cohere" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/cohere/model.cpp
        arch/cohere/capabilities.cpp
        arch/cohere/weights.cpp
        arch/cohere/encoder.cpp
        arch/cohere/decoder.cpp
    )
endif()
if("cohere_v2" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/cohere_v2/model.cpp
        arch/cohere_v2/capabilities.cpp
        arch/cohere_v2/weights.cpp
        arch/cohere_v2/encoder.cpp
        arch/cohere_v2/decoder.cpp
        arch/cohere_v2/longform.cpp
        arch/cohere_v2/text.cpp
        arch/cohere_v2/align.cpp
    )
endif()
if("canary" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/canary/model.cpp
        arch/canary/capabilities.cpp
        arch/canary/weights.cpp
        arch/canary/encoder.cpp
        arch/canary/decoder.cpp
    )
endif()
if("qwen3_asr" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/qwen3_asr/model.cpp
        arch/qwen3_asr/capabilities.cpp
        arch/qwen3_asr/weights.cpp
        arch/qwen3_asr/encoder.cpp
        arch/qwen3_asr/decoder.cpp
    )
endif()
if("moss" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/moss/model.cpp
        arch/moss/capabilities.cpp
        arch/moss/diarize.cpp
        arch/moss/weights.cpp
        arch/moss/encoder.cpp
        arch/moss/decoder.cpp
    )
endif()
if("sortformer" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/sortformer/model.cpp
        arch/sortformer/stream.cpp
        arch/sortformer/weights.cpp
    )
    # Sortformer reuses parakeet::build_encoder_graph.
    if(NOT "parakeet" IN_LIST _transcribe_enabled_models)
        list(APPEND _transcribe_model_sources arch/parakeet/encoder.cpp)
    endif()
endif()
if("nemotron3_diar" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/nemotron3_diar/model.cpp
        arch/nemotron3_diar/stream.cpp
        arch/nemotron3_diar/weights.cpp
    )
endif()
if("ecapa_tdnn" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/ecapa_tdnn/graph.cpp
        arch/ecapa_tdnn/model.cpp
        arch/ecapa_tdnn/weights.cpp
    )
endif()
if("smart_turn" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/smart_turn/model.cpp
    )
    # smart_turn reuses Whisper's frontend/encoder helpers.
    if(NOT "whisper" IN_LIST _transcribe_enabled_models)
        list(APPEND _transcribe_model_sources
            arch/whisper/weights.cpp
            arch/whisper/encoder.cpp
        )
    endif()
endif()
if("sava" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/sava/graph.cpp
        arch/sava/model.cpp
        arch/sava/weights.cpp
    )
endif()
if("voxtral" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/voxtral/model.cpp
        arch/voxtral/capabilities.cpp
        arch/voxtral/weights.cpp
        arch/voxtral/encoder.cpp
        arch/voxtral/decoder.cpp
    )
endif()
if("voxtral_realtime" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/voxtral_realtime/model.cpp
        arch/voxtral_realtime/capabilities.cpp
        arch/voxtral_realtime/weights.cpp
        arch/voxtral_realtime/encoder.cpp
        arch/voxtral_realtime/decoder.cpp
    )
endif()
if("canary_qwen" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/canary_qwen/model.cpp
        arch/canary_qwen/capabilities.cpp
        arch/canary_qwen/weights.cpp
        arch/canary_qwen/encoder.cpp
        arch/canary_qwen/decoder.cpp
    )
endif()
if("whisper" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/whisper/model.cpp
        arch/whisper/capabilities.cpp
        arch/whisper/weights.cpp
        arch/whisper/encoder.cpp
        arch/whisper/decoder.cpp
        arch/whisper/bin_load.cpp
        # Vendored miniz (src/third_party/miniz, see its UPSTREAM file): the
        # deflate compressor behind Whisper's compression-ratio heuristic.
        # Compiled into libtranscribe itself so the static/shared artifact is
        # self-contained (no external zlib to find, link, or stage). Trim flags
        # + warning suppression are set below.
        third_party/miniz/miniz.c
    )
endif()
if("moonshine" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/moonshine/model.cpp
        arch/moonshine/capabilities.cpp
        arch/moonshine/weights.cpp
        arch/moonshine/encoder.cpp
        arch/moonshine/decoder.cpp
    )
endif()
if("moonshine_streaming" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/moonshine_streaming/model.cpp
        arch/moonshine_streaming/capabilities.cpp
        arch/moonshine_streaming/weights.cpp
        arch/moonshine_streaming/encoder.cpp
        arch/moonshine_streaming/decoder.cpp
    )
endif()
if("sensevoice" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/sensevoice/model.cpp
        arch/sensevoice/capabilities.cpp
        arch/sensevoice/weights.cpp
        arch/sensevoice/encoder.cpp
    )
endif()
if("funasr_nano" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/funasr_nano/model.cpp
        arch/funasr_nano/capabilities.cpp
        arch/funasr_nano/weights.cpp
        arch/funasr_nano/encoder.cpp
        arch/funasr_nano/decoder.cpp
        arch/funasr_nano/adaptor.cpp
    )
endif()
if("gigaam" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/gigaam/model.cpp
        arch/gigaam/capabilities.cpp
        arch/gigaam/weights.cpp
        arch/gigaam/encoder.cpp
        arch/gigaam/decoder.cpp
        arch/gigaam/mel.cpp
    )
endif()
if("granite" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/granite/model.cpp
        arch/granite/diarize.cpp
        arch/granite/capabilities.cpp
        arch/granite/weights.cpp
        arch/granite/encoder.cpp
        arch/granite/projector.cpp
        arch/granite/decoder.cpp
    )
endif()
if("granite5_ctc" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/granite5_ctc/model.cpp
        arch/granite5_ctc/capabilities.cpp
        arch/granite5_ctc/weights.cpp
        arch/granite5_ctc/encoder.cpp
        arch/granite5_ctc/decoder.cpp
    )
endif()
if("granite_nar" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/granite_nar/model.cpp
        arch/granite_nar/capabilities.cpp
        arch/granite_nar/weights.cpp
        arch/granite_nar/encoder.cpp
        arch/granite_nar/projector.cpp
        arch/granite_nar/decoder.cpp
    )
endif()
if("medasr" IN_LIST _transcribe_enabled_models)
    list(APPEND _transcribe_model_sources
        arch/medasr/model.cpp
        arch/medasr/capabilities.cpp
        arch/medasr/weights.cpp
        arch/medasr/encoder.cpp
    )
endif()

add_library(transcribe
    transcribe.cpp
    transcribe-asr.cpp
    transcribe-diarize.cpp
    transcribe-langid.cpp
    transcribe-vad.cpp
    transcribe-turn.cpp
    transcribe-loader.cpp
    transcribe-arch.cpp
    transcribe-ext-init.cpp
    transcribe-meta.cpp
    transcribe-kaldi-fbank.cpp
    transcribe-mel.cpp
    transcribe-model.cpp
    transcribe-tokenizer.cpp
    transcribe-prompting.cpp
    transcribe-phrase-boost.cpp
    transcribe-unicode.cpp
    transcribe-unicode-data.cpp
    transcribe-debug.cpp
    transcribe-env.cpp
    transcribe-flash-policy.cpp
    transcribe-backend.cpp
    transcribe-load-common.cpp
    transcribe-mmap.cpp
    transcribe-weights-util.cpp
    transcribe-bin-loader.cpp
    transcribe-batch-util.cpp
    conformer/conformer.cpp
    sanm/sanm.cpp
    causal_lm/causal_lm.cpp
    granite_conformer/shaw_attn.cpp
    arch/silero_vad/decoder.cpp
    arch/silero_vad/encoder.cpp
    arch/silero_vad/model.cpp
    arch/silero_vad/weights.cpp
    arch/whisper/public.cpp
    ${_transcribe_model_sources}
)

target_include_directories(transcribe
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    PRIVATE
        # Internal headers (transcribe-loader.h, transcribe-arch.h) live
        # alongside the .cpp files. PRIVATE so they never escape into the
        # public include path.
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_definitions(transcribe
    PRIVATE
        TRANSCRIBE_BUILD
        # Git commit stamped at configure time; surfaced by
        # transcribe_version_commit(). Falls back to "unknown" in the source
        # (see transcribe.cpp) when the build tree has no git metadata.
        TRANSCRIBE_COMMIT="${TRANSCRIBE_BUILD_COMMIT}"
        ${_transcribe_model_defs}
)

if(TRANSCRIBE_GGML_BACKEND_DL)
    target_compile_definitions(transcribe PRIVATE TRANSCRIBE_GGML_BACKEND_DL)
    if(CMAKE_DL_LIBS)
        target_link_libraries(transcribe PRIVATE ${CMAKE_DL_LIBS})
    endif()
endif()

# Lets the loader call the Metal capability query behind the AUTO-selection
# gate (see metal_backend_lacks_simdgroup_mm in transcribe-load-common.cpp).
if(GGML_METAL)
    target_compile_definitions(transcribe PRIVATE TRANSCRIBE_HAS_METAL=1)
endif()

if(TRANSCRIBE_ENABLE_VALIDATION_HOOKS)
    target_compile_definitions(transcribe PRIVATE TRANSCRIBE_ENABLE_VALIDATION_HOOKS)
endif()

# Static posture: tell transcribe.h to drop the Windows __declspec(dllimport/
# export) decoration. PUBLIC so it reaches both this archive's own TUs and any
# CMake consumer linking `transcribe` (C++ tests/examples) — without it a static
# MSVC consumer that includes transcribe.h links against __imp_* thunks the
# archive never provides (LNK2019). Bindgen/Python FFIs carry no __declspec and
# are unaffected. No-op off Windows/MSVC (the header guard is _WIN32-only).
if(NOT TRANSCRIBE_BUILD_SHARED)
    target_compile_definitions(transcribe PUBLIC TRANSCRIBE_STATIC)
endif()

# ggml is the runtime substrate. Linked PRIVATE because the public header
# stays ggml-free (callers never include <ggml.h>).
target_link_libraries(transcribe
    PRIVATE
        ggml
)

# BLAS for the host decoder (cblas_sgemv in decoder.cpp). On Apple we
# link Accelerate directly; elsewhere system BLAS is opt-in via
# TRANSCRIBE_USE_SYSTEM_BLAS (default OFF; the fallback is within ~3%,
# gigaam excepted, measured 2026-11-25).
if(APPLE)
    target_link_libraries(transcribe PRIVATE "-framework Accelerate")
    target_compile_definitions(transcribe PRIVATE TRANSCRIBE_HAS_BLAS=1)
elseif(TRANSCRIBE_USE_SYSTEM_BLAS)
    # BLA_VENDOR can be set by the user to prefer a specific BLAS
    # (e.g. -DBLA_VENDOR=OpenBLAS). find_package probes the system.
    find_package(BLAS QUIET)
    if(BLAS_FOUND)
        # find_package(BLAS) may find a Fortran-only BLAS that lacks the cblas
        # C wrappers (e.g. Netlib `blas` on Arch/Fedora, where they live in a
        # separate libcblas). The header can be present while the library is
        # not, and a shared libtranscribe still links (undefined symbols are
        # allowed), then dies at runtime with "undefined symbol: cblas_sgemm".
        # So check that the symbols actually link, not just that cblas.h exists.
        # OpenBLAS on Arch (blas-openblas) and Fedora (openblas-devel) puts
        # cblas.h under include/openblas/, off the default search path.
        include(CheckSymbolExists)
        include(CMakePushCheckState)
        find_path(TRANSCRIBE_CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
        if(TRANSCRIBE_CBLAS_INCLUDE_DIR)
            set(HAVE_CBLAS_H TRUE)
        else()
            set(HAVE_CBLAS_H FALSE)
        endif()
        set(_transcribe_cblas_libs "")
        if(HAVE_CBLAS_H)
            cmake_push_check_state(RESET)
            set(CMAKE_REQUIRED_INCLUDES ${TRANSCRIBE_CBLAS_INCLUDE_DIR})
            set(CMAKE_REQUIRED_LIBRARIES ${BLAS_LIBRARIES})
            check_symbol_exists(cblas_sgemm "cblas.h" TRANSCRIBE_BLAS_HAS_CBLAS_SGEMM)
            check_symbol_exists(cblas_sgemv "cblas.h" TRANSCRIBE_BLAS_HAS_CBLAS_SGEMV)
            cmake_pop_check_state()
            if(TRANSCRIBE_BLAS_HAS_CBLAS_SGEMM AND TRANSCRIBE_BLAS_HAS_CBLAS_SGEMV)
                set(_transcribe_cblas_libs ${BLAS_LIBRARIES})
            else()
                # Fortran-only BLAS: try the separate reference CBLAS library.
                find_library(TRANSCRIBE_CBLAS_LIBRARY NAMES cblas)
                if(TRANSCRIBE_CBLAS_LIBRARY)
                    cmake_push_check_state(RESET)
                    set(CMAKE_REQUIRED_INCLUDES ${TRANSCRIBE_CBLAS_INCLUDE_DIR})
                    set(CMAKE_REQUIRED_LIBRARIES ${TRANSCRIBE_CBLAS_LIBRARY} ${BLAS_LIBRARIES})
                    check_symbol_exists(cblas_sgemm "cblas.h" TRANSCRIBE_LIBCBLAS_HAS_CBLAS_SGEMM)
                    check_symbol_exists(cblas_sgemv "cblas.h" TRANSCRIBE_LIBCBLAS_HAS_CBLAS_SGEMV)
                    cmake_pop_check_state()
                    if(TRANSCRIBE_LIBCBLAS_HAS_CBLAS_SGEMM AND TRANSCRIBE_LIBCBLAS_HAS_CBLAS_SGEMV)
                        set(_transcribe_cblas_libs ${TRANSCRIBE_CBLAS_LIBRARY} ${BLAS_LIBRARIES})
                    endif()
                endif()
            endif()
        endif()
        if(_transcribe_cblas_libs)
            target_include_directories(transcribe PRIVATE ${TRANSCRIBE_CBLAS_INCLUDE_DIR})
            target_link_libraries(transcribe PRIVATE ${_transcribe_cblas_libs})
            target_compile_definitions(transcribe PRIVATE TRANSCRIBE_HAS_BLAS=1)
            message(STATUS "transcribe: CBLAS found (${_transcribe_cblas_libs}) — decoder will use cblas_sgemm/cblas_sgemv")
        elseif(NOT HAVE_CBLAS_H)
            message(STATUS "transcribe: BLAS found but cblas.h missing — decoder uses scalar fallback (install OpenBLAS)")
        else()
            message(WARNING "transcribe: BLAS found (${BLAS_LIBRARIES}) but it does not provide cblas_sgemm/cblas_sgemv — decoder uses scalar fallback (install OpenBLAS or pass -DBLA_VENDOR=OpenBLAS)")
        endif()
    else()
        message(STATUS "transcribe: no BLAS found — decoder uses scalar fallback")
    endif()
else()
    message(STATUS "transcribe: TRANSCRIBE_USE_SYSTEM_BLAS=OFF — decoder uses scalar fallback (default)")
endif()

if(PROJECT_VERSION_MAJOR EQUAL 0)
    # Pre-1.0 policy permits ABI changes only on minor releases. Encode that
    # boundary in the shared-library identity so an old raw-C binary fails to
    # load a new incompatible minor instead of silently binding to it.
    set(TRANSCRIBE_SOVERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}")
else()
    set(TRANSCRIBE_SOVERSION "${PROJECT_VERSION_MAJOR}")
endif()

set_target_properties(transcribe PROPERTIES
    OUTPUT_NAME transcribe
    POSITION_INDEPENDENT_CODE ON
    # Versions the shared lib (for 0.2.0: libtranscribe.0.2.0.dylib plus the
    # libtranscribe.0.2.dylib compatibility link). Ignored for the static archive. Before 1.0 SOVERSION tracks
    # major.minor because the public ABI policy allows breaks on minor bumps;
    # from 1.0 onward it tracks the major conventionally.
    VERSION   ${PROJECT_VERSION}
    SOVERSION ${TRANSCRIBE_SOVERSION}
)

# miniz (vendored, src/third_party/miniz) provides the deflate compressor for
# Whisper's temperature-fallback compression_ratio metric (HF
# generation_whisper.py:_retrieve_compression_ratio uses
# len(token_bytes) / len(deflate(token_bytes)) to detect decoder token-id
# loops). Replaces system zlib so there is no find_package(ZLIB) / vcpkg
# dependency and nothing extra to stage into the install link manifest.
#
# Trim flags reach both miniz.c and its only consumer (arch/whisper/model.cpp),
# so they are PRIVATE on the target, not per-source:
#   NO_INFLATE_APIS  compress-only (this also makes miniz.h auto-define
#                    MINIZ_NO_ARCHIVE_APIS, so ZIP is off too — defining the
#                    latter here as well would clash with that and warn).
#   NO_STDIO         no file I/O    NO_TIME      no wall-clock
#   NO_ZLIB_COMPATIBLE_NAMES  don't export global compress/crc32/Z_OK/... that
#                             could collide with a real zlib downstream; call
#                             sites use the mz_-prefixed native API instead.
target_compile_definitions(transcribe PRIVATE
    MINIZ_NO_INFLATE_APIS
    MINIZ_NO_STDIO
    MINIZ_NO_TIME
    MINIZ_NO_ZLIB_COMPATIBLE_NAMES
)

# miniz is third-party C; its style trips our -Wshadow/-Wpedantic/-Wextra set.
# Silence warnings for this one translation unit only (-w / MSVC /w wins over
# the project flags transcribe_apply_warnings appends to the whole target).
if("whisper" IN_LIST _transcribe_enabled_models)
    if(MSVC)
        set_source_files_properties(third_party/miniz/miniz.c PROPERTIES COMPILE_OPTIONS "/w")
    else()
        set_source_files_properties(third_party/miniz/miniz.c PROPERTIES COMPILE_OPTIONS "-w")
    endif()
endif()

if(WIN32)
    # Windows toolchains hide M_PI and friends behind _USE_MATH_DEFINES
    # (used by the mel frontends and Whisper's bin loader). MSVC and MinGW
    # both honor it — MinGW's strict-C++17 mode hides M_PI the same way.
    target_compile_definitions(transcribe PRIVATE _USE_MATH_DEFINES)
endif()

transcribe_apply_warnings(transcribe)

# nemotron3_diar/stream.cpp reproduces torch's CPU float arithmetic bit-for-bit
# (Sleef logf, ATen sum order) for the speaker-cache top-k; the compiler must not
# fuse its separate multiplies/adds into FMAs. Clang also honors the in-source
# `#pragma clang fp contract(off)`; GCC needs the flag.
if("nemotron3_diar" IN_LIST _transcribe_enabled_models AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(arch/nemotron3_diar/stream.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
