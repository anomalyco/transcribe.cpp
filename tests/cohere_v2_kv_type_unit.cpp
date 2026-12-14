// cohere_v2_kv_type_unit.cpp - unit tests for cohere_v2 KV cache dtype policy.
//
// Verifies that TRANSCRIBE_KV_TYPE_AUTO keeps F32 KV on host backends running
// unquantized weights (preserving the CPU reference-dtype parity regime),
// resolves to F16 KV on GPU backends and quantized presets, and honors
// explicit F16 / F32 overrides on every backend.

#include "arch/cohere_v2/cohere_v2.h"

#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

#define CHECK_EQ(actual, expected)                                                                                  \
    do {                                                                                                            \
        const ggml_type _a = (actual);                                                                              \
        const ggml_type _e = (expected);                                                                            \
        if (_a != _e) {                                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: got %s, expected %s\n", __FILE__, __LINE__, ggml_type_name(_a),       \
                         ggml_type_name(_e));                                                                       \
            ++g_failures;                                                                                           \
        }                                                                                                           \
    } while (0)

}  // namespace

int main() {
    using transcribe::BackendKind;
    using transcribe::cohere_v2::resolve_kv_type;

    // AUTO: host backends running unquantized weights keep F32 (CPU parity regime).
    CHECK_EQ(resolve_kv_type(BackendKind::Cpu, false, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F32);
    CHECK_EQ(resolve_kv_type(BackendKind::Accel, false, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F32);
    CHECK_EQ(resolve_kv_type(BackendKind::Unknown, false, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F32);

    // AUTO: quantized presets on host backends resolve to F16.
    CHECK_EQ(resolve_kv_type(BackendKind::Cpu, true, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F16);
    CHECK_EQ(resolve_kv_type(BackendKind::Accel, true, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F16);
    CHECK_EQ(resolve_kv_type(BackendKind::Unknown, true, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F16);

    // AUTO: all GPU backends resolve to F16 regardless of quantization.
    for (bool quantized : { false, true }) {
        CHECK_EQ(resolve_kv_type(BackendKind::Metal, quantized, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F16);
        CHECK_EQ(resolve_kv_type(BackendKind::Vulkan, quantized, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F16);
        CHECK_EQ(resolve_kv_type(BackendKind::Cuda, quantized, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F16);
        CHECK_EQ(resolve_kv_type(BackendKind::Rocm, quantized, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F16);
        CHECK_EQ(resolve_kv_type(BackendKind::Sycl, quantized, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F16);
        CHECK_EQ(resolve_kv_type(BackendKind::OtherGpu, quantized, TRANSCRIBE_KV_TYPE_AUTO), GGML_TYPE_F16);
    }

    // Explicit F32 / F16 overrides always win.
    for (BackendKind kind :
         { BackendKind::Cpu, BackendKind::Accel, BackendKind::Unknown, BackendKind::Metal, BackendKind::Vulkan,
           BackendKind::Cuda, BackendKind::Rocm, BackendKind::Sycl, BackendKind::OtherGpu }) {
        for (bool quantized : { false, true }) {
            CHECK_EQ(resolve_kv_type(kind, quantized, TRANSCRIBE_KV_TYPE_F32), GGML_TYPE_F32);
            CHECK_EQ(resolve_kv_type(kind, quantized, TRANSCRIBE_KV_TYPE_F16), GGML_TYPE_F16);
        }
    }

    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
