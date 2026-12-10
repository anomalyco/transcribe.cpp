// vulkan_idle_release_unit.cpp - verify ggml-vulkan destroys idle VkDevice
// instances once backends, buffers, and events are freed, without recreating
// the device on idle buffer-type queries, and cleanly re-initializes on next
// use.
//
// Part 1 requires only an available Vulkan device (exits 77 otherwise).
// Part 2 additionally exercises full Parakeet/GGUF load -> transcribe -> unload ->
// reload -> transcribe when TRANSCRIBE_TEST_GGUF is set.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-backend.h"
#include "transcribe-load-common.h"
#include "transcribe.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

std::mutex               g_log_mutex;
std::vector<std::string> g_log;

void capture_cb(transcribe_log_level, const char * msg, void *) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log.emplace_back(msg != nullptr ? msg : "");
}

void log_clear() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log.clear();
}

int log_count(const char * needle) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    int                         n = 0;
    for (const auto & m : g_log) {
        if (m.find(needle) != std::string::npos) {
            ++n;
        }
    }
    return n;
}

void free_plan(transcribe::BackendPlan & plan) {
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        transcribe::safe_backend_free(*it);
    }
    plan.scheduler_list.clear();
    plan.primary      = nullptr;
    plan.primary_kind = transcribe::BackendKind::Unknown;
}

bool run_add_compute_check(ggml_backend_t backend) {
    constexpr int64_t n_elems = 16;

    ggml_init_params params{};
    params.mem_size   = ggml_tensor_overhead() * 4 + ggml_graph_overhead() + 4096;
    params.mem_buffer = nullptr;
    params.no_alloc   = true;

    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elems);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elems);
    ggml_tensor * c = ggml_add(ctx, a, b);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        ggml_free(ctx);
        return false;
    }

    std::vector<float> in_a(static_cast<size_t>(n_elems));
    std::vector<float> in_b(static_cast<size_t>(n_elems));
    for (int64_t i = 0; i < n_elems; ++i) {
        const auto idx = static_cast<size_t>(i);
        in_a[idx]      = static_cast<float>(i + 1);
        in_b[idx]      = 2.0f * static_cast<float>(i) + 0.5f;
    }
    ggml_backend_tensor_set(a, in_a.data(), 0, in_a.size() * sizeof(float));
    ggml_backend_tensor_set(b, in_b.data(), 0, in_b.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    const ggml_status gs = ggml_backend_graph_compute(backend, gf);

    std::vector<float> out(static_cast<size_t>(n_elems), 0.0f);
    ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));

    transcribe::safe_buffer_free(buf);
    ggml_free(ctx);

    if (gs != GGML_STATUS_SUCCESS) {
        return false;
    }
    for (int64_t i = 0; i < n_elems; ++i) {
        const float expected = 3.0f * static_cast<float>(i) + 1.5f;
        if (std::fabs(out[static_cast<size_t>(i)] - expected) >= 1e-5f) {
            return false;
        }
    }
    return true;
}

bool load_wav_pcm16(const char * path, std::vector<float> & out) {
    FILE * f = std::fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 44) {
        std::fclose(f);
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);

    if (std::memcmp(raw.data(), "RIFF", 4) != 0 || std::memcmp(raw.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    uint16_t channels = 1;
    uint32_t data_off = 0;
    uint32_t data_sz  = 0;
    size_t   pos      = 12;
    while (pos + 8 <= raw.size()) {
        uint32_t chunk_sz = 0;
        std::memcpy(&chunk_sz, raw.data() + pos + 4, 4);
        if (pos + 8 + chunk_sz > raw.size()) {
            break;
        }
        if (std::memcmp(raw.data() + pos, "fmt ", 4) == 0 && chunk_sz >= 16) {
            std::memcpy(&channels, raw.data() + pos + 10, 2);
        } else if (std::memcmp(raw.data() + pos, "data", 4) == 0) {
            data_off = static_cast<uint32_t>(pos + 8);
            data_sz  = chunk_sz;
            break;
        }
        pos += 8 + chunk_sz + (chunk_sz & 1u);
    }
    if (data_sz == 0 || channels == 0) {
        return false;
    }
    const size_t n_frames = data_sz / (sizeof(int16_t) * channels);
    out.resize(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        double sum = 0.0;
        for (uint16_t ch = 0; ch < channels; ++ch) {
            int16_t sample = 0;
            std::memcpy(&sample, raw.data() + data_off + (i * channels + ch) * sizeof(int16_t), sizeof(int16_t));
            sum += static_cast<double>(sample) / 32768.0;
        }
        out[i] = static_cast<float>(sum / static_cast<double>(channels));
    }
    return true;
}

}  // namespace

int main() {
    using namespace transcribe;
    using transcribe::load_common::init_backends;

    transcribe_init_backends_default();
    transcribe_log_set(&capture_cb, nullptr);

    // ---------------------------------------------------------------
    // Check 1: Compute + sync_staging + backend teardown destroys VkDevice
    // ---------------------------------------------------------------
    log_clear();
    BackendPlan plan;
    if (init_backends(TRANSCRIBE_BACKEND_VULKAN, nullptr, "test-vk-1", plan) != TRANSCRIBE_OK ||
        plan.primary == nullptr || plan.primary_kind != BackendKind::Vulkan) {
        std::fprintf(stderr, "SKIP: no Vulkan backend available\n");
        return 77;
    }
    CHECK(log_count("ggml_vulkan: initializing device") == 1);

    ggml_backend_dev_t dev = ggml_backend_get_device(plan.primary);
    CHECK(dev != nullptr);

    ggml_backend_buffer_type_t dev_buft  = ggml_backend_dev_buffer_type(dev);
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    CHECK(dev_buft != nullptr);
    CHECK(host_buft != nullptr);
    CHECK(ggml_backend_dev_supports_buft(dev, dev_buft));

    const size_t live_dev_align  = ggml_backend_buft_get_alignment(dev_buft);
    const size_t live_dev_max    = ggml_backend_buft_get_max_size(dev_buft);
    const size_t live_host_align = ggml_backend_buft_get_alignment(host_buft);
    const size_t live_host_max   = ggml_backend_buft_get_max_size(host_buft);
    CHECK(live_dev_align > 0);
    CHECK(live_dev_max > 0);
    CHECK(live_host_align > 0);
    CHECK(live_host_max > 0);

    CHECK(run_add_compute_check(plan.primary));
    CHECK(log_count("ggml_vulkan: destroy device") == 0);

    log_clear();
    free_plan(plan);
    CHECK(log_count("ggml_vulkan: destroy device") == 1);

    // ---------------------------------------------------------------
    // Check 2: Idle queries return exact cached limits without recreating VkDevice
    // ---------------------------------------------------------------
    log_clear();
    CHECK(ggml_backend_dev_buffer_type(dev) == dev_buft);
    CHECK(ggml_backend_dev_host_buffer_type(dev) == host_buft);
    CHECK(ggml_backend_dev_supports_buft(dev, dev_buft));
    CHECK(ggml_backend_buft_get_alignment(dev_buft) == live_dev_align);
    CHECK(ggml_backend_buft_get_max_size(dev_buft) == live_dev_max);
    CHECK(ggml_backend_buft_get_alignment(host_buft) == live_host_align);
    CHECK(ggml_backend_buft_get_max_size(host_buft) == live_host_max);
    CHECK(log_count("ggml_vulkan: initializing device") == 0);

    // ---------------------------------------------------------------
    // Check 3a: Device buffer outlives backend; final buffer free destroys VkDevice
    // ---------------------------------------------------------------
    log_clear();
    CHECK(init_backends(TRANSCRIBE_BACKEND_VULKAN, nullptr, "test-vk-3a", plan) == TRANSCRIBE_OK);
    CHECK(log_count("ggml_vulkan: initializing device") == 1);
    ggml_backend_buffer_t dev_buf_3a = ggml_backend_alloc_buffer(plan.primary, 4096);
    CHECK(dev_buf_3a != nullptr);
    log_clear();
    free_plan(plan);
    CHECK(log_count("ggml_vulkan: destroy device") == 0);
    if (dev_buf_3a != nullptr) {
        transcribe::safe_buffer_free(dev_buf_3a);
    }
    CHECK(log_count("ggml_vulkan: destroy device") == 1);

    // ---------------------------------------------------------------
    // Check 3b: Recorded & synchronized event outlives backend; event_free destroys VkDevice
    // ---------------------------------------------------------------
    log_clear();
    CHECK(init_backends(TRANSCRIBE_BACKEND_VULKAN, nullptr, "test-vk-3b", plan) == TRANSCRIBE_OK);
    CHECK(log_count("ggml_vulkan: initializing device") == 1);
    ggml_backend_event_t ev = ggml_backend_event_new(dev);
    CHECK(ev != nullptr);
    if (ev != nullptr) {
        ggml_backend_event_record(ev, plan.primary);
        ggml_backend_event_synchronize(ev);
    }
    log_clear();
    free_plan(plan);
    CHECK(log_count("ggml_vulkan: destroy device") == 0);
    if (ev != nullptr) {
        ggml_backend_event_free(ev);
    }
    CHECK(log_count("ggml_vulkan: destroy device") == 1);

    // ---------------------------------------------------------------
    // Check 3c: Buffer-only allocation from idle initializes and releases VkDevice
    // ---------------------------------------------------------------
    log_clear();
    ggml_backend_buffer_t lazy_buf = ggml_backend_buft_alloc_buffer(dev_buft, 4096);
    CHECK(lazy_buf != nullptr);
    CHECK(log_count("ggml_vulkan: initializing device") == 1);
    log_clear();
    if (lazy_buf != nullptr) {
        transcribe::safe_buffer_free(lazy_buf);
    }
    CHECK(log_count("ggml_vulkan: destroy device") == 1);

    // ggml_backend_buft_alloc_buffer short-circuits size==0 before calling Vulkan
    log_clear();
    ggml_backend_buffer_t zero_dummy = ggml_backend_buft_alloc_buffer(dev_buft, 0);
    CHECK(zero_dummy != nullptr);
    CHECK(log_count("ggml_vulkan: initializing device") == 0);
    CHECK(log_count("ggml_vulkan: destroy device") == 0);
    if (zero_dummy != nullptr) {
        transcribe::safe_buffer_free(zero_dummy);
    }

    // Failed allocation from idle must release the newly initialized VkDevice
    log_clear();
    ggml_backend_buffer_t fail_buf = ggml_backend_buft_alloc_buffer(dev_buft, SIZE_MAX / 2);
    CHECK(fail_buf == nullptr);
    CHECK(log_count("ggml_vulkan: initializing device") == 1);
    CHECK(log_count("ggml_vulkan: destroy device") == 1);

    // ---------------------------------------------------------------
    // Check 3d: Pinned host buffer used for device transfer outlives backend
    // ---------------------------------------------------------------
    log_clear();
    CHECK(init_backends(TRANSCRIBE_BACKEND_VULKAN, nullptr, "test-vk-3d", plan) == TRANSCRIBE_OK);
    CHECK(log_count("ggml_vulkan: initializing device") == 1);
    {
        constexpr int64_t n_elems = 64;
        ggml_init_params  ctx_params{};
        ctx_params.mem_size   = ggml_tensor_overhead() * 2 + 1024;
        ctx_params.mem_buffer = nullptr;
        ctx_params.no_alloc   = true;

        ggml_context *        h_ctx    = ggml_init(ctx_params);
        ggml_tensor *         t        = h_ctx != nullptr ? ggml_new_tensor_1d(h_ctx, GGML_TYPE_F32, n_elems) : nullptr;
        ggml_backend_buffer_t d_buf    = t != nullptr ? ggml_backend_alloc_ctx_tensors(h_ctx, plan.primary) : nullptr;
        ggml_backend_buffer_t host_buf = ggml_backend_buft_alloc_buffer(host_buft, 4096);
        CHECK(t != nullptr);
        CHECK(d_buf != nullptr);

        if (host_buf != nullptr && d_buf != nullptr) {
            void * host_ptr = ggml_backend_buffer_get_base(host_buf);
            if (host_ptr != nullptr) {
                float * vals = static_cast<float *>(host_ptr);
                for (int64_t i = 0; i < n_elems; ++i) {
                    vals[i] = static_cast<float>(i);
                }
                ggml_backend_tensor_set_async(plan.primary, t, host_ptr, 0,
                                              static_cast<size_t>(n_elems) * sizeof(float));
                ggml_backend_synchronize(plan.primary);
            }
        }

        log_clear();
        free_plan(plan);
        if (d_buf != nullptr) {
            transcribe::safe_buffer_free(d_buf);
        }
        if (h_ctx != nullptr) {
            ggml_free(h_ctx);
        }
        const int destroyed_before_host = log_count("ggml_vulkan: destroy device");
        if (host_buf != nullptr) {
            transcribe::safe_buffer_free(host_buf);
        }
        const int destroyed_total = log_count("ggml_vulkan: destroy device");
        CHECK(destroyed_before_host <= 1);
        CHECK(destroyed_total == 1);
    }

    // ---------------------------------------------------------------
    // Check 4: Second full compute cycle on recreated VkDevice produces exact output
    // ---------------------------------------------------------------
    log_clear();
    CHECK(init_backends(TRANSCRIBE_BACKEND_VULKAN, nullptr, "test-vk-4", plan) == TRANSCRIBE_OK);
    CHECK(log_count("ggml_vulkan: initializing device") == 1);
    CHECK(run_add_compute_check(plan.primary));
    log_clear();
    free_plan(plan);
    CHECK(log_count("ggml_vulkan: destroy device") == 1);

    // ---------------------------------------------------------------
    // Part 2 (optional): Full GGUF load -> run -> unload -> reload -> run
    // ---------------------------------------------------------------
    const char * gguf_path = std::getenv("TRANSCRIBE_TEST_GGUF");
    if (gguf_path != nullptr && *gguf_path != '\0') {
        const char *       wav_path = std::getenv("TRANSCRIBE_TEST_WAV");
        std::vector<float> pcm;
        if (wav_path != nullptr && *wav_path != '\0') {
            CHECK(load_wav_pcm16(wav_path, pcm));
        } else {
            const std::string fallback = std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/jfk.wav";
            CHECK(load_wav_pcm16(fallback.c_str(), pcm));
        }

        auto run_once = [&](std::string & text_out) -> bool {
            log_clear();
            transcribe_model_load_params mp;
            transcribe_model_load_params_init(&mp);
            mp.backend               = TRANSCRIBE_BACKEND_VULKAN;
            transcribe_model * model = nullptr;
            if (transcribe_model_load_file(gguf_path, &mp, &model) != TRANSCRIBE_OK || model == nullptr) {
                return false;
            }
            CHECK(log_count("ggml_vulkan: initializing device") == 1);

            transcribe_session_params sp;
            transcribe_session_params_init(&sp);
            transcribe_session * sess = nullptr;
            if (transcribe_session_init(model, &sp, &sess) != TRANSCRIBE_OK || sess == nullptr) {
                transcribe_model_free(model);
                return false;
            }

            transcribe_run_params rp;
            transcribe_run_params_init(&rp);
            rp.language                = "en";
            const transcribe_status rs = transcribe_run(sess, pcm.data(), static_cast<int>(pcm.size()), &rp);
            CHECK(rs == TRANSCRIBE_OK);
            const char * t = transcribe_full_text(sess);
            text_out       = t != nullptr ? t : "";
            transcribe_session_free(sess);

            log_clear();
            transcribe_model_free(model);
            CHECK(log_count("ggml_vulkan: destroy device") == 1);
            return true;
        };

        std::string first_text;
        std::string second_text;
        CHECK(run_once(first_text));
        CHECK(!first_text.empty());
        CHECK(run_once(second_text));
        CHECK(first_text == second_text);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "vulkan_idle_release_unit: %d failure(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "vulkan_idle_release_unit: ok\n");
    return 0;
}
