// ggml_oom_unit.cpp - OOM / overflow handling in ggml_init and
// ggml_backend_sched_new, plus cohere_v2 dynamic scheduler sizing.

#include "arch/cohere_v2/cohere_v2.h"
#include "arch/cohere_v2/decoder.h"
#include "arch/cohere_v2/encoder.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "transcribe.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#    include <sys/resource.h>
#endif

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || defined(__SANITIZE_MEMORY__)
#    define TRANSCRIBE_TEST_HAS_SANITIZER 1
#elif defined(__has_feature)
#    if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#        define TRANSCRIBE_TEST_HAS_SANITIZER 1
#    else
#        define TRANSCRIBE_TEST_HAS_SANITIZER 0
#    endif
#else
#    define TRANSCRIBE_TEST_HAS_SANITIZER 0
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

std::vector<std::string> g_logs;

void capture_ggml_log(ggml_log_level, const char * text, void *) {
    if (text != nullptr) {
        g_logs.emplace_back(text);
    }
}

bool log_contains(const char * needle) {
    for (const auto & line : g_logs) {
        if (line.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

void test_ggml_init_oom_and_overflow() {
    // Zero-size and normal allocations still succeed.
    {
        ggml_init_params p{};
        p.mem_size       = 0;
        p.no_alloc       = true;
        ggml_context * c = ggml_init(p);
        CHECK(c != nullptr);
        ggml_free(c);
    }
    {
        alignas(64) unsigned char buf[4096]{};
        ggml_init_params          p{};
        p.mem_size       = sizeof(buf);
        p.mem_buffer     = buf;
        p.no_alloc       = true;
        ggml_context * c = ggml_init(p);
        CHECK(c != nullptr);
        ggml_free(c);
    }

    // Sizes that would wrap inside GGML_PAD(mem_size, GGML_MEM_ALIGN) must
    // return NULL without calling the allocator or aborting.
    const size_t overflow_sizes[] = {
        SIZE_MAX,
        SIZE_MAX - 1,
        SIZE_MAX - (GGML_MEM_ALIGN - 2),
    };
    for (const size_t sz : overflow_sizes) {
        g_logs.clear();
        ggml_init_params p{};
        p.mem_size       = sz;
        p.no_alloc       = true;
        ggml_context * c = ggml_init(p);
        CHECK(c == nullptr);
        CHECK(log_contains("mem_size overflow"));
        ggml_free(c);
    }

#if !TRANSCRIBE_TEST_HAS_SANITIZER
    // Unfulfillable (non-overflowing) request must return NULL instead of
    // hitting GGML_ASSERT(ctx->mem_buffer != NULL). Skipped under sanitizers
    // because ASan's default allocator_may_return_null=0 aborts on huge sizes.
    {
        g_logs.clear();
        ggml_init_params p{};
        p.mem_size       = SIZE_MAX - 1024;
        p.no_alloc       = true;
        ggml_context * c = ggml_init(p);
        CHECK(c == nullptr);
        CHECK(log_contains("failed to allocate mem_buffer"));
        ggml_free(c);
    }
#endif
}

#if defined(__linux__) && !TRANSCRIBE_TEST_HAS_SANITIZER
size_t read_self_vmsize_bytes() {
    FILE * f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return 0;
    }
    char   line[256];
    size_t kb = 0;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, "VmSize:", 7) == 0) {
            unsigned long long v = 0;
            if (std::sscanf(line + 7, "%llu", &v) == 1) {
                kb = static_cast<size_t>(v);
            }
            break;
        }
    }
    std::fclose(f);
    return kb * 1024;
}
#endif

void test_sched_new_oom_and_overflow() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    if (cpu == nullptr) {
        return;
    }
    ggml_backend_t backends[1] = { cpu };

    // Overflow / INT_MAX-exceeding hash_set.size (ggml_hash_size(INT_MAX) > INT_MAX).
    const size_t bad_sizes[] = {
        SIZE_MAX,
        static_cast<size_t>(INT_MAX) + 1,
        static_cast<size_t>(INT_MAX),
    };
    for (const size_t gs : bad_sizes) {
        g_logs.clear();
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, gs, false, true);
        CHECK(sched == nullptr);
        CHECK(log_contains("too large"));
        ggml_backend_sched_free(sched);
    }

#if defined(__linux__) && !TRANSCRIBE_TEST_HAS_SANITIZER
    // Cap virtual address space so graph_size=32768's ~631 MiB context_buffer
    // malloc fails while small allocations succeed (mirrors Windows commit
    // exhaustion where ggml_backend_sched_new previously returned a non-NULL
    // scheduler with context_buffer == NULL).
    const size_t vm_now = read_self_vmsize_bytes();
    rlimit       old_lim{};
    bool         ran_rlimit = false;
    if (vm_now > 0 && getrlimit(RLIMIT_AS, &old_lim) == 0) {
        const rlim_t cap = static_cast<rlim_t>(vm_now + 128ULL * 1024ULL * 1024ULL);
        if (old_lim.rlim_max == RLIM_INFINITY || cap <= old_lim.rlim_max) {
            rlimit tight{ cap, old_lim.rlim_max };
            if (setrlimit(RLIMIT_AS, &tight) == 0) {
                ran_rlimit = true;
                g_logs.clear();
                ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 32768, false, true);
                const int            rc    = setrlimit(RLIMIT_AS, &old_lim);
                CHECK(rc == 0);
                CHECK(sched == nullptr);
                CHECK(log_contains("failed to allocate scheduler buffers"));
                ggml_backend_sched_free(sched);
                std::printf("sched_new RLIMIT_AS 32768 OOM: OK\n");
            }
        }
    }
    CHECK(ran_rlimit);
#endif

    // Normal scheduler creation still works afterward.
    ggml_backend_sched_t ok = ggml_backend_sched_new(backends, nullptr, 1, 64, false, true);
    CHECK(ok != nullptr);
    ggml_backend_sched_free(ok);
    ggml_backend_free(cpu);
}

size_t count_distinct_leafs_and_views(ggml_cgraph * g) {
    std::unordered_set<const ggml_tensor *> seen;
    const int                               nn = ggml_graph_n_nodes(g);
    for (int i = 0; i < nn; ++i) {
        const ggml_tensor * node = ggml_graph_node(g, i);
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = node->src[j];
            if (src != nullptr && src->op == GGML_OP_NONE) {
                seen.insert(src);
                if (src->view_src != nullptr) {
                    seen.insert(src->view_src);
                }
            }
        }
        if (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE) {
            seen.insert(node->view_src);
        }
    }
    return seen.size();
}

void populate_toy_cohere_v2(ggml_context *                   wctx,
                            int                              enc_layers,
                            int                              dec_layers,
                            bool                             packed,
                            transcribe::cohere_v2::HParams & hp,
                            transcribe::cohere_v2::Weights & w) {
    using namespace transcribe::cohere_v2;
    hp.enc_n_layers      = enc_layers;
    hp.enc_d_model       = 16;
    hp.enc_n_heads       = 2;
    hp.enc_head_dim      = 8;
    hp.enc_d_ff          = 32;
    hp.enc_mlp_bias      = true;
    hp.enc_ffn_scale     = 0.5f;
    hp.enc_rms_eps       = 1e-6f;
    hp.enc_attn_out_bias = true;
    hp.enc_rope_theta    = 10000.0f;
    hp.enc_max_pos       = 1024;
    hp.enc_conv_kernel   = 9;
    hp.enc_conv_bias     = true;
    hp.enc_bn_eps        = 1e-5f;
    hp.sub_factor        = 8;
    hp.sub_channels      = 8;
    hp.sub_kernel        = 3;
    hp.sub_stride        = 2;
    hp.sub_n_stages      = 3;
    hp.n_mels            = 16;

    hp.dec_n_layers   = dec_layers;
    hp.dec_d_model    = 16;
    hp.dec_n_heads    = 2;
    hp.dec_n_kv_heads = 1;
    hp.dec_head_dim   = 8;
    hp.dec_d_ff       = 32;
    hp.dec_rms_eps    = 1e-6f;
    hp.dec_rope_theta = 10000.0f;
    hp.dec_max_pos    = 128;
    hp.vocab_size     = 32;

    hp.ctc_layer      = std::max(0, enc_layers / 2);
    hp.ctc_n_classes  = 16;
    hp.ctc_blank_id   = 15;
    hp.wbh_layer      = std::max(0, enc_layers - 1);
    hp.wbh_hidden     = 8;
    hp.wbh_kernel     = 3;
    hp.wbh_dilations  = { 1, 2, 4, 8 };
    hp.wbh_mel_kernel = 3;
    hp.wbh_gn_eps     = 1e-5f;
    hp.ts_sub_factor  = 8;

    const int d = hp.enc_d_model, ff = hp.enc_d_ff, hd = hp.enc_head_dim;
    const int C = hp.sub_channels, k = hp.sub_kernel;
    const int f_out = subsample_length(hp.n_mels, hp);

    auto t1 = [&](int64_t a) {
        return ggml_new_tensor_1d(wctx, GGML_TYPE_F32, a);
    };
    auto t2 = [&](int64_t a, int64_t b) {
        return ggml_new_tensor_2d(wctx, GGML_TYPE_F32, a, b);
    };
    auto t3 = [&](int64_t a, int64_t b, int64_t c) {
        return ggml_new_tensor_3d(wctx, GGML_TYPE_F32, a, b, c);
    };
    auto t4 = [&](int64_t a, int64_t b, int64_t c, int64_t e) {
        return ggml_new_tensor_4d(wctx, GGML_TYPE_F32, a, b, c, e);
    };

    w.pre_encode.conv0_w = t4(k, k, 1, C);
    w.pre_encode.conv0_b = t1(C);
    for (int s = 1; s < hp.sub_n_stages; ++s) {
        w.pre_encode.dw_w.push_back(t4(k, k, 1, C));
        w.pre_encode.dw_b.push_back(t1(C));
        w.pre_encode.pw_w.push_back(t4(1, 1, C, C));
        w.pre_encode.pw_b.push_back(t1(C));
    }
    w.pre_encode.out_w = t2(C * f_out, d);
    w.pre_encode.out_b = t1(d);

    w.blocks.resize(static_cast<size_t>(enc_layers));
    for (auto & b : w.blocks) {
        b.norm_ff1_w    = t1(d);
        b.ff1_gate_w    = t2(d, ff);
        b.ff1_gate_b    = t1(ff);
        b.ff1_up_w      = t2(d, ff);
        b.ff1_up_b      = t1(ff);
        b.ff1_down_w    = t2(ff, d);
        b.ff1_down_b    = t1(d);
        b.norm_attn_w   = t1(d);
        b.attn_q_w      = t2(d, d);
        b.attn_k_w      = t2(d, d);
        b.attn_v_w      = t2(d, d);
        b.attn_out_w    = t2(d, d);
        b.attn_out_b    = t1(d);
        b.attn_q_norm   = t1(hd);
        b.attn_k_norm   = t1(hd);
        b.norm_conv_w   = t1(d);
        b.conv_pw1_w    = t2(d, 2 * d);
        b.conv_pw1_b    = t1(2 * d);
        b.conv_dw_w     = t3(hp.enc_conv_kernel, 1, d);
        b.conv_dw_b     = t1(d);
        b.conv_bn_alpha = t1(d);
        b.conv_bn_beta  = t1(d);
        b.conv_pw2_w    = t2(d, d);
        b.conv_pw2_b    = t1(d);
        b.norm_ff2_w    = t1(d);
        b.ff2_gate_w    = t2(d, ff);
        b.ff2_gate_b    = t1(ff);
        b.ff2_up_w      = t2(d, ff);
        b.ff2_up_b      = t1(ff);
        b.ff2_down_w    = t2(ff, d);
        b.ff2_down_b    = t1(d);
        if (packed) {
            b.attn_qkv_w           = t2(d, 3 * d);
            b.attn_qkv_w->view_src = b.attn_q_w;
            b.ff1_gu_w             = t2(d, 2 * ff);
            b.ff1_gu_w->view_src   = b.ff1_gate_w;
            b.ff1_gu_b             = t1(2 * ff);
            b.ff1_gu_b->view_src   = b.ff1_gate_b;
            b.ff2_gu_w             = t2(d, 2 * ff);
            b.ff2_gu_w->view_src   = b.ff2_gate_w;
            b.ff2_gu_b             = t1(2 * ff);
            b.ff2_gu_b->view_src   = b.ff2_gate_b;
        }
    }
    w.enc_final_norm = t1(d);
    w.enc_dec_proj   = t2(d, hp.dec_d_model);
    w.dec_embed      = t2(hp.dec_d_model, hp.vocab_size);
    w.dec_final_norm = t1(hp.dec_d_model);

    const int D = hp.dec_d_model, H = hp.dec_n_heads, Hkv = hp.dec_n_kv_heads, dhd = hp.dec_head_dim;
    const int dff = hp.dec_d_ff;
    w.dec_blocks.resize(static_cast<size_t>(dec_layers));
    for (auto & b : w.dec_blocks) {
        b.norm_self_w  = t1(D);
        b.self_q_w     = t2(D, H * dhd);
        b.self_k_w     = t2(D, Hkv * dhd);
        b.self_v_w     = t2(D, Hkv * dhd);
        b.self_o_w     = t2(H * dhd, D);
        b.self_q_norm  = t1(dhd);
        b.self_k_norm  = t1(dhd);
        b.norm_cross_w = t1(D);
        b.cross_q_w    = t2(D, H * dhd);
        b.cross_k_w    = t2(D, H * dhd);
        b.cross_v_w    = t2(D, H * dhd);
        b.cross_o_w    = t2(H * dhd, D);
        b.cross_q_norm = t1(dhd);
        b.cross_k_norm = t1(dhd);
        b.norm_ff_w    = t1(D);
        b.ff_gate_w    = t2(D, dff);
        b.ff_up_w      = t2(D, dff);
        b.ff_down_w    = t2(dff, D);
        if (packed) {
            b.self_qkv_w = t2(D, (H + 2 * Hkv) * dhd);
            b.ff_gu_w    = t2(D, 2 * dff);
        }
    }

    w.ctc_w          = t2(d, hp.ctc_n_classes);
    w.ctc_b          = t1(hp.ctc_n_classes);
    const int wh     = hp.wbh_hidden;
    w.wbh_enc_proj_w = t2(d, wh);
    w.wbh_enc_proj_b = t1(wh);
    w.wbh_subframe   = t2(wh, hp.ts_sub_factor);
    w.wbh_mel_proj_w = t3(hp.wbh_mel_kernel, hp.n_mels, wh);
    w.wbh_mel_proj_b = t1(wh);
    w.wbh_blocks.resize(hp.wbh_dilations.size());
    for (auto & bb : w.wbh_blocks) {
        bb.norm_w = t1(wh);
        bb.norm_b = t1(wh);
        bb.conv_w = t3(hp.wbh_kernel, wh, wh);
        bb.conv_b = t1(wh);
        bb.pw_w   = t2(wh, wh);
        bb.pw_b   = t1(wh);
    }
    w.wbh_cls_w = t2(wh, 2);
    w.wbh_cls_b = t1(2);
}

void test_cohere_v2_sched_sizing() {
    using namespace transcribe::cohere_v2;
    CHECK(sched_graph_size_for(nullptr) == 4096);

    struct EncCase {
        const char * label;
        int          enc_layers;
        int          dec_layers;
        bool         gpu;
        bool         packed;
        size_t       expected_max;
    };

    const EncCase cases[] = {
        { "nano-24L-cpu",        24, 4, false, false, 8192  },
        { "nano-24L-gpu-packed", 24, 4, true,  true,  8192  },
        { "2B-48L-cpu",          48, 8, false, false, 16384 },
        { "2B-48L-gpu-packed",   48, 8, true,  true,  16384 },
    };

    for (const auto & tc : cases) {
        ggml_init_params wp{};
        wp.mem_size         = 8192 * ggml_tensor_overhead() + 4096;
        wp.no_alloc         = true;
        ggml_context * wctx = ggml_init(wp);
        CHECK(wctx != nullptr);

        HParams hp;
        Weights w;
        populate_toy_cohere_v2(wctx, tc.enc_layers, tc.dec_layers, tc.packed, hp, w);

        ggml_init_params cp{};
        cp.mem_size         = 65536 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32768, false) + 4096;
        cp.no_alloc         = true;
        ggml_context * cctx = ggml_init(cp);
        CHECK(cctx != nullptr);

        EncoderConfig cfg;
        cfg.n_mel_frames = 33;  // includes trailing padded frame (T_full > T_valid)
        cfg.n_mel_valid  = 32;
        cfg.heads        = true;
        cfg.gpu          = tc.gpu;
        cfg.dw_direct    = tc.gpu;
        cfg.use_flash    = false;

        EncoderGraph eg     = build_encoder_graph(cctx, w, hp, cfg);
        const size_t nn     = static_cast<size_t>(ggml_graph_n_nodes(eg.graph));
        const size_t nl     = count_distinct_leafs_and_views(eg.graph);
        const size_t chosen = sched_graph_size_for(eg.graph);
        std::printf("cohere_v2 %s: n_nodes=%zu distinct_leafs=%zu chosen=%zu\n", tc.label, nn, nl, chosen);
        CHECK(chosen >= 2 * (nn + nl));
        CHECK(chosen <= tc.expected_max);
        CHECK((chosen & (chosen - 1)) == 0);

        ggml_free(cctx);
        ggml_free(wctx);
    }

    // Batched decoder graph grows past 8192 when B is large.
    {
        ggml_init_params wp{};
        wp.mem_size         = 4096 * ggml_tensor_overhead() + 4096;
        wp.no_alloc         = true;
        ggml_context * wctx = ggml_init(wp);
        HParams        hp;
        Weights        w;
        populate_toy_cohere_v2(wctx, 2, 8, false, hp, w);

        ggml_backend_t cpu = ggml_backend_cpu_init();
        CHECK(cpu != nullptr);

        for (const int B : { 1, 32 }) {
            std::vector<std::unique_ptr<KvCache>> caches;
            std::vector<DecStream>                streams(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                auto c = std::make_unique<KvCache>();
                CHECK(c->init(cpu, hp, 32, 8, GGML_TYPE_F32, false));
                streams[static_cast<size_t>(b)].cache  = c.get();
                streams[static_cast<size_t>(b)].n_past = 4;
                caches.push_back(std::move(c));
            }
            ggml_init_params cp{};
            cp.mem_size         = 65536 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false) + 4096;
            cp.no_alloc         = true;
            ggml_context * cctx = ggml_init(cp);
            DecodeOptions  opt;
            opt.n_tok           = 1;
            opt.static_kv       = 32;
            opt.static_window   = 16;
            DecodeGraph  dg     = build_decode_graph(cctx, w, hp, streams, opt);
            const size_t nn     = static_cast<size_t>(ggml_graph_n_nodes(dg.graph));
            const size_t nl     = count_distinct_leafs_and_views(dg.graph);
            const size_t chosen = sched_graph_size_for(dg.graph);
            std::printf("cohere_v2 dec-8L B=%d: n_nodes=%zu distinct_leafs=%zu chosen=%zu\n", B, nn, nl, chosen);
            CHECK(chosen >= 2 * (nn + nl));
            if (B == 1) {
                CHECK(chosen == 4096);
            } else {
                CHECK(chosen > 8192);
            }
            ggml_free(cctx);
        }

        ggml_backend_free(cpu);
        ggml_free(wctx);
    }
}

#ifdef TRANSCRIBE_TEST_FIXTURES_DIR
void test_cohere_v2_fixture_run() {
    const std::string path = std::string(TRANSCRIBE_TEST_FIXTURES_DIR) + "/arch_cohere_v2_minimal.gguf";

    transcribe_model_load_params mp{};
    transcribe_model_load_params_init(&mp);
    mp.backend = TRANSCRIBE_BACKEND_CPU;

    transcribe_model * model = nullptr;
    CHECK(transcribe_model_load_file(path.c_str(), &mp, &model) == TRANSCRIBE_OK);
    if (model == nullptr) {
        return;
    }

    transcribe_session_params sp{};
    transcribe_session_params_init(&sp);
    sp.n_threads = 1;

    transcribe_session * sess = nullptr;
    CHECK(transcribe_session_init(model, &sp, &sess) == TRANSCRIBE_OK);
    if (sess != nullptr) {
        std::vector<float>    pcm(512, 0.0f);
        transcribe_run_params rp{};
        transcribe_run_params_init(&rp);

        // Toy fixture weights can hit the 16-token cap before EOS (result-bearing).
        auto run_ok = [](transcribe_status st) {
            return st == TRANSCRIBE_OK || st == TRANSCRIBE_ERR_OUTPUT_TRUNCATED;
        };

        // Two consecutive single runs exercise ensure_sched + ScratchReleaseGuard
        // resetting CohereV2Session::sched_graph_size to 0 between runs.
        CHECK(run_ok(transcribe_run(sess, pcm.data(), static_cast<int>(pcm.size()), &rp)));
        auto * cs = static_cast<transcribe::cohere_v2::CohereV2Session *>(sess);
        CHECK(cs->sched == nullptr);
        CHECK(cs->sched_graph_size == 0);
        CHECK(run_ok(transcribe_run(sess, pcm.data(), static_cast<int>(pcm.size()), &rp)));
        CHECK(cs->sched == nullptr);
        CHECK(cs->sched_graph_size == 0);

        // Batched run exercises decode_streams with B > 1.
        const float * pcms[2] = { pcm.data(), pcm.data() };
        const int     lens[2] = { static_cast<int>(pcm.size()), static_cast<int>(pcm.size()) };
        CHECK(transcribe_run_batch(sess, pcms, lens, 2, &rp) == TRANSCRIBE_OK);
        CHECK(cs->sched == nullptr);
        CHECK(cs->sched_graph_size == 0);

        transcribe_session_free(sess);
    }
    transcribe_model_free(model);
    std::printf("cohere_v2 fixture run + batch: OK\n");
}
#endif
}  // namespace

int main() {
    ggml_log_callback prev_cb = nullptr;
    void *            prev_ud = nullptr;
    ggml_log_get(&prev_cb, &prev_ud);
    ggml_log_set(capture_ggml_log, nullptr);

    test_ggml_init_oom_and_overflow();
    test_sched_new_oom_and_overflow();
    test_cohere_v2_sched_sizing();
#ifdef TRANSCRIBE_TEST_FIXTURES_DIR
    test_cohere_v2_fixture_run();
#endif

    ggml_log_set(prev_cb, prev_ud);
    if (g_failures > 0) {
        std::fprintf(stderr, "ggml_oom_unit: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ggml_oom_unit: OK\n");
    return 0;
}
