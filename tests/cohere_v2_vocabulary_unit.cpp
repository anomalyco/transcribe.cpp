// cohere_v2_vocabulary_unit.cpp - unit tests for cohere_v2 <|startofcontext|>
// vocabulary conditioning via the public C API (feature probe, run/batch with
// vocabulary, control-token rejection, and budget trimming on the minimal
// synthetic cohere_v2 fixture).

#include "transcribe.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        if (!(expr)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                     \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

std::string fixture(const char * name) {
    return std::string(TRANSCRIBE_TEST_FIXTURES_DIR) + "/" + name;
}

bool status_run_ok(transcribe_status st) {
    return st == TRANSCRIBE_OK || st == TRANSCRIBE_ERR_OUTPUT_TRUNCATED;
}

struct LogCapture {
    std::vector<std::string> warnings;
    std::vector<std::string> errors;
};

LogCapture g_logs;

void capture_log(transcribe_log_level level, const char * text, void * /*user_data*/) {
    if (text == nullptr) {
        return;
    }
    if (level == TRANSCRIBE_LOG_LEVEL_WARN) {
        g_logs.warnings.emplace_back(text);
    } else if (level == TRANSCRIBE_LOG_LEVEL_ERROR) {
        g_logs.errors.emplace_back(text);
    }
}

bool has_substr(const std::vector<std::string> & lines, const char * needle) {
    for (const auto & s : lines) {
        if (s.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

}  // namespace

int main() {
    transcribe_log_set(capture_log, nullptr);

    const std::string path = fixture("arch_cohere_v2_minimal.gguf");

    // 1. Metadata-only load exposes TRANSCRIBE_FEATURE_VOCABULARY.
    {
        transcribe_model_load_params lp{};
        transcribe_model_load_params_init(&lp);
        lp.metadata_only          = true;
        transcribe_model * m_meta = nullptr;
        transcribe_status  st     = transcribe_model_load_file(path.c_str(), &lp, &m_meta);
        CHECK(m_meta != nullptr);
        CHECK(st == TRANSCRIBE_OK);
        if (m_meta != nullptr) {
            CHECK(transcribe_model_supports(m_meta, TRANSCRIBE_FEATURE_VOCABULARY));
            transcribe_model_free(m_meta);
        }
    }

    // 2. Full CPU load + session.
    transcribe_model_load_params lp{};
    transcribe_model_load_params_init(&lp);
    lp.backend           = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * m = nullptr;
    transcribe_status st = transcribe_model_load_file(path.c_str(), &lp, &m);
    CHECK(m != nullptr);
    CHECK(st == TRANSCRIBE_OK);
    if (m == nullptr) {
        return 1;
    }
    CHECK(transcribe_model_supports(m, TRANSCRIBE_FEATURE_VOCABULARY));

    transcribe_session_params sp{};
    transcribe_session_params_init(&sp);
    sp.n_threads           = 1;
    transcribe_session * s = nullptr;
    st                     = transcribe_session_init(m, &sp, &s);
    CHECK(s != nullptr);
    CHECK(st == TRANSCRIBE_OK);
    if (s == nullptr) {
        transcribe_model_free(m);
        return 1;
    }

    // Minimal valid PCM (> 2 frame hops = 8 samples on the toy fixture, use 256).
    const std::vector<float> pcm(256, 0.0f);

    // 3. Normal vocabulary run succeeds (single + batch).
    {
        const char *          terms[] = { "hello" };
        transcribe_run_params rp{};
        transcribe_run_params_init(&rp);
        rp.language     = "en";
        rp.timestamps   = TRANSCRIBE_TIMESTAMPS_NONE;
        rp.vocabulary   = terms;
        rp.n_vocabulary = 1;
        g_logs          = LogCapture{};
        CHECK(status_run_ok(transcribe_run(s, pcm.data(), static_cast<int>(pcm.size()), &rp)));
        CHECK(!has_substr(g_logs.warnings, "dropped"));

        const float * pcms[2] = { pcm.data(), pcm.data() };
        const int     lens[2] = { static_cast<int>(pcm.size()), static_cast<int>(pcm.size()) };
        CHECK(status_run_ok(transcribe_run_batch(s, pcms, lens, 2, &rp)));
    }

    // 4. Control / special token literals in vocabulary are rejected with INVALID_ARG.
    for (const char * bad : { "<|endoftext|>", "hello <|startoftranscript|>", "<unk>" }) {
        const char *          terms[] = { bad };
        transcribe_run_params rp{};
        transcribe_run_params_init(&rp);
        rp.language     = "en";
        rp.timestamps   = TRANSCRIBE_TIMESTAMPS_NONE;
        rp.vocabulary   = terms;
        rp.n_vocabulary = 1;
        g_logs          = LogCapture{};
        CHECK(transcribe_run(s, pcm.data(), static_cast<int>(pcm.size()), &rp) == TRANSCRIBE_ERR_INVALID_ARG);
        CHECK(has_substr(g_logs.errors, "control token"));
    }

    // 5. Over-budget vocabulary drops trailing terms with one WARN and still runs.
    {
        const char *          terms[] = { "hello", "world", "hello", "world", "hello", "world" };
        transcribe_run_params rp{};
        transcribe_run_params_init(&rp);
        rp.language     = "en";
        rp.timestamps   = TRANSCRIBE_TIMESTAMPS_NONE;
        rp.vocabulary   = terms;
        rp.n_vocabulary = 6;
        g_logs          = LogCapture{};
        CHECK(status_run_ok(transcribe_run(s, pcm.data(), static_cast<int>(pcm.size()), &rp)));
        CHECK(has_substr(g_logs.warnings, "dropped"));
    }

    transcribe_session_free(s);
    transcribe_model_free(m);

    if (g_failures != 0) {
        std::fprintf(stderr, "cohere_v2_vocabulary_unit: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("cohere_v2_vocabulary_unit: OK\n");
    return 0;
}
