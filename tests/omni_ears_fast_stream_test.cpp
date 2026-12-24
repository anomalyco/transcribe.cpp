// tests/omni_ears_fast_stream_test.cpp - Streaming vs offline parity, reset, silence, and vocab smoke test.
#include "transcribe.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool load_wav_16k_mono(const char * path, std::vector<float> & out) {
    FILE * f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 44) {
        std::fclose(f);
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    // Find "data" chunk
    size_t pos = 12;
    while (pos + 8 <= buf.size()) {
        const uint32_t csz = static_cast<uint32_t>(buf[pos + 4]) | (static_cast<uint32_t>(buf[pos + 5]) << 8) |
                             (static_cast<uint32_t>(buf[pos + 6]) << 16) | (static_cast<uint32_t>(buf[pos + 7]) << 24);
        if (std::memcmp(buf.data() + pos, "data", 4) == 0) {
            const size_t  n_samp = std::min<size_t>(csz / 2, (buf.size() - pos - 8) / 2);
            const int16_t * p    = reinterpret_cast<const int16_t *>(buf.data() + pos + 8);
            out.resize(n_samp);
            for (size_t i = 0; i < n_samp; ++i) out[i] = static_cast<float>(p[i]) / 32768.0f;
            return true;
        }
        pos += 8 + csz + (csz & 1);
    }
    return false;
}

std::vector<int32_t> collect_token_ids(transcribe_session * s) {
    const int            n = transcribe_n_tokens(s);
    std::vector<int32_t> ids(static_cast<size_t>(std::max(0, n)));
    for (int i = 0; i < n; ++i) {
        transcribe_token tk{};
        transcribe_token_init(&tk);
        if (transcribe_get_token(s, i, &tk) == TRANSCRIBE_OK) ids[static_cast<size_t>(i)] = tk.id;
    }
    return ids;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <audio.wav>\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * wav_path   = argv[2];

    std::vector<float> pcm;
    if (!load_wav_16k_mono(wav_path, pcm) || pcm.empty()) {
        std::fprintf(stderr, "failed to load wav %s\n", wav_path);
        return 2;
    }

    transcribe_model_load_params lp{};
    transcribe_model_load_params_init(&lp);
    lp.backend = TRANSCRIBE_BACKEND_CPU;

    transcribe_model * model = nullptr;
    if (transcribe_model_load_file(model_path, &lp, &model) != TRANSCRIBE_OK || model == nullptr) {
        std::fprintf(stderr, "failed to load model %s\n", model_path);
        return 1;
    }

    transcribe_session_params sp{};
    transcribe_session_params_init(&sp);
    sp.n_threads = 4;

    transcribe_session * sess = nullptr;
    if (transcribe_session_init(model, &sp, &sess) != TRANSCRIBE_OK || sess == nullptr) {
        std::fprintf(stderr, "failed to create session\n");
        transcribe_model_free(model);
        return 1;
    }

    // 1. Offline run (caller sets TRANSCRIBE_OMNI_EARS_FAST_STREAMING_OFFLINE=1 for chunk=1 parity check)
    transcribe_run_params rp{};
    transcribe_run_params_init(&rp);
    if (transcribe_run(sess, pcm.data(), static_cast<int>(pcm.size()), &rp) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "offline run failed\n");
        return 1;
    }
    const std::string          off_text = transcribe_full_text(sess) ? transcribe_full_text(sess) : "";
    const std::vector<int32_t> off_ids  = collect_token_ids(sess);

    // 2. Streaming runs across multiple chunk sizes: exact 80ms (1280), odd 333, and 240ms (3840)
    const int chunk_sizes[] = { 1280, 333, 3840 };
    for (int cs : chunk_sizes) {
        transcribe_stream_params stp{};
        transcribe_stream_params_init(&stp);
        if (transcribe_stream_begin(sess, &rp, &stp) != TRANSCRIBE_OK) {
            std::fprintf(stderr, "stream_begin failed (cs=%d)\n", cs);
            return 1;
        }
        transcribe_stream_update upd{};
        int                      pos = 0;
        const int                N   = static_cast<int>(pcm.size());
        while (pos < N) {
            const int n = std::min(cs, N - pos);
            transcribe_stream_update_init(&upd);
            if (transcribe_stream_feed(sess, pcm.data() + pos, n, &upd) != TRANSCRIBE_OK) {
                std::fprintf(stderr, "stream_feed failed (cs=%d pos=%d)\n", cs, pos);
                return 1;
            }
            pos += n;
        }
        transcribe_stream_update_init(&upd);
        if (transcribe_stream_finalize(sess, &upd) != TRANSCRIBE_OK) {
            std::fprintf(stderr, "stream_finalize failed (cs=%d)\n", cs);
            return 1;
        }
        const std::string          st_text = transcribe_full_text(sess) ? transcribe_full_text(sess) : "";
        const std::vector<int32_t> st_ids  = collect_token_ids(sess);
        if (st_ids != off_ids || st_text != off_text) {
            std::fprintf(stderr, "STREAM PARITY MISMATCH (cs=%d): off_n=%zu st_n=%zu\n  off='%s'\n  st ='%s'\n", cs,
                         off_ids.size(), st_ids.size(), off_text.c_str(), st_text.c_str());
            return 1;
        }
        transcribe_stream_reset(sess);
    }

    // 3. Pure silence check (1.6 s zeros)
    std::vector<float> sil(25600, 0.0f);
    if (transcribe_run(sess, sil.data(), static_cast<int>(sil.size()), &rp) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "silence run failed\n");
        return 1;
    }

    // 4. Custom vocabulary API smoke test
    const char * vocab[] = { "Americans", "Kubernetes", "PostgreSQL" };
    rp.vocabulary        = vocab;
    rp.n_vocabulary      = 3;
    if (transcribe_run(sess, pcm.data(), static_cast<int>(pcm.size()), &rp) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "vocab run failed\n");
        return 1;
    }

    std::printf("STREAM_PARITY_PASS tokens=%zu text=\"%s\"\n", off_ids.size(), off_text.c_str());
    transcribe_session_free(sess);
    transcribe_model_free(model);
    return 0;
}