// arch/atlas_asr/beam.cpp - KV-cached beam search and exact CTC rescoring.
#include "beam.h"

#include "decoder.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-log.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace transcribe::atlas_asr {
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

bool reset_compute(AtlasAsrSession * cc) {
    if (cc->compute_ctx != nullptr) ggml_free(cc->compute_ctx);
    ggml_init_params ip{};
    ip.mem_size = 32 * 1024 * 1024;
    ip.no_alloc = true;
    cc->compute_ctx = ggml_init(ip);
    return cc->compute_ctx != nullptr;
}

void log_softmax(float * x, int n) {
    float max_v = kNegInf;
    for (int i = 0; i < n; ++i) max_v = std::max(max_v, x[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += std::exp(static_cast<double>(x[i] - max_v));
    const float log_z = max_v + std::log(sum);
    for (int i = 0; i < n; ++i) x[i] -= log_z;
}

float log_add(float a, float b) {
    if (a == kNegInf) return b;
    if (b == kNegInf) return a;
    const float hi = std::max(a, b);
    return hi + std::log(std::exp(a - hi) + std::exp(b - hi));
}

float log_add3(float a, float b, float c) {
    return log_add(log_add(a, b), c);
}

struct Candidate {
    float score = kNegInf;
    int parent = -1;
    int token = -1;
};

void best_candidates(const float * row, int vocab, int parent, int n, std::vector<Candidate> & out) {
    std::vector<int> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    const int take = std::min(n, vocab);
    std::partial_sort(ids.begin(), ids.begin() + take, ids.end(), [&](int a, int b) {
        if (row[a] != row[b]) return row[a] > row[b];
        return a < b;
    });
    for (int i = 0; i < take; ++i) out.push_back({ row[ids[i]], parent, ids[i] });
}

void select_candidates(std::vector<Candidate> & candidates, int n) {
    const int take = std::min<int>(n, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + take, candidates.end(),
                      [](const Candidate & a, const Candidate & b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.parent != b.parent) return a.parent < b.parent;
        return a.token < b.token;
    });
    candidates.resize(take);
}

struct BeamWorker {
    causal_lm::KvCache kv;
    ggml_context * ctx = nullptr;
    ggml_backend_sched_t sched = nullptr;
    DecoderStepBuild step;
    std::vector<ggml_fp16_t> mask;

    ~BeamWorker() {
        if (sched != nullptr) safe_sched_free(sched);
        if (ctx != nullptr) ggml_free(ctx);
        kv.free();
    }
};

bool copy_prefix(AtlasAsrSession * cc, AtlasAsrModel * cm, BeamWorker & dst) {
    const int d = cm->hparams.d_model;
    const int n_ctx = cc->kv_cache.n_ctx;
    std::vector<float> buf(static_cast<size_t>(2) * d);
    for (int k = 0; k < 2; ++k) {
        ggml_tensor * src = k == 0 ? cc->kv_cache.self_k : cc->kv_cache.self_v;
        ggml_tensor * out = k == 0 ? dst.kv.self_k : dst.kv.self_v;
        for (int layer = 0; layer < cm->hparams.dec_n_layers; ++layer) {
            const size_t off = static_cast<size_t>(layer) * n_ctx * d * sizeof(float);
            ggml_backend_tensor_get(src, buf.data(), off, buf.size() * sizeof(float));
            ggml_backend_tensor_set(out, buf.data(), off, buf.size() * sizeof(float));
        }
    }
    dst.kv.n = dst.kv.head = 2;
    return true;
}

bool init_worker(AtlasAsrSession * cc, AtlasAsrModel * cm, std::unique_ptr<BeamWorker> & out) {
    out = std::make_unique<BeamWorker>();
    BeamWorker & w = *out;
    const auto & hp = cm->hparams;
    if (!causal_lm::kv_init(w.kv, cm->plan.primary, cc->kv_cache.n_ctx, hp.n_heads,
                            hp.head_dim, hp.dec_n_layers, GGML_TYPE_F32)) return false;
    if (!copy_prefix(cc, cm, w)) return false;
    ggml_init_params ip{};
    ip.mem_size = 32 * 1024 * 1024;
    ip.no_alloc = true;
    w.ctx = ggml_init(ip);
    if (w.ctx == nullptr) return false;
    w.step = build_decoder_step(w.ctx, cm->weights, hp, w.kv, cc->enc_buf.size() / hp.d_model,
                                cc->kv_cache.n_ctx, cc->decoder_use_flash);
    if (w.step.graph == nullptr) return false;
    w.sched = ggml_backend_sched_new(cm->plan.scheduler_list.data(), nullptr,
                                     cm->plan.scheduler_list.size(), 8192, false, true);
    if (w.sched == nullptr) return false;
    configure_sched_n_threads(w.sched, cc->n_threads);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(w.sched, w.step.graph, "atlas_asr")) return false;
    const size_t layer = static_cast<size_t>(hp.d_model) * w.step.cross_k[0]->ne[1];
    for (int i = 0; i < hp.dec_n_layers; ++i) {
        ggml_backend_tensor_set(w.step.cross_k[i], cc->cross_k_buf.data() + i * layer, 0, layer * sizeof(float));
        ggml_backend_tensor_set(w.step.cross_v[i], cc->cross_v_buf.data() + i * layer, 0, layer * sizeof(float));
    }
    w.mask.resize(cc->kv_cache.n_ctx);
    return true;
}

transcribe_status worker_step(AtlasAsrSession * cc, BeamWorker & w, int token, int pos, float * logits) {
    const int64_t kvpos = pos;
    ggml_backend_tensor_set(w.step.input_id_in, &token, 0, sizeof(token));
    ggml_backend_tensor_set(w.step.position_in, &pos, 0, sizeof(pos));
    ggml_backend_tensor_set(w.step.kv_idx_in, &kvpos, 0, sizeof(kvpos));
    for (int i = 0; i < cc->kv_cache.n_ctx; ++i) w.mask[i] = ggml_fp32_to_fp16(i <= pos ? 0.0f : -INFINITY);
    ggml_backend_tensor_set(w.step.mask_in, w.mask.data(), 0, w.mask.size() * sizeof(w.mask[0]));
    if (auto gs = ggml_backend_sched_graph_compute(w.sched, w.step.graph); gs != GGML_STATUS_SUCCESS)
        return TRANSCRIBE_ERR_BACKEND;
    ggml_backend_tensor_get(w.step.out, logits, 0, cc->logits_buf.size() * sizeof(float));
    w.kv.n = w.kv.head = pos + 1;
    return TRANSCRIBE_OK;
}

void read_cache(AtlasAsrModel * cm, const BeamWorker & src, int pos, std::vector<float> & out) {
    const int d = cm->hparams.d_model;
    const int n_ctx = src.kv.n_ctx;
    const size_t row = static_cast<size_t>(pos + 1) * d;
    out.resize(row * cm->hparams.dec_n_layers * 2);
    for (int k = 0; k < 2; ++k) {
        const ggml_tensor * in = k == 0 ? src.kv.self_k : src.kv.self_v;
        for (int layer = 0; layer < cm->hparams.dec_n_layers; ++layer) {
            const size_t src_off = static_cast<size_t>(layer) * n_ctx * d * sizeof(float);
            float * dst = out.data() + (static_cast<size_t>(layer) * 2 + k) * row;
            ggml_backend_tensor_get(in, dst, src_off, row * sizeof(float));
        }
    }
}

void restore_cache(AtlasAsrModel * cm, BeamWorker & dst, int pos, const std::vector<float> & in) {
    const int d = cm->hparams.d_model;
    const int n_ctx = dst.kv.n_ctx;
    const size_t row = static_cast<size_t>(pos + 1) * d;
    for (int k = 0; k < 2; ++k) {
        ggml_tensor * out = k == 0 ? dst.kv.self_k : dst.kv.self_v;
        for (int layer = 0; layer < cm->hparams.dec_n_layers; ++layer) {
            const size_t dst_off = static_cast<size_t>(layer) * n_ctx * d * sizeof(float);
            const float * src = in.data() + (static_cast<size_t>(layer) * 2 + k) * row;
            ggml_backend_tensor_set(out, src, dst_off, row * sizeof(float));
        }
    }
}

struct Beam {
    std::vector<int> ids;
    float score = 0.0f;
    float length = 1.0f;
    bool finished = false;
};

float ctc_score(AtlasAsrSession * cc, int t40, const std::vector<int> & target) {
    const auto & hp = static_cast<AtlasAsrModel *>(cc->model)->hparams;
    const int vocab = hp.vocab_size;
    std::vector<int> ext;
    ext.reserve(target.size() * 2 + 1);
    ext.push_back(hp.blank_id);
    for (int id : target) {
        ext.push_back(id);
        ext.push_back(hp.blank_id);
    }
    const int S = ext.size();
    std::vector<float> prev(S, kNegInf), curr(S, kNegInf);
    std::vector<float> row(cc->logits_buf.begin(), cc->logits_buf.begin() + vocab);
    for (int t = 0; t < t40; ++t) {
        const float * src = cc->ctc_logits_buf.data() + static_cast<size_t>(t) * vocab;
        std::copy(src, src + vocab, row.data());
        log_softmax(row.data(), vocab);
        if (t == 0) {
            prev[0] = row[hp.blank_id];
            if (S > 1) prev[1] = row[target[0]];
            continue;
        }
        for (int s = 0; s < S; ++s) {
            float v = s == 0 ? prev[s] : log_add(prev[s], prev[s - 1]);
            if (s >= 2 && ext[s] != hp.blank_id && ext[s] != ext[s - 2]) v = log_add3(prev[s], prev[s - 1], prev[s - 2]);
            curr[s] = v + row[ext[s]];
        }
        std::swap(prev, curr);
        std::fill(curr.begin(), curr.end(), kNegInf);
    }
    const float nll = -log_add(prev[S - 1], prev[S - 2]);
    // torch.nn.functional.ctc_loss(zero_infinity=True)
    const float finite_nll = std::isfinite(nll) ? nll : 0.0f;
    return -finite_nll / std::max<int>(target.size(), 1);
}

transcribe_status prefill(AtlasAsrSession * cc, AtlasAsrModel * cm, int t40, int lang_id) {
    const auto & hp = cm->hparams;
    if (!reset_compute(cc)) return TRANSCRIBE_ERR_OOM;
    DecoderPrefillBuild pb = build_decoder_prefill(cc->compute_ctx, cm->weights, hp, cc->kv_cache,
                                                   t40, cc->kv_cache.n_ctx, cc->decoder_use_flash);
    if (pb.graph == nullptr) return TRANSCRIBE_ERR_GGUF;
    ggml_backend_sched_reset(cc->sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(cc->sched, pb.graph, "atlas_asr")) return TRANSCRIBE_ERR_OOM;
    const int32_t ids[2] = { hp.bos_id, lang_id };
    const int32_t pos[2] = { 0, 1 };
    const int64_t kvpos[2] = { 0, 1 };
    ggml_backend_tensor_set(pb.input_ids_in, ids, 0, sizeof(ids));
    ggml_backend_tensor_set(pb.positions_in, pos, 0, sizeof(pos));
    ggml_backend_tensor_set(pb.kv_idx_in, kvpos, 0, sizeof(kvpos));
    const ggml_fp16_t mask[4] = { ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(-INFINITY),
                                  ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(0.0f) };
    ggml_backend_tensor_set(pb.mask_in, mask, 0, sizeof(mask));
    ggml_backend_tensor_set(pb.enc_in, cc->enc_buf.data(), 0, cc->enc_buf.size() * sizeof(float));
    if (auto gs = ggml_backend_sched_graph_compute(cc->sched, pb.graph); gs != GGML_STATUS_SUCCESS)
        return TRANSCRIBE_ERR_BACKEND;
    cc->kv_cache.n = cc->kv_cache.head = 2;
    cc->logits_buf.resize(hp.vocab_size);
    ggml_backend_tensor_get(pb.out, cc->logits_buf.data(), 0, cc->logits_buf.size() * sizeof(float));
    const size_t layer = static_cast<size_t>(hp.d_model) * t40;
    cc->cross_k_buf.resize(layer * hp.dec_n_layers);
    cc->cross_v_buf.resize(layer * hp.dec_n_layers);
    for (int i = 0; i < hp.dec_n_layers; ++i) {
        ggml_backend_tensor_get(pb.cross_k[i], cc->cross_k_buf.data() + i * layer, 0, layer * sizeof(float));
        ggml_backend_tensor_get(pb.cross_v[i], cc->cross_v_buf.data() + i * layer, 0, layer * sizeof(float));
    }
    return TRANSCRIBE_OK;
}

}  // namespace

transcribe_status decode_aed_beam(AtlasAsrSession * cc, AtlasAsrModel * cm, int t40, int lang_id,
                                  int max_tokens, int beam_size, float ctc_weight) {
    const auto & hp = cm->hparams;
    if (cc == nullptr || cm == nullptr || beam_size <= 1) return TRANSCRIBE_ERR_INVALID_ARG;
    if (auto st = prefill(cc, cm, t40, lang_id); st != TRANSCRIBE_OK) return st;
    const int cap = std::min(max_tokens, std::max(12, static_cast<int>(1.40 * cc->ctc_ids.size() + 12)));
    cc->logits_buf[hp.blank_id] = kNegInf;
    cc->logits_buf[hp.pad_id] = kNegInf;
    cc->logits_buf[hp.bos_id] = kNegInf;
    log_softmax(cc->logits_buf.data(), hp.vocab_size);
    std::vector<Candidate> initial;
    best_candidates(cc->logits_buf.data(), hp.vocab_size, -1, beam_size, initial);
    select_candidates(initial, beam_size);

    std::vector<Beam> beams;
    std::vector<std::unique_ptr<BeamWorker>> workers;
    beams.reserve(beam_size);
    workers.reserve(beam_size);
    for (const Candidate & c : initial) {
        beams.push_back({ { c.token }, c.score, 1.0f, c.token == hp.eos_id });
        if (!init_worker(cc, cm, workers.emplace_back())) return TRANSCRIBE_ERR_OOM;
    }

    for (int step_i = 1, pos = 2; step_i < cap; ++step_i, ++pos) {
        if (cc->poll_abort()) return TRANSCRIBE_ERR_ABORTED;
        bool all_finished = true;
        for (const Beam & b : beams) all_finished = all_finished && b.finished;
        if (all_finished) break;
        std::vector<Candidate> candidates;
        for (int bi = 0; bi < static_cast<int>(beams.size()); ++bi) {
            const Beam & b = beams[bi];
            if (b.finished) {
                candidates.push_back({ b.score, bi, hp.eos_id });
                continue;
            }
            int last = b.ids.back() == hp.eos_id ? hp.pad_id : b.ids.back();
            if (auto st = worker_step(cc, *workers[bi], last, pos, cc->logits_buf.data()); st != TRANSCRIBE_OK)
                return st;
            cc->logits_buf[hp.blank_id] = kNegInf;
            cc->logits_buf[hp.pad_id] = kNegInf;
            cc->logits_buf[hp.bos_id] = kNegInf;
            log_softmax(cc->logits_buf.data(), hp.vocab_size);
            for (int v = 0; v < hp.vocab_size; ++v) cc->logits_buf[v] += b.score;
            best_candidates(cc->logits_buf.data(), hp.vocab_size, bi, beam_size, candidates);
        }
        select_candidates(candidates, beam_size);
        std::vector<Beam> next;
        next.reserve(beams.size());
        for (const Candidate & c : candidates) {
            const Beam & parent = beams[c.parent];
            Beam b = parent;
            b.ids.push_back(c.token);
            b.score = c.score;
            b.finished = parent.finished || c.token == hp.eos_id;
            b.length = parent.length + (parent.finished ? 0.0f : 1.0f);
            next.push_back(std::move(b));
        }
        std::vector<std::vector<float>> parent_cache(candidates.size());
        for (int bi = 0; bi < static_cast<int>(candidates.size()); ++bi)
            read_cache(cm, *workers[candidates[bi].parent], pos, parent_cache[bi]);
        for (int bi = 0; bi < static_cast<int>(candidates.size()); ++bi)
            restore_cache(cm, *workers[bi], pos, parent_cache[bi]);
        beams = std::move(next);
    }

    float best_value = -1.0e18f;
    cc->token_ids.clear();
    for (const Beam & b : beams) {
        std::vector<int> clean;
        for (int id : b.ids) {
            if (id == hp.eos_id) break;
            if (id >= 7) clean.push_back(id);
        }
        for (int ng = 1; ng <= 6; ++ng) {
            const int n = clean.size();
            if (n < 3 * ng) continue;
            bool repeat = true;
            for (int j = 0; j < ng; ++j) {
                if (clean[n - 1 - j] != clean[n - 1 - ng - j] ||
                    clean[n - 1 - j] != clean[n - 1 - 2 * ng - j]) {
                    repeat = false;
                    break;
                }
            }
            if (repeat) {
                clean.resize(n - 2 * ng);
                break;
            }
        }
        float value = (1.0f - ctc_weight) * b.score / std::max<float>(clean.size() + 1, 1.0f);
        if (ctc_weight > 0.0f && !clean.empty() && static_cast<int>(clean.size()) < t40)
            value += ctc_weight * ctc_score(cc, t40, clean);
        if (value > best_value) {
            best_value = value;
            cc->token_ids = clean;
        }
    }
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::atlas_as
