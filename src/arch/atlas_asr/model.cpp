// arch/atlas_asr/model.cpp - Atlas model loading and offline CTC -> AED driver.
#include "atlas_asr.h"

#include "beam.h"
#include "decoder.h"
#include "encoder.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-flash-policy.h"
#include "transcribe-load-common.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe/atlas_asr_run.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>

namespace transcribe::atlas_asr {

extern const Arch arch;
static_assert(std::is_base_of_v<transcribe_model, AtlasAsrModel>);
static_assert(std::is_base_of_v<transcribe_session, AtlasAsrSession>);

AtlasAsrSession::~AtlasAsrSession() {
    kv_cache.free();
}

AtlasAsrModel::~AtlasAsrModel() {
    if (ctx_meta != nullptr) ggml_free(ctx_meta);
    weight_storage.reset();
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) safe_backend_free(*it);
    plan.scheduler_list.clear();
    plan.primary = nullptr;
    plan.primary_kind = BackendKind::Unknown;
}

namespace {

transcribe_status load_header(Loader & loader, const transcribe_model_load_params *, transcribe_model ** out) {
    auto m = std::make_unique<AtlasAsrModel>();
    m->arch = &arch;
    m->variant = loader.variant().empty() ? "en-zh" : loader.variant();
    apply_family_invariants(*m);
    if (auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) return st;
    if (auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) return st;
    m->set_language_aliases({ "auto" });
    if (auto st = m->tok.load(loader.gguf()); st != TRANSCRIBE_OK) return st;
    if (auto st = read_atlas_asr_hparams(loader.gguf(), m->hparams); st != TRANSCRIBE_OK) return st;
    if (m->tok.n_tokens() != m->hparams.vocab_size) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "atlas_asr: tokenizer/model vocab mismatch");
        return TRANSCRIBE_ERR_GGUF;
    }
    *out = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, transcribe_model * model) {
    auto * m = static_cast<AtlasAsrModel *>(model);
    MelConfig cfg{};
    cfg.sample_rate = m->hparams.fe_sample_rate;
    cfg.num_mels = m->hparams.fe_num_mels;
    cfg.n_fft = m->hparams.fe_n_fft;
    cfg.win_length = m->hparams.fe_win_length;
    cfg.hop_length = m->hparams.fe_hop_length;
    cfg.pre_emphasis = 0.0f;
    cfg.f_min = 0.0f;
    cfg.f_max = 8000.0f;
    cfg.pad_mode = m->hparams.fe_pad_mode;
    cfg.window_type = m->hparams.fe_window;
    cfg.normalize = m->hparams.fe_normalize;
    cfg.log_clamp_min = m->hparams.fe_log_clamp_min;
    using R = load_common::ReadF32Result;
    const size_t fb_n = static_cast<size_t>(cfg.num_mels) * (cfg.n_fft / 2 + 1);
    if (auto r = load_common::read_f32_tensor_checked(loader.gguf(), loader.path(), "frontend.mel_filterbank",
            fb_n, "atlas_asr", cfg.filterbank); r != R::Ok) return TRANSCRIBE_ERR_GGUF;
    if (auto r = load_common::read_f32_tensor_checked(loader.gguf(), loader.path(), "frontend.window",
            cfg.win_length, "atlas_asr", cfg.window); r != R::Ok) return TRANSCRIBE_ERR_GGUF;
    m->mel.emplace(cfg);

    gguf_init_params ip{};
    ip.no_alloc = true;
    ip.ctx = &m->ctx_meta;
    gguf_context * data = gguf_init_from_file(loader.path().c_str(), ip);
    if (data == nullptr) return TRANSCRIBE_ERR_GGUF;
    if (auto st = build_atlas_asr_weights(m->ctx_meta, m->hparams, m->weights); st != TRANSCRIBE_OK) {
        gguf_free(data);
        return st;
    }
    const auto req = params != nullptr ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    if (auto st = load_common::init_backends(req, params != nullptr ? params->device : nullptr,
            "atlas_asr", m->plan); st != TRANSCRIBE_OK) {
        gguf_free(data);
        return st;
    }
    m->backend = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;
    const auto st = load_common::load_weights(loader.path(), data, m->ctx_meta, m->plan,
                                              params, "atlas_asr", m->weight_storage);
    gguf_free(data);
    return st;
}

transcribe_status init_context(transcribe_model * model, const transcribe_session_params * params,
                               transcribe_session ** out) {
    if (model->arch != &arch) return TRANSCRIBE_ERR_INVALID_ARG;
    auto cc = std::make_unique<AtlasAsrSession>();
    auto * cm = static_cast<AtlasAsrModel *>(model);
    cc->model = model;
    cc->n_threads = params->n_threads;
    cc->kv_type = params->kv_type;
    flash::apply_env_overrides(cc->encoder_use_flash, cc->decoder_use_flash);
    // Keep decoder state F32: the GGUF is already quantized and F16 KV
    // would add a second, avoidable source of transcript divergence.
    const ggml_type kt = GGML_TYPE_F32;
    if (!causal_lm::kv_init(cc->kv_cache, cm->plan.primary, cm->hparams.max_tokens + 2,
                            cm->hparams.n_heads, cm->hparams.head_dim, cm->hparams.dec_n_layers, kt)) {
        return TRANSCRIBE_ERR_OOM;
    }
    *out = cc.release();
    return TRANSCRIBE_OK;
}

bool reset_compute(AtlasAsrSession * cc) {
    if (cc->compute_ctx != nullptr) ggml_free(cc->compute_ctx);
    ggml_init_params ip{};
    ip.mem_size = 32 * 1024 * 1024;
    ip.no_alloc = true;
    cc->compute_ctx = ggml_init(ip);
    return cc->compute_ctx != nullptr;
}

transcribe_status ensure_sched(AtlasAsrSession * cc, AtlasAsrModel * cm) {
    if (cc->sched == nullptr) {
        cc->sched = ggml_backend_sched_new(cm->plan.scheduler_list.data(), nullptr,
                                           cm->plan.scheduler_list.size(), 8192, false, true);
        if (cc->sched == nullptr) return TRANSCRIBE_ERR_BACKEND;
    }
    transcribe::configure_sched_n_threads(cc->sched, cc->n_threads);
    return TRANSCRIBE_OK;
}

int argmax_masked(const float * logits, int vocab, int blank, int pad) {
    int best = -1;
    float score = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) {
        const float v = (i == blank || i == pad) ? -1.0e9f : logits[i];
        if (v > score) {
            score = v;
            best = i;
        }
    }
    return best;
}

int resolve_language(const AtlasAsrHParams & hp, const char * lang) {
    if (lang == nullptr || lang[0] == '\0') return hp.lang_en_id;
    if (std::strcmp(lang, "zh") == 0 || std::strcmp(lang, "cmn") == 0) return hp.lang_zh_id;
    if (std::strcmp(lang, "en") == 0) return hp.lang_en_id;
    return hp.lang_auto_id;
}

uint32_t decode_cp(const std::string & s, size_t at, size_t & len) {
    const auto c0 = static_cast<unsigned char>(s[at]);
    len = 1;
    if (c0 < 0x80) return c0;
    if ((c0 & 0xe0) == 0xc0 && at + 1 < s.size()) {
        len = 2;
        return ((c0 & 0x1f) << 6) | (static_cast<unsigned char>(s[at + 1]) & 0x3f);
    }
    if ((c0 & 0xf0) == 0xe0 && at + 2 < s.size()) {
        len = 3;
        return ((c0 & 0x0f) << 12) | ((static_cast<unsigned char>(s[at + 1]) & 0x3f) << 6) |
               (static_cast<unsigned char>(s[at + 2]) & 0x3f);
    }
    if ((c0 & 0xf8) == 0xf0 && at + 3 < s.size()) {
        len = 4;
        return ((c0 & 7) << 18) | ((static_cast<unsigned char>(s[at + 1]) & 0x3f) << 12) |
               ((static_cast<unsigned char>(s[at + 2]) & 0x3f) << 6) |
               (static_cast<unsigned char>(s[at + 3]) & 0x3f);
    }
    return c0;
}

bool cjk(uint32_t cp) {
    return (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf);
}

std::string clean_text(const std::string & text) {
    std::string out;
    size_t i = 0;
    uint32_t prev_cp = 0;
    while (i < text.size()) {
        size_t len = 1;
        const uint32_t cp = decode_cp(text, i, len);
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
            size_t j = i + len;
            while (j < text.size()) {
                size_t l2 = 1;
                const uint32_t c2 = decode_cp(text, j, l2);
                if (!(c2 == ' ' || c2 == '\t' || c2 == '\n' || c2 == '\r')) break;
                j += l2;
            }
            if (j < text.size()) {
                size_t l2 = 1;
                const uint32_t next_cp = decode_cp(text, j, l2);
                if (!out.empty() && !(cjk(prev_cp) && cjk(next_cp))) out.push_back(' ');
            }
            i = j;
            continue;
        }
        out.append(text, i, len);
        prev_cp = cp;
        i += len;
    }
    return out;
}

void populate_result(AtlasAsrSession * cc, AtlasAsrModel * cm, int n_samples, bool keep_special) {
    std::vector<int> clean;
    cc->tokens.reserve(cc->token_ids.size());
    for (int id : cc->token_ids) {
        transcribe_session::TokenEntry te;
        te.id = id;
        te.text = cm->tok.decode(&id, 1);
        cc->tokens.push_back(std::move(te));
        if (keep_special || id >= 7) clean.push_back(id);
    }
    cc->raw_text = clean_text(cc->token_ids.empty() ? std::string() :
            cm->tok.decode(cc->token_ids.data(), cc->token_ids.size()));
    cc->full_text = clean_text(clean.empty() ? std::string() : cm->tok.decode(clean.data(), clean.size()));
    transcribe_session::SegmentEntry seg;
    seg.t0_ms = 0;
    seg.t1_ms = static_cast<int64_t>(n_samples) * 1000 / cm->hparams.fe_sample_rate;
    seg.first_token = 0;
    seg.n_tokens = cc->tokens.size();
    seg.text = cc->full_text;
    cc->segments.push_back(std::move(seg));
    cc->result_kind = TRANSCRIBE_TIMESTAMPS_NONE;
    cc->has_result = true;
}

bool accepts_ext_kind(const transcribe_model * model, transcribe_ext_slot slot, uint32_t kind) {
    return model != nullptr && slot == TRANSCRIBE_EXT_SLOT_RUN && kind == TRANSCRIBE_EXT_KIND_ATLAS_ASR_RUN;
}

transcribe_status run_validate(const transcribe_session * session, const transcribe_run_params * params) {
    if (params == nullptr || params->family == nullptr) return TRANSCRIBE_OK;
    if (auto st = transcribe_ext_check(params->family, TRANSCRIBE_EXT_KIND_ATLAS_ASR_RUN,
                                       sizeof(transcribe_atlas_asr_run_ext)); st != TRANSCRIBE_OK) return st;
    const auto * ext = reinterpret_cast<const transcribe_atlas_asr_run_ext *>(params->family);
    const auto * cm = static_cast<const AtlasAsrModel *>(session->model);
    if (ext->decode_mode != TRANSCRIBE_ATLAS_ASR_DECODE_AED_GREEDY &&
        ext->decode_mode != TRANSCRIBE_ATLAS_ASR_DECODE_CTC_GREEDY) return TRANSCRIBE_ERR_INVALID_ARG;
    if (ext->max_tokens < 0 || ext->max_tokens > cm->hparams.max_tokens) return TRANSCRIBE_ERR_INVALID_ARG;
    if (ext->beam_size < 0 || ext->beam_size > 16) return TRANSCRIBE_ERR_INVALID_ARG;
    if (!std::isfinite(ext->ctc_weight) || ext->ctc_weight < 0.0f || ext->ctc_weight > 1.0f)
        return TRANSCRIBE_ERR_INVALID_ARG;
    return TRANSCRIBE_OK;
}

struct RunConfig {
    transcribe_atlas_asr_decode_mode decode_mode = TRANSCRIBE_ATLAS_ASR_DECODE_AED_GREEDY;
    int max_tokens = 0;
    int beam_size = 4;
    float ctc_weight = 0.25f;
};

transcribe_status run_chunk(AtlasAsrSession * cc, AtlasAsrModel * cm, const float * pcm, int n_samples,
                            const transcribe_run_params * params, const RunConfig & config) {
    if (pcm == nullptr || n_samples <= 0) return TRANSCRIBE_ERR_INVALID_ARG;
    if (cc->poll_abort()) return TRANSCRIBE_ERR_ABORTED;
    cc->clear_result();
    cc->t_mel_us = cc->t_encode_us = cc->t_decode_us = 0;

    const int64_t mel_start = ggml_time_us();
    int n_mels = 0;
    int t10 = 0;
    if (auto st = cm->mel->compute(pcm, n_samples, cc->mel_buf,
                                   n_mels, t10, cc->n_threads); st != TRANSCRIBE_OK) return st;
    cc->t_mel_us = ggml_time_us() - mel_start;
    if (n_mels != cm->hparams.fe_num_mels || t10 <= 0) return TRANSCRIBE_ERR_INVALID_ARG;
    if (!reset_compute(cc)) return TRANSCRIBE_ERR_OOM;
    if (auto st = ensure_sched(cc, cm); st != TRANSCRIBE_OK) return st;
    EncoderBuild eb = build_encoder_graph(cc->compute_ctx, cm->weights, cm->hparams, t10, cc->encoder_use_flash);
    if (eb.graph == nullptr) return TRANSCRIBE_ERR_GGUF;
    ggml_backend_sched_reset(cc->sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(cc->sched, eb.graph, "atlas_asr")) return TRANSCRIBE_ERR_OOM;
    ggml_backend_tensor_set(eb.mel_in, cc->mel_buf.data(), 0, cc->mel_buf.size() * sizeof(float));
    std::vector<int32_t> positions(eb.t40);
    for (int i = 0; i < eb.t40; ++i) positions[i] = i;
    ggml_backend_tensor_set(eb.positions_in, positions.data(), 0, positions.size() * sizeof(int32_t));
    const int64_t enc_start = ggml_time_us();
    if (auto gs = ggml_backend_sched_graph_compute(cc->sched, eb.graph); gs != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "atlas_asr: encoder compute failed (%d)", static_cast<int>(gs));
        return TRANSCRIBE_ERR_BACKEND;
    }
    cc->t_encode_us = ggml_time_us() - enc_start;
    debug::dump_tensor("frontend.mel_cmvn", eb.mel_in, "frontend");
    debug::dump_tensor("enc.sub.conv1.out", eb.sub_conv1_out, "subsampling.conv1");
    debug::dump_tensor("enc.sub.dw2.out", eb.sub_dw2_out, "subsampling.dw2");
    debug::dump_tensor("enc.sub.pw2.out", eb.sub_pw2_out, "subsampling.pw2");
    debug::dump_tensor("enc.subsampling.out", eb.subsampling_out, "subsampling");
    debug::dump_tensor("enc.final.out", eb.enc_out, "encoder");
    debug::dump_tensor("ctc.logits.raw", eb.ctc_logits, "ctc");

    const int d = cm->hparams.d_model;
    const int vocab = cm->hparams.vocab_size;
    const int t40 = eb.t40;
    cc->enc_buf.resize(static_cast<size_t>(d) * t40);
    cc->ctc_logits_buf.resize(static_cast<size_t>(vocab) * t40);
    ggml_backend_tensor_get(eb.enc_out, cc->enc_buf.data(), 0, cc->enc_buf.size() * sizeof(float));
    ggml_backend_tensor_get(eb.ctc_logits, cc->ctc_logits_buf.data(), 0, cc->ctc_logits_buf.size() * sizeof(float));

    const int64_t dec_start = ggml_time_us();
    cc->ctc_ids.clear();
    int prev = cm->hparams.blank_id;
    for (int t = 0; t < t40; ++t) {
        const float * row = cc->ctc_logits_buf.data() + static_cast<size_t>(t) * vocab;
        int best = 0;
        for (int v = 1; v < vocab; ++v) if (row[v] > row[best]) best = v;
        if (best != prev && best >= 7) cc->ctc_ids.push_back(best);
        prev = best;
    }

    if (config.decode_mode == TRANSCRIBE_ATLAS_ASR_DECODE_CTC_GREEDY) {
        cc->token_ids = cc->ctc_ids;
        cc->t_decode_us = ggml_time_us() - dec_start;
        populate_result(cc, cm, n_samples, params != nullptr && params->keep_special_tags);
        return TRANSCRIBE_OK;
    }

    if (config.beam_size > 1) {
        if (auto st = decode_aed_beam(cc, cm, t40, resolve_language(cm->hparams,
                params != nullptr ? params->language : nullptr), config.max_tokens, config.beam_size, config.ctc_weight);
            st != TRANSCRIBE_OK) return st;
        cc->t_decode_us = ggml_time_us() - dec_start;
        populate_result(cc, cm, n_samples, params != nullptr && params->keep_special_tags);
        return TRANSCRIBE_OK;
    }

    // AED prefill [BOS, language] and per-layer cross-KV cache.
    if (!reset_compute(cc)) return TRANSCRIBE_ERR_OOM;
    const int max_n_kv = cm->hparams.max_tokens + 2;
    DecoderPrefillBuild pb = build_decoder_prefill(cc->compute_ctx, cm->weights, cm->hparams,
                                                   cc->kv_cache, t40, max_n_kv, cc->decoder_use_flash);
    if (pb.graph == nullptr) return TRANSCRIBE_ERR_GGUF;
    ggml_backend_sched_reset(cc->sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(cc->sched, pb.graph, "atlas_asr")) return TRANSCRIBE_ERR_OOM;
    const int lang = resolve_language(cm->hparams, params != nullptr ? params->language : nullptr);
    const int32_t ids[2] = { cm->hparams.bos_id, lang };
    const int32_t pos2[2] = { 0, 1 };
    const int64_t kv2[2] = { 0, 1 };
    ggml_backend_tensor_set(pb.input_ids_in, ids, 0, sizeof(ids));
    ggml_backend_tensor_set(pb.positions_in, pos2, 0, sizeof(pos2));
    ggml_backend_tensor_set(pb.kv_idx_in, kv2, 0, sizeof(kv2));
    const ggml_fp16_t mask2[4] = { ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(-INFINITY),
                                   ggml_fp32_to_fp16(0.0f), ggml_fp32_to_fp16(0.0f) };
    ggml_backend_tensor_set(pb.mask_in, mask2, 0, sizeof(mask2));
    ggml_backend_tensor_set(pb.enc_in, cc->enc_buf.data(), 0, cc->enc_buf.size() * sizeof(float));
    if (auto gs = ggml_backend_sched_graph_compute(cc->sched, pb.graph); gs != GGML_STATUS_SUCCESS)
        return TRANSCRIBE_ERR_BACKEND;
    cc->kv_cache.n = cc->kv_cache.head = 2;
    cc->logits_buf.resize(vocab);
    ggml_backend_tensor_get(pb.out, cc->logits_buf.data(), 0, vocab * sizeof(float));
    const size_t cross_layer = static_cast<size_t>(d) * t40;
    cc->cross_k_buf.resize(cross_layer * cm->hparams.dec_n_layers);
    cc->cross_v_buf.resize(cross_layer * cm->hparams.dec_n_layers);
    for (int i = 0; i < cm->hparams.dec_n_layers; ++i) {
        ggml_backend_tensor_get(pb.cross_k[i], cc->cross_k_buf.data() + i * cross_layer, 0,
                                cross_layer * sizeof(float));
        ggml_backend_tensor_get(pb.cross_v[i], cc->cross_v_buf.data() + i * cross_layer, 0,
                                cross_layer * sizeof(float));
    }

    cc->token_ids.clear();
    int next = argmax_masked(cc->logits_buf.data(), vocab, cm->hparams.blank_id, cm->hparams.pad_id);
    bool done = next == cm->hparams.eos_id;
    if (!done) cc->token_ids.push_back(next);
    const int cap = std::min(config.max_tokens, std::max(12, static_cast<int>(1.40 * cc->ctc_ids.size() + 12)));

    if (!reset_compute(cc)) return TRANSCRIBE_ERR_OOM;
    DecoderStepBuild sb = build_decoder_step(cc->compute_ctx, cm->weights, cm->hparams,
                                             cc->kv_cache, t40, max_n_kv, cc->decoder_use_flash);
    if (sb.graph == nullptr) return TRANSCRIBE_ERR_GGUF;
    ggml_backend_sched_reset(cc->sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(cc->sched, sb.graph, "atlas_asr")) return TRANSCRIBE_ERR_OOM;
    for (int i = 0; i < cm->hparams.dec_n_layers; ++i) {
        ggml_backend_tensor_set(sb.cross_k[i], cc->cross_k_buf.data() + i * cross_layer, 0,
                                cross_layer * sizeof(float));
        ggml_backend_tensor_set(sb.cross_v[i], cc->cross_v_buf.data() + i * cross_layer, 0,
                                cross_layer * sizeof(float));
    }
    std::vector<ggml_fp16_t> step_mask(max_n_kv);
    for (int iteration = 0; iteration < cap - 1 && !done; ++iteration) {
        if (cc->poll_abort()) return TRANSCRIBE_ERR_ABORTED;
        const int pos = iteration + 2;
        ggml_backend_tensor_set(sb.input_id_in, &next, 0, sizeof(next));
        ggml_backend_tensor_set(sb.position_in, &pos, 0, sizeof(pos));
        const int64_t kvpos = pos;
        ggml_backend_tensor_set(sb.kv_idx_in, &kvpos, 0, sizeof(kvpos));
        for (int i = 0; i < max_n_kv; ++i) step_mask[i] = ggml_fp32_to_fp16(i <= pos ? 0.0f : -INFINITY);
        ggml_backend_tensor_set(sb.mask_in, step_mask.data(), 0, step_mask.size() * sizeof(step_mask[0]));
        if (auto gs = ggml_backend_sched_graph_compute(cc->sched, sb.graph); gs != GGML_STATUS_SUCCESS)
            return TRANSCRIBE_ERR_BACKEND;
        ggml_backend_tensor_get(sb.out, cc->logits_buf.data(), 0, vocab * sizeof(float));
        next = argmax_masked(cc->logits_buf.data(), vocab, cm->hparams.blank_id, cm->hparams.pad_id);
        if (next == cm->hparams.eos_id || static_cast<int>(cc->token_ids.size()) >= cap) {
            done = true;
            continue;
        }
        cc->token_ids.push_back(next);
        const int n = cc->token_ids.size();
        for (int ng = 1; ng <= 6 && !done; ++ng) {
            if (n < 3 * ng) continue;
            bool repeat = true;
            for (int j = 0; j < ng; ++j) {
                if (cc->token_ids[n - 1 - j] != cc->token_ids[n - 1 - ng - j] ||
                    cc->token_ids[n - 1 - j] != cc->token_ids[n - 1 - 2 * ng - j]) {
                    repeat = false;
                    break;
                }
            }
            if (repeat) {
                cc->token_ids.resize(n - 2 * ng);
                done = true;
            }
        }
        cc->kv_cache.n = cc->kv_cache.head = pos + 1;
    }
    cc->t_decode_us = ggml_time_us() - dec_start;
    populate_result(cc, cm, n_samples, params != nullptr && params->keep_special_tags);
    return TRANSCRIBE_OK;
}

transcribe_status run(transcribe_session * session, const float * pcm, int n_samples,
                      const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples <= 0) return TRANSCRIBE_ERR_INVALID_ARG;
    auto * cc = static_cast<AtlasAsrSession *>(session);
    auto * cm = static_cast<AtlasAsrModel *>(cc->model);
    if (cc->poll_abort()) return TRANSCRIBE_ERR_ABORTED;
    debug::init();

    RunConfig config;
    config.max_tokens = cm->hparams.max_tokens;
    if (params != nullptr && params->family != nullptr) {
        const auto * ext = reinterpret_cast<const transcribe_atlas_asr_run_ext *>(params->family);
        config.decode_mode = ext->decode_mode;
        if (ext->max_tokens > 0) config.max_tokens = ext->max_tokens;
        if (ext->beam_size > 0) config.beam_size = ext->beam_size;
        config.ctc_weight = ext->ctc_weight;
    }

    // Normalize once for the whole utterance, then split the normalized
    // samples exactly like atlas_asr._split_long_audio_16k.
    cc->pcm_buf.assign(pcm, pcm + n_samples);
    double sumsq = 0.0;
    float peak = 0.0f;
    for (float v : cc->pcm_buf) {
        sumsq += static_cast<double>(v) * v;
        peak = std::max(peak, std::fabs(v));
    }
    const double rms = std::sqrt(sumsq / n_samples + 1.0e-12);
    if (rms >= 1.0e-6) {
        const float gain = std::min(0.10f / static_cast<float>(rms), 0.95f / std::max(peak, 1.0e-6f));
        for (float & v : cc->pcm_buf) v *= gain;
    }

    const int sr = cm->hparams.fe_sample_rate;
    const int max_n = 28 * sr;
    if (n_samples <= max_n) return run_chunk(cc, cm, cc->pcm_buf.data(), n_samples, params, config);

    std::vector<std::pair<int, int>> chunks;
    const int step_hi = 24 * sr;
    const int step_lo = 16 * sr;
    for (int pos = 0; pos < n_samples;) {
        if (n_samples - pos <= max_n) {
            chunks.push_back({ pos, n_samples - pos });
            break;
        }
        const int begin = pos + step_lo;
        const int end = pos + step_hi;
        const int n_frames = (end - begin) / 1280;
        int quiet = 0;
        double best = std::numeric_limits<double>::infinity();
        for (int f = 0; f < n_frames; ++f) {
            double ss = 0.0;
            const float * frame = cc->pcm_buf.data() + begin + f * 1280;
            for (int j = 0; j < 1280; ++j) ss += static_cast<double>(frame[j]) * frame[j];
            const double value = ss / 1280;
            if (value < best) {
                best = value;
                quiet = f;
            }
        }
        const int cut = begin + quiet * 1280 + 640;
        chunks.push_back({ pos, cut - pos });
        pos = cut;
    }

    std::vector<transcribe_session::ResultSet> results;
    results.reserve(chunks.size());
    for (const auto & chunk : chunks) {
        if (auto st = run_chunk(cc, cm, cc->pcm_buf.data() + chunk.first, chunk.second, params, config);
            st != TRANSCRIBE_OK) return st;
        results.push_back(cc->capture_result());
    }

    cc->clear_result();
    cc->token_ids.clear();
    std::vector<std::string> text_parts;
    std::vector<std::string> raw_parts;
    for (int i = 0; i < static_cast<int>(results.size()); ++i) {
        const auto & rs = results[i];
        cc->t_mel_us += rs.t_mel_us;
        cc->t_encode_us += rs.t_encode_us;
        cc->t_decode_us += rs.t_decode_us;
        const int64_t offset_ms = static_cast<int64_t>(chunks[i].first) * 1000 / sr;
        const int first_token = cc->tokens.size();
        for (auto seg : rs.segments) {
            seg.t0_ms += offset_ms;
            seg.t1_ms += offset_ms;
            seg.first_token = first_token;
            cc->segments.push_back(std::move(seg));
        }
        for (auto token : rs.tokens) {
            token.seg_index = i;
            cc->tokens.push_back(std::move(token));
        }
        if (!rs.full_text.empty()) text_parts.push_back(rs.full_text);
        if (!rs.raw_text.empty()) raw_parts.push_back(rs.raw_text);
    }
    auto join = [](const std::vector<std::string> & parts) {
        std::string out;
        for (const auto & part : parts) {
            if (!out.empty()) out.push_back(' ');
            out += part;
        }
        return out;
    };
    cc->full_text = join(text_parts);
    cc->raw_text = join(raw_parts);
    cc->result_kind = TRANSCRIBE_TIMESTAMPS_NONE;
    cc->has_result = true;
    return TRANSCRIBE_OK;
}

}  // namespace

extern "C" void transcribe_atlas_asr_run_ext_init(struct transcribe_atlas_asr_run_ext * ext) {
    if (ext == nullptr) return;
    ext->ext.size = sizeof(*ext);
    ext->ext.kind = TRANSCRIBE_EXT_KIND_ATLAS_ASR_RUN;
    ext->decode_mode = TRANSCRIBE_ATLAS_ASR_DECODE_AED_GREEDY;
    ext->max_tokens = 0;
    ext->beam_size = 4;
    ext->ctc_weight = 0.25f;
}

extern const Arch arch = {
    /* .name            = */ "atlas_asr",
    /* .load_header     = */ load_header,
    /* .load_weights    = */ load_weights,
    /* .init_context    = */ init_context,
    /* .run             = */ run,
    /* .run_batch       = */ nullptr,
    /* .stream_validate = */ nullptr,
    /* .stream_begin    = */ nullptr,
    /* .stream_feed     = */ nullptr,
    /* .stream_finalize = */ nullptr,
    /* .stream_reset    = */ nullptr,
    /* .accepts_ext_kind = */ accepts_ext_kind,
    /* .run_validate    = */ run_validate,
};

}  // namespace transcribe::atlas_as
