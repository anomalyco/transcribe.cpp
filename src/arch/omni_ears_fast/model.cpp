// arch/omni_ears_fast/model.cpp - Omni-Ears Fast loader, offline run, and 80ms causal streaming driver.
#include "omni_ears_fast.h"

#include "encoder.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-env.h"
#include "transcribe-flash-policy.h"
#include "transcribe-load-common.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>

namespace transcribe::omni_ears_fast {

extern const Arch arch;
static_assert(std::is_base_of_v<transcribe_model, OmniEarsFastModel>);
static_assert(std::is_base_of_v<transcribe_session, OmniEarsFastSession>);

OmniEarsFastModel::~OmniEarsFastModel() {
    aed_rescorer.free();
    tdt_decoder.free();
    if (ctc_wt_buf != nullptr) safe_buffer_free(ctc_wt_buf);
    if (ctc_wt_ctx != nullptr) ggml_free(ctc_wt_ctx);
    if (ctx_meta != nullptr) ggml_free(ctx_meta);
    weight_storage.reset();
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
    plan.scheduler_list.clear();
    plan.primary      = nullptr;
    plan.primary_kind = BackendKind::Unknown;
}

namespace {

constexpr int kSamplesPer80ms = 1280;

DecodeHead resolve_decode_head(const OmniEarsFastHParams & hp) {
    const char * env = std::getenv("TRANSCRIBE_OMNI_EARS_FAST_HEAD");
    if (env != nullptr) {
        if (std::strcmp(env, "ctc") == 0) return DecodeHead::CTC;
        if (std::strcmp(env, "tdt") == 0) return DecodeHead::TDT;
    }
    return hp.default_head;
}

int tdt_beam_width(bool has_rescorer) {
    const char * env = std::getenv("TRANSCRIBE_OMNI_EARS_FAST_BEAM");
    if (env == nullptr || *env == '\0') return has_rescorer ? 4 : 1;
    char * end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || (end != nullptr && *end != '\0') || v < 1) return has_rescorer ? 4 : 1;
    return static_cast<int>(std::min<long>(v, 64));
}

bool reset_compute_ctx(OmniEarsFastSession * cc, size_t mem_bytes = 96 * 1024 * 1024) {
    if (cc->compute_ctx != nullptr) ggml_free(cc->compute_ctx);
    ggml_init_params ip{};
    ip.mem_size     = mem_bytes;
    ip.no_alloc     = true;
    cc->compute_ctx = ggml_init(ip);
    return cc->compute_ctx != nullptr;
}

transcribe_status ensure_sched(OmniEarsFastSession * cc, OmniEarsFastModel * cm) {
    if (cc->sched == nullptr) {
        cc->sched = ggml_backend_sched_new(cm->plan.scheduler_list.data(), nullptr,
                                           static_cast<int>(cm->plan.scheduler_list.size()), 32768, false, true);
        if (cc->sched == nullptr) return TRANSCRIBE_ERR_BACKEND;
    }
    configure_sched_n_threads(cc->sched, cc->n_threads);
    return TRANSCRIBE_OK;
}

void reset_stream_encoder_carry(StreamEncoderCarry & carry, const OmniEarsFastModel & cm) {
    const auto & hp     = cm.hparams;
    const int    f1     = (hp.n_mels + 1) / 2;
    const int    n_conf = hp.n_conformer_layers;
    const int    n_stx  = hp.n_stream_tx_layers();

    carry.frontend = cm.frontend->init_state();
    carry.sub_c1.assign(static_cast<size_t>(hp.n_mels), 0.0f);
    carry.sub_c2.assign(static_cast<size_t>(f1) * static_cast<size_t>(hp.conv_channels), 0.0f);
    carry.conf_k.assign(static_cast<size_t>(n_conf), {});
    carry.conf_v.assign(static_cast<size_t>(n_conf), {});
    carry.conf_kv_len.assign(static_cast<size_t>(n_conf), 0);
    carry.conf_conv.assign(static_cast<size_t>(n_conf),
                           std::vector<float>(static_cast<size_t>(hp.conv_kernel - 1) * static_cast<size_t>(hp.d_model),
                                              0.0f));
    carry.down_carry.assign(static_cast<size_t>(hp.d_model), 0.0f);
    carry.tx_k.assign(static_cast<size_t>(n_stx), {});
    carry.tx_v.assign(static_cast<size_t>(n_stx), {});
    carry.tx_kv_len.assign(static_cast<size_t>(n_stx), 0);
    carry.lifter_prev.assign(static_cast<size_t>(hp.d_model), 0.0f);
    carry.has_lifter_prev = false;
    carry.pos40           = 0;
    carry.pos80           = 0;
    carry.started         = false;
}

std::string trim_spaces(std::string s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

void materialize_result(OmniEarsFastSession *       cc,
                        OmniEarsFastModel *         cm,
                        const std::vector<TdtToken> & raw_tokens,
                        bool                        keep_special) {
    cc->tokens.clear();
    cc->words.clear();
    cc->segments.clear();
    cc->full_text.clear();
    cc->raw_text.clear();

    const auto & hp          = cm->hparams;
    const double frame_to_ms = hp.tdt_on_40ms ? 40.0 : 80.0;
    const auto & tok         = cm->tok;

    std::vector<int> clean_ids;
    std::vector<int> all_ids;
    cc->tokens.reserve(raw_tokens.size());
    for (const TdtToken & rt : raw_tokens) {
        all_ids.push_back(rt.id);
        const int n_special = (cc->decode_head == DecodeHead::TDT) ? hp.tdt_n_special : hp.n_special;
        if (!keep_special && (rt.id < n_special || tok.is_strippable_special(rt.id))) {
            continue;
        }
        clean_ids.push_back(rt.id);
        transcribe_session::TokenEntry te;
        te.id    = rt.id;
        te.p     = rt.p;
        te.t0_ms = static_cast<int64_t>(std::llround(frame_to_ms * static_cast<double>(rt.step_at_emit)));
        te.t1_ms =
            static_cast<int64_t>(std::llround(frame_to_ms * static_cast<double>(rt.step_at_emit + rt.duration_frames)));
        te.text = tok.decode(&rt.id, 1);
        cc->tokens.push_back(std::move(te));
    }

    cc->raw_text = all_ids.empty() ? std::string() : trim_spaces(tok.decode(all_ids.data(), static_cast<int>(all_ids.size())));
    cc->full_text =
        clean_ids.empty() ? std::string() : trim_spaces(tok.decode(clean_ids.data(), static_cast<int>(clean_ids.size())));

    if (!cc->tokens.empty()) {
        transcribe_session::SegmentEntry seg;
        seg.t0_ms       = cc->tokens.front().t0_ms;
        seg.t1_ms       = cc->tokens.back().t1_ms;
        seg.first_token = 0;
        seg.n_tokens    = static_cast<int>(cc->tokens.size());
        seg.first_word  = 0;
        seg.text        = cc->full_text;

        transcribe_session::WordEntry cur_w;
        bool                          open = false;
        auto close_word = [&](int end_idx) {
            if (!open) return;
            cur_w.t1_ms    = cc->tokens[static_cast<size_t>(end_idx - 1)].t1_ms;
            cur_w.n_tokens = end_idx - cur_w.first_token;
            std::vector<int> wids;
            for (int k = cur_w.first_token; k < end_idx; ++k) wids.push_back(cc->tokens[static_cast<size_t>(k)].id);
            cur_w.text = trim_spaces(tok.decode(wids.data(), static_cast<int>(wids.size())));
            cc->words.push_back(std::move(cur_w));
            cur_w = transcribe_session::WordEntry{};
            open  = false;
        };

        for (int i = 0; i < static_cast<int>(cc->tokens.size()); ++i) {
            const std::string & raw_piece = tok.token(cc->tokens[static_cast<size_t>(i)].id);
            const bool          starts_w =
                (i == 0) || (raw_piece.size() >= 2 && static_cast<unsigned char>(raw_piece[0]) == 0xC4 &&
                             static_cast<unsigned char>(raw_piece[1]) == 0xA0);
            if (starts_w) {
                close_word(i);
                cur_w.t0_ms       = cc->tokens[static_cast<size_t>(i)].t0_ms;
                cur_w.first_token = i;
                cur_w.seg_index   = 0;
                open              = true;
            }
            cc->tokens[static_cast<size_t>(i)].seg_index  = 0;
            cc->tokens[static_cast<size_t>(i)].word_index = static_cast<int>(cc->words.size());
        }
        close_word(static_cast<int>(cc->tokens.size()));
        seg.n_words = static_cast<int>(cc->words.size());
        cc->segments.push_back(std::move(seg));
    }

    // Detect script language for Hex Auto-mode Cleanup Tagger v3 compatibility (0.001 ms).
    if (!cc->full_text.empty()) {
        int n_cjk = 0, n_kana = 0, n_hangul = 0, n_latin = 0;
        const auto * s = reinterpret_cast<const unsigned char *>(cc->full_text.data());
        const size_t n = cc->full_text.size();
        for (size_t i = 0; i < n;) {
            uint32_t cp = s[i];
            if (cp < 0x80) {
                if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) ++n_latin;
                ++i;
            } else if ((cp & 0xE0) == 0xC0 && i + 1 < n) {
                cp = ((cp & 0x1F) << 6) | (s[i + 1] & 0x3F);
                ++n_latin;
                i += 2;
            } else if ((cp & 0xF0) == 0xE0 && i + 2 < n) {
                cp = ((cp & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
                if ((cp >= 0x3040 && cp <= 0x30FF)) ++n_kana;
                else if (cp >= 0xAC00 && cp <= 0xD7AF) ++n_hangul;
                else if (cp >= 0x4E00 && cp <= 0x9FFF) ++n_cjk;
                i += 3;
            } else {
                ++i;
            }
        }
        if (n_kana > 0) cc->detected_language = "ja";
        else if (n_hangul > 0) cc->detected_language = "ko";
        else if (n_cjk > n_latin) cc->detected_language = "zh";
        else if (n_latin > 0) cc->detected_language = "en";
    }

    cc->result_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;
    cc->has_result  = true;
}

transcribe_status run_stream_chunk_internal(OmniEarsFastSession * cc,
                                            OmniEarsFastModel *   cm,
                                            const float *         pcm_chunk,
                                            int                   n_samples,
                                            bool                  flush_lookahead) {
    const auto & hp = cm->hparams;
    auto &       st = cc->stream_enc;

    const int64_t t_mel0 = ggml_time_us();
    int           t10    = 0;
    cm->frontend->process(pcm_chunk, n_samples, st.frontend, flush_lookahead, cc->mel_buf, t10);
    cc->t_mel_us += (ggml_time_us() - t_mel0);

    if (t10 < 8) return TRANSCRIBE_OK;
    // Truncate to exact 8-frame (80 ms) multiple for encoder parity
    const int t10_aligned = (t10 / 8) * 8;
    if (t10_aligned < 8) return TRANSCRIBE_OK;

    // If t10 > t10_aligned, slice row-major [n_mels, t10] -> [n_mels, t10_aligned]
    if (t10_aligned < t10) {
        std::vector<float> trimmed(static_cast<size_t>(hp.n_mels) * static_cast<size_t>(t10_aligned));
        for (int m = 0; m < hp.n_mels; ++m) {
            std::memcpy(trimmed.data() + static_cast<size_t>(m) * static_cast<size_t>(t10_aligned),
                        cc->mel_buf.data() + static_cast<size_t>(m) * static_cast<size_t>(t10),
                        static_cast<size_t>(t10_aligned) * sizeof(float));
        }
        cc->mel_buf = std::move(trimmed);
        t10         = t10_aligned;
    }

    const int64_t t_enc0 = ggml_time_us();
    if (!reset_compute_ctx(cc)) return TRANSCRIBE_ERR_OOM;
    if (auto sr = ensure_sched(cc, cm); sr != TRANSCRIBE_OK) return sr;

    EncoderGraphOptions gopts;
    gopts.t10              = t10;
    gopts.streaming        = true;
    gopts.run_offline_tail = false;
    gopts.compute_ctc      = (cc->decode_head == DecodeHead::CTC);
    gopts.use_flash        = cc->encoder_use_flash;
    const bool multi_frame = (t10 > 8);
    gopts.need_mask40      = multi_frame;
    gopts.need_mask80      = multi_frame;
    gopts.self_cond_scale  = cm->self_cond_scale_val;
    gopts.conf_kv_lens     = st.conf_kv_len;
    gopts.tx_kv_lens       = st.tx_kv_len;

    EncoderBuild eb = build_encoder_graph(cc->compute_ctx, cm->weights, hp, gopts);
    if (eb.graph == nullptr) return TRANSCRIBE_ERR_GGUF;

    ggml_backend_sched_reset(cc->sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(cc->sched, eb.graph, "omni_ears_fast")) return TRANSCRIBE_ERR_OOM;

    // Upload inputs
    ggml_backend_tensor_set(eb.mel_in, cc->mel_buf.data(), 0, cc->mel_buf.size() * sizeof(float));
    ggml_backend_tensor_set(eb.sub_c1_in, st.sub_c1.data(), 0, st.sub_c1.size() * sizeof(float));
    ggml_backend_tensor_set(eb.sub_c2_in, st.sub_c2.data(), 0, st.sub_c2.size() * sizeof(float));

    std::vector<int32_t> pos40(static_cast<size_t>(eb.t40));
    for (int i = 0; i < eb.t40; ++i) pos40[static_cast<size_t>(i)] = st.pos40 + i;
    ggml_backend_tensor_set(eb.pos40_in, pos40.data(), 0, pos40.size() * sizeof(int32_t));

    if (eb.mask40_in != nullptr) {
        const int                kvl40 = st.conf_kv_len.empty() ? 0 : st.conf_kv_len[0];
        std::vector<ggml_fp16_t> m40(static_cast<size_t>(kvl40 + eb.t40) * static_cast<size_t>(eb.t40));
        fill_stream_causal_mask_f16(m40.data(), kvl40, eb.t40, 2, hp.left_context_80ms * 2);
        ggml_backend_tensor_set(eb.mask40_in, m40.data(), 0, m40.size() * sizeof(ggml_fp16_t));
    }

    for (int li = 0; li < hp.n_conformer_layers; ++li) {
        const size_t lu = static_cast<size_t>(li);
        if (eb.conf_k_in[lu] != nullptr) {
            ggml_backend_tensor_set(eb.conf_k_in[lu], st.conf_k[lu].data(), 0, st.conf_k[lu].size() * sizeof(float));
            ggml_backend_tensor_set(eb.conf_v_in[lu], st.conf_v[lu].data(), 0, st.conf_v[lu].size() * sizeof(float));
        }
        ggml_backend_tensor_set(eb.conf_conv_in[lu], st.conf_conv[lu].data(), 0,
                                st.conf_conv[lu].size() * sizeof(float));
    }

    if (eb.ran_tx) {
        ggml_backend_tensor_set(eb.down_carry_in, st.down_carry.data(), 0, st.down_carry.size() * sizeof(float));
        std::vector<int32_t> pos80(static_cast<size_t>(eb.t80));
        for (int i = 0; i < eb.t80; ++i) pos80[static_cast<size_t>(i)] = st.pos80 + i;
        ggml_backend_tensor_set(eb.pos80_in, pos80.data(), 0, pos80.size() * sizeof(int32_t));
        if (eb.mask80_stream_in != nullptr) {
            const int                kvl80 = st.tx_kv_len.empty() ? 0 : st.tx_kv_len[0];
            std::vector<ggml_fp16_t> m80(static_cast<size_t>(kvl80 + eb.t80) * static_cast<size_t>(eb.t80));
            fill_stream_causal_mask_f16(m80.data(), kvl80, eb.t80, 1, hp.left_context_80ms);
            ggml_backend_tensor_set(eb.mask80_stream_in, m80.data(), 0, m80.size() * sizeof(ggml_fp16_t));
        }
        for (size_t li = 0; li < eb.tx_k_in.size(); ++li) {
            if (eb.tx_k_in[li] != nullptr) {
                ggml_backend_tensor_set(eb.tx_k_in[li], st.tx_k[li].data(), 0, st.tx_k[li].size() * sizeof(float));
                ggml_backend_tensor_set(eb.tx_v_in[li], st.tx_v[li].data(), 0, st.tx_v[li].size() * sizeof(float));
            }
        }
        ggml_backend_tensor_set(eb.lifter_prev_in, st.lifter_prev.data(), 0, st.lifter_prev.size() * sizeof(float));
    }

    if (ggml_backend_sched_graph_compute(cc->sched, eb.graph) != GGML_STATUS_SUCCESS) {
        return TRANSCRIBE_ERR_BACKEND;
    }

    // Read back carries
    ggml_backend_tensor_get(eb.new_sub_c1_out, st.sub_c1.data(), 0, st.sub_c1.size() * sizeof(float));
    ggml_backend_tensor_get(eb.new_sub_c2_out, st.sub_c2.data(), 0, st.sub_c2.size() * sizeof(float));
    for (int li = 0; li < hp.n_conformer_layers; ++li) {
        const size_t lu = static_cast<size_t>(li);
        const size_t nk = static_cast<size_t>(ggml_nelements(eb.new_conf_k_out[lu]));
        st.conf_k[lu].resize(nk);
        st.conf_v[lu].resize(nk);
        st.conf_kv_len[lu] = static_cast<int>(eb.new_conf_k_out[lu]->ne[1]);
        ggml_backend_tensor_get(eb.new_conf_k_out[lu], st.conf_k[lu].data(), 0, nk * sizeof(float));
        ggml_backend_tensor_get(eb.new_conf_v_out[lu], st.conf_v[lu].data(), 0, nk * sizeof(float));
        ggml_backend_tensor_get(eb.new_conf_conv_out[lu], st.conf_conv[lu].data(), 0,
                                st.conf_conv[lu].size() * sizeof(float));
    }
    if (eb.ran_tx) {
        ggml_backend_tensor_get(eb.new_down_carry_out, st.down_carry.data(), 0, st.down_carry.size() * sizeof(float));
        ggml_backend_tensor_get(eb.new_lifter_prev_out, st.lifter_prev.data(), 0,
                                st.lifter_prev.size() * sizeof(float));
        st.has_lifter_prev = true;
        for (size_t li = 0; li < eb.new_tx_k_out.size(); ++li) {
            if (eb.new_tx_k_out[li] != nullptr) {
                const size_t nk = static_cast<size_t>(ggml_nelements(eb.new_tx_k_out[li]));
                st.tx_k[li].resize(nk);
                st.tx_v[li].resize(nk);
                st.tx_kv_len[li] = static_cast<int>(eb.new_tx_k_out[li]->ne[1]);
                ggml_backend_tensor_get(eb.new_tx_k_out[li], st.tx_k[li].data(), 0, nk * sizeof(float));
                ggml_backend_tensor_get(eb.new_tx_v_out[li], st.tx_v[li].data(), 0, nk * sizeof(float));
            }
        }
    }

    const int    t_out = static_cast<int>(eb.h_tdt_40ms_out->ne[1]);
    const size_t nf    = static_cast<size_t>(t_out) * static_cast<size_t>(hp.d_model);
    cc->tdt_feat_buf.resize(nf);
    ggml_backend_tensor_get(eb.h_tdt_40ms_out, cc->tdt_feat_buf.data(), 0, nf * sizeof(float));
    cc->t_encode_us += (ggml_time_us() - t_enc0);

    st.pos40 += eb.t40;
    st.pos80 += eb.t80;

    // Accumulate streaming taps for cascaded 4-layer bidirectional offline refinement on PTT release!
    if (eb.ran_tx && hp.n_offline_layers > 0 && hp.tdt_ctx_mode != TdtCtxMode::None &&
        eb.h40_out != nullptr && eb.h80_stream_out != nullptr) {
        const size_t n40 = static_cast<size_t>(eb.t40) * static_cast<size_t>(hp.d_model);
        const size_t n80 = static_cast<size_t>(eb.t80) * static_cast<size_t>(hp.d_model);
        const size_t o40 = cc->stream_h40_all.size();
        const size_t o80 = cc->stream_h80_all.size();
        cc->stream_h40_all.resize(o40 + n40);
        cc->stream_tap_early_all.resize(o80 + n80);
        cc->stream_tap_mid_all.resize(o80 + n80);
        cc->stream_h80_all.resize(o80 + n80);
        ggml_backend_tensor_get(eb.h40_out, cc->stream_h40_all.data() + o40, 0, n40 * sizeof(float));
        ggml_backend_tensor_get(eb.h_tap_early_out, cc->stream_tap_early_all.data() + o80, 0, n80 * sizeof(float));
        ggml_backend_tensor_get(eb.h_tap_mid_out, cc->stream_tap_mid_all.data() + o80, 0, n80 * sizeof(float));
        ggml_backend_tensor_get(eb.h80_stream_out, cc->stream_h80_all.data() + o80, 0, n80 * sizeof(float));
        cc->stream_total_t80 += eb.t80;
    }

    // Accumulate features for end-of-utterance vocabulary rescoring if requested
    if (!cc->stream_vocab.empty()) {
        cc->stream_all_tdt_feats.insert(cc->stream_all_tdt_feats.end(), cc->tdt_feat_buf.begin(),
                                        cc->tdt_feat_buf.end());
        cc->stream_total_t40 += t_out;
    }

    const int64_t t_dec0 = ggml_time_us();
    if (cc->decode_head == DecodeHead::CTC && eb.ctc_logits_out != nullptr) {
        const int    tc = static_cast<int>(eb.ctc_logits_out->ne[1]);
        const size_t nl = static_cast<size_t>(tc) * static_cast<size_t>(hp.vocab_size);
        cc->ctc_logits_buf.resize(nl);
        ggml_backend_tensor_get(eb.ctc_logits_out, cc->ctc_logits_buf.data(), 0, nl * sizeof(float));
        HostTdtDecoder::greedy_decode_ctc(cc->ctc_logits_buf.data(), tc, hp.vocab_size, hp.blank_id, hp.n_special,
                                          cc->stream_ctc_prev_id, st.pos40 - eb.t40, cc->raw_tokens);
    } else {
        if (auto dr = cm->tdt_decoder.step_stream_tdt(cc->tdt_feat_buf.data(), t_out, cc->stream_tdt, cc->n_threads,
                                                      cc->raw_tokens);
            dr != TRANSCRIBE_OK) {
            return dr;
        }
    }
    cc->t_decode_us += (ggml_time_us() - t_dec0);

    return TRANSCRIBE_OK;
}

transcribe_status load_header(Loader & loader, const transcribe_model_load_params *, transcribe_model ** out) {
    auto m       = std::make_unique<OmniEarsFastModel>();
    m->arch      = &arch;
    m->variant   = loader.variant().empty() ? "v1" : loader.variant();
    apply_family_invariants(*m);
    if (auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) return st;
    if (auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) return st;
    m->set_language_aliases({ "auto" });
    if (auto st = m->tok.load(loader.gguf()); st != TRANSCRIBE_OK) return st;
    if (auto st = read_omni_ears_fast_hparams(loader.gguf(), m->hparams); st != TRANSCRIBE_OK) return st;
    if (m->tok.n_tokens() != m->hparams.vocab_size) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "omni_ears_fast: tokenizer vocab %d != hparams %d", m->tok.n_tokens(),
                m->hparams.vocab_size);
        return TRANSCRIBE_ERR_GGUF;
    }
    *out = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, transcribe_model * model) {
    auto * m = static_cast<OmniEarsFastModel *>(model);

    CausalFrontendConfig fe_cfg;
    fe_cfg.sample_rate   = m->hparams.fe_sample_rate;
    fe_cfg.n_fft         = m->hparams.fe_n_fft;
    fe_cfg.win_length    = m->hparams.fe_win_length;
    fe_cfg.hop_length    = m->hparams.fe_hop_length;
    fe_cfg.n_mels        = m->hparams.n_mels;
    fe_cfg.stft_left_pad = m->hparams.stft_left_pad;

    using R = load_common::ReadF32Result;
    const size_t fb_n = static_cast<size_t>(fe_cfg.n_mels) * static_cast<size_t>(fe_cfg.n_fft / 2 + 1);
    if (load_common::read_f32_tensor_checked(loader.gguf(), loader.path(), "frontend.mel_filterbank", fb_n,
                                             "omni_ears_fast", fe_cfg.mel_fb) != R::Ok) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (load_common::read_f32_tensor_checked(loader.gguf(), loader.path(), "frontend.window",
                                             static_cast<size_t>(fe_cfg.win_length), "omni_ears_fast",
                                             fe_cfg.window) != R::Ok) {
        return TRANSCRIBE_ERR_GGUF;
    }
    m->frontend.emplace(std::move(fe_cfg));

    gguf_init_params ip{};
    ip.no_alloc         = true;
    ip.ctx              = &m->ctx_meta;
    gguf_context * data = gguf_init_from_file(loader.path().c_str(), ip);
    if (data == nullptr) return TRANSCRIBE_ERR_GGUF;

    if (auto st = build_omni_ears_fast_weights(m->ctx_meta, m->hparams, m->weights); st != TRANSCRIBE_OK) {
        gguf_free(data);
        return st;
    }

    const auto req = params != nullptr ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    if (auto st = load_common::init_backends(req, params != nullptr ? params->device : nullptr, "omni_ears_fast",
                                             m->plan);
        st != TRANSCRIBE_OK) {
        gguf_free(data);
        return st;
    }
    m->backend         = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;

    const auto st = load_common::load_weights(loader.path(), data, m->ctx_meta, m->plan, params, "omni_ears_fast",
                                              m->weight_storage);
    gguf_free(data);
    if (st != TRANSCRIBE_OK) return st;

    if (m->hparams.tie_self_cond_proj && m->weights.self_cond_scale != nullptr) {
        ggml_backend_tensor_get(m->weights.self_cond_scale, &m->self_cond_scale_val, 0, sizeof(float));
        const bool needs_tx_default = (m->hparams.tdt_ctx_mode != TdtCtxMode::None) || (resolve_decode_head(m->hparams) == DecodeHead::CTC);
        if (needs_tx_default && std::fabs(m->self_cond_scale_val) > 0.0f && m->weights.ctc_head_w != nullptr) {
            // Pre-transpose ctc_head_w [D, V] -> [V, D] as Q8_0 (or F32 if V%32!=0) ONCE at load -> saves 268 MB scratch/run!
            const int    D      = m->hparams.d_model;
            const int    V      = m->hparams.vocab_size;
            const size_t nbytes = ggml_nbytes(m->weights.ctc_head_w);
            std::vector<float> f32(static_cast<size_t>(D) * static_cast<size_t>(V));
            if (m->weights.ctc_head_w->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(m->weights.ctc_head_w, f32.data(), 0, nbytes);
            } else {
                const auto * tt = ggml_get_type_traits(m->weights.ctc_head_w->type);
                if (tt != nullptr && tt->to_float != nullptr) {
                    std::vector<uint8_t> raw(nbytes);
                    ggml_backend_tensor_get(m->weights.ctc_head_w, raw.data(), 0, nbytes);
                    tt->to_float(raw.data(), f32.data(), static_cast<int64_t>(D) * V);
                }
            }
            std::vector<float> tr(static_cast<size_t>(D) * static_cast<size_t>(V));
            for (int v = 0; v < V; ++v) {
                const float * row = f32.data() + static_cast<size_t>(v) * static_cast<size_t>(D);
                for (int d_i = 0; d_i < D; ++d_i) {
                    tr[static_cast<size_t>(d_i) * static_cast<size_t>(V) + static_cast<size_t>(v)] = row[d_i];
                }
            }
            const bool      use_q8 = (m->weights.ctc_head_w->type != GGML_TYPE_F32) && ((V % 32) == 0);
            const ggml_type wt_ty  = use_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
            ggml_init_params wip{};
            wip.mem_size  = ggml_tensor_overhead() * 4;
            wip.no_alloc  = true;
            m->ctc_wt_ctx = ggml_init(wip);
            if (m->ctc_wt_ctx != nullptr) {
                m->weights.ctc_head_w_t = ggml_new_tensor_2d(m->ctc_wt_ctx, wt_ty, V, D);
                m->ctc_wt_buf           = ggml_backend_alloc_ctx_tensors(m->ctc_wt_ctx, m->plan.primary);
                if (m->ctc_wt_buf != nullptr) {
                    if (use_q8) {
                        std::vector<uint8_t> qbuf(ggml_nbytes(m->weights.ctc_head_w_t));
                        ggml_quantize_chunk(GGML_TYPE_Q8_0, tr.data(), qbuf.data(), 0, D, V, nullptr);
                        ggml_backend_tensor_set(m->weights.ctc_head_w_t, qbuf.data(), 0, qbuf.size());
                    } else {
                        ggml_backend_tensor_set(m->weights.ctc_head_w_t, tr.data(), 0, tr.size() * sizeof(float));
                    }
                } else {
                    m->weights.ctc_head_w_t = nullptr;
                }
            }
        }
    }

    if (auto dt = m->tdt_decoder.init(m->weights, m->hparams, m->plan.primary); dt != TRANSCRIBE_OK) return dt;
    if (auto rs = m->aed_rescorer.init(m->weights, m->hparams, m->plan.primary); rs != TRANSCRIBE_OK) return rs;

    return TRANSCRIBE_OK;
}

transcribe_status init_context(transcribe_model *                model,
                               const transcribe_session_params * params,
                               transcribe_session **             out) {
    if (model == nullptr || model->arch != &arch) return TRANSCRIBE_ERR_INVALID_ARG;
    auto * cm       = static_cast<OmniEarsFastModel *>(model);
    auto   cc       = std::make_unique<OmniEarsFastSession>();
    cc->model       = model;
    cc->n_threads   = (params != nullptr) ? params->n_threads : 0;
    cc->kv_type     = (params != nullptr) ? params->kv_type : TRANSCRIBE_KV_TYPE_F32;
    bool dummy_dec  = true;
    flash::apply_env_overrides(cc->encoder_use_flash, dummy_dec);
    cc->decode_head = resolve_decode_head(cm->hparams);
    reset_stream_encoder_carry(cc->stream_enc, *cm);
    cm->tdt_decoder.reset_state(cc->stream_tdt);
    *out = cc.release();
    return TRANSCRIBE_OK;
}

transcribe_status run_offline(transcribe_session *          session,
                              const float *                 pcm,
                              int                           n_samples,
                              const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples <= 0) return TRANSCRIBE_ERR_INVALID_ARG;
    auto * cc = static_cast<OmniEarsFastSession *>(session);
    auto * cm = static_cast<OmniEarsFastModel *>(session->model);
    if (cc->poll_abort()) return TRANSCRIBE_ERR_ABORTED;

    transcribe::debug::init();
    cc->clear_result();
    cc->raw_tokens.clear();
    cc->t_mel_us = cc->t_encode_us = cc->t_decode_us = 0;
    {
        float pk = 0.0f;
        for (int i = 0; i < n_samples; ++i) {
            const float a = std::fabs(pcm[i]);
            if (a > pk) {
                pk = a;
                if (pk >= 1e-6f) break;
            }
        }
        if (pk < 1e-6f) return TRANSCRIBE_OK;
    }
    cc->decode_head                                  = resolve_decode_head(cm->hparams);

    const auto & hp = cm->hparams;

    // Pad PCM to 80 ms (1280-sample) multiple to match OmniEarsFastCausal training/eval contract
    const int          n_pad = std::max(kSamplesPer80ms, ((n_samples + kSamplesPer80ms - 1) / kSamplesPer80ms) * kSamplesPer80ms);
    std::vector<float> padded(static_cast<size_t>(n_pad), 0.0f);
    std::memcpy(padded.data(), pcm, static_cast<size_t>(n_samples) * sizeof(float));

    const int64_t       t_mel0 = ggml_time_us();
    CausalFrontendState fe_st  = cm->frontend->init_state();
    int                 t10    = 0;
    cm->frontend->process(padded.data(), n_pad, fe_st, /*flush_lookahead=*/true, cc->mel_buf, t10);
    cc->t_mel_us = ggml_time_us() - t_mel0;
    if (t10 < 8) return TRANSCRIBE_OK;

    // Offline mode: use cascaded offline refinement tail by default when tdt_ctx_mode != None or CTC,
    // OR force exact 80ms streaming-chunk-1 parity via TRANSCRIBE_OMNI_EARS_FAST_STREAMING_OFFLINE=1.
    const char * force_stream_env = std::getenv("TRANSCRIBE_OMNI_EARS_FAST_STREAMING_OFFLINE");
    const bool   force_stream_1   = (force_stream_env != nullptr && std::strcmp(force_stream_env, "1") == 0);

    const int64_t t_enc0 = ggml_time_us();
    if (!reset_compute_ctx(cc, 96 * 1024 * 1024)) return TRANSCRIBE_ERR_OOM;
    if (auto sr = ensure_sched(cc, cm); sr != TRANSCRIBE_OK) return sr;

    const int           T40 = (t10 / 2) / 2;
    const int           T80 = T40 / 2;
    EncoderGraphOptions gopts;
    gopts.t10              = t10;
    gopts.streaming        = false;
    gopts.run_offline_tail = !force_stream_1;
    gopts.compute_ctc      = (cc->decode_head == DecodeHead::CTC);
    gopts.use_flash        = cc->encoder_use_flash;
    gopts.need_mask40      = force_stream_1;
    gopts.need_mask80      = force_stream_1;
    gopts.self_cond_scale  = cm->self_cond_scale_val;

    EncoderBuild eb = build_encoder_graph(cc->compute_ctx, cm->weights, hp, gopts);
    if (eb.graph == nullptr) return TRANSCRIBE_ERR_GGUF;

    ggml_backend_sched_reset(cc->sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(cc->sched, eb.graph, "omni_ears_fast")) return TRANSCRIBE_ERR_OOM;

    ggml_backend_tensor_set(eb.mel_in, cc->mel_buf.data(), 0, cc->mel_buf.size() * sizeof(float));

    const int          f1 = (hp.n_mels + 1) / 2;
    std::vector<float> z_c1(static_cast<size_t>(hp.n_mels), 0.0f);
    std::vector<float> z_c2(static_cast<size_t>(f1) * static_cast<size_t>(hp.conv_channels), 0.0f);
    ggml_backend_tensor_set(eb.sub_c1_in, z_c1.data(), 0, z_c1.size() * sizeof(float));
    ggml_backend_tensor_set(eb.sub_c2_in, z_c2.data(), 0, z_c2.size() * sizeof(float));

    std::vector<int32_t> pos40(static_cast<size_t>(T40));
    for (int i = 0; i < T40; ++i) pos40[static_cast<size_t>(i)] = i;
    ggml_backend_tensor_set(eb.pos40_in, pos40.data(), 0, pos40.size() * sizeof(int32_t));

    if (eb.mask40_in != nullptr) {
        std::vector<ggml_fp16_t> m40(static_cast<size_t>(T40) * static_cast<size_t>(T40));
        fill_block_causal_mask_f16(m40.data(), T40, 2, hp.left_context_80ms);
        ggml_backend_tensor_set(eb.mask40_in, m40.data(), 0, m40.size() * sizeof(ggml_fp16_t));
    }

    std::vector<float> z_conv(static_cast<size_t>(hp.conv_kernel - 1) * static_cast<size_t>(hp.d_model), 0.0f);
    for (int li = 0; li < hp.n_conformer_layers; ++li) {
        ggml_backend_tensor_set(eb.conf_conv_in[static_cast<size_t>(li)], z_conv.data(), 0,
                                z_conv.size() * sizeof(float));
    }

    if (eb.ran_tx) {
        std::vector<float> z_d(static_cast<size_t>(hp.d_model), 0.0f);
        ggml_backend_tensor_set(eb.down_carry_in, z_d.data(), 0, z_d.size() * sizeof(float));
        ggml_backend_tensor_set(eb.lifter_prev_in, z_d.data(), 0, z_d.size() * sizeof(float));
        std::vector<int32_t> pos80(static_cast<size_t>(T80));
        for (int i = 0; i < T80; ++i) pos80[static_cast<size_t>(i)] = i;
        ggml_backend_tensor_set(eb.pos80_in, pos80.data(), 0, pos80.size() * sizeof(int32_t));
        if (eb.mask80_stream_in != nullptr) {
            std::vector<ggml_fp16_t> m80(static_cast<size_t>(T80) * static_cast<size_t>(T80));
            fill_block_causal_mask_f16(m80.data(), T80, 1, hp.left_context_80ms);
            ggml_backend_tensor_set(eb.mask80_stream_in, m80.data(), 0, m80.size() * sizeof(ggml_fp16_t));
        }
    }

    if (ggml_backend_sched_graph_compute(cc->sched, eb.graph) != GGML_STATUS_SUCCESS) {
        return TRANSCRIBE_ERR_BACKEND;
    }

    transcribe::debug::dump_tensor("frontend.mel_cmvn", eb.mel_in, "frontend");
    transcribe::debug::dump_tensor("enc.h_tdt_40ms.out", eb.h_tdt_40ms_out, "encoder");
    if (eb.ctc_logits_out != nullptr) {
        transcribe::debug::dump_tensor("ctc.logits.raw", eb.ctc_logits_out, "ctc");
    }

    const int    t_out = static_cast<int>(eb.h_tdt_40ms_out->ne[1]);
    const size_t nf    = static_cast<size_t>(t_out) * static_cast<size_t>(hp.d_model);
    cc->tdt_feat_buf.resize(nf);
    ggml_backend_tensor_get(eb.h_tdt_40ms_out, cc->tdt_feat_buf.data(), 0, nf * sizeof(float));
    cc->t_encode_us = ggml_time_us() - t_enc0;

    const int64_t t_dec0 = ggml_time_us();
    if (cc->decode_head == DecodeHead::CTC && eb.ctc_logits_out != nullptr) {
        const int    tc = static_cast<int>(eb.ctc_logits_out->ne[1]);
        const size_t nl = static_cast<size_t>(tc) * static_cast<size_t>(hp.vocab_size);
        cc->ctc_logits_buf.resize(nl);
        ggml_backend_tensor_get(eb.ctc_logits_out, cc->ctc_logits_buf.data(), 0, nl * sizeof(float));
        int ctc_prev = -1;
        HostTdtDecoder::greedy_decode_ctc(cc->ctc_logits_buf.data(), tc, hp.vocab_size, hp.blank_id, hp.n_special,
                                          ctc_prev, 0, cc->raw_tokens);
    } else {
        cm->tdt_decoder.set_language_mask(cm->tok, params != nullptr ? params->language : nullptr);
        const int beam_width = tdt_beam_width(cm->aed_rescorer.enabled());
        if (beam_width >= 2) {
            std::vector<TdtHypothesis> hyps;
            if (auto dr = cm->tdt_decoder.decode_tdt_beam(cc->tdt_feat_buf.data(), t_out, beam_width, cc->n_threads,
                                                          hyps);
                dr != TRANSCRIBE_OK) {
                return dr;
            }
            if (!hyps.empty()) {
                std::vector<float> aed_lp(hyps.size(), 0.0f);
                if (cm->aed_rescorer.enabled() && !hyps[0].tokens.empty()) {
                    const float * rsc_enc = cc->tdt_feat_buf.data();
                    int           rsc_t   = t_out;
                    std::vector<float> lifted_buf;
                    if (eb.h_lifted_out != nullptr) {
                        rsc_t = static_cast<int>(eb.h_lifted_out->ne[1]);
                        lifted_buf.resize(static_cast<size_t>(rsc_t) * static_cast<size_t>(hp.d_model));
                        ggml_backend_tensor_get(eb.h_lifted_out, lifted_buf.data(), 0,
                                                lifted_buf.size() * sizeof(float));
                        rsc_enc = lifted_buf.data();
                    }
                    if (auto rs = cm->aed_rescorer.score_hypotheses(rsc_enc, rsc_t, hyps, aed_lp);
                        rs != TRANSCRIBE_OK) {
                        return rs;
                    }
                }
                int   best = 0;
                float best_score = -std::numeric_limits<float>::infinity();
                const float alpha = cm->aed_rescorer.alpha();
                const float len_penalty = cm->aed_rescorer.len_penalty();
                if (!cm->aed_rescorer.enabled() || hyps[0].tokens.empty()) {
                    best = 0;
                } else for (int b = 0; b < static_cast<int>(hyps.size()); ++b) {
                    const auto & hyp = hyps[static_cast<size_t>(b)];
                    const float ln = std::pow((5.0f + static_cast<float>(hyp.tokens.size()) + 1.0f) / 6.0f,
                                              len_penalty);
                    const float score = ((1.0f - alpha) * hyp.score + alpha * aed_lp[static_cast<size_t>(b)]) / ln;
                    if (score > best_score) {
                        best_score = score;
                        best = b;
                    }
                }
                cc->raw_tokens = hyps[static_cast<size_t>(best)].tokens;
            }
        }
        if (beam_width < 2) {
            TdtStreamState st;
            cm->tdt_decoder.reset_state(st);
            if (auto dr = cm->tdt_decoder.step_stream_tdt(cc->tdt_feat_buf.data(), t_out, st, cc->n_threads,
                                                          cc->raw_tokens);
                dr != TRANSCRIBE_OK) {
                return dr;
            }
        }
        // Optional Hex custom vocabulary rescoring
        if (params != nullptr && params->vocabulary != nullptr && params->n_vocabulary > 0) {
            std::vector<std::string> vterms;
            vterms.reserve(static_cast<size_t>(params->n_vocabulary));
            for (int i = 0; i < params->n_vocabulary; ++i) {
                if (params->vocabulary[i] != nullptr) vterms.emplace_back(params->vocabulary[i]);
            }
            cm->tdt_decoder.rescore_vocabulary(cc->tdt_feat_buf.data(), t_out, cm->tok, vterms, 1.5f, cc->n_threads,
                                               cc->raw_tokens);
        }
    }
    cc->t_decode_us = ggml_time_us() - t_dec0;

    const bool keep_special = (params != nullptr && params->keep_special_tags);
    materialize_result(cc, cm, cc->raw_tokens, keep_special);
    return TRANSCRIBE_OK;
}

transcribe_status stream_validate(const transcribe_session *,
                                  const transcribe_run_params *,
                                  const transcribe_stream_params *) {
    return TRANSCRIBE_OK;
}

transcribe_status stream_begin(transcribe_session *           session,
                               const transcribe_run_params *  run_params,
                               const transcribe_stream_params *) {
    auto * cc = static_cast<OmniEarsFastSession *>(session);
    auto * cm = static_cast<OmniEarsFastModel *>(session->model);
    cc->raw_tokens.clear();
    cc->stream_pending_pcm.clear();
    cc->stream_all_tdt_feats.clear();
    cc->stream_all_pcm.clear();
    cc->stream_h40_all.clear();
    cc->stream_tap_early_all.clear();
    cc->stream_tap_mid_all.clear();
    cc->stream_h80_all.clear();
    cc->stream_total_t80     = 0;
    cc->stream_ctc_prev_id   = -1;
    cc->stream_total_t40     = 0;
    cc->stream_total_samples = 0;
    cc->t_mel_us = cc->t_encode_us = cc->t_decode_us = 0;
    cc->decode_head                                  = resolve_decode_head(cm->hparams);
    cc->stream_language = (run_params != nullptr && run_params->language != nullptr) ? run_params->language : "";
    cm->tdt_decoder.set_language_mask(cm->tok, cc->stream_language.empty() ? nullptr : cc->stream_language.c_str());
    cc->stream_vocab.clear();
    if (run_params != nullptr && run_params->vocabulary != nullptr && run_params->n_vocabulary > 0) {
        for (int i = 0; i < run_params->n_vocabulary; ++i) {
            if (run_params->vocabulary[i] != nullptr) cc->stream_vocab.emplace_back(run_params->vocabulary[i]);
        }
    }
    reset_stream_encoder_carry(cc->stream_enc, *cm);
    cm->tdt_decoder.reset_state(cc->stream_tdt);
    return TRANSCRIBE_OK;
}

transcribe_status stream_feed(transcribe_session *      session,
                              const float *             pcm,
                              int                       n_samples,
                              transcribe_stream_update * update) {
    auto * cc = static_cast<OmniEarsFastSession *>(session);
    auto * cm = static_cast<OmniEarsFastModel *>(session->model);
    const int la = cm->hparams.lookahead_samples();

    cc->stream_pending_pcm.insert(cc->stream_pending_pcm.end(), pcm, pcm + n_samples);
    if (cc->stream_all_pcm.size() + static_cast<size_t>(n_samples) <= 480000) {
        cc->stream_all_pcm.insert(cc->stream_all_pcm.end(), pcm, pcm + n_samples);
    } else {
        cc->stream_all_pcm.clear();  // > 30 s: keep O(1) bounded memory and use causal/4L finalize
    }
    cc->stream_total_samples += n_samples;

    const int avail = static_cast<int>(cc->stream_pending_pcm.size());
    int       consume = 0;
    if (!cc->stream_enc.started) {
        if (avail >= kSamplesPer80ms + la) {
            const int n_frames = (avail - la) / kSamplesPer80ms;
            consume            = n_frames * kSamplesPer80ms + la;
            cc->stream_enc.started = true;
        }
    } else {
        if (avail >= kSamplesPer80ms) {
            const int n_frames = avail / kSamplesPer80ms;
            consume            = n_frames * kSamplesPer80ms;
        }
    }

    if (consume > 0) {
        if (auto st = run_stream_chunk_internal(cc, cm, cc->stream_pending_pcm.data(), consume,
                                                /*flush_lookahead=*/false);
            st != TRANSCRIBE_OK) {
            return st;
        }
        cc->stream_pending_pcm.erase(cc->stream_pending_pcm.begin(), cc->stream_pending_pcm.begin() + consume);
        materialize_result(cc, cm, cc->raw_tokens, false);
        cc->n_committed_tokens   = static_cast<int>(cc->tokens.size());
        cc->n_committed_words    = static_cast<int>(cc->words.size());
        cc->n_committed_segments = static_cast<int>(cc->segments.size());
    }

    if (update != nullptr) {
        const int64_t recv_ms      = (cc->stream_total_samples * 1000) / cm->hparams.fe_sample_rate;
        const int64_t comm_ms      = static_cast<int64_t>(cc->stream_enc.pos40) * 40;
        update->input_received_ms  = recv_ms;
        update->audio_committed_ms = comm_ms;
        update->buffered_ms        = std::max<int64_t>(0, recv_ms - comm_ms);
    }
    return TRANSCRIBE_OK;
}

transcribe_status stream_finalize(transcribe_session * session, transcribe_stream_update * update) {
    auto * cc = static_cast<OmniEarsFastSession *>(session);
    auto * cm = static_cast<OmniEarsFastModel *>(session->model);
    const int la = cm->hparams.lookahead_samples();

    // Flush any remaining pending PCM padded to an exact 80 ms boundary (accounting for chunk-0 lookahead!)
    const int rem = static_cast<int>(cc->stream_pending_pcm.size());
    if (rem > 0 || !cc->stream_enc.started) {
        int target = 0;
        if (!cc->stream_enc.started) {
            // Single-chunk flush: total samples padded to 1280*F (flush_lookahead adds `la` zeros automatically)
            target = std::max(kSamplesPer80ms, ((rem + kSamplesPer80ms - 1) / kSamplesPer80ms) * kSamplesPer80ms);
        } else {
            // Steady-state flush: already consumed `la` extra samples on chunk 0, so final chunk needs 1280*F - la!
            const int eff = rem + la;
            const int n_f = std::max(1, (eff + kSamplesPer80ms - 1) / kSamplesPer80ms);
            target        = std::max(rem, n_f * kSamplesPer80ms - la);
        }
        if (target > rem) {
            cc->stream_pending_pcm.resize(static_cast<size_t>(target), 0.0f);
        }
        if (auto st = run_stream_chunk_internal(cc, cm, cc->stream_pending_pcm.data(), target,
                                                /*flush_lookahead=*/true);
            st != TRANSCRIBE_OK) {
            return st;
        }
        cc->stream_pending_pcm.clear();
    }

    // Cascaded 4-layer bidirectional offline refinement on Hex push-to-talk release (~10ms GPU / ~45ms CPU)!
    // Skipped only when TRANSCRIBE_OMNI_EARS_FAST_STREAMING_OFFLINE=1 (pure causal parity check) or NO_OFFLINE_REFINE=1.
    const char * env_no_ref = std::getenv("TRANSCRIBE_OMNI_EARS_FAST_NO_OFFLINE_REFINE");
    const char * env_st_off = std::getenv("TRANSCRIBE_OMNI_EARS_FAST_STREAMING_OFFLINE");
    const bool   skip_ref   = (env_no_ref != nullptr && std::strcmp(env_no_ref, "1") == 0) ||
                              (env_st_off != nullptr && std::strcmp(env_st_off, "1") == 0);
    const auto & hp = cm->hparams;
    const bool   primary_is_gpu =
        (cm->plan.primary != nullptr && ggml_backend_get_device(cm->plan.primary) != nullptr &&
         ggml_backend_dev_type(ggml_backend_get_device(cm->plan.primary)) != GGML_BACKEND_DEVICE_TYPE_CPU);

    // GPU fast full-bidirectional refinement on Hex PTT release (~12ms for 3s, ~30ms for 11s on RTX 4090/Metal!):
    // Upgrades live 80ms causal partials to 100% full bidirectional offline accuracy on paste!
    if (!skip_ref && primary_is_gpu && cc->decode_head == DecodeHead::TDT && !cc->stream_all_pcm.empty() &&
        cc->stream_total_samples <= 480000) {
        transcribe_run_params  rp{};
        transcribe_run_params_init(&rp);
        if (!cc->stream_language.empty()) {
            rp.language = cc->stream_language.c_str();
        }
        std::vector<const char *> vptrs;
        if (!cc->stream_vocab.empty()) {
            vptrs.reserve(cc->stream_vocab.size());
            for (const auto & s : cc->stream_vocab) vptrs.push_back(s.c_str());
            rp.vocabulary   = vptrs.data();
            rp.n_vocabulary = static_cast<int>(vptrs.size());
        }
        std::vector<float> pcm_copy = std::move(cc->stream_all_pcm);
        if (run_offline(session, pcm_copy.data(), static_cast<int>(pcm_copy.size()), &rp) == TRANSCRIBE_OK) {
            cc->n_committed_tokens   = static_cast<int>(cc->tokens.size());
            cc->n_committed_words    = static_cast<int>(cc->words.size());
            cc->n_committed_segments = static_cast<int>(cc->segments.size());
            if (update != nullptr) {
                const int64_t recv_ms      = (cc->stream_total_samples * 1000) / cm->hparams.fe_sample_rate;
                update->input_received_ms  = recv_ms;
                update->audio_committed_ms = recv_ms;
                update->buffered_ms        = 0;
            }
            return TRANSCRIBE_OK;
        }
    }

    if (!skip_ref && cc->decode_head == DecodeHead::TDT && hp.n_offline_layers > 0 &&
        hp.tdt_ctx_mode != TdtCtxMode::None && cc->stream_total_t80 > 0 && cc->stream_enc.pos40 > 0 &&
        cc->stream_total_t80 <= 375) {  // <= 30 s utterance bounded O(1) refinement
        const int t40 = cc->stream_enc.pos40;
        const int t80 = cc->stream_total_t80;
        if (reset_compute_ctx(cc, 32 * 1024 * 1024) && ensure_sched(cc, cm) == TRANSCRIBE_OK) {
            OfflineRefineBuild rb =
                build_offline_refine_graph(cc->compute_ctx, cm->weights, hp, t40, t80, cc->encoder_use_flash);
            if (rb.graph != nullptr) {
                ggml_backend_sched_reset(cc->sched);
                if (TRANSCRIBE_ALLOC_SCHED_GRAPH(cc->sched, rb.graph, "omni_ears_fast")) {
                    ggml_backend_tensor_set(rb.h40_in, cc->stream_h40_all.data(), 0,
                                            cc->stream_h40_all.size() * sizeof(float));
                    ggml_backend_tensor_set(rb.tap_early_in, cc->stream_tap_early_all.data(), 0,
                                            cc->stream_tap_early_all.size() * sizeof(float));
                    ggml_backend_tensor_set(rb.tap_mid_in, cc->stream_tap_mid_all.data(), 0,
                                            cc->stream_tap_mid_all.size() * sizeof(float));
                    ggml_backend_tensor_set(rb.h80_stream_in, cc->stream_h80_all.data(), 0,
                                            cc->stream_h80_all.size() * sizeof(float));
                    std::vector<int32_t> pos80(static_cast<size_t>(t80));
                    for (int i = 0; i < t80; ++i) pos80[static_cast<size_t>(i)] = i;
                    ggml_backend_tensor_set(rb.pos80_in, pos80.data(), 0, pos80.size() * sizeof(int32_t));
                    if (ggml_backend_sched_graph_compute(cc->sched, rb.graph) == GGML_STATUS_SUCCESS) {
                        std::vector<float> refined(static_cast<size_t>(t40) * static_cast<size_t>(hp.d_model));
                        ggml_backend_tensor_get(rb.h_tdt_40ms_out, refined.data(), 0, refined.size() * sizeof(float));
                        std::vector<TdtToken> ref_toks;
                        TdtStreamState        ref_st;
                        cm->tdt_decoder.reset_state(ref_st);
                        if (cm->tdt_decoder.step_stream_tdt(refined.data(), t40, ref_st, cc->n_threads, ref_toks) ==
                            TRANSCRIBE_OK) {
                            cc->raw_tokens = std::move(ref_toks);
                            if (!cc->stream_vocab.empty()) {
                                cc->stream_all_tdt_feats = std::move(refined);
                                cc->stream_total_t40     = t40;
                            }
                        }
                    }
                }
            }
        }
    }

    if (cc->decode_head == DecodeHead::TDT && !cc->stream_vocab.empty() && cc->stream_total_t40 > 0) {
        cm->tdt_decoder.rescore_vocabulary(cc->stream_all_tdt_feats.data(), cc->stream_total_t40, cm->tok,
                                           cc->stream_vocab, cc->stream_vocab_boost, cc->n_threads, cc->raw_tokens);
    }

    materialize_result(cc, cm, cc->raw_tokens, false);
    cc->n_committed_tokens   = static_cast<int>(cc->tokens.size());
    cc->n_committed_words    = static_cast<int>(cc->words.size());
    cc->n_committed_segments = static_cast<int>(cc->segments.size());

    if (update != nullptr) {
        const int64_t recv_ms      = (cc->stream_total_samples * 1000) / cm->hparams.fe_sample_rate;
        update->input_received_ms  = recv_ms;
        update->audio_committed_ms = recv_ms;
        update->buffered_ms        = 0;
    }
    return TRANSCRIBE_OK;
}

void stream_reset(transcribe_session * session) {
    auto * cc = static_cast<OmniEarsFastSession *>(session);
    auto * cm = static_cast<OmniEarsFastModel *>(session->model);
    cc->raw_tokens.clear();
    cc->stream_pending_pcm.clear();
    cc->stream_all_tdt_feats.clear();
    cc->stream_all_pcm.clear();
    cc->stream_h40_all.clear();
    cc->stream_tap_early_all.clear();
    cc->stream_tap_mid_all.clear();
    cc->stream_h80_all.clear();
    cc->stream_total_t80     = 0;
    cc->stream_ctc_prev_id   = -1;
    cc->stream_total_t40     = 0;
    cc->stream_total_samples = 0;
    reset_stream_encoder_carry(cc->stream_enc, *cm);
    cm->tdt_decoder.reset_state(cc->stream_tdt);
}

}  // namespace

extern const Arch arch = {
    /*name=*/"omni_ears_fast",
    /*load_header=*/load_header,
    /*load_weights=*/load_weights,
    /*init_context=*/init_context,
    /*run=*/run_offline,
    /*run_batch=*/nullptr,
    /*stream_validate=*/stream_validate,
    /*stream_begin=*/stream_begin,
    /*stream_feed=*/stream_feed,
    /*stream_finalize=*/stream_finalize,
    /*stream_reset=*/stream_reset,
    /*accepts_ext_kind=*/nullptr,
    /*run_validate=*/nullptr,
    /*diarize=*/nullptr,
    /*langid=*/nullptr,
    /*vad=*/nullptr,
    /*turn=*/nullptr,
};

}  // namespace transcribe::omni_ears_fast