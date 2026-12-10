// transcribe-allowed-languages.h - restricting Auto to the caller's languages.
//
// transcribe_run_params::allowed_languages limits what a model may choose when
// no language hint is given. Families apply it in one of two ways
// (transcribe_allowed_languages_mode):
//
//   PICK    the model scores its own languages (Whisper's detection pass,
//           Cohere 2's language slot, Qwen3-ASR's "language X" prefix). The
//           decision is restricted to the allowed ones with pick(), and the
//           run then decodes exactly as if that language had been the hint.
//   SCRIPT  the model has no language input. Output tokens holding letters of
//           a writing system none of the allowed languages use are masked
//           (ScriptMask).
//
// Everything here is pure host code with no model dependency, so it is unit
// tested on its own (tests/allowed_languages_unit.cpp).
//
// INTERNAL: nothing here crosses the public C ABI.

#pragma once

#include "transcribe.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace transcribe::allowed {

// Audio shorter than this is too short to judge: pick() treats it like an
// allowed mass below the threshold (the fallback language, when given).
constexpr int k_min_judge_samples = 4000;  // 250 ms at 16 kHz

// ---------------------------------------------------------------------------
// Language codes
// ---------------------------------------------------------------------------

// True when a run asks for a restriction: a non-empty list and no hint.
bool requested(const transcribe_run_params * params);

// Lower-cased primary subtag with legacy aliases folded ("en-US" -> "en",
// "iw" -> "he", "jw" -> "jv", "nb" -> "no", "fil" -> "tl").
std::string canonical(std::string_view code);

// True when a caller's code names a model's code: same canonical primary
// subtag. "en", "en-US" and "EN_us" all match a model's "en" or "en-US".
bool same_language(std::string_view requested, std::string_view model_code);

// Indices into `model_codes` the run allows, in model order, without
// duplicates. Codes the model does not have are ignored (a caller passes the
// user's list to every model). Empty when nothing matches.
std::vector<int> resolve(const std::vector<std::string> & model_codes, const transcribe_run_params * params);

// Index of the run's fallback language among `allowed` model indices, or -1
// when there is none or it is not allowed.
int resolve_fallback(const std::vector<std::string> & model_codes,
                     const std::vector<int> &         allowed,
                     const transcribe_run_params *    params);

// The threshold below which pick() falls back: the caller's
// min_allowed_mass when > 0, else the family's default.
float min_mass(const transcribe_run_params * params, float family_default);

// ---------------------------------------------------------------------------
// Restricted pick
// ---------------------------------------------------------------------------

struct Pick {
    int   index     = -1;   // into the scored languages; -1 = no restriction
    float mass      = NAN;  // softmax share of the allowed languages
    bool  fell_back = false;
};

// Restrict a decision over n scored languages (logits; -inf allowed) to
// `allowed` (indices into scores). mass is the softmax over all n summed over
// the allowed ones. The pick is the best allowed language, or `fallback`
// (an allowed index, -1 for none) when mass < threshold or too_short.
// Returns index -1 when `allowed` is empty.
Pick pick(const float * scores, size_t n, const std::vector<int> & allowed, int fallback, float threshold,
          bool too_short);

// ---------------------------------------------------------------------------
// Writing systems
// ---------------------------------------------------------------------------

// One bit per writing system. Letters outside every listed range are kOther.
enum Script : uint32_t {
    kLatin      = 1u << 0,
    kGreek      = 1u << 1,
    kCyrillic   = 1u << 2,
    kArmenian   = 1u << 3,
    kHebrew     = 1u << 4,
    kArabic     = 1u << 5,
    kDevanagari = 1u << 6,
    kBengali    = 1u << 7,
    kGurmukhi   = 1u << 8,
    kGujarati   = 1u << 9,
    kOriya      = 1u << 10,
    kTamil      = 1u << 11,
    kTelugu     = 1u << 12,
    kKannada    = 1u << 13,
    kMalayalam  = 1u << 14,
    kSinhala    = 1u << 15,
    kThai       = 1u << 16,
    kLao        = 1u << 17,
    kTibetan    = 1u << 18,
    kMyanmar    = 1u << 19,
    kGeorgian   = 1u << 20,
    kHangul     = 1u << 21,
    kEthiopic   = 1u << 22,
    kKhmer      = 1u << 23,
    kHan        = 1u << 24,
    kHiragana   = 1u << 25,
    kKatakana   = 1u << 26,
    kThaana     = 1u << 27,
    kOther      = 1u << 31,
};

// Scripts a mask never blocks: Latin (brand names, code and loanwords appear
// in every language's transcripts) and letters of unlisted scripts, which a
// mask cannot reason about. Digits, punctuation, symbols, marks and
// whitespace are not letters and never count.
constexpr uint32_t k_always_allowed = kLatin | kOther;

// Script of one code point's letter; 0 for anything that is not a letter.
uint32_t script_of(uint32_t cpt);

// Union of the scripts of every letter in UTF-8 `text` (invalid bytes are
// skipped).
uint32_t scripts_of(std::string_view text);

// Scripts a language is written in, by canonical code; 0 for an unknown
// code.
uint32_t scripts_for_language(std::string_view code);

// Union over the run's allowed languages plus k_always_allowed. Returns 0
// (no mask) when no restriction is requested or any listed code is unknown:
// masking a script the user may speak is worse than not masking.
uint32_t allowed_scripts(const transcribe_run_params * params);

// Per-token mask for a vocabulary: ok(id) is false for a token whose letters
// use a script outside the allowed set. Inactive (every token ok) when built
// from allowed == 0.
class ScriptMask {
  public:
    // token_text(i) returns the text of token i for i in [0, n_tokens).
    template <typename TokenText> void build(uint32_t allowed, int n_tokens, TokenText && token_text) {
        blocked_.clear();
        n_blocked_ = 0;
        if (allowed == 0) {
            return;
        }
        blocked_.assign(static_cast<size_t>(n_tokens), 0);
        for (int i = 0; i < n_tokens; ++i) {
            const uint32_t s = scripts_of(token_text(i));
            if ((s & ~allowed) != 0) {
                blocked_[static_cast<size_t>(i)] = 1;
                ++n_blocked_;
            }
        }
    }

    bool active() const { return n_blocked_ > 0; }

    int n_blocked() const { return n_blocked_; }

    bool ok(int id) const {
        return id < 0 || static_cast<size_t>(id) >= blocked_.size() || blocked_[static_cast<size_t>(id)] == 0;
    }

    // Argmax over logits[0, n) skipping blocked ids. Ties go to the first
    // occurrence, like the unmasked argmax; with nothing blocked it equals
    // the plain argmax.
    int argmax(const float * logits, int n) const;

  private:
    std::vector<uint8_t> blocked_;
    int                  n_blocked_ = 0;
};

}  // namespace transcribe::allowed
