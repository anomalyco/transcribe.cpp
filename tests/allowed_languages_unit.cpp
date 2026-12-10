// Allowed-languages helpers (pure host, no model): language code matching, the
// restricted pick, and the language -> writing system map the SCRIPT mask uses.
// A wrong answer here either lets a model pick a language the user never
// speaks or masks text the user did say.

#include "transcribe-allowed-languages.h"
#include "transcribe.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace al = transcribe::allowed;

int g_failures = 0;

void check(const char * what, bool ok) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_failures;
    }
}

transcribe_run_params params_with(const std::vector<const char *> & codes, const char * fallback = nullptr) {
    transcribe_run_params p;
    transcribe_run_params_init(&p);
    p.allowed_languages   = codes.empty() ? nullptr : codes.data();
    p.n_allowed_languages = static_cast<int32_t>(codes.size());
    p.fallback_language   = fallback;
    return p;
}

}  // namespace

int main(void) {
    // ---- defaults: init leaves the restriction off ----
    {
        transcribe_run_params p;
        transcribe_run_params_init(&p);
        check("init: no list", p.allowed_languages == nullptr && p.n_allowed_languages == 0);
        check("init: no fallback", p.fallback_language == nullptr);
        check("init: default threshold", p.min_allowed_mass == 0.0f);
        check("init: not requested", !al::requested(&p));
    }

    // ---- code matching ----
    check("canonical region", al::canonical("en-US") == "en");
    check("canonical underscore + case", al::canonical("PT_br") == "pt");
    check("canonical alias iw", al::canonical("iw") == "he");
    check("canonical alias jw", al::canonical("jw") == "jv");
    check("canonical alias nb", al::canonical("nb") == "no");
    check("same en/en-US", al::same_language("en", "en-US"));
    check("same en-GB/en", al::same_language("en-GB", "en"));
    check("not same zh/yue", !al::same_language("zh", "yue"));
    check("not same empty", !al::same_language("", "en"));

    const std::vector<std::string> whisper_like = { "en", "zh", "de", "es", "ru", "he", "jw", "yue" };
    {
        const std::vector<const char *> codes = { "es-MX", "EN", "xx", "en", "iw" };
        const transcribe_run_params     p     = params_with(codes);
        const std::vector<int>          idx   = al::resolve(whisper_like, &p);
        check("resolve: model order, deduped, unknown ignored", idx == std::vector<int>({ 0, 3, 5 }));
    }
    {
        // A hint wins: the list is ignored.
        const std::vector<const char *> codes = { "es" };
        transcribe_run_params           p     = params_with(codes);
        p.language                            = "de";
        check("resolve: ignored with a hint", al::resolve(whisper_like, &p).empty());
        p.language = "";
        check("resolve: empty hint is auto", al::resolve(whisper_like, &p).size() == 1);
    }
    {
        // Locale-coded models (Nemotron): "es" selects every es-* locale, and
        // an exact fallback beats a primary-subtag match.
        const std::vector<std::string>  locales = { "en-US", "es-ES", "es-US", "de-DE" };
        const std::vector<const char *> codes   = { "es", "en" };
        const transcribe_run_params     p       = params_with(codes, "es-US");
        const std::vector<int>          idx     = al::resolve(locales, &p);
        check("resolve locales", idx == std::vector<int>({ 0, 1, 2 }));
        check("fallback exact locale", al::resolve_fallback(locales, idx, &p) == 2);
        const transcribe_run_params p2 = params_with(codes, "es");
        check("fallback by primary subtag", al::resolve_fallback(locales, idx, &p2) == 1);
        const transcribe_run_params p3 = params_with(codes, "de");
        check("fallback not in list", al::resolve_fallback(locales, idx, &p3) == -1);
    }

    // ---- threshold ----
    {
        transcribe_run_params p = params_with({});
        check("min_mass default", al::min_mass(&p, 0.7f) == 0.7f);
        p.min_allowed_mass = 0.5f;
        check("min_mass caller", al::min_mass(&p, 0.7f) == 0.5f);
        p.min_allowed_mass = -1.0f;
        check("min_mass negative = default", al::min_mass(&p, 0.9f) == 0.9f);
    }

    // ---- restricted pick ----
    {
        // logits for {en, de, es}: de is the unrestricted winner.
        const float scores[3] = { 1.0f, 3.0f, 0.5f };
        const std::vector<int> allowed = { 0, 2 };
        al::Pick p = al::pick(scores, 3, allowed, -1, 0.7f, false);
        check("pick best allowed", p.index == 0 && !p.fell_back);
        const double e0 = std::exp(1.0), e1 = std::exp(3.0), e2 = std::exp(0.5);
        check("pick mass", std::fabs(p.mass - static_cast<float>((e0 + e2) / (e0 + e1 + e2))) < 1e-6f);
        p = al::pick(scores, 3, allowed, 2, 0.7f, false);
        check("low mass -> fallback", p.index == 2 && p.fell_back);
        p = al::pick(scores, 3, allowed, 2, 0.05f, false);
        check("mass above threshold keeps best", p.index == 0 && !p.fell_back);
        p = al::pick(scores, 3, allowed, 2, 0.05f, true);
        check("too short -> fallback", p.index == 2 && p.fell_back);
        p = al::pick(scores, 3, {}, 2, 0.7f, false);
        check("no allowed -> no restriction", p.index == -1 && std::isnan(p.mass));
        const float neg[3] = { -INFINITY, 0.0f, -INFINITY };
        p                  = al::pick(neg, 3, { 0, 1 }, -1, 0.7f, false);
        check("-inf scores", p.index == 1 && std::fabs(p.mass - 1.0f) < 1e-6f);
    }

    // ---- writing systems ----
    check("latin", al::scripts_of("Hello, world!") == al::kLatin);
    check("accented latin", al::scripts_of("mañana") == al::kLatin);
    check("cyrillic", al::scripts_of("привет") == al::kCyrillic);
    check("greek", al::scripts_of("Καλημέρα") == al::kGreek);
    check("japanese", al::scripts_of("こんにちはカタカナ漢字") == (al::kHiragana | al::kKatakana | al::kHan));
    check("hangul", al::scripts_of("안녕") == al::kHangul);
    check("arabic", al::scripts_of("مرحبا") == al::kArabic);
    check("hebrew", al::scripts_of("שלום") == al::kHebrew);
    check("devanagari with sign", al::scripts_of("नमस्ते") == al::kDevanagari);
    check("neutral: digits, punctuation, sentencepiece space", al::scripts_of("\xE2\x96\x81" "42, .?!") == 0);
    check("neutral: CJK punctuation", al::scripts_of("\xE3\x80\x82") == 0);
    check("neutral: Arabic comma", al::scripts_of("\xD8\x8C") == 0);
    check("mixed", al::scripts_of("aб") == (al::kLatin | al::kCyrillic));
    check("invalid utf-8 skipped", al::scripts_of("\xFF\xC3") == 0);

    check("map en", al::scripts_for_language("en") == al::kLatin);
    check("map ru-RU", al::scripts_for_language("ru-RU") == al::kCyrillic);
    check("map ja", al::scripts_for_language("ja") == (al::kHan | al::kHiragana | al::kKatakana));
    check("map ko", al::scripts_for_language("ko") == (al::kHangul | al::kHan));
    check("map iw", al::scripts_for_language("iw") == al::kHebrew);
    check("map unknown", al::scripts_for_language("tlh") == 0);

    {
        const std::vector<const char *> codes = { "en", "es" };
        const transcribe_run_params     p     = params_with(codes);
        check("allowed en+es", al::allowed_scripts(&p) == al::k_always_allowed);
        const std::vector<const char *> codes2 = { "en", "ru" };
        const transcribe_run_params     p2     = params_with(codes2);
        check("allowed en+ru", al::allowed_scripts(&p2) == (al::k_always_allowed | al::kCyrillic));
        const std::vector<const char *> codes3 = { "en", "tlh" };
        const transcribe_run_params     p3     = params_with(codes3);
        check("unknown code disables mask", al::allowed_scripts(&p3) == 0);
        transcribe_run_params p4 = params_with(codes);
        p4.language              = "en";
        check("hint disables mask", al::allowed_scripts(&p4) == 0);
    }

    // ---- token mask ----
    {
        const std::vector<std::string> vocab = { "\xE2\x96\x81the", "\xD0\xB8", "\xCE\xB1", "\xE2\x96\x81", "7", "<en-US>",
                                                 "\xE4\xB8\xAD" };
        al::ScriptMask                 mask;
        mask.build(al::k_always_allowed, static_cast<int>(vocab.size()), [&](int i) { return vocab[static_cast<size_t>(i)]; });
        check("mask blocks cyrillic, greek, han", mask.n_blocked() == 3 && !mask.ok(1) && !mask.ok(2) && !mask.ok(6));
        check("mask keeps latin, space, digits, tags", mask.ok(0) && mask.ok(3) && mask.ok(4) && mask.ok(5));
        check("mask out of range ok", mask.ok(-1) && mask.ok(100));
        const float logits[7] = { 0.1f, 5.0f, 4.0f, 0.2f, 0.0f, 0.0f, 3.0f };
        check("masked argmax", mask.argmax(logits, 7) == 3);
        const float logits2[7] = { 2.0f, 1.0f, 1.0f, 0.2f, 2.0f, 0.0f, 0.0f };
        check("masked argmax = plain argmax when allowed (ties first)", mask.argmax(logits2, 7) == 0);

        al::ScriptMask off;
        off.build(0, static_cast<int>(vocab.size()), [&](int i) { return vocab[static_cast<size_t>(i)]; });
        check("mask off", !off.active() && off.ok(1) && off.argmax(logits, 7) == 1);
        al::ScriptMask ru;
        ru.build(al::k_always_allowed | al::kCyrillic, static_cast<int>(vocab.size()),
                 [&](int i) { return vocab[static_cast<size_t>(i)]; });
        check("mask with ru keeps cyrillic", ru.ok(1) && !ru.ok(2));
    }

    if (g_failures == 0) {
        std::printf("allowed_languages_unit: ok\n");
    }
    return g_failures == 0 ? 0 : 1;
}
