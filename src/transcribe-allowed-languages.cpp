// transcribe-allowed-languages.cpp - see transcribe-allowed-languages.h.

#include "transcribe-allowed-languages.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>

namespace transcribe::allowed {

namespace {

bool has_text(const char * s) {
    return s != nullptr && s[0] != '\0';
}

}  // namespace

bool requested(const transcribe_run_params * params) {
    return params != nullptr && !has_text(params->language) && params->allowed_languages != nullptr &&
           params->n_allowed_languages > 0;
}

std::string canonical(std::string_view code) {
    std::string primary;
    for (const char c : code) {
        if (c == '-' || c == '_') {
            break;
        }
        primary.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    struct Alias {
        const char * from;
        const char * to;
    };
    static constexpr Alias k_aliases[] = {
        { "iw",  "he" },
        { "jw",  "jv" },
        { "in",  "id" },
        { "ji",  "yi" },
        { "nb",  "no" },
        { "fil", "tl" },
    };
    for (const auto & a : k_aliases) {
        if (primary == a.from) {
            return a.to;
        }
    }
    return primary;
}

bool same_language(std::string_view requested_code, std::string_view model_code) {
    const std::string a = canonical(requested_code);
    return !a.empty() && a == canonical(model_code);
}

std::vector<int> resolve(const std::vector<std::string> & model_codes, const transcribe_run_params * params) {
    std::vector<int> out;
    if (!requested(params)) {
        return out;
    }
    std::vector<uint8_t> seen(model_codes.size(), 0);
    for (int32_t i = 0; i < params->n_allowed_languages; ++i) {
        const char * code = params->allowed_languages[i];
        if (!has_text(code)) {
            continue;
        }
        for (size_t j = 0; j < model_codes.size(); ++j) {
            if (!seen[j] && same_language(code, model_codes[j])) {
                seen[j] = 1;
            }
        }
    }
    for (size_t j = 0; j < seen.size(); ++j) {
        if (seen[j]) {
            out.push_back(static_cast<int>(j));
        }
    }
    return out;
}

int resolve_fallback(const std::vector<std::string> & model_codes,
                     const std::vector<int> &         allowed_idx,
                     const transcribe_run_params *    params) {
    if (params == nullptr || !has_text(params->fallback_language)) {
        return -1;
    }
    // An exact code wins over a primary-subtag match ("es-US" over "es-ES").
    for (const int j : allowed_idx) {
        if (model_codes[static_cast<size_t>(j)] == params->fallback_language) {
            return j;
        }
    }
    for (const int j : allowed_idx) {
        if (same_language(params->fallback_language, model_codes[static_cast<size_t>(j)])) {
            return j;
        }
    }
    return -1;
}

float min_mass(const transcribe_run_params * params, float family_default) {
    if (params != nullptr && params->min_allowed_mass > 0.0f && std::isfinite(params->min_allowed_mass)) {
        return params->min_allowed_mass;
    }
    return family_default;
}

Pick pick(const float * scores, size_t n, const std::vector<int> & allowed_idx, int fallback, float threshold,
          bool too_short) {
    Pick p;
    if (allowed_idx.empty() || scores == nullptr || n == 0) {
        return p;
    }
    float max_all = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        max_all = std::max(max_all, scores[i]);
    }
    double total = 0.0;
    double in    = 0.0;
    int    best  = -1;
    for (size_t i = 0; i < n; ++i) {
        total += std::isfinite(max_all) ? std::exp(static_cast<double>(scores[i]) - max_all) : 0.0;
    }
    for (const int j : allowed_idx) {
        if (j < 0 || static_cast<size_t>(j) >= n) {
            continue;
        }
        in += std::isfinite(max_all) ? std::exp(static_cast<double>(scores[j]) - max_all) : 0.0;
        if (best < 0 || scores[j] > scores[best]) {
            best = j;
        }
    }
    if (best < 0) {
        return p;
    }
    p.index = best;
    p.mass  = total > 0.0 ? static_cast<float>(in / total) : 0.0f;
    if ((too_short || p.mass < threshold) && fallback >= 0) {
        p.index     = fallback;
        p.fell_back = true;
    }
    return p;
}

// ---------------------------------------------------------------------------
// Writing systems
// ---------------------------------------------------------------------------

namespace {

struct Range {
    uint32_t lo;
    uint32_t hi;
    uint32_t script;
};

// Letter-bearing blocks, sorted by lo. Common punctuation, symbols, digits
// and combining marks inside these blocks are filtered out by is_letter().
constexpr Range k_ranges[] = {
    { 0x0041,  0x005A,  kLatin      },
    { 0x0061,  0x007A,  kLatin      },
    { 0x00AA,  0x00AA,  kLatin      },
    { 0x00BA,  0x00BA,  kLatin      },
    { 0x00C0,  0x024F,  kLatin      },
    { 0x0250,  0x02AF,  kLatin      },  // IPA
    { 0x0370,  0x03FF,  kGreek      },
    { 0x0400,  0x052F,  kCyrillic   },
    { 0x0531,  0x058F,  kArmenian   },
    { 0x0591,  0x05FF,  kHebrew     },
    { 0x0600,  0x06FF,  kArabic     },
    { 0x0750,  0x077F,  kArabic     },
    { 0x0780,  0x07BF,  kThaana     },
    { 0x0870,  0x08FF,  kArabic     },
    { 0x0900,  0x097F,  kDevanagari },
    { 0x0980,  0x09FF,  kBengali    },
    { 0x0A00,  0x0A7F,  kGurmukhi   },
    { 0x0A80,  0x0AFF,  kGujarati   },
    { 0x0B00,  0x0B7F,  kOriya      },
    { 0x0B80,  0x0BFF,  kTamil      },
    { 0x0C00,  0x0C7F,  kTelugu     },
    { 0x0C80,  0x0CFF,  kKannada    },
    { 0x0D00,  0x0D7F,  kMalayalam  },
    { 0x0D80,  0x0DFF,  kSinhala    },
    { 0x0E00,  0x0E7F,  kThai       },
    { 0x0E80,  0x0EFF,  kLao        },
    { 0x0F00,  0x0FFF,  kTibetan    },
    { 0x1000,  0x109F,  kMyanmar    },
    { 0x10A0,  0x10FF,  kGeorgian   },
    { 0x1100,  0x11FF,  kHangul     },
    { 0x1200,  0x139F,  kEthiopic   },
    { 0x1780,  0x17FF,  kKhmer      },
    { 0x19E0,  0x19FF,  kKhmer      },
    { 0x1C80,  0x1C8F,  kCyrillic   },
    { 0x1C90,  0x1CBF,  kGeorgian   },
    { 0x1D00,  0x1DBF,  kLatin      },  // phonetic extensions
    { 0x1E00,  0x1EFF,  kLatin      },
    { 0x1F00,  0x1FFF,  kGreek      },
    { 0x2C60,  0x2C7F,  kLatin      },
    { 0x2D00,  0x2D2F,  kGeorgian   },
    { 0x2D80,  0x2DDF,  kEthiopic   },
    { 0x2DE0,  0x2DFF,  kCyrillic   },
    { 0x2E80,  0x2FDF,  kHan        },
    { 0x3005,  0x3007,  kHan        },
    { 0x3021,  0x3029,  kHan        },
    { 0x3038,  0x303B,  kHan        },
    { 0x3041,  0x309F,  kHiragana   },
    { 0x30A1,  0x30FF,  kKatakana   },
    { 0x3131,  0x318F,  kHangul     },
    { 0x31F0,  0x31FF,  kKatakana   },
    { 0x3400,  0x4DBF,  kHan        },
    { 0x4E00,  0x9FFF,  kHan        },
    { 0xA640,  0xA69F,  kCyrillic   },
    { 0xA720,  0xA7FF,  kLatin      },
    { 0xA8E0,  0xA8FF,  kDevanagari },
    { 0xA960,  0xA97F,  kHangul     },
    { 0xAB30,  0xAB6F,  kLatin      },
    { 0xAC00,  0xD7FF,  kHangul     },
    { 0xF900,  0xFAFF,  kHan        },
    { 0xFB00,  0xFB06,  kLatin      },
    { 0xFB13,  0xFB17,  kArmenian   },
    { 0xFB1D,  0xFB4F,  kHebrew     },
    { 0xFB50,  0xFDFF,  kArabic     },
    { 0xFE70,  0xFEFF,  kArabic     },
    { 0xFF21,  0xFF3A,  kLatin      },
    { 0xFF41,  0xFF5A,  kLatin      },
    { 0xFF66,  0xFF9F,  kKatakana   },
    { 0xFFA0,  0xFFDC,  kHangul     },
    { 0x20000, 0x323AF, kHan        },
};

// Letters (and syllabic marks that only occur inside words of their
// script) - everything else is script-neutral. A code point inside a
// script block counts unless it is a digit, punctuation, symbol or space,
// so Indic vowel signs and Hebrew points still count for their script.
bool is_neutral_in_block(uint32_t cpt) {
    // ASCII and Latin-1 non-letters.
    if (cpt < 0x00C0) {
        return !((cpt >= 'A' && cpt <= 'Z') || (cpt >= 'a' && cpt <= 'z') || cpt == 0xAA || cpt == 0xBA);
    }
    if (cpt == 0xD7 || cpt == 0xF7) {
        return true;  // multiplication / division signs
    }
    // Greek and Coptic: keraia/ano teleia/question mark-like signs.
    if (cpt == 0x037E || cpt == 0x0384 || cpt == 0x0385 || cpt == 0x0387) {
        return true;
    }
    // Arabic: comma, semicolon, question mark, Arabic-Indic digits, percent.
    if (cpt == 0x060C || cpt == 0x061B || cpt == 0x061F || (cpt >= 0x0660 && cpt <= 0x066D) ||
        (cpt >= 0x06F0 && cpt <= 0x06F9) || cpt == 0x06D4) {
        return true;
    }
    // Devanagari danda / double danda (shared by many Indic scripts).
    if (cpt == 0x0964 || cpt == 0x0965) {
        return true;
    }
    // Hebrew punctuation (maqaf, paseq, sof pasuq, geresh/gershayim).
    if (cpt == 0x05BE || cpt == 0x05C0 || cpt == 0x05C3 || cpt == 0x05F3 || cpt == 0x05F4) {
        return true;
    }
    // Indic/SE Asian digits: the 0x?6-0x?F tail of each 128-block from
    // Devanagari through Malayalam, plus Thai/Lao/Tibetan/Myanmar/Khmer.
    if (cpt >= 0x0966 && cpt <= 0x0D7F) {
        const uint32_t off = cpt & 0x7F;
        if (off >= 0x66 && off <= 0x6F) {
            return true;
        }
    }
    if ((cpt >= 0x0E50 && cpt <= 0x0E59) || (cpt >= 0x0ED0 && cpt <= 0x0ED9) || (cpt >= 0x0F20 && cpt <= 0x0F33) ||
        (cpt >= 0x1040 && cpt <= 0x1049) || (cpt >= 0x17E0 && cpt <= 0x17E9)) {
        return true;
    }
    // Fullwidth forms that are not letters live outside the listed ranges.
    return false;
}

// Minimal non-throwing UTF-8 decoder: returns false at the end, skips
// invalid bytes.
bool next_cpt(std::string_view s, size_t & i, uint32_t & cpt) {
    while (i < s.size()) {
        const auto b0 = static_cast<unsigned char>(s[i]);
        int        len;
        uint32_t   c;
        if (b0 < 0x80) {
            len = 1;
            c   = b0;
        } else if ((b0 & 0xE0) == 0xC0) {
            len = 2;
            c   = b0 & 0x1F;
        } else if ((b0 & 0xF0) == 0xE0) {
            len = 3;
            c   = b0 & 0x0F;
        } else if ((b0 & 0xF8) == 0xF0) {
            len = 4;
            c   = b0 & 0x07;
        } else {
            ++i;
            continue;
        }
        if (i + static_cast<size_t>(len) > s.size()) {
            i = s.size();
            return false;
        }
        bool ok = true;
        for (int k = 1; k < len; ++k) {
            const auto b = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
            if ((b & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            c = (c << 6) | (b & 0x3F);
        }
        if (!ok) {
            ++i;
            continue;
        }
        i += static_cast<size_t>(len);
        cpt = c;
        return true;
    }
    return false;
}

struct LanguageScripts {
    const char * code;
    uint32_t     scripts;
};

// Canonical primary subtag -> scripts. Covers every language a transcribe.cpp
// ASR model advertises today; Latin-script languages are listed so they are
// "known" (Latin is always allowed anyway).
constexpr LanguageScripts k_languages[] = {
    { "af",  kLatin                         },
    { "am",  kEthiopic                      },
    { "ar",  kArabic                        },
    { "as",  kBengali                       },
    { "az",  kLatin | kCyrillic             },
    { "ba",  kCyrillic                      },
    { "be",  kCyrillic                      },
    { "bg",  kCyrillic                      },
    { "bn",  kBengali                       },
    { "bo",  kTibetan                       },
    { "br",  kLatin                         },
    { "bs",  kLatin | kCyrillic             },
    { "ca",  kLatin                         },
    { "ceb", kLatin                         },
    { "ckb", kArabic                        },
    { "co",  kLatin                         },
    { "cs",  kLatin                         },
    { "cy",  kLatin                         },
    { "da",  kLatin                         },
    { "de",  kLatin                         },
    { "dv",  kThaana                        },
    { "el",  kGreek                         },
    { "en",  kLatin                         },
    { "eo",  kLatin                         },
    { "es",  kLatin                         },
    { "et",  kLatin                         },
    { "eu",  kLatin                         },
    { "fa",  kArabic                        },
    { "fi",  kLatin                         },
    { "fo",  kLatin                         },
    { "fr",  kLatin                         },
    { "fy",  kLatin                         },
    { "ga",  kLatin                         },
    { "gd",  kLatin                         },
    { "gl",  kLatin                         },
    { "gu",  kGujarati                      },
    { "ha",  kLatin                         },
    { "haw", kLatin                         },
    { "he",  kHebrew                        },
    { "hi",  kDevanagari                    },
    { "hr",  kLatin                         },
    { "ht",  kLatin                         },
    { "hu",  kLatin                         },
    { "hy",  kArmenian                      },
    { "id",  kLatin                         },
    { "ig",  kLatin                         },
    { "is",  kLatin                         },
    { "it",  kLatin                         },
    { "ja",  kHan | kHiragana | kKatakana   },
    { "jv",  kLatin                         },
    { "ka",  kGeorgian                      },
    { "kk",  kCyrillic                      },
    { "km",  kKhmer                         },
    { "kn",  kKannada                       },
    { "ko",  kHangul | kHan                 },
    { "ku",  kLatin | kArabic               },
    { "ky",  kCyrillic                      },
    { "la",  kLatin                         },
    { "lb",  kLatin                         },
    { "ln",  kLatin                         },
    { "lo",  kLao                           },
    { "lt",  kLatin                         },
    { "lv",  kLatin                         },
    { "mg",  kLatin                         },
    { "mi",  kLatin                         },
    { "mk",  kCyrillic                      },
    { "ml",  kMalayalam                     },
    { "mn",  kCyrillic                      },
    { "mr",  kDevanagari                    },
    { "ms",  kLatin                         },
    { "mt",  kLatin                         },
    { "my",  kMyanmar                       },
    { "ne",  kDevanagari                    },
    { "nl",  kLatin                         },
    { "nn",  kLatin                         },
    { "no",  kLatin                         },
    { "ny",  kLatin                         },
    { "oc",  kLatin                         },
    { "or",  kOriya                         },
    { "pa",  kGurmukhi | kArabic            },
    { "pl",  kLatin                         },
    { "ps",  kArabic                        },
    { "pt",  kLatin                         },
    { "ro",  kLatin                         },
    { "ru",  kCyrillic                      },
    { "sa",  kDevanagari                    },
    { "sd",  kArabic                        },
    { "si",  kSinhala                       },
    { "sk",  kLatin                         },
    { "sl",  kLatin                         },
    { "sn",  kLatin                         },
    { "so",  kLatin                         },
    { "sq",  kLatin                         },
    { "sr",  kCyrillic | kLatin             },
    { "su",  kLatin                         },
    { "sv",  kLatin                         },
    { "sw",  kLatin                         },
    { "ta",  kTamil                         },
    { "te",  kTelugu                        },
    { "tg",  kCyrillic                      },
    { "th",  kThai                          },
    { "ti",  kEthiopic                      },
    { "tk",  kLatin                         },
    { "tl",  kLatin                         },
    { "tr",  kLatin                         },
    { "tt",  kCyrillic                      },
    { "ug",  kArabic                        },
    { "uk",  kCyrillic                      },
    { "ur",  kArabic                        },
    { "uz",  kLatin | kCyrillic             },
    { "vi",  kLatin                         },
    { "wo",  kLatin                         },
    { "xh",  kLatin                         },
    { "yi",  kHebrew                        },
    { "yo",  kLatin                         },
    { "yue", kHan                           },
    { "zh",  kHan                           },
    { "zu",  kLatin                         },
};

}  // namespace

uint32_t script_of(uint32_t cpt) {
    if (is_neutral_in_block(cpt)) {
        return 0;
    }
    // Binary search the sorted ranges.
    size_t lo = 0;
    size_t hi = sizeof(k_ranges) / sizeof(k_ranges[0]);
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cpt < k_ranges[mid].lo) {
            hi = mid;
        } else if (cpt > k_ranges[mid].hi) {
            lo = mid + 1;
        } else {
            return k_ranges[mid].script;
        }
    }
    // Outside every script block: general punctuation, symbols, CJK
    // punctuation, combining diacritics, emoji... are script-neutral. The
    // remaining letter-bearing blocks belong to scripts no language here
    // uses.
    if ((cpt >= 0x0300 && cpt <= 0x036F) || (cpt >= 0x2000 && cpt <= 0x2BFF) || (cpt >= 0x3000 && cpt <= 0x303F) ||
        (cpt >= 0xFE00 && cpt <= 0xFE6F) || (cpt >= 0xFF00 && cpt <= 0xFF20) || (cpt >= 0xFF3B && cpt <= 0xFF40) ||
        (cpt >= 0xFF5B && cpt <= 0xFF65) || (cpt >= 0xFFE0 && cpt <= 0xFFFF) || (cpt >= 0x1F000 && cpt <= 0x1FFFF) ||
        (cpt >= 0x1AB0 && cpt <= 0x1AFF) || (cpt >= 0x1DC0 && cpt <= 0x1DFF) || (cpt >= 0x20D0 && cpt <= 0x20FF) ||
        (cpt >= 0x02B0 && cpt <= 0x02FF) || cpt >= 0xE0000 || (cpt >= 0xE000 && cpt <= 0xF8FF) ||
        (cpt >= 0x30FB && cpt <= 0x30FC)) {
        return 0;
    }
    return kOther;
}

uint32_t scripts_of(std::string_view text) {
    uint32_t out = 0;
    size_t   i   = 0;
    uint32_t cpt = 0;
    while (next_cpt(text, i, cpt)) {
        out |= script_of(cpt);
    }
    return out;
}

uint32_t scripts_for_language(std::string_view code) {
    const std::string c = canonical(code);
    for (const auto & e : k_languages) {
        if (c == e.code) {
            return e.scripts;
        }
    }
    return 0;
}

uint32_t allowed_scripts(const transcribe_run_params * params) {
    if (!requested(params)) {
        return 0;
    }
    uint32_t out = k_always_allowed;
    for (int32_t i = 0; i < params->n_allowed_languages; ++i) {
        const char * code = params->allowed_languages[i];
        if (!has_text(code)) {
            continue;
        }
        const uint32_t s = scripts_for_language(code);
        if (s == 0) {
            return 0;
        }
        out |= s;
    }
    return out;
}

int ScriptMask::argmax(const float * logits, int n) const {
    int   best   = -1;
    float best_v = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (!ok(i)) {
            continue;
        }
        if (best < 0 || logits[i] > best_v) {
            best   = i;
            best_v = logits[i];
        }
    }
    return best < 0 ? 0 : best;
}

}  // namespace transcribe::allowed
