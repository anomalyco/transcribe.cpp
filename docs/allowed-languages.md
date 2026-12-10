# Allowed languages

`transcribe_run_params::allowed_languages` (CLI `--allowed-languages en,es`)
limits autodetection to the languages the speaker actually uses. It only
applies when no `language` hint is given. Without it, a model on auto can
pick a language nobody spoke: a short English clip transcribed in Cyrillic,
Hindi written as Urdu.

How a model applies the list is `transcribe_capabilities::allowed_languages_mode`:

| Mode | Families | What happens |
|---|---|---|
| `PICK` | Whisper (multilingual), Cohere Transcribe 2 (`cohere_v2`), Qwen3-ASR | The model's own language decision is restricted to the list, then the run decodes exactly as if that language were the hint. |
| `SCRIPT` | Parakeet (every variant, including Nemotron 3.5 on auto), Granite Speech 5 CTC | Output tokens with letters from a writing system none of the listed languages uses are masked. |
| `NONE` | everything else | The list is ignored. |

Codes match the model's own codes by primary subtag, case-insensitively:
`"en-US"` selects Whisper's `"en"`, `"es"` selects every `es-*` locale.
Legacy aliases fold together (`iw`/`he`, `jw`/`jv`, `in`/`id`,
`nb`/`no`, `fil`/`tl`). A code the model does not know is ignored, not an
error, so one user list can go to every model. A PICK model that knows none of
the listed codes runs plain auto.

## PICK

The model scores its languages the way it already does on auto:

- **Whisper**: the detection pass (one decoder step after
  `<|startoftranscript|>`) over its language tokens. Already part of auto, so
  the restriction costs nothing.
- **Cohere Transcribe 2**: the prompt's language slot (normally
  `<|unklang|>` on auto). The prefill's logits at the slot score the 14
  prompt languages; the run then prefills again with the chosen language token,
  reusing the cross-attention K/V (about one extra decoder prefill).
- **Qwen3-ASR**: the "language {Name}<asr_text>" prefix the model writes on
  auto. The prompt is seeded with the prefix every name shares, the next-token
  logits score each name (and "None", the model's no-speech answer), and the
  chosen name is forced. When "None" wins unrestricted, it is kept, as on plain
  auto, so silence still transcribes as nothing instead of a forced language.

The choice is the best allowed language. Its evidence is the **allowed mass**:
the softmax over every language the model scores, summed over the allowed ones
(`transcribe_language_allowed_mass`). Below `min_allowed_mass` (or for audio
under 250 ms) the run uses `fallback_language` instead, when one is given and
listed, and reports `transcribe_language_fell_back`. Defaults:

| Family | Default `min_allowed_mass` |
|---|---|
| whisper | 0.7 |
| cohere_v2 | 0.9 |
| qwen3_asr | 0.9 |

`transcribe_detected_language` reports the chosen code. Cohere Transcribe 2
now also reports a language on plain auto (the language slot's argmax); its
decoding and transcript on plain auto are unchanged.

### Measured

76 synthetic clips (macOS `say`, en/es/de/fr/it/pt, 0.5 to 10 s, plus 4
Spanish/English code-switched clips), Apple M5 Max, Q8_0 models.

| | Whisper large-v3-turbo | Cohere 2 Nano | Qwen3-ASR 0.6B |
|---|---|---|---|
| Pick with {en, L}, short / medium / long | 49/51, 51/51, 34/34 | 50/51, 51/51, 34/34 | 50/51, 49/51, 34/34 |
| Pick with {en, es, pt} on en/es/pt clips | 47/48 | 48/48 | 47/48 |
| Code-switched clips with {en, es} | 4/4 es | 4/4 es | 4/4 es |
| Out-of-list (de/fr/it, 40 trials) flagged at the default threshold, {en, es} | 40/40 | 40/40 | 40/40 |
| In-list clips kept at the default threshold, {en, es} | 32/32 | 32/32 | 31/32 |
| Transcript equals the hint's when the pick is right | 138/138 | 139/139 | 137/137 |
| Batch equals single runs (pick and mass) | 76/76 | 76/76 | 76/76 |

The misses are clips the model itself hears as another language (German
"Ja, klar" as English; a French clip with an English loanword).

## SCRIPT

Each language maps to its writing systems (`ru` Cyrillic, `ja` Han +
Hiragana + Katakana, `ko` Hangul + Han, `sr` Cyrillic + Latin, ...). A
token is masked when any of its letters belongs to a writing system outside
the union of the listed languages' systems. Latin is never masked (brand
names, code and loanwords occur in every language's transcripts), and neither
are digits, punctuation, symbols, whitespace or letters of scripts the table
does not know. If any listed code has no known writing system the mask is off
for that run.

The mask only changes the token argmax of the greedy decoders (TDT, RNN-T,
CTC, streaming, and the greedy backbone of vocabulary-tree decoding;
vocabulary terms themselves are never masked). When every heard token is
allowed, output is byte-identical to a run without the list.

### Measured

| | Parakeet TDT 0.6B v3 |
|---|---|
| Short English clips (4830: 46 words/names x 35 `say` voices x clean/noisy/quiet) with Cyrillic/Greek/CJK output on auto | 11 |
| ... with `{en, es}` | 0 |
| Clips whose auto output was all Latin, unchanged with `{en, es}` | 4819/4819 |
| The 76 clips with `{en, es}` / `{en, es, de, fr, it, pt}` unchanged | 76/76, 76/76 |

Parakeet Ultra, Nemotron 3.5 ASR (auto) and Granite Speech 5 CTC: the 76
clips are unchanged with `{en, es}` (76/76 each, single and batch).

Speech actually in a masked script comes out as Latin approximations or
nothing (Russian speech with `{en, es}`: empty on Parakeet v3, punctuation
on Nemotron). That is the point of the list; add the language to keep it.
