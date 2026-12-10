//! [`RunOptions`]: the per-run parameters of `transcribe_cpp::Session::run`,
//! `run_batch` and `stream`.

use crate::family::RunExtension;
use crate::types::{Diarize, Itn, Pnc, Task, TimestampKind, TranscriptStyle};

/// Per-run parameters.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct RunOptions {
    pub task: Task,
    pub timestamps: TimestampKind,
    pub pnc: Pnc,
    pub itn: Itn,
    pub diarize: Diarize,
    /// Verbatim or clean transcript (`Feature::TranscriptStyle`; a non-default
    /// value logs a warning elsewhere and the model's default is used).
    pub transcript_style: TranscriptStyle,
    /// Source language hint (ISO code), or `None` to autodetect.
    pub language: Option<String>,
    /// Target language for translation, or `None`.
    pub target_language: Option<String>,
    /// Keep special vocab tags (e.g. `<|...|>`) in the returned text.
    pub keep_special_tags: bool,
    /// Speculative-decode draft length. `-1` = family default, `0` = disabled.
    pub spec_k_drafts: i32,
    /// Optional family-specific run extension (e.g. whisper decode knobs).
    pub family: Option<RunExtension>,
    /// Custom terms in priority order, formatted per family
    /// (`Feature::Vocabulary`; ignored with a warning elsewhere).
    pub vocabulary: Vec<String>,
    /// Context text under `Task::Transcribe`/`Translate`
    /// (`Feature::ContextPrompt`); the required instruction under
    /// `Task::Instruct`.
    pub prompt: Option<String>,
    /// Transcript text the model continues from (`Feature::TranscriptPrefix`;
    /// an error elsewhere, and in batch and streaming runs). `text` holds only
    /// the continuation; `raw_text` leads with the prefix.
    pub prefix: Option<String>,
    /// The languages the speaker uses, e.g. `["en", "es"]`. Only applies
    /// without a `language` hint; `None` (or empty) = no restriction. How a
    /// model applies it is `Capabilities::allowed_languages`. Codes match the
    /// model's by primary subtag (`"en-US"` selects `"en"`, `"es"` selects
    /// `"es-ES"`); codes a model does not know are ignored, so the same list
    /// can go to every model.
    pub allowed_languages: Option<Vec<String>>,
    /// [`AllowedLanguages::Pick`] only: the language to use when the model's
    /// evidence for the listed languages is below `min_allowed_mass` or the
    /// audio is under 250 ms. Ignored unless it is one of the listed languages
    /// the model knows. `None` keeps the best listed language.
    pub fallback_language: Option<String>,
    /// [`AllowedLanguages::Pick`] only: the allowed-mass threshold in (0, 1]
    /// below which `fallback_language` is used. `None` = the model's default.
    pub min_allowed_mass: Option<f32>,
}

impl Default for RunOptions {
    fn default() -> Self {
        RunOptions {
            task: Task::Transcribe,
            timestamps: TimestampKind::Auto,
            pnc: Pnc::Default,
            itn: Itn::Default,
            diarize: Diarize::Default,
            transcript_style: TranscriptStyle::Default,
            language: None,
            target_language: None,
            keep_special_tags: false,
            spec_k_drafts: -1,
            family: None,
            vocabulary: Vec::new(),
            prompt: None,
            prefix: None,
            allowed_languages: None,
            fallback_language: None,
            min_allowed_mass: None,
        }
    }
}
