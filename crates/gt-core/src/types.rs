use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Supported CJK source languages (primary specialization).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceLang {
    Ja,
    Zh,
    Ko,
}

impl SourceLang {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ja => "ja",
            Self::Zh => "zh",
            Self::Ko => "ko",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Ja => "Japanese",
            Self::Zh => "Chinese",
            Self::Ko => "Korean",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ja" | "jp" | "jpn" | "japanese" => Some(Self::Ja),
            "zh" | "cn" | "chs" | "cht" | "chinese" => Some(Self::Zh),
            "ko" | "kr" | "kor" | "korean" => Some(Self::Ko),
            _ => None,
        }
    }
}

/// Exclusive target languages: English (primary) and Brazilian Portuguese.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TargetLang {
    #[serde(rename = "en")]
    En,
    #[serde(rename = "pt-BR")]
    PtBr,
}

impl TargetLang {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::PtBr => "pt-BR",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::PtBr => "Brazilian Portuguese (PT-BR)",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "en" | "en-us" | "en-gb" | "english" => Some(Self::En),
            "pt" | "pt-br" | "pt_br" | "portuguese" => Some(Self::PtBr),
            _ => None,
        }
    }
}

/// Knowledge inheritance layer: shared across a franchise/series or local to a game.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KnowledgeScope {
    Series,
    #[default]
    Game,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeriesMeta {
    pub slug: String,
    pub name: String,
    pub source_lang: SourceLang,
    pub target_langs: Vec<TargetLang>,
    pub description: String,
    pub games: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectMeta {
    pub slug: String,
    pub name: String,
    pub series_slug: Option<String>,
    pub series_db_path: Option<String>,
    pub source_lang: SourceLang,
    pub target_langs: Vec<TargetLang>,
    pub source_dir: String,
    pub docs_dir: String,
    pub backup_dir: Option<String>,
    pub creative_direction_approved: bool,
    pub cost_approved: bool,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneCategory {
    Cutscene,
    Dialogue,
    Ui,
    System,
    Graphic,
}

impl SceneCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cutscene => "cutscene",
            Self::Dialogue => "dialogo",
            Self::Ui => "ui",
            Self::System => "sistema",
            Self::Graphic => "grafico",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneLine {
    pub line_id: String,
    pub speaker_id: Option<String>,
    pub source: String,
    /// Text-box index inside the scene; preserves comedic/dramatic click pacing.
    pub box_index: u32,
    pub max_px: Option<u32>,
    pub max_lines: Option<u32>,
    pub tags: Vec<String>,
    pub notes: Option<String>,
    #[serde(default)]
    pub locked_by_user: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scene {
    pub id: String,
    pub file_path: String,
    pub order_index: u32,
    pub arc_id: Option<String>,
    pub category: SceneCategory,
    /// High-impact scene (opening, climax, major cutscene, poem, tough pun) -> role.master.
    pub is_key_scene: bool,
    pub lines: Vec<SceneLine>,
    pub source_blake3: String,
    pub state_by_lang: BTreeMap<TargetLang, SceneState>,
}

impl Scene {
    pub fn char_count(&self) -> usize {
        self.lines.iter().map(|l| l.source.chars().count()).sum()
    }

    pub fn unique_speakers(&self) -> Vec<String> {
        let mut out = Vec::new();
        for l in &self.lines {
            if let Some(sp) = &l.speaker_id
                && !sp.is_empty()
                && !out.contains(sp)
            {
                out.push(sp.clone());
            }
        }
        out
    }
}

/// Strict anti-shortcut finite-state machine per scene & target language.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneState {
    Pending,
    Step1Done,
    Step2Done,
    LintFailed,
    LintPassed,
    Step3Done,
    Step4Conflict,
    Reviewed,
    Audited,
}

impl SceneState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pendente",
            Self::Step1Done => "passo1_ok",
            Self::Step2Done => "passo2_ok",
            Self::LintFailed => "lint_falhou",
            Self::LintPassed => "lint_ok",
            Self::Step3Done => "passo3_ok",
            Self::Step4Conflict => "conflito_p4",
            Self::Reviewed => "revisado",
            Self::Audited => "auditado",
        }
    }
}

/// Emotional beat shift inside a scene (anti-monotony).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmotionalBeat {
    pub start_line_id: String,
    pub end_line_id: String,
    pub mood: String,
    pub pacing_hint: String,
}

/// CJK-specific structural resolution captured once in Step 1.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CjkLineNote {
    pub line_id: String,
    pub resolved_subject: Option<String>,
    pub addressee: Option<String>,
    pub register_level: Option<String>,
    /// Explicitly flags sudden politeness/register switches (e.g. jondaetmal -> banmal, keigo drop).
    pub register_shift: Option<String>,
    pub idiom_or_pun: Option<String>,
    pub subtext: Option<String>,
}

/// Step 1 — Fidelity & CJK structural analysis (shared across EN and PT-BR).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step1Fidelity {
    pub scene_id: String,
    pub source_lang: SourceLang,
    pub summary: String,
    pub tone_profile: String,
    #[serde(default)]
    pub beats: Vec<EmotionalBeat>,
    /// Facts, intent, irony direction, foreshadowing that Step 2 MUST NEVER violate.
    #[serde(default)]
    pub invariants: Vec<String>,
    #[serde(default)]
    pub cjk_notes: Vec<CjkLineNote>,
    pub model_used: String,
    #[serde(default = "Utc::now")]
    pub created_at: DateTime<Utc>,
}

/// Step 2 — Literary localization for one target language.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step2Localization {
    pub scene_id: String,
    pub target_lang: TargetLang,
    pub lines: BTreeMap<String, String>,
    #[serde(default)]
    pub translator_notes: Option<String>,
    pub model_used: String,
    #[serde(default = "default_attempt")]
    pub attempt: u32,
    #[serde(default = "Utc::now")]
    pub created_at: DateTime<Utc>,
}

fn default_attempt() -> u32 {
    1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IssueSeverity {
    Error,
    Warning,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LintIssue {
    pub line_id: String,
    pub code: String,
    pub severity: IssueSeverity,
    pub message: String,
    pub suggestion: Option<String>,
}

/// Deterministic 0-token Rust validation run between Step 2 and Step 3.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LintReport {
    pub scene_id: String,
    pub target_lang: TargetLang,
    pub passed: bool,
    pub hard_errors: Vec<LintIssue>,
    pub style_warnings: Vec<LintIssue>,
    pub failing_line_ids: Vec<String>,
    pub checked_at: DateTime<Utc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditIssue {
    pub line_id: String,
    pub kind: String,
    pub detail: String,
    pub blocks_approval: bool,
}

/// Step 3 — Technical & fidelity audit (role.fast).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step3Audit {
    pub scene_id: String,
    pub target_lang: TargetLang,
    pub approved: bool,
    pub has_real_conflict: bool,
    #[serde(default)]
    pub issues: Vec<AuditIssue>,
    pub summary: String,
    pub model_used: String,
    #[serde(default = "Utc::now")]
    pub created_at: DateTime<Utc>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlindVote {
    pub voter_role: String,
    pub model_used: String,
    pub chosen_lines: BTreeMap<String, String>,
    pub rationale: String,
}

/// Step 4 — Blind 3-vote tie-breaker (2x writer + 1x master), triggered only on real conflict.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step4Tiebreak {
    pub scene_id: String,
    pub target_lang: TargetLang,
    pub votes: Vec<BlindVote>,
    pub winning_lines: BTreeMap<String, String>,
    #[serde(default)]
    pub needs_user_decision: bool,
    #[serde(default = "Utc::now")]
    pub created_at: DateTime<Utc>,
}

/// Localization Bible & unique literary DNA per game (or shared across a series).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BibleData {
    pub tone_overview: String,
    pub era_setting: String,
    pub core_themes: Vec<String>,
    pub leitmotifs: Vec<String>,
    pub arc_tones: BTreeMap<String, String>,
    pub prose_guidelines: String,
    /// Aesthetic anchors preventing generic AI voice (e.g. "restrained gothic", "dry noir").
    pub style_anchors: Vec<String>,
    pub forbidden_anachronisms_en: Vec<String>,
    pub forbidden_anachronisms_pt: Vec<String>,
    pub custom_slop_blacklist_en: Vec<String>,
    pub custom_slop_blacklist_pt: Vec<String>,
    pub en_contractions_policy: String,
    #[serde(default)]
    pub pt_register_policy: String,
    pub cjk_honorifics_policy: String,
    pub technical_rules: String,
}

/// Aligned multi-language glossary term (EN + PT-BR).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlossaryEntry {
    pub source: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub en: String,
    pub pt_br: String,
    pub category: String,
    pub notes: String,
    #[serde(default)]
    pub locked_by_user: bool,
    #[serde(default)]
    pub scope: KnowledgeScope,
}

/// Character voice profile with verifiable traits and signature lines.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub speaker_id: String,
    pub display_name_en: String,
    pub display_name_pt: String,
    pub formality: String,
    pub vocabulary: String,
    pub cadence: String,
    pub verbal_tics: Vec<String>,
    /// CJK first/second-person pronouns and speech styles (e.g., ore/boku/watashi, Kansai-ben, banmal).
    pub pronouns_cjk: String,
    pub uses_en_contractions: Option<bool>,
    #[serde(default)]
    pub signature_lines_en: Vec<String>,
    #[serde(default)]
    pub signature_lines_pt: Vec<String>,
    pub notes: String,
    #[serde(default)]
    pub locked_by_user: bool,
    #[serde(default)]
    pub scope: KnowledgeScope,
    /// Grammatical gender for Romance agreement in PT-BR (`"masculine"`, `"feminine"`, `"neutral"`, `"unknown"`).
    #[serde(default)]
    pub grammatical_gender: Option<String>,
    /// Whether colloquial PT-BR oral reductions (`pra`, `tá`, `né`) are natural for this voice.
    #[serde(default)]
    pub uses_pt_oral_reductions: Option<bool>,
}

/// Dynamic speaker-to-speaker relationship edge versioned by story arc.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationEdge {
    pub from_speaker: String,
    pub to_speaker: String,
    /// `"default"` or a specific `arc_id` (e.g. `"arc_03_betrayal"`).
    pub arc_id: String,
    pub tone: String,
    pub address_en: String,
    pub address_pt: String,
    pub notes: String,
    /// Structured 2nd-person pronoun regime in PT-BR (`"tu_strict"`, `"tu_colloquial_3p"`, `"voce"`, `"senhor_a"`, `"vossa_merce"`).
    #[serde(default)]
    pub pt_address_pronoun: Option<String>,
}

/// Multi-agent claim lease preventing parallel subagents from pulling the exact same scene step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneLease {
    pub task_key: String,
    pub scene_id: String,
    pub step: String,
    pub target_lang: Option<TargetLang>,
    pub agent_id: String,
    pub expires_at_ms: i64,
}

/// User-approved Gold Standard calibration scene ("Cena-Farol").
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GoldSample {
    pub id: String,
    pub mood_tag: String,
    pub scene_id: Option<String>,
    pub source_excerpt: String,
    pub en_gold: String,
    pub pt_br_gold: String,
    pub why_it_works: String,
    #[serde(default = "default_true")]
    pub approved_by_user: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallbackKind {
    Leitmotif,
    Foreshadowing,
    RunningGag,
    CrossGameEcho,
}

/// Narrative callback / foreshadowing entry ensuring exact echoing across scenes and sequels.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CallbackEntry {
    pub id: String,
    pub kind: CallbackKind,
    pub trigger_phrases: Vec<String>,
    pub origin_scene_id: String,
    pub canonical_en: String,
    pub canonical_pt_br: String,
    pub notes: String,
    #[serde(default)]
    pub scope: KnowledgeScope,
}

/// Graphic asset entry discovered during exhaustive scan (for Phase 2/3 texture pipeline).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphicAsset {
    pub path: String,
    pub format: String,
    pub size_bytes: u64,
    pub blake3: String,
    pub has_text: Option<bool>,
    pub status: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureFormat {
    Tim,
    Tm2,
    Png,
    Tga,
    Dds,
    Bmp,
    Webp,
    Jpeg,
    RawCarved,
    Unknown,
}

impl TextureFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tim => "tim",
            Self::Tm2 => "tm2",
            Self::Png => "png",
            Self::Tga => "tga",
            Self::Dds => "dds",
            Self::Bmp => "bmp",
            Self::Webp => "webp",
            Self::Jpeg => "jpeg",
            Self::RawCarved => "raw_carved",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OcrStage {
    #[default]
    None,
    PrefilterSkipped,
    Stage1Paddle,
    Stage2Vision,
    Manual,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureTypeId {
    #[default]
    T1Art,
    T1Wide169,
    T2UiFrame,
    T3SmallIcon,
    T4UiButtonsText,
    T5DenseHud,
    T6LogoWord,
    T7ProseCalligraphy,
    T8BitmapFont,
    Skip3d,
    Sprite,
}

impl TextureTypeId {
    pub fn as_code(self) -> &'static str {
        match self {
            Self::T1Art => "T1",
            Self::T1Wide169 => "T1-Wide",
            Self::T2UiFrame => "T2",
            Self::T3SmallIcon => "T3",
            Self::T4UiButtonsText => "T4",
            Self::T5DenseHud => "T5",
            Self::T6LogoWord => "T6",
            Self::T7ProseCalligraphy => "T7",
            Self::T8BitmapFont => "T8",
            Self::Skip3d => "3D",
            Self::Sprite => "Sprite",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "t1" | "t1_art" | "art" => Some(Self::T1Art),
            "t1-wide" | "t1_wide" | "t1_wide169" | "wide" | "16:9" | "outpaint" => {
                Some(Self::T1Wide169)
            }
            "t2" | "t2_ui_frame" | "frame" | "ui_frame" => Some(Self::T2UiFrame),
            "t3" | "t3_small_icon" | "icon" | "cursor" => Some(Self::T3SmallIcon),
            "t4" | "t4_ui_buttons_text" | "buttons" | "ui_text" => Some(Self::T4UiButtonsText),
            "t5" | "t5_dense_hud" | "hud" => Some(Self::T5DenseHud),
            "t6" | "t6_logo_word" | "logo" => Some(Self::T6LogoWord),
            "t7" | "t7_prose_calligraphy" | "prose" | "credits" => Some(Self::T7ProseCalligraphy),
            "t8" | "t8_bitmap_font" | "font" => Some(Self::T8BitmapFont),
            "3d" | "skip3d" | "skip_3d" => Some(Self::Skip3d),
            "sprite" | "sprites" | "skip_sprite" | "char_sprite" => Some(Self::Sprite),
            _ => None,
        }
    }

    pub fn default_engine(self) -> UpscaleEngine {
        match self {
            Self::T1Art | Self::T1Wide169 | Self::T2UiFrame | Self::T3SmallIcon | Self::T6LogoWord => {
                UpscaleEngine::Nb3
            }
            Self::T4UiButtonsText => UpscaleEngine::Nb3Translated,
            Self::T5DenseHud | Self::T7ProseCalligraphy | Self::T8BitmapFont => {
                UpscaleEngine::TrueType
            }
            Self::Skip3d => UpscaleEngine::Skip3d,
            Self::Sprite => UpscaleEngine::SkipSprite,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetRuntime {
    Iso,
    #[default]
    Emulator,
    Recomp,
}

impl TargetRuntime {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Iso => "iso",
            Self::Emulator => "emulator",
            Self::Recomp => "recomp",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "iso" | "1x" | "native" | "console" => Some(Self::Iso),
            "emulator" | "emu" | "duckstation" | "pcsx2" | "ppsspp" | "dolphin" | "hd" => {
                Some(Self::Emulator)
            }
            "recomp" | "recompilation" | "widescreen" | "16:9" | "psxrecomp" | "ps2recomp" => {
                Some(Self::Recomp)
            }
            _ => None,
        }
    }

    pub fn allows_outpaint_169(self) -> bool {
        matches!(self, Self::Recomp)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorLockMode {
    #[default]
    Auto,
    Off,
    Global,
    Wavelet,
    Strict,
}

impl ColorLockMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Global => "global",
            Self::Wavelet => "wavelet",
            Self::Strict => "strict",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "off" | "none" | "false" => Some(Self::Off),
            "global" | "reinhard" | "affine" => Some(Self::Global),
            "wavelet" | "local" | "oklab" => Some(Self::Wavelet),
            "strict" | "hard" | "gamut" => Some(Self::Strict),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileReusePolicy {
    #[default]
    WarnFirst,
    WarnLast,
    Average,
    Error,
}

impl TileReusePolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WarnFirst => "warn_first",
            Self::WarnLast => "warn_last",
            Self::Average => "average",
            Self::Error => "error",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "warn_first" | "first" | "warn" => Some(Self::WarnFirst),
            "warn_last" | "last" => Some(Self::WarnLast),
            "average" | "avg" | "blend" => Some(Self::Average),
            "error" | "strict" | "fail" => Some(Self::Error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscaleEngine {
    #[default]
    Nb3,
    Nb3Translated,
    TrueType,
    Skip3d,
    SkipSprite,
    Nb3CleanPlate,
    SdfFont,
}

impl UpscaleEngine {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nb3 => "nb3",
            Self::Nb3Translated => "nb3_translated",
            Self::TrueType => "truetype",
            Self::Skip3d => "skip_3d",
            Self::SkipSprite => "skip_sprite",
            Self::Nb3CleanPlate => "nb3_clean_plate",
            Self::SdfFont => "sdf_font",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nb3" => Some(Self::Nb3),
            "nb3_translated" | "hybrid" => Some(Self::Nb3Translated),
            "nb3_clean_plate" | "clean_plate" | "plate" => Some(Self::Nb3CleanPlate),
            "truetype" | "tier1_rust" | "rust" => Some(Self::TrueType),
            "sdf_font" | "sdf" | "bitmap_sdf" => Some(Self::SdfFont),
            "skip_3d" | "skip3d" | "colab" | "local" => Some(Self::Skip3d),
            "skip_sprite" | "sprite" | "sprites" => Some(Self::SkipSprite),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChromaMode {
    #[default]
    Opaque,
    Luma,
    Green,
    Magenta,
    Cyan,
    Blue,
}

impl ChromaMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Opaque => "opaque",
            Self::Luma => "luma",
            Self::Green => "green",
            Self::Magenta => "magenta",
            Self::Cyan => "cyan",
            Self::Blue => "blue",
        }
    }

    pub fn rgb(self) -> [u8; 3] {
        match self {
            Self::Opaque | Self::Luma => [0, 0, 0],
            Self::Green => [0, 255, 0],
            Self::Magenta => [255, 0, 255],
            Self::Cyan => [0, 255, 255],
            Self::Blue => [0, 0, 255],
        }
    }

    pub fn prompt_label(self) -> &'static str {
        match self {
            Self::Opaque => "OPAQUE",
            Self::Luma => "PURE BLACK (#000000)",
            Self::Green => "GREEN (#00FF00)",
            Self::Magenta => "MAGENTA (#FF00FF)",
            Self::Cyan => "CYAN (#00FFFF)",
            Self::Blue => "BLUE (#0000FF)",
        }
    }
}

/// Deterministic 0-token UV alignment, color fidelity, and alpha/chroma hygiene metrics.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UvQaMetrics {
    pub uv_iou: f32,
    pub bbox_shift_pct: f32,
    pub atst_noise_pixels: usize,
    pub chroma_residue_pixels: usize,
    pub status: String,
    #[serde(default)]
    pub uv_diff_path: Option<String>,
    #[serde(default)]
    pub center_mad_169: Option<f32>,
    #[serde(default)]
    pub color_delta_e: Option<f32>,
    #[serde(default)]
    pub color_delta_e_raw: Option<f32>,
    #[serde(default)]
    pub luma_bias: Option<f32>,
    #[serde(default)]
    pub chroma_ratio: Option<f32>,
    #[serde(default)]
    pub mask_residue_px: usize,
    #[serde(default)]
    pub seam_jump: Option<f32>,
    #[serde(default)]
    pub aligned_dx: i32,
    #[serde(default)]
    pub aligned_dy: i32,
    #[serde(default)]
    pub color_locked: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecreationTier {
    #[default]
    Unset,
    RustTypography,
    AiStudioNanoBanana,
    AntigravityNanoBanana,
    ColabHd,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutReviewStatus {
    #[default]
    Pending,
    Approved,
    Rejected,
}

impl LayoutReviewStatus {
    pub fn tsv_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Approved => "aprovado",
            Self::Rejected => "recusado",
        }
    }

    pub fn parse_tsv(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "aprovado" | "approved" | "ok" => Self::Approved,
            "recusado" | "rejected" | "reprovado" => Self::Rejected,
            _ => Self::Pending,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextBBox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub text: String,
    pub confidence: f32,
    #[serde(default)]
    pub vertical: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TileSlice {
    pub texture_id: String,
    pub file_path: String,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    #[serde(default)]
    pub src_x: u32,
    #[serde(default)]
    pub src_y: u32,
    #[serde(default)]
    pub src_w: u32,
    #[serde(default)]
    pub src_h: u32,
    #[serde(default)]
    pub flip_x: bool,
    #[serde(default)]
    pub flip_y: bool,
    #[serde(default)]
    pub rotate_deg: u16,
    #[serde(default)]
    pub layer: u16,
    #[serde(default)]
    pub anim_frame: Option<u16>,
    #[serde(default)]
    pub preserve_alpha: bool,
    #[serde(default)]
    pub z_order: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TileAssemblySpec {
    pub group_id: String,
    pub width: u32,
    pub height: u32,
    pub assembled_orig_path: String,
    #[serde(default)]
    pub assembled_trans_path: Option<String>,
    pub slices: Vec<TileSlice>,
}

/// Extracted native texture record persisted in `project.redb`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextureRecord {
    pub id: String,
    pub source_path: String,
    pub extracted_png: String,
    pub format: TextureFormat,
    pub width: u32,
    pub height: u32,
    pub bpp: u8,
    pub has_alpha: bool,
    pub ps2_alpha: bool,
    pub clut_index: u16,
    #[serde(default)]
    pub vram_x: Option<u16>,
    #[serde(default)]
    pub vram_y: Option<u16>,
    #[serde(default)]
    pub container_group: Option<String>,
    #[serde(default)]
    pub container_path: Option<String>,
    #[serde(default)]
    pub container_offset: Option<u64>,
    #[serde(default)]
    pub container_len: Option<u64>,
    pub blake3: String,
    pub silhouette_hash: String,
    pub layout_key: String,
    #[serde(default)]
    pub tile_group_id: Option<String>,
    #[serde(default)]
    pub is_169_candidate: bool,
    #[serde(default)]
    pub ocr_has_text: Option<bool>,
    #[serde(default)]
    pub ocr_stage: OcrStage,
    #[serde(default)]
    pub ocr_confidence: f32,
    #[serde(default)]
    pub ocr_boxes: Vec<TextBBox>,
    #[serde(default)]
    pub ocr_full_text: String,
    #[serde(default)]
    pub scene_id: Option<String>,
}

/// Representative layout clustering CLUT/color variants (one card in conference HTML).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextureLayout {
    pub id: u32,
    pub key: String,
    pub description: String,
    pub rep_texture_id: String,
    pub arquivo_rep: String,
    pub variantes: Vec<String>,
    pub width: u32,
    pub height: u32,
    pub has_alpha: bool,
    pub ps2_alpha: bool,
    pub font_used: String,
    #[serde(default)]
    pub tile_assembly: Option<TileAssemblySpec>,
    #[serde(default)]
    pub extra_tile_assemblies: Vec<TileAssemblySpec>,
    #[serde(default)]
    pub classification_locked: bool,
    #[serde(default)]
    pub source_text: String,
    #[serde(default)]
    pub translated_en: Option<String>,
    #[serde(default)]
    pub translated_pt_br: Option<String>,
    #[serde(default)]
    pub translated_path: Option<String>,
    #[serde(default)]
    pub translated_paths: BTreeMap<TargetLang, String>,
    #[serde(default)]
    pub recreation_tier: RecreationTier,
    #[serde(default)]
    pub review_status: LayoutReviewStatus,
    #[serde(default)]
    pub review_status_by_lang: BTreeMap<TargetLang, LayoutReviewStatus>,
    #[serde(default = "default_round")]
    pub round: u32,
    #[serde(default)]
    pub round_by_lang: BTreeMap<TargetLang, u32>,
    #[serde(default)]
    pub previous_feedback: Option<String>,
    #[serde(default)]
    pub previous_feedback_by_lang: BTreeMap<TargetLang, String>,
    #[serde(default)]
    pub latest_feedback: Option<String>,
    #[serde(default)]
    pub propagated_variants: Vec<String>,
    #[serde(default)]
    pub propagated_variants_by_lang: BTreeMap<TargetLang, Vec<String>>,
    #[serde(default)]
    pub texture_type: TextureTypeId,
    #[serde(default)]
    pub upscale_engine: UpscaleEngine,
    #[serde(default)]
    pub is_169_outpaint: bool,
    #[serde(default)]
    pub anchor_x: u32,
    #[serde(default)]
    pub wide_w: u32,
    #[serde(default)]
    pub uv_qa_by_lang: BTreeMap<TargetLang, UvQaMetrics>,
    #[serde(default)]
    pub series_id: Option<String>,
    #[serde(default)]
    pub display_aspect: Option<String>,
}

impl TextureLayout {
    pub fn uv_qa_for(&self, lang: TargetLang) -> Option<&UvQaMetrics> {
        self.uv_qa_by_lang.get(&lang)
    }

    pub fn translated_path_for(&self, lang: TargetLang) -> Option<&str> {
        if !self.translated_paths.is_empty() {
            return self.translated_paths.get(&lang).map(String::as_str);
        }
        self.translated_path.as_deref()
    }

    pub fn review_status_for(&self, lang: TargetLang) -> LayoutReviewStatus {
        if !self.review_status_by_lang.is_empty() {
            return self
                .review_status_by_lang
                .get(&lang)
                .copied()
                .unwrap_or(LayoutReviewStatus::Pending);
        }
        self.review_status
    }

    pub fn round_for(&self, lang: TargetLang) -> u32 {
        if !self.round_by_lang.is_empty() {
            return self.round_by_lang.get(&lang).copied().unwrap_or(1).max(1);
        }
        self.round.max(1)
    }

    pub fn previous_feedback_for(&self, lang: TargetLang) -> Option<&str> {
        if !self.previous_feedback_by_lang.is_empty() {
            return self.previous_feedback_by_lang.get(&lang).map(String::as_str);
        }
        self.previous_feedback.as_deref()
    }
}

fn default_round() -> u32 {
    1
}

/// MCP/Batch job entry for Tier 2/3 texture recreation (AI Studio or Antigravity Nano Banana).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextureJob {
    pub job_id: String,
    pub layout_key: String,
    pub target_lang: TargetLang,
    pub tier: RecreationTier,
    pub status: String,
    pub prompt_brief: String,
    pub input_png: String,
    pub expected_output_png: String,
    pub updated_at: DateTime<Utc>,
}

/// Overlapping 1x sub-region of a mega-scene split into macro-tiles for seam-free NB3 upscaling.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MacroRegion {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub ov_l: u32,
    pub ov_r: u32,
    pub ov_t: u32,
    pub ov_b: u32,
    pub index: u16,
    pub total: u16,
}

/// One packed sprite cell inside a 1024x1024 Nano Banana 3 grid atlas (or 1x1 / 16:9 canvas).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AtlasCell {
    pub layout_key: String,
    pub rep_texture_id: String,
    pub cell_x: u32,
    pub cell_y: u32,
    pub cell_w: u32,
    pub cell_h: u32,
    pub orig_w: u32,
    pub orig_h: u32,
    pub target_w: u32,
    pub target_h: u32,
    #[serde(default)]
    pub is_widescreen: bool,
    #[serde(default)]
    pub anchor_x: u32,
    #[serde(default)]
    pub wide_w: u32,
    #[serde(default)]
    pub is_anchor: bool,
    #[serde(default)]
    pub macro_region: Option<MacroRegion>,
    #[serde(default)]
    pub active_trim: Option<[u32; 4]>,
}

/// Quota-saving Nano Banana 3 atlas job (packs 1, 2, 4, 8, 9, or 16 sprites into a single call).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AtlasJob {
    pub atlas_id: String,
    pub wave_index: u32,
    pub target_lang: TargetLang,
    pub texture_type: TextureTypeId,
    pub engine: UpscaleEngine,
    pub scale: u32,
    pub grid_cols: u32,
    pub grid_rows: u32,
    pub canvas_w: u32,
    pub canvas_h: u32,
    pub chroma_mode: ChromaMode,
    pub chroma_rgb: [u8; 3],
    pub gutter_px: u32,
    pub input_png: String,
    pub expected_raw_output: String,
    pub prompt: String,
    pub cache_key: String,
    pub cached_hit: bool,
    pub status: String,
    pub cells: Vec<AtlasCell>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub anchor_png: Option<String>,
    #[serde(default)]
    pub series_id: Option<String>,
    #[serde(default)]
    pub aspect_ratio: Option<String>,
    #[serde(default)]
    pub image_size: Option<String>,
    #[serde(default)]
    pub mask_mode: Option<ChromaMode>,
    #[serde(default)]
    pub color_lock: ColorLockMode,
}

/// Immutable content-addressed cache entry (`blake3(input_png + prompt + mode + scale)`) preventing duplicate NB3 calls.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Nb3CacheEntry {
    pub cache_key: String,
    pub atlas_id: String,
    pub raw_output_path: String,
    pub model_used: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackupKind {
    Translation,
    Textures,
    Series,
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackupChannel {
    PrismaPipe,
    PrismaWatchedFolder,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackupReceipt {
    pub id: String,
    pub kind: BackupKind,
    pub pack_path: String,
    pub digest_blake3: String,
    pub size_bytes: u64,
    pub channel: BackupChannel,
    pub status: String,
    pub note: Option<String>,
    pub created_at: DateTime<Utc>,
}

/// Merged view of Series + Game knowledge (Series locked terms take precedence on conflicts).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MergedKnowledge {
    #[serde(default)]
    pub editorial: EditorialSettings,
    pub series_name: Option<String>,
    pub bible: BibleData,
    pub glossary: Vec<GlossaryEntry>,
    pub voices: BTreeMap<String, VoiceProfile>,
    pub relations: Vec<RelationEdge>,
    pub gold_samples: Vec<GoldSample>,
    pub callbacks: Vec<CallbackEntry>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EditorialSettings {
    #[serde(default)]
    pub parents: BTreeMap<String, Option<String>>,
    #[serde(default)]
    pub variants: Vec<TermVariant>,
    #[serde(default)]
    pub blind_review: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TermVariant {
    pub source: String,
    pub lang: TargetLang,
    pub forms: Vec<String>,
    pub arc_id: Option<String>,
    pub scene_id: Option<String>,
}

impl EditorialSettings {
    pub fn forms<'a>(&'a self, scene: &'a Scene, source: &'a str, lang: TargetLang) -> impl Iterator<Item=&'a String> {
        self.variants.iter().filter(move |v| {
            v.source == source && v.lang == lang
                && v.arc_id.as_deref().is_none_or(|arc| scene.arc_id.as_deref().unwrap_or("default") == arc)
                && v.scene_id.as_ref().is_none_or(|id| id == &scene.id)
        }).flat_map(|v| &v.forms)
    }
}

/// Sliding-window crutch usage entry stored per scene/lang for cross-scene repetition detection.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrutchHitLog {
    pub scene_order: u32,
    pub scene_id: String,
    pub target_lang: TargetLang,
    pub hits: BTreeMap<String, u32>,
}

/// Compact summary returned to agents (zero raw file dumps).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectStatusSummary {
    pub project_slug: String,
    pub project_name: String,
    pub series_slug: Option<String>,
    pub source_lang: SourceLang,
    pub target_langs: Vec<TargetLang>,
    pub total_scenes: usize,
    pub total_lines: usize,
    pub total_chars: usize,
    pub graphic_assets: usize,
    #[serde(default)]
    pub extracted_textures: usize,
    #[serde(default)]
    pub textures_with_text: usize,
    #[serde(default)]
    pub texture_layouts: usize,
    #[serde(default)]
    pub layouts_approved: usize,
    pub glossary_terms_game: usize,
    pub glossary_terms_series: usize,
    pub voice_profiles: usize,
    pub gold_samples: usize,
    pub callbacks: usize,
    pub states_by_lang: BTreeMap<String, BTreeMap<String, usize>>,
    pub creative_direction_approved: bool,
    pub cost_approved: bool,
    pub last_backup: Option<BackupReceipt>,
}

/// Compute fast SIMD BLAKE3 hex digest for a UTF-8 string.
pub fn blake3_hex(input: &str) -> String {
    blake3::hash(input.as_bytes()).to_hex().to_string()
}
