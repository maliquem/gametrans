use anyhow::{Result, bail};
use gt_core::SceneCategory;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const PRESET_NAMES: &[&str] = &[
    "ps1_sjis_jp",
    "ps1_custom_tbl",
    "ps2_sjis_iso",
    "ps2_utf8_iso",
    "retro_8_16bit",
    "handheld_nds_psp",
    "pc_utf8",
    "custom",
];

fn default_schema_version() -> u32 {
    1
}
fn default_true() -> bool {
    true
}
fn default_one() -> u32 {
    1
}
fn default_unit_bytes() -> usize {
    1
}
fn default_align() -> usize {
    1
}
fn default_source_lang() -> String {
    "ja".into()
}
fn default_target_langs() -> Vec<String> {
    vec!["en".into(), "pt-BR".into()]
}
fn default_region() -> String {
    "jp".into()
}
fn default_writing_dir() -> String {
    "horizontal_ltr".into()
}
fn default_endian() -> String {
    "little".into()
}
fn default_encoding_kind() -> String {
    "utf8".into()
}
fn default_newline_token() -> String {
    "\n".into()
}
fn default_page_token() -> String {
    "{PAGE}".into()
}
fn default_line_endings() -> String {
    "lf".into()
}
fn default_width_mode() -> String {
    "keep".into()
}
fn default_diacritics() -> String {
    "keep".into()
}
fn default_dashes() -> String {
    "--".into()
}
fn default_ellipsis() -> String {
    "...".into()
}
fn default_font_mode() -> String {
    "vwf".into()
}
fn default_missing_policy() -> String {
    "error".into()
}
fn default_wrap_mode() -> String {
    "preserve_manual".into()
}
fn default_min_hyphen() -> usize {
    3
}
fn default_expansion_warn() -> f64 {
    2.5
}
fn default_severity() -> String {
    "warning".into()
}
fn default_quirk_severity() -> String {
    "high".into()
}
fn default_quirk_category() -> String {
    "general".into()
}
fn default_pointer_kind() -> String {
    "u32_le".into()
}
fn default_base_mode() -> String {
    "file_start".into()
}
fn default_compression() -> String {
    "none".into()
}
fn default_disc_format() -> String {
    "iso_2048".into()
}
fn default_size_units() -> String {
    "bytes".into()
}

/// Complete declarative profile for inserting Western text into an Eastern (CJK) game.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InsertionProfile {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Optional path to a shared series-level insertion profile (fields inherited, child overrides).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series_profile: Option<String>,
    #[serde(default)]
    pub game: GameProfile,
    #[serde(default)]
    pub encoding: EncodingProfile,
    #[serde(default)]
    pub normalization: NormalizationProfile,
    #[serde(default)]
    pub font: FontProfile,
    #[serde(default)]
    pub tags: TagProfile,
    #[serde(default)]
    pub wrap: WrapProfile,
    /// Named text-box constraint profiles (first matching non-default wins; `default` is fallback).
    #[serde(default)]
    pub boxes: BTreeMap<String, BoxProfile>,
    #[serde(default)]
    pub rules: RulesProfile,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<TargetSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disc: Option<DiscProfile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook: Option<HookMetadata>,
}

impl Default for InsertionProfile {
    fn default() -> Self {
        Self::from_preset("custom", "game", "Game", "ja")
            .expect("custom preset is always valid")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GameProfile {
    #[serde(default)]
    pub slug: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub platform: String,
    #[serde(default = "default_source_lang")]
    pub source_lang: String,
    #[serde(default = "default_target_langs")]
    pub target_langs: Vec<String>,
    /// Region of the base ROM/image actually being patched (`jp`, `us`, `eu`, `multi`).
    #[serde(default = "default_region")]
    pub base_rom_region: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_rom_sha1: Option<String>,
    /// `horizontal_ltr` or `vertical_rl` (tategaki — requires engine patch/rotation for Western text).
    #[serde(default = "default_writing_dir")]
    pub writing_direction: String,
    #[serde(default = "default_endian")]
    pub endianness: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
    /// Structured list of per-game particularities and verified workarounds.
    #[serde(default)]
    pub quirks: Vec<GameQuirk>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GameQuirk {
    pub id: String,
    #[serde(default = "default_quirk_category")]
    pub category: String,
    /// `critical` | `high` | `medium` | `info`. Unverified `critical` quirks block release gate.
    #[serde(default = "default_quirk_severity")]
    pub severity: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub rule: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub workaround: String,
    #[serde(default)]
    pub verified: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EncodingProfile {
    /// `utf8|utf16le|utf16be|shift_jis|euc_jp|gbk|gb18030|big5|euc_kr|windows_1252|ascii|tbl`
    #[serde(default = "default_encoding_kind")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tbl_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_tbl_paths: Vec<String>,
    #[serde(default)]
    pub bom: bool,
    #[serde(default = "default_unit_bytes")]
    pub unit_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminator_hex: Option<String>,
    #[serde(default = "default_newline_token")]
    pub newline_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub newline_hex: Option<String>,
    #[serde(default = "default_page_token")]
    pub page_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_hex: Option<String>,
    #[serde(default = "default_align")]
    pub string_align: usize,
    #[serde(default)]
    pub pad_byte: u8,
    #[serde(default = "default_true")]
    pub forbid_embedded_terminator: bool,
    /// Single byte values forbidden inside encoded string payloads (e.g. control-code lead bytes).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forbidden_bytes: Vec<u8>,
    /// Inline DTE/MTE dictionary: hex code -> literal string (e.g. `"80" = "th"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dte_table: BTreeMap<String, String>,
    /// Optional inline control/char overrides (`hex` -> `token_or_char`), merged over `.tbl`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_entries: BTreeMap<String, String>,
    /// Allow `[RAW:XXXX]`, `{RAW:XXXX}`, and `[U+XXXX]` raw byte/unit escapes in `.tbl` or standard modes.
    #[serde(default = "default_true")]
    pub allow_raw_escapes: bool,
    /// Endianness used for `[U+XXXX]` 16-bit escapes (`little` or `big`).
    #[serde(default = "default_endian")]
    pub u16_escape_endian: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NormalizationOverride {
    pub line_endings: Option<String>,
    pub fold_smart_quotes: Option<bool>,
    pub fold_dashes: Option<String>,
    pub fold_ellipsis: Option<String>,
    pub fold_cjk_punctuation: Option<bool>,
    pub strip_invisible: Option<bool>,
    pub width_mode: Option<String>,
    pub diacritics: Option<String>,
    #[serde(default)]
    pub replace_map: BTreeMap<String, String>,
    pub collapse_spaces: Option<bool>,
    pub trim_lines: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NormalizationProfile {
    /// `lf` | `crlf` | `strip`
    #[serde(default = "default_line_endings")]
    pub line_endings: String,
    #[serde(default = "default_true")]
    pub fold_smart_quotes: bool,
    /// Replacement for `—` / `–` (set `"none"` to keep as-is).
    #[serde(default = "default_dashes")]
    pub fold_dashes: String,
    /// Replacement for `…` (set `"none"` to keep as-is).
    #[serde(default = "default_ellipsis")]
    pub fold_ellipsis: String,
    #[serde(default = "default_true")]
    pub fold_cjk_punctuation: bool,
    #[serde(default = "default_true")]
    pub strip_invisible: bool,
    /// `keep` | `to_halfwidth` | `to_fullwidth` (use `to_fullwidth` for pure-JP 2-byte Shift-JIS slots).
    #[serde(default = "default_width_mode")]
    pub width_mode: String,
    /// `keep` | `strip` | `error` (never silently drops accented letters to spaces).
    #[serde(default = "default_diacritics")]
    pub diacritics: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub replace_map: BTreeMap<String, String>,
    #[serde(default)]
    pub collapse_spaces: bool,
    #[serde(default)]
    pub trim_lines: bool,
    /// Eastern punctuation/symbols explicitly allowed in the game's font (e.g. `「」・▼○×△□`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allow_eastern_chars: Vec<String>,
    /// Per-target-language normalization overrides (e.g. `[normalization.by_lang."pt-BR"]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_lang: BTreeMap<String, NormalizationOverride>,
}

impl Default for NormalizationProfile {
    fn default() -> Self {
        Self {
            line_endings: default_line_endings(),
            fold_smart_quotes: true,
            fold_dashes: default_dashes(),
            fold_ellipsis: default_ellipsis(),
            fold_cjk_punctuation: true,
            strip_invisible: true,
            width_mode: default_width_mode(),
            diacritics: default_diacritics(),
            replace_map: BTreeMap::new(),
            collapse_spaces: false,
            trim_lines: false,
            allow_eastern_chars: vec![],
            by_lang: BTreeMap::new(),
        }
    }
}

impl NormalizationProfile {
    pub fn resolved_for(&self, lang: &str, box_rule: &BoxProfile) -> Self {
        let mut out = self.clone();
        if let Some(ov) = self.by_lang.get(lang) {
            apply_norm_override(&mut out, ov);
        }
        if let Some(ref wm) = box_rule.width_mode_override {
            out.width_mode = wm.clone();
        }
        if let Some(ref dm) = box_rule.diacritics_override {
            out.diacritics = dm.clone();
        }
        out
    }

    pub fn allowed_eastern_set(&self) -> BTreeSet<char> {
        self.allow_eastern_chars
            .iter()
            .flat_map(|s| s.chars())
            .collect()
    }
}

fn apply_norm_override(dst: &mut NormalizationProfile, ov: &NormalizationOverride) {
    if let Some(ref v) = ov.line_endings {
        dst.line_endings = v.clone();
    }
    if let Some(v) = ov.fold_smart_quotes {
        dst.fold_smart_quotes = v;
    }
    if let Some(ref v) = ov.fold_dashes {
        dst.fold_dashes = v.clone();
    }
    if let Some(ref v) = ov.fold_ellipsis {
        dst.fold_ellipsis = v.clone();
    }
    if let Some(v) = ov.fold_cjk_punctuation {
        dst.fold_cjk_punctuation = v;
    }
    if let Some(v) = ov.strip_invisible {
        dst.strip_invisible = v;
    }
    if let Some(ref v) = ov.width_mode {
        dst.width_mode = v.clone();
    }
    if let Some(ref v) = ov.diacritics {
        dst.diacritics = v.clone();
    }
    for (k, v) in &ov.replace_map {
        dst.replace_map.insert(k.clone(), v.clone());
    }
    if let Some(v) = ov.collapse_spaces {
        dst.collapse_spaces = v;
    }
    if let Some(v) = ov.trim_lines {
        dst.trim_lines = v;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontProfile {
    /// `vwf` | `fixed_width` | `halfwidth_and_fullwidth` | `system_ttf`
    #[serde(default = "default_font_mode")]
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics_path: Option<String>,
    #[serde(default)]
    pub default_glyph_px: u32,
    #[serde(default)]
    pub space_px: u32,
    #[serde(default)]
    pub halfwidth_px: u32,
    #[serde(default)]
    pub fullwidth_px: u32,
    #[serde(default)]
    pub tracking_px: i32,
    #[serde(default)]
    pub line_height_px: u32,
    #[serde(default)]
    pub cell_w: u32,
    #[serde(default)]
    pub cell_h: u32,
    #[serde(default)]
    pub bpp: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttf_path: Option<String>,
    #[serde(default)]
    pub has_diacritics_pt: bool,
    #[serde(default)]
    pub has_diacritics_es: bool,
    #[serde(default)]
    pub needs_vwf_hack: bool,
    #[serde(default = "default_missing_policy")]
    pub missing_glyph_policy: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TagProfile {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_patterns: Vec<String>,
    /// Tags whose exact relative sequence cannot change (e.g. non-indexed `%s`/`%d` in SOV->SVO).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ordered_tags: Vec<String>,
    /// Balanced open/close tag pairs (supports trailing `*` wildcard on prefix, e.g. `["{COLOR:*}", "{/COLOR}"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paired_tags: Vec<[String; 2]>,
    /// Tags that must remain anchored at the start of the string if present in source.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leading_tags: Vec<String>,
    /// Tags that must remain anchored at the end of the string if present in source.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trailing_tags: Vec<String>,
    /// Layout tags excluded from source/target parity checks (e.g. `{PAGE}`, `<LINE>`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ignored_tags: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub var_widths_px: BTreeMap<String, u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub var_widths_chars: BTreeMap<String, u32>,
    #[serde(default)]
    pub default_var_px: u32,
    #[serde(default)]
    pub default_var_chars: u32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub icon_widths_px: BTreeMap<String, u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub icon_widths_chars: BTreeMap<String, u32>,
    #[serde(default = "default_true")]
    pub forbid_literal_escapes: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WrapProfile {
    /// `none` | `preserve_manual` | `auto_px` | `auto_chars`
    #[serde(default = "default_wrap_mode")]
    pub mode: String,
    /// Minimize raggedness across lines (Knuth-Plass-style DP) on short dialogue/subtitle boxes.
    #[serde(default)]
    pub prefer_balanced: bool,
    /// Split oversized single words with `-` only when `true`.
    #[serde(default)]
    pub hyphenate: bool,
    #[serde(default = "default_min_hyphen")]
    pub min_hyphen_left: usize,
    #[serde(default = "default_min_hyphen")]
    pub min_hyphen_right: usize,
    /// Leading tokens kept glued to the following word (e.g. `Mr.`, `Dr.`, `HP`, `MP`, `Lv.`).
    #[serde(default)]
    pub non_breaking_prefixes: Vec<String>,
    /// Automatically split overflowing lines into `{PAGE}` pages when the box allows `can_add_pages`.
    #[serde(default)]
    pub allow_page_split: bool,
    #[serde(default = "default_one")]
    pub max_pages_default: u32,
    #[serde(default = "default_true")]
    pub strip_trailing_space_per_line: bool,
}

impl Default for WrapProfile {
    fn default() -> Self {
        Self {
            mode: default_wrap_mode(),
            prefer_balanced: false,
            hyphenate: false,
            min_hyphen_left: 3,
            min_hyphen_right: 3,
            non_breaking_prefixes: vec![
                "Mr.".into(),
                "Mrs.".into(),
                "Ms.".into(),
                "Dr.".into(),
                "St.".into(),
                "Sr.".into(),
                "Sra.".into(),
                "HP".into(),
                "MP".into(),
                "Lv.".into(),
                "No.".into(),
            ],
            allow_page_split: false,
            max_pages_default: 1,
            strip_trailing_space_per_line: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoxProfile {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub match_categories: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_scene_regex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_line_regex: Option<String>,
    pub max_px: Option<u32>,
    pub max_chars: Option<u32>,
    pub max_lines: Option<u32>,
    pub max_pages: Option<u32>,
    pub max_bytes: Option<usize>,
    pub max_code_units: Option<usize>,
    #[serde(default)]
    pub can_add_pages: bool,
    #[serde(default)]
    pub padding_px: u32,
    #[serde(default)]
    pub padding_v_px: u32,
    #[serde(default)]
    pub speaker_line_cost: u32,
    #[serde(default)]
    pub quote_indent_px: u32,
    #[serde(default)]
    pub dynamic_size: bool,
    #[serde(default = "default_expansion_warn")]
    pub expansion_warn_ratio: f64,
    #[serde(default)]
    pub preserve_edge_whitespace: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width_mode_override: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding_override: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wrap_mode_override: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diacritics_override: Option<String>,
    #[serde(default = "default_true")]
    pub forbid_empty: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CustomRuleCheck {
    pub id: String,
    pub message: String,
    #[serde(default = "default_severity")]
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_line_regex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_scene_regex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forbid_regex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_regex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_expansion_ratio: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RulesProfile {
    #[serde(default = "default_true")]
    pub block_on_unreviewed_scenes: bool,
    #[serde(default = "default_true")]
    pub block_on_missing_glyph: bool,
    #[serde(default = "default_true")]
    pub block_on_overflow: bool,
    #[serde(default = "default_true")]
    pub block_on_byte_overflow: bool,
    #[serde(default = "default_true")]
    pub block_on_tag_error: bool,
    #[serde(default = "default_true")]
    pub block_on_residual_eastern: bool,
    #[serde(default = "default_true")]
    pub block_on_roundtrip_mismatch: bool,
    #[serde(default = "default_true")]
    pub block_on_unverified_critical_quirks: bool,
    #[serde(default = "default_true")]
    pub require_approved_fmv_if_present: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protected_line_regexes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_checks: Vec<CustomRuleCheck>,
}

impl Default for RulesProfile {
    fn default() -> Self {
        Self {
            block_on_unreviewed_scenes: true,
            block_on_missing_glyph: true,
            block_on_overflow: true,
            block_on_byte_overflow: true,
            block_on_tag_error: true,
            block_on_residual_eastern: true,
            block_on_roundtrip_mismatch: true,
            block_on_unverified_critical_quirks: true,
            require_approved_fmv_if_present: true,
            protected_line_regexes: vec![],
            custom_checks: vec![],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ByteRange {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SizeFieldSpec {
    /// Signed offset relative to the pointer address (e.g. `4` right after a u32 pointer).
    pub offset_delta: i64,
    /// `u8` | `u16_le` | `u16_be` | `u32_le` | `u32_be`
    pub kind: String,
    /// `bytes` | `chars` | `code_units`
    #[serde(default = "default_size_units")]
    pub units: String,
    #[serde(default)]
    pub include_terminator: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TargetSpec {
    pub id: String,
    /// `fixed_slots` | `pointer_table` | `length_prefixed` | `json_map`
    pub kind: String,
    pub source_file: String,
    pub output_file: String,
    #[serde(default = "default_compression")]
    pub compression: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_compressed_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_file_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_map_path: Option<String>,
    /// Pointer width & endianness (`u16_le|u16_be|u24_le|u24_be|u32_le|u32_be|i32_le|i32_be`).
    #[serde(default = "default_pointer_kind")]
    pub pointer_kind: String,
    /// `file_start` | `table_start` | `pointer_self` | `table_end`
    #[serde(default = "default_base_mode")]
    pub base_mode: String,
    #[serde(default)]
    pub base_offset: i64,
    #[serde(default)]
    pub table_start: usize,
    #[serde(default)]
    pub table_end: usize,
    #[serde(default)]
    pub shift: u32,
    #[serde(default)]
    pub bias: i64,
    #[serde(default)]
    pub or_mask: u64,
    #[serde(default)]
    pub stride: usize,
    #[serde(default = "default_align")]
    pub align: usize,
    #[serde(default)]
    pub pad_byte: u8,
    #[serde(default)]
    pub deduplicate: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<ByteRange>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reserved_ranges: Vec<ByteRange>,
    #[serde(default)]
    pub allow_append: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clear_old_byte: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_field: Option<SizeFieldSpec>,
    /// For `length_prefixed`: header type (`u8|u16_le|u16_be|u32_le|u32_be`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_kind: Option<String>,
    #[serde(default)]
    pub length_includes_terminator: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub box_override: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding_override: Option<String>,
    /// For `json_map`: `flat` (`{line_id: text}`) or `nested` (`{scene_id: {line_id: text}}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_layout: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscProfile {
    /// `ps1_mode2_2352` | `iso_2048`
    #[serde(default = "default_disc_format")]
    pub format: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub clean_images: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fixed_lba_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub raw_files: Vec<String>,
    #[serde(default)]
    pub preserve_sector_count: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xdelta3_bin: Option<String>,
    #[serde(default = "default_true")]
    pub generate_cue: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HookMetadata {
    pub command: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
}

/// Per-line override loaded from `slot_map.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SlotOverride {
    #[serde(default)]
    pub line_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub box_name: Option<String>,
    pub max_px: Option<u32>,
    pub max_chars: Option<u32>,
    pub max_lines: Option<u32>,
    pub max_pages: Option<u32>,
    pub max_bytes: Option<usize>,
    pub max_code_units: Option<usize>,
    pub can_add_pages: Option<bool>,
    #[serde(default)]
    pub speaker_line: bool,
    #[serde(default)]
    pub has_quote: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suffix_hex: Option<String>,
    #[serde(default)]
    pub protected: bool,
    /// Binary patching metadata (`fixed_slots`, `pointer_table`, `length_prefixed`).
    pub offset: Option<usize>,
    pub pointer_offset: Option<usize>,
    pub pointer_offsets: Option<Vec<usize>>,
    pub orig_offset: Option<usize>,
    pub orig_len: Option<usize>,
    pub base_offset: Option<i64>,
    pub or_mask: Option<u64>,
}

/// Macro ensuring `Default::default()` matches every `#[serde(default = "...")]` value identically.
macro_rules! serde_default {
    ($($t:ty),+ $(,)?) => {
        $(
            impl Default for $t {
                fn default() -> Self {
                    serde_json::from_str("{}").expect(concat!("serde default for ", stringify!($t)))
                }
            }
        )+
    };
}

serde_default!(
    GameProfile,
    EncodingProfile,
    FontProfile,
    TagProfile,
    BoxProfile,
    DiscProfile,
);

impl Default for TargetSpec {
    fn default() -> Self {
        serde_json::from_str(r#"{"id":"","kind":"","source_file":"","output_file":""}"#)
            .expect("serde default for TargetSpec")
    }
}

/// Build an `InsertionProfile` populated with battle-tested defaults for a console/encoding preset.
impl InsertionProfile {
    pub fn from_preset(preset: &str, slug: &str, title: &str, source_lang: &str) -> Result<Self> {
        let p = preset.trim().to_ascii_lowercase();
        if !PRESET_NAMES.contains(&p.as_str()) {
            bail!(
                "unknown preset '{preset}'; expected one of: {}",
                PRESET_NAMES.join(", ")
            );
        }
        let mut boxes = default_boxes();
        let mut game = GameProfile {
            slug: slug.into(),
            title: title.into(),
            platform: "generic".into(),
            source_lang: source_lang.into(),
            target_langs: default_target_langs(),
            base_rom_region: "jp".into(),
            writing_direction: "horizontal_ltr".into(),
            endianness: "little".into(),
            ..Default::default()
        };
        let mut enc = EncodingProfile::default();
        let mut norm = NormalizationProfile::default();
        let mut font = FontProfile::default();
        let mut wrap = WrapProfile::default();
        let mut tags = TagProfile::default();
        let mut disc = None;

        match p.as_str() {
            "ps1_sjis_jp" => {
                game.platform = "PS1".into();
                enc.kind = "shift_jis".into();
                enc.terminator_hex = Some("00".into());
                enc.string_align = 4;
                norm.width_mode = "to_fullwidth".into();
                norm.diacritics = "error".into();
                font.mode = "fixed_width".into();
                font.default_glyph_px = 12;
                font.fullwidth_px = 12;
                font.halfwidth_px = 6;
                font.line_height_px = 14;
                font.needs_vwf_hack = true;
                wrap.mode = "auto_px".into();
                wrap.allow_page_split = true;
                wrap.max_pages_default = 4;
                game.quirks.push(quirk(
                    "sjis_pt_diacritics",
                    "encoding",
                    "critical",
                    "Shift-JIS lacks PT-BR accented letters (áàâãéêíóôõúç).",
                    "Remap spare Shift-JIS kanji slots in a .tbl and inject bitmap glyphs before enabling pt-BR, or disable pt-BR.",
                    false,
                ));
                game.quirks.push(quirk(
                    "ps1_sjis_width",
                    "font",
                    "critical",
                    "Pure-JP PS1 engines often render only 2-byte fullwidth Shift-JIS (12px/16px).",
                    "Confirm whether the engine supports 1-byte halfwidth/VWF; if not, keep width_mode=to_fullwidth or add a VWF hook.",
                    false,
                ));
                game.quirks.push(quirk(
                    "ps1_lba_table",
                    "disc",
                    "high",
                    "Verify whether the EXE loads files via ISO9660 or a hardcoded LBA table.",
                    "List hardcoded executables/archives in [disc].fixed_lba_files.",
                    false,
                ));
                disc = Some(DiscProfile {
                    format: "ps1_mode2_2352".into(),
                    fixed_lba_files: vec!["SYSTEM.CNF".into()],
                    generate_cue: true,
                    ..Default::default()
                });
            }
            "ps1_custom_tbl" => {
                game.platform = "PS1".into();
                game.base_rom_region = "us".into();
                enc.kind = "tbl".into();
                enc.tbl_path = Some(".gametrans/table.tbl".into());
                enc.unit_bytes = 2;
                enc.terminator_hex = Some("0000".into());
                enc.string_align = 4;
                norm.width_mode = "to_halfwidth".into();
                norm.diacritics = "error".into();
                font.mode = "vwf".into();
                font.metrics_path = Some(".gametrans/font_widths.json".into());
                font.default_glyph_px = 8;
                font.space_px = 4;
                font.line_height_px = 14;
                wrap.mode = "auto_px".into();
                wrap.prefer_balanced = true;
                wrap.allow_page_split = true;
                wrap.max_pages_default = 6;
                tags.ignored_tags = vec!["{PAGE}".into(), "<LINE>".into()];
                game.quirks.push(quirk(
                    "ps1_custom_tbl_ready",
                    "encoding",
                    "critical",
                    "Populate .gametrans/table.tbl and .gametrans/font_widths.json from the game's real font.",
                    "Confirm every control code and diacritic slot before final insert_prepare.",
                    false,
                ));
                game.quirks.push(quirk(
                    "ps1_form2_raw",
                    "disc",
                    "high",
                    "Preserve Form 2 XA/STR/FMV sectors bit-for-bit and regenerate Mode 2 EDC/ECC.",
                    "Use disc_pack rebuild + verify against clean image.",
                    false,
                ));
                disc = Some(DiscProfile {
                    format: "ps1_mode2_2352".into(),
                    fixed_lba_files: vec!["SYSTEM.CNF".into()],
                    generate_cue: true,
                    ..Default::default()
                });
            }
            "ps2_sjis_iso" => {
                game.platform = "PS2".into();
                enc.kind = "shift_jis".into();
                enc.terminator_hex = Some("00".into());
                enc.string_align = 16;
                norm.width_mode = "to_halfwidth".into();
                norm.diacritics = "error".into();
                font.mode = "halfwidth_and_fullwidth".into();
                font.default_glyph_px = 10;
                font.halfwidth_px = 10;
                font.fullwidth_px = 20;
                font.space_px = 6;
                font.line_height_px = 22;
                wrap.mode = "auto_px".into();
                boxes.entry("dialogue".into()).and_modify(|b| {
                    b.max_px = Some(480);
                    b.max_lines = Some(3);
                });
                game.quirks.push(quirk(
                    "ps2_sjis_diacritics",
                    "encoding",
                    "critical",
                    "Shift-JIS lacks PT-BR diacritics; check whether the font uses TM2/CLUT slots for remapping.",
                    "Run insert_font_plan with generate_remap=true and update the TM2 font sheet (alpha 0..128).",
                    false,
                ));
                disc = Some(DiscProfile {
                    format: "iso_2048".into(),
                    fixed_lba_files: vec!["SYSTEM.CNF".into()],
                    preserve_sector_count: false,
                    generate_cue: false,
                    ..Default::default()
                });
            }
            "ps2_utf8_iso" => {
                game.platform = "PS2".into();
                enc.kind = "utf8".into();
                enc.terminator_hex = Some("00".into());
                enc.string_align = 16;
                norm.diacritics = "keep".into();
                font.mode = "vwf".into();
                font.has_diacritics_pt = true;
                font.has_diacritics_es = true;
                font.line_height_px = 22;
                wrap.mode = "auto_px".into();
                boxes.entry("dialogue".into()).and_modify(|b| {
                    b.max_px = Some(480);
                    b.max_lines = Some(3);
                });
                disc = Some(DiscProfile {
                    format: "iso_2048".into(),
                    fixed_lba_files: vec!["SYSTEM.CNF".into()],
                    generate_cue: false,
                    ..Default::default()
                });
            }
            "retro_8_16bit" => {
                game.platform = "SNES/GBA/MD/PCE".into();
                enc.kind = "tbl".into();
                enc.tbl_path = Some(".gametrans/table.tbl".into());
                enc.unit_bytes = 1;
                enc.terminator_hex = Some("00".into());
                norm.width_mode = "to_halfwidth".into();
                norm.diacritics = "error".into();
                font.mode = "fixed_width".into();
                font.default_glyph_px = 8;
                font.space_px = 8;
                font.line_height_px = 8;
                font.cell_w = 8;
                font.cell_h = 8;
                font.bpp = 2;
                font.needs_vwf_hack = true;
                wrap.mode = "auto_chars".into();
                wrap.allow_page_split = true;
                wrap.max_pages_default = 4;
                boxes.entry("dialogue".into()).and_modify(|b| {
                    b.max_px = None;
                    b.max_chars = Some(28);
                    b.max_lines = Some(3);
                    b.can_add_pages = true;
                });
                boxes.entry("menu".into()).and_modify(|b| {
                    b.max_px = None;
                    b.max_chars = Some(14);
                    b.max_lines = Some(1);
                });
                game.quirks.push(quirk(
                    "retro_bank_budget",
                    "memory",
                    "high",
                    "8/16-bit ROMs have tight bank boundaries and 1.5-3x Western text expansion.",
                    "Use insert_font_plan DTE/MTE candidates, enable target deduplicate=true, and declare exact free-space regions.",
                    false,
                ));
            }
            "handheld_nds_psp" => {
                game.platform = "NDS/PSP".into();
                enc.kind = "utf8".into();
                enc.terminator_hex = Some("00".into());
                enc.string_align = 4;
                norm.width_mode = "to_halfwidth".into();
                norm.diacritics = "keep".into();
                font.mode = "vwf".into();
                font.default_glyph_px = 7;
                font.space_px = 4;
                font.line_height_px = 12;
                wrap.mode = "auto_px".into();
                boxes.entry("dialogue".into()).and_modify(|b| {
                    b.max_px = Some(220);
                    b.max_lines = Some(3);
                });
            }
            "pc_utf8" => {
                game.platform = "PC".into();
                enc.kind = "utf8".into();
                norm.fold_smart_quotes = false;
                norm.fold_dashes = "none".into();
                norm.fold_ellipsis = "none".into();
                norm.fold_cjk_punctuation = true;
                norm.diacritics = "keep".into();
                font.mode = "system_ttf".into();
                font.has_diacritics_pt = true;
                font.has_diacritics_es = true;
                wrap.mode = "preserve_manual".into();
            }
            _ => {}
        }

        // Add a dedicated save/system fullwidth note box for pure-JP Shift-JIS games.
        if matches!(p.as_str(), "ps1_sjis_jp" | "ps2_sjis_iso") {
            boxes.insert(
                "save_slot".into(),
                BoxProfile {
                    match_line_regex: Some("(?i)(save|memcard|slot_title)".into()),
                    max_chars: Some(16),
                    max_lines: Some(2),
                    max_bytes: Some(32),
                    width_mode_override: Some("to_fullwidth".into()),
                    diacritics_override: Some("strip".into()),
                    can_add_pages: false,
                    forbid_empty: true,
                    expansion_warn_ratio: 2.0,
                    ..Default::default()
                },
            );
        }

        Ok(Self {
            schema_version: 1,
            preset: Some(p),
            series_profile: None,
            game,
            encoding: enc,
            normalization: norm,
            font,
            tags,
            wrap,
            boxes,
            rules: RulesProfile::default(),
            targets: vec![],
            disc,
            hook: None,
        })
    }

    /// Validate structural consistency of the profile; returns fatal errors and advisory warnings.
    pub fn validate(&self) -> (Vec<String>, Vec<String>) {
        let mut errors = Vec::new();
        let mut warnings = Vec::new();
        let valid_enc = [
            "utf8",
            "utf16le",
            "utf16be",
            "shift_jis",
            "euc_jp",
            "gbk",
            "gb18030",
            "big5",
            "euc_kr",
            "windows_1252",
            "ascii",
            "tbl",
        ];
        if !valid_enc.contains(&self.encoding.kind.as_str()) {
            errors.push(format!("invalid encoding.kind '{}'", self.encoding.kind));
        }
        if !matches!(self.encoding.unit_bytes, 1 | 2 | 4) {
            errors.push(format!(
                "encoding.unit_bytes must be 1, 2, or 4 (got {})",
                self.encoding.unit_bytes
            ));
        }
        if self.encoding.string_align == 0 || !self.encoding.string_align.is_power_of_two() {
            errors.push(format!(
                "encoding.string_align must be a power of two (got {})",
                self.encoding.string_align
            ));
        }
        if self.encoding.kind == "tbl"
            && self.encoding.tbl_path.is_none()
            && self.encoding.extra_entries.is_empty()
        {
            warnings.push(
                "encoding.kind is 'tbl' with no tbl_path or extra_entries configured yet".into(),
            );
        }
        if !matches!(
            self.normalization.width_mode.as_str(),
            "keep" | "to_halfwidth" | "to_fullwidth"
        ) {
            errors.push(format!(
                "invalid normalization.width_mode '{}'",
                self.normalization.width_mode
            ));
        }
        if !matches!(
            self.normalization.diacritics.as_str(),
            "keep" | "strip" | "error"
        ) {
            errors.push(format!(
                "invalid normalization.diacritics '{}'",
                self.normalization.diacritics
            ));
        }
        if !matches!(
            self.wrap.mode.as_str(),
            "none" | "preserve_manual" | "auto_px" | "auto_chars"
        ) {
            errors.push(format!("invalid wrap.mode '{}'", self.wrap.mode));
        }
        if !matches!(
            self.game.writing_direction.as_str(),
            "horizontal_ltr" | "vertical_rl"
        ) {
            errors.push(format!(
                "invalid game.writing_direction '{}'",
                self.game.writing_direction
            ));
        }
        for (name, b) in &self.boxes {
            if let Some(ref re) = b.match_scene_regex
                && Regex::new(re).is_err()
            {
                errors.push(format!("boxes.{name}.match_scene_regex is invalid regex"));
            }
            if let Some(ref re) = b.match_line_regex
                && Regex::new(re).is_err()
            {
                errors.push(format!("boxes.{name}.match_line_regex is invalid regex"));
            }
            if let Some(ref e) = b.encoding_override
                && !valid_enc.contains(&e.as_str())
            {
                errors.push(format!("boxes.{name}.encoding_override '{e}' is invalid"));
            }
        }
        for pat in &self.tags.extra_patterns {
            if Regex::new(pat).is_err() {
                errors.push(format!("tags.extra_patterns '{pat}' is invalid regex"));
            }
        }
        for pat in &self.rules.protected_line_regexes {
            if Regex::new(pat).is_err() {
                errors.push(format!(
                    "rules.protected_line_regexes '{pat}' is invalid regex"
                ));
            }
        }
        for c in &self.rules.custom_checks {
            for (field, opt) in [
                ("match_line_regex", &c.match_line_regex),
                ("match_scene_regex", &c.match_scene_regex),
                ("forbid_regex", &c.forbid_regex),
                ("require_regex", &c.require_regex),
            ] {
                if let Some(re) = opt
                    && Regex::new(re).is_err()
                {
                    errors.push(format!("rules.custom_checks.{}.{field} invalid regex", c.id));
                }
            }
        }
        let mut seen_t = BTreeSet::new();
        for t in &self.targets {
            if !super::is_safe_id(&t.id) {
                errors.push(format!("target id '{}' is not a safe ASCII id", t.id));
            }
            if !seen_t.insert(t.id.clone()) {
                errors.push(format!("duplicate target id '{}'", t.id));
            }
            if !matches!(
                t.kind.as_str(),
                "fixed_slots" | "pointer_table" | "length_prefixed" | "json_map"
            ) {
                errors.push(format!("target '{}' has invalid kind '{}'", t.id, t.kind));
            }
            if t.align == 0 || !t.align.is_power_of_two() {
                errors.push(format!(
                    "target '{}' align must be a power of two (got {})",
                    t.id, t.align
                ));
            }
            for r in &t.regions {
                if r.end < r.start {
                    errors.push(format!(
                        "target '{}' region {:#x}..{:#x} is inverted",
                        t.id, r.start, r.end
                    ));
                }
            }
            for r in &t.reserved_ranges {
                if r.end < r.start {
                    errors.push(format!(
                        "target '{}' reserved_range {:#x}..{:#x} is inverted",
                        t.id, r.start, r.end
                    ));
                }
            }
        }
        let has_pt = self
            .game
            .target_langs
            .iter()
            .any(|l| l.eq_ignore_ascii_case("pt-br") || l.eq_ignore_ascii_case("pt"));
        if has_pt
            && matches!(self.encoding.kind.as_str(), "shift_jis" | "ascii" | "euc_jp")
            && self.normalization.diacritics == "keep"
        {
            warnings.push(format!(
                "pt-BR targeted with encoding '{}' and diacritics='keep': accented chars cannot be encoded natively unless remapped via .tbl",
                self.encoding.kind
            ));
        }
        if self.game.writing_direction == "vertical_rl" {
            warnings.push(
                "game.writing_direction is 'vertical_rl' (tategaki): Western text requires a horizontal-rendering engine patch or rotated glyph font".into(),
            );
        }
        (errors, warnings)
    }

    /// Resolve the effective `(box_name, BoxProfile)` for a given scene & line.
    pub fn resolve_box(
        &self,
        category: SceneCategory,
        scene_id: &str,
        line_id: &str,
        explicit_box: Option<&str>,
    ) -> (String, BoxProfile) {
        if let Some(name) = explicit_box
            && let Some(b) = self.boxes.get(name)
        {
            return (name.to_string(), b.clone());
        }
        let cat_en = match category {
            SceneCategory::Cutscene => "cutscene",
            SceneCategory::Dialogue => "dialogue",
            SceneCategory::Ui => "ui",
            SceneCategory::System => "system",
            SceneCategory::Graphic => "graphic",
        };
        let cat_pt = category.as_str();
        // Priority 1: line/scene regex-matched non-default boxes.
        for (name, b) in &self.boxes {
            if name == "default" {
                continue;
            }
            let has_re = b.match_line_regex.is_some() || b.match_scene_regex.is_some();
            if !has_re {
                continue;
            }
            let line_ok = b
                .match_line_regex
                .as_deref()
                .is_none_or(|re| Regex::new(re).is_ok_and(|r| r.is_match(line_id)));
            let scene_ok = b
                .match_scene_regex
                .as_deref()
                .is_none_or(|re| Regex::new(re).is_ok_and(|r| r.is_match(scene_id)));
            let cat_ok = b.match_categories.is_empty()
                || b.match_categories
                    .iter()
                    .any(|c| c.eq_ignore_ascii_case(cat_en) || c.eq_ignore_ascii_case(cat_pt));
            if line_ok && scene_ok && cat_ok {
                return (name.clone(), b.clone());
            }
        }
        // Priority 2: category-matched non-default boxes.
        for (name, b) in &self.boxes {
            if name == "default" || b.match_categories.is_empty() {
                continue;
            }
            if b.match_categories
                .iter()
                .any(|c| c.eq_ignore_ascii_case(cat_en) || c.eq_ignore_ascii_case(cat_pt))
            {
                return (name.clone(), b.clone());
            }
        }
        self.boxes
            .get("default")
            .cloned()
            .map(|b| ("default".into(), b))
            .unwrap_or_else(|| ("default".into(), BoxProfile::default()))
    }
}

fn quirk(
    id: &str,
    category: &str,
    severity: &str,
    summary: &str,
    rule: &str,
    verified: bool,
) -> GameQuirk {
    GameQuirk {
        id: id.into(),
        category: category.into(),
        severity: severity.into(),
        summary: summary.into(),
        rule: rule.into(),
        workaround: String::new(),
        verified,
    }
}

fn default_boxes() -> BTreeMap<String, BoxProfile> {
    let mut m = BTreeMap::new();
    m.insert(
        "default".into(),
        BoxProfile {
            expansion_warn_ratio: 2.5,
            forbid_empty: true,
            ..Default::default()
        },
    );
    m.insert(
        "dialogue".into(),
        BoxProfile {
            match_categories: vec!["dialogue".into(), "cutscene".into()],
            max_px: Some(236),
            max_lines: Some(3),
            max_pages: Some(4),
            can_add_pages: true,
            padding_px: 16,
            padding_v_px: 6,
            speaker_line_cost: 1,
            expansion_warn_ratio: 2.5,
            forbid_empty: true,
            ..Default::default()
        },
    );
    m.insert(
        "menu".into(),
        BoxProfile {
            match_categories: vec!["ui".into(), "system".into()],
            max_px: Some(128),
            max_lines: Some(1),
            max_pages: Some(1),
            can_add_pages: false,
            expansion_warn_ratio: 2.0,
            forbid_empty: true,
            ..Default::default()
        },
    );
    m
}
