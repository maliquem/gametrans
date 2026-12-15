use super::codec::{
    DteCandidate, LATIN_ASCII, LATIN_ES_FR, LATIN_PT_BR, TextCodec, apply_line_endings,
    format_hex, is_latin_diacritic, normalize_text, parse_hex, suggest_dte_entries,
};
use super::profile::{BoxProfile, CustomRuleCheck, InsertionProfile, SlotOverride, TagProfile};
use super::wrap::{WrapLimits, wrap_and_measure};
use crate::lint::{FontMetrics, find_eastern_char, strip_tags};
use crate::scanner::extract_tags;
use anyhow::{Context, Result};
use gt_core::{IssueSeverity, Scene, SceneCategory, SceneState, TargetLang};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InsertIssue {
    pub scene_id: String,
    pub line_id: String,
    pub code: String,
    pub severity: IssueSeverity,
    pub blocking: bool,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedEntry {
    pub scene_id: String,
    pub line_id: String,
    pub box_name: String,
    pub encoding: String,
    pub protected: bool,
    pub source: String,
    pub raw_translation: String,
    pub normalized_text: String,
    pub wrapped_text: String,
    pub pages: Vec<Vec<String>>,
    pub hex_bytes: String,
    pub byte_len: usize,
    pub payload_len: usize,
    pub code_units: usize,
    pub max_line_px: u32,
    pub max_line_chars: u32,
    pub line_count: u32,
    pub page_count: u32,
    pub box_w_px: u32,
    pub box_h_px: u32,
    pub expansion_ratio: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub normalizations: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<usize>,
    pub ok: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExpansionSample {
    pub line_id: String,
    pub box_name: String,
    pub src_chars: usize,
    pub dst_chars: usize,
    pub ratio: f64,
    pub byte_len: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrepareReport {
    pub target_lang: String,
    pub total_lines: usize,
    pub encoded_lines: usize,
    pub missing_translations: usize,
    pub protected_lines: usize,
    pub unreviewed_scenes: Vec<String>,
    pub unverified_critical_quirks: Vec<String>,
    pub fmv_unapproved: bool,
    pub blocking_errors: usize,
    pub warnings: usize,
    pub passed: bool,
    pub gate_passed: bool,
    pub total_bytes: usize,
    pub max_line_bytes: usize,
    pub counts_by_code: BTreeMap<String, usize>,
    pub missing_glyph_freq: BTreeMap<String, usize>,
    pub overflow_line_ids: Vec<String>,
    pub top_expansions: Vec<ExpansionSample>,
    pub issues: Vec<InsertIssue>,
    pub issues_truncated: usize,
}

/// Scene-scoped translation lookup avoiding collisions when multiple scenes share `L0001..` IDs.
#[derive(Clone, Debug, Default)]
pub struct TranslationLookup {
    pub by_scene: BTreeMap<(String, String), String>,
    pub flat: BTreeMap<String, String>,
}

impl TranslationLookup {
    pub fn insert_scoped(&mut self, scene_id: String, line_id: String, text: String) {
        self.by_scene.insert((scene_id, line_id), text);
    }

    pub fn insert_flat(&mut self, line_id: String, text: String) {
        self.flat.insert(line_id, text);
    }

    pub fn get(&self, scene_id: &str, line_id: &str) -> Option<&String> {
        self.by_scene
            .get(&(scene_id.to_string(), line_id.to_string()))
            .or_else(|| self.flat.get(line_id))
    }

    pub fn is_empty(&self) -> bool {
        self.by_scene.is_empty() && self.flat.is_empty()
    }
}

/// External global gate signals passed by the CLI/MCP caller.
#[derive(Clone, Debug, Default)]
pub struct GlobalGateContext {
    pub fmv_manifest_present: bool,
    pub fmv_approved: bool,
    pub check_review_state: bool,
    pub max_issues_in_report: usize,
}

struct CompiledBox {
    name: String,
    profile: BoxProfile,
    scene_re: Option<Regex>,
    line_re: Option<Regex>,
}

struct CompiledCheck {
    spec: CustomRuleCheck,
    scene_re: Option<Regex>,
    line_re: Option<Regex>,
    forbid_re: Option<Regex>,
    require_re: Option<Regex>,
}

struct PreparedRuntime {
    base_dir: std::path::PathBuf,
    default_codec: TextCodec,
    codec_cache: BTreeMap<String, TextCodec>,
    font: Option<FontMetrics>,
    extra_tag_res: Vec<Regex>,
    protected_res: Vec<Regex>,
    compiled_boxes: Vec<CompiledBox>,
    compiled_checks: Vec<CompiledCheck>,
    ignored_tags: BTreeSet<String>,
    allow_eastern: BTreeSet<char>,
}

impl PreparedRuntime {
    fn build(
        profile: &InsertionProfile,
        base_dir: &Path,
        font_override: Option<FontMetrics>,
    ) -> Result<Self> {
        let default_codec = TextCodec::from_profile(&profile.encoding, base_dir)?;
        let font = build_effective_font(profile, font_override);
        let extra_tag_res = compile_regex_list(&profile.tags.extra_patterns, "tags.extra_patterns")?;
        let protected_res =
            compile_regex_list(&profile.rules.protected_line_regexes, "rules.protected_line_regexes")?;
        let mut compiled_boxes = Vec::new();
        for (name, bp) in &profile.boxes {
            if name == "default" {
                continue;
            }
            compiled_boxes.push(CompiledBox {
                name: name.clone(),
                profile: bp.clone(),
                scene_re: bp
                    .match_scene_regex
                    .as_deref()
                    .map(Regex::new)
                    .transpose()
                    .with_context(|| format!("boxes.{name}.match_scene_regex"))?,
                line_re: bp
                    .match_line_regex
                    .as_deref()
                    .map(Regex::new)
                    .transpose()
                    .with_context(|| format!("boxes.{name}.match_line_regex"))?,
            });
        }
        let mut compiled_checks = Vec::new();
        for c in &profile.rules.custom_checks {
            compiled_checks.push(CompiledCheck {
                scene_re: c.match_scene_regex.as_deref().map(Regex::new).transpose()?,
                line_re: c.match_line_regex.as_deref().map(Regex::new).transpose()?,
                forbid_re: c.forbid_regex.as_deref().map(Regex::new).transpose()?,
                require_re: c.require_regex.as_deref().map(Regex::new).transpose()?,
                spec: c.clone(),
            });
        }
        let mut ignored_tags: BTreeSet<String> = profile.tags.ignored_tags.iter().cloned().collect();
        if profile.wrap.allow_page_split && !profile.encoding.page_token.is_empty() {
            ignored_tags.insert(profile.encoding.page_token.clone());
        }
        Ok(Self {
            base_dir: base_dir.to_path_buf(),
            default_codec,
            codec_cache: BTreeMap::new(),
            font,
            extra_tag_res,
            protected_res,
            compiled_boxes,
            compiled_checks,
            ignored_tags,
            allow_eastern: profile.normalization.allowed_eastern_set(),
        })
    }

    fn resolve_box<'a>(
        &'a self,
        profile: &'a InsertionProfile,
        category: SceneCategory,
        scene_id: &str,
        line_id: &str,
        explicit: Option<&str>,
    ) -> (&'a str, &'a BoxProfile) {
        static FALLBACK: std::sync::OnceLock<BoxProfile> = std::sync::OnceLock::new();
        let default_box = || {
            (
                "default",
                profile
                    .boxes
                    .get("default")
                    .unwrap_or_else(|| FALLBACK.get_or_init(BoxProfile::default)),
            )
        };
        if let Some(name) = explicit {
            if name == "default" {
                return default_box();
            }
            if let Some(cb) = self.compiled_boxes.iter().find(|b| b.name == name) {
                return (&cb.name, &cb.profile);
            }
        }
        let (cat_en, cat_pt) = cat_names(category);
        for cb in &self.compiled_boxes {
            if cb.scene_re.is_none() && cb.line_re.is_none() {
                continue;
            }
            let s_ok = cb.scene_re.as_ref().is_none_or(|r| r.is_match(scene_id));
            let l_ok = cb.line_re.as_ref().is_none_or(|r| r.is_match(line_id));
            let c_ok = cat_matches(&cb.profile.match_categories, cat_en, cat_pt);
            if s_ok && l_ok && c_ok {
                return (&cb.name, &cb.profile);
            }
        }
        for cb in &self.compiled_boxes {
            if !cb.profile.match_categories.is_empty()
                && cat_matches(&cb.profile.match_categories, cat_en, cat_pt)
            {
                return (&cb.name, &cb.profile);
            }
        }
        default_box()
    }

    fn codec_for(&mut self, profile: &InsertionProfile, kind: &str) -> Result<&TextCodec> {
        if kind == profile.encoding.kind {
            return Ok(&self.default_codec);
        }
        if !self.codec_cache.contains_key(kind) {
            let mut cfg = profile.encoding.clone();
            cfg.kind = kind.to_string();
            let c = TextCodec::from_profile(&cfg, &self.base_dir)?;
            self.codec_cache.insert(kind.to_string(), c);
        }
        Ok(&self.codec_cache[kind])
    }
}

/// Build effective `FontMetrics` by layering profile defaults and inline tag widths onto loaded JSON.
pub fn build_effective_font(
    profile: &InsertionProfile,
    loaded: Option<FontMetrics>,
) -> Option<FontMetrics> {
    let mut fm = match loaded {
        Some(f) => f,
        None if profile.font.default_glyph_px > 0
            || profile.font.space_px > 0
            || profile.font.halfwidth_px > 0
            || profile.font.fullwidth_px > 0 =>
        {
            FontMetrics::default()
        }
        None => return None,
    };
    if fm.default_glyph_px == 0 && profile.font.default_glyph_px > 0 {
        fm.default_glyph_px = profile.font.default_glyph_px;
    }
    if fm.space_px == 0 && profile.font.space_px > 0 {
        fm.space_px = profile.font.space_px;
    }
    if fm.tracking_px == 0 && profile.font.tracking_px != 0 {
        fm.tracking_px = profile.font.tracking_px;
    }
    if fm.line_height_px == 0 && profile.font.line_height_px > 0 {
        fm.line_height_px = profile.font.line_height_px;
    }
    if fm.default_var_px == 0 && profile.tags.default_var_px > 0 {
        fm.default_var_px = profile.tags.default_var_px;
    }
    for (k, &v) in &profile.tags.var_widths_px {
        fm.tag_widths_px.entry(k.clone()).or_insert(v);
    }
    for (k, &v) in &profile.tags.icon_widths_px {
        fm.tag_widths_px.entry(k.clone()).or_insert(v);
    }
    if profile.font.halfwidth_px > 0 {
        for ch in '!'..='~' {
            fm.glyph_widths.entry(ch).or_insert(profile.font.halfwidth_px);
        }
    }
    if profile.font.fullwidth_px > 0 {
        for u in 0xFF01u32..=0xFF5Eu32 {
            if let Some(ch) = char::from_u32(u) {
                fm.glyph_widths.entry(ch).or_insert(profile.font.fullwidth_px);
            }
        }
        fm.glyph_widths
            .entry('\u{3000}')
            .or_insert(profile.font.fullwidth_px);
    }
    Some(fm)
}

/// Run the full deterministic Western-into-Eastern normalization, validation, wrap, and encode pass.
#[allow(clippy::too_many_arguments)]
pub fn prepare_insertion(
    profile: &InsertionProfile,
    base_dir: &Path,
    lang: TargetLang,
    scenes: &[Scene],
    translations: &TranslationLookup,
    slots: &[SlotOverride],
    font_override: Option<FontMetrics>,
    gate_ctx: &GlobalGateContext,
) -> Result<(PrepareReport, Vec<PreparedEntry>)> {
    let mut rt = PreparedRuntime::build(profile, base_dir, font_override)?;
    let lang_str = lang.as_str();
    let max_issues = if gate_ctx.max_issues_in_report == 0 {
        500
    } else {
        gate_ctx.max_issues_in_report
    };

    let mut report = PrepareReport {
        target_lang: lang_str.into(),
        total_lines: 0,
        encoded_lines: 0,
        missing_translations: 0,
        protected_lines: 0,
        unreviewed_scenes: vec![],
        unverified_critical_quirks: vec![],
        fmv_unapproved: false,
        blocking_errors: 0,
        warnings: 0,
        passed: false,
        gate_passed: false,
        total_bytes: 0,
        max_line_bytes: 0,
        counts_by_code: BTreeMap::new(),
        missing_glyph_freq: BTreeMap::new(),
        overflow_line_ids: vec![],
        top_expansions: vec![],
        issues: vec![],
        issues_truncated: 0,
    };
    let mut entries = Vec::new();
    let mut overflow_set = BTreeSet::new();

    for sc in scenes {
        if gate_ctx.check_review_state {
            let st = sc
                .state_by_lang
                .get(&lang)
                .copied()
                .unwrap_or(SceneState::Pending);
            if !matches!(st, SceneState::Reviewed | SceneState::Audited) {
                report.unreviewed_scenes.push(sc.id.clone());
            }
        }
        for line in &sc.lines {
            report.total_lines += 1;
            let slot = slots
                .iter()
                .find(|s| s.scene_id.as_deref() == Some(sc.id.as_str()) && s.line_id == line.line_id)
                .or_else(|| slots.iter().find(|s| s.scene_id.is_none() && s.line_id == line.line_id));
            let is_protected = slot.is_some_and(|s| s.protected)
                || rt.protected_res.iter().any(|r| r.is_match(&line.line_id));
            let Some(raw_tr) = translations.get(&sc.id, &line.line_id) else {
                if is_protected {
                    report.protected_lines += 1;
                    continue;
                }
                report.missing_translations += 1;
                push_issue(
                    &mut report,
                    max_issues,
                    InsertIssue {
                        scene_id: sc.id.clone(),
                        line_id: line.line_id.clone(),
                        code: "MISSING_TRANSLATION".into(),
                        severity: IssueSeverity::Error,
                        blocking: true,
                        message: "No translation found for line".into(),
                        hint: None,
                    },
                );
                continue;
            };
            if is_protected && raw_tr != &line.source {
                push_issue(
                    &mut report,
                    max_issues,
                    InsertIssue {
                        scene_id: sc.id.clone(),
                        line_id: line.line_id.clone(),
                        code: "PROTECTED_LINE_MODIFIED".into(),
                        severity: IssueSeverity::Error,
                        blocking: true,
                        message: "Protected line differs from original source".into(),
                        hint: Some("Restore original string or remove protected rule.".into()),
                    },
                );
            }
            if is_protected {
                report.protected_lines += 1;
            }

            let entry = process_single_line(
                profile,
                &mut rt,
                lang_str,
                sc,
                line,
                raw_tr,
                slot,
                is_protected,
                max_issues,
                &mut report,
                &mut overflow_set,
            )?;
            report.total_bytes += entry.byte_len;
            report.max_line_bytes = report.max_line_bytes.max(entry.byte_len);
            if entry.ok {
                report.encoded_lines += 1;
            }
            entries.push(entry);
        }
    }

    report.overflow_line_ids = overflow_set.into_iter().collect();
    report.top_expansions.sort_by(|a, b| {
        b.ratio
            .partial_cmp(&a.ratio)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    report.top_expansions.truncate(20);

    for q in &profile.game.quirks {
        if q.severity.eq_ignore_ascii_case("critical") && !q.verified {
            report.unverified_critical_quirks.push(q.id.clone());
        }
    }
    report.fmv_unapproved = gate_ctx.fmv_manifest_present && !gate_ctx.fmv_approved;

    report.passed = report.blocking_errors == 0;
    let global_ok = (!profile.rules.block_on_unreviewed_scenes || report.unreviewed_scenes.is_empty())
        && (!profile.rules.block_on_unverified_critical_quirks
            || report.unverified_critical_quirks.is_empty())
        && (!profile.rules.require_approved_fmv_if_present || !report.fmv_unapproved);
    report.gate_passed = report.passed && global_ok;

    Ok((report, entries))
}

/// Validate a single scene's translated lines directly against an `InsertionProfile` so `lint_scene`
/// catches byte budgets, SOV->SVO `ordered_tags`, `speaker_line_cost`, `page_token`, `.tbl` unmapped
/// glyphs, and `custom_checks` during Step 2 instead of failing late at `insert_prepare`.
pub fn lint_scene_against_profile(
    profile: &InsertionProfile,
    base_dir: &Path,
    scene: &Scene,
    lang: TargetLang,
    translations: &BTreeMap<String, String>,
    slots: &[SlotOverride],
    font_override: Option<FontMetrics>,
) -> Result<Vec<gt_core::LintIssue>> {
    let mut lookup = TranslationLookup::default();
    for (line_id, text) in translations {
        lookup.insert_scoped(scene.id.clone(), line_id.clone(), text.clone());
    }
    let gate_ctx = GlobalGateContext {
        fmv_manifest_present: false,
        fmv_approved: true,
        check_review_state: false,
        max_issues_in_report: 500,
    };
    let (prep_rep, _) = prepare_insertion(
        profile,
        base_dir,
        lang,
        std::slice::from_ref(scene),
        &lookup,
        slots,
        font_override,
        &gate_ctx,
    )?;
    let mut out = Vec::with_capacity(prep_rep.issues.len());
    for iss in prep_rep.issues {
        let mapped_code = match iss.code.as_str() {
            "MISSING_TRANSLATION" => "MISSING_LINE".to_string(),
            "WIDTH_OVERFLOW" => "VWF_WIDTH_OVERFLOW".to_string(),
            "LINE_OVERFLOW" => "VWF_LINE_OVERFLOW".to_string(),
            "RESIDUAL_EASTERN_CHAR" => "RESIDUAL_CJK".to_string(),
            other => other.to_string(),
        };
        let severity = if iss.blocking {
            IssueSeverity::Error
        } else {
            IssueSeverity::Warning
        };
        out.push(gt_core::LintIssue {
            line_id: iss.line_id,
            code: mapped_code,
            severity,
            message: iss.message,
            suggestion: iss.hint,
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn process_single_line(
    profile: &InsertionProfile,
    rt: &mut PreparedRuntime,
    lang_str: &str,
    sc: &Scene,
    line: &gt_core::SceneLine,
    raw_tr: &str,
    slot: Option<&SlotOverride>,
    is_protected: bool,
    max_issues: usize,
    report: &mut PrepareReport,
    overflow_set: &mut BTreeSet<String>,
) -> Result<PreparedEntry> {
    let (box_name_ref, box_ref) = rt.resolve_box(
        profile,
        sc.category,
        &sc.id,
        &line.line_id,
        slot.and_then(|s| s.box_name.as_deref()),
    );
    let box_name = box_name_ref.to_string();
    let box_cfg = box_ref.clone();
    let enc_kind = slot
        .and_then(|s| s.encoding.as_deref())
        .or(box_cfg.encoding_override.as_deref())
        .unwrap_or(&profile.encoding.kind)
        .to_string();
    let norm_cfg = profile.normalization.resolved_for(lang_str, &box_cfg);
    let (normalized, norm_tags) = normalize_text(raw_tr, &norm_cfg);
    let mut line_ok = true;
    let mut local_issues: Vec<InsertIssue> = Vec::new();
    let mut flag = |code: &str, sev: IssueSeverity, blocking: bool, msg: String, hint: Option<&str>| {
        if blocking {
            line_ok = false;
        }
        local_issues.push(InsertIssue {
            scene_id: sc.id.clone(),
            line_id: line.line_id.clone(),
            code: code.into(),
            severity: sev,
            blocking,
            message: msg,
            hint: hint.map(str::to_string),
        });
    };

    if box_cfg.forbid_empty && normalized.trim().is_empty() && !line.source.trim().is_empty() {
        flag(
            "EMPTY_TRANSLATION",
            IssueSeverity::Error,
            true,
            "Non-empty source normalized to empty string".into(),
            None,
        );
    }

    if box_cfg.preserve_edge_whitespace {
        let src_lead = line.source.len() - line.source.trim_start().len();
        let src_trail = line.source.len() - line.source.trim_end().len();
        let dst_lead = raw_tr.len() - raw_tr.trim_start().len();
        let dst_trail = raw_tr.len() - raw_tr.trim_end().len();
        if (src_lead > 0) != (dst_lead > 0) || (src_trail > 0) != (dst_trail > 0) {
            flag(
                "EDGE_WHITESPACE_CHANGED",
                IssueSeverity::Warning,
                false,
                "Leading or trailing whitespace differs from source (concatenation fragment risk)".into(),
                Some("Preserve intentional boundary spaces for concatenated strings.".into()),
            );
        }
    }

    // Tag integrity (parity, relative order, open/close pairing, anchors, literal escapes).
    check_tags(
        profile,
        rt,
        &line.source,
        &normalized,
        &mut flag,
    );

    // Diacritics policy `error` check before encoding.
    if norm_cfg.diacritics == "error" {
        let visible = strip_tags(&normalized);
        let acc: Vec<char> = visible.chars().filter(|&c| is_latin_diacritic(c)).collect();
        if !acc.is_empty() {
            flag(
                "DISALLOWED_DIACRITIC",
                IssueSeverity::Error,
                profile.rules.block_on_missing_glyph,
                format!("Diacritics rejected by policy: {:?}", dedup_chars(&acc)),
                Some("Set diacritics='keep' (with remapped font/.tbl) or 'strip' (explicit ASCII fallback).".into()),
            );
        }
    }

    // Residual Eastern script / unexpected fullwidth ASCII.
    let allow_fw = norm_cfg.width_mode == "to_fullwidth";
    let visible_for_cjk = strip_tags(&normalized);
    if !is_protected
        && let Some(ch) = find_eastern_char(&visible_for_cjk, allow_fw, &rt.allow_eastern)
    {
        flag(
            "RESIDUAL_EASTERN_CHAR",
            IssueSeverity::Error,
            profile.rules.block_on_residual_eastern,
            format!("Residual Eastern/fullwidth char '{ch}' (U+{:04X})", ch as u32),
            Some("Translate, add to allow_eastern_chars, or enable fold_cjk_punctuation/to_halfwidth.".into()),
        );
    }

    // Wrap & measure.
    let limits = WrapLimits {
        max_px: slot.and_then(|s| s.max_px).or(line.max_px).or(box_cfg.max_px),
        max_chars: slot.and_then(|s| s.max_chars).or(box_cfg.max_chars),
        max_lines: slot.and_then(|s| s.max_lines).or(line.max_lines).or(box_cfg.max_lines),
        max_pages: slot.and_then(|s| s.max_pages).or(box_cfg.max_pages),
        can_add_pages: slot.and_then(|s| s.can_add_pages).unwrap_or(box_cfg.can_add_pages),
        first_line_indent_px: if slot.is_some_and(|s| s.has_quote) {
            box_cfg.quote_indent_px
        } else {
            0
        },
        speaker_line_cost: if slot.is_some_and(|s| s.speaker_line)
            || line.speaker_id.as_deref().is_some_and(|s| !s.is_empty())
        {
            box_cfg.speaker_line_cost
        } else {
            0
        },
    };
    let wrapped = wrap_and_measure(
        &normalized,
        &profile.wrap,
        &box_cfg,
        rt.font.as_ref(),
        &profile.tags,
        &profile.encoding.newline_token,
        &profile.encoding.page_token,
        limits,
    );
    if !wrapped.width_overflow_lines.is_empty() {
        overflow_set.insert(line.line_id.clone());
        flag(
            "WIDTH_OVERFLOW",
            IssueSeverity::Error,
            profile.rules.block_on_overflow,
            format!("Line width overflow: {}", wrapped.width_overflow_lines[0]),
            Some("Shorten text, enable wrap.mode=auto_px/auto_chars, or run vwf_shorten_overflows.".into()),
        );
    }
    if wrapped.line_overflow {
        overflow_set.insert(line.line_id.clone());
        flag(
            "LINE_OVERFLOW",
            IssueSeverity::Error,
            profile.rules.block_on_overflow,
            format!(
                "Page uses {} lines (max {:?})",
                wrapped.line_count, limits.max_lines
            ),
            Some("Tighten text or enable can_add_pages/allow_page_split if not voice-timed.".into()),
        );
    }
    if wrapped.page_overflow {
        overflow_set.insert(line.line_id.clone());
        flag(
            "PAGE_OVERFLOW",
            IssueSeverity::Error,
            profile.rules.block_on_overflow,
            format!(
                "Uses {} pages (can_add_pages={}, max {:?})",
                wrapped.page_count, limits.can_add_pages, limits.max_pages
            ),
            Some("Keep within original page count (critical for voice-timed or menu lines).".into()),
        );
    }

    // Font charset check (if `font_widths.json` supplies explicit allowed_charset).
    if let Some(ref fm) = rt.font
        && !fm.allowed_charset.is_empty()
    {
        let mut bad = Vec::new();
        for ch in strip_tags(&wrapped.text).chars() {
            if !ch.is_control() && !fm.allowed_charset.contains(&ch) {
                *report.missing_glyph_freq.entry(ch.to_string()).or_insert(0) += 1;
                if !bad.contains(&ch) {
                    bad.push(ch);
                }
            }
        }
        if !bad.is_empty() {
            flag(
                "FONT_MISSING_GLYPH",
                IssueSeverity::Error,
                profile.rules.block_on_missing_glyph,
                format!("Characters absent from font allowed_charset: {bad:?}"),
                Some("Run insert_font_plan to remap/inject missing glyphs.".into()),
            );
        }
    }

    // Binary encode + round-trip check + optional per-slot prefix/suffix.
    let prefix = match slot.and_then(|s| s.prefix_hex.as_deref()) {
        Some(h) if !h.is_empty() => parse_hex(h)?,
        _ => vec![],
    };
    let suffix = match slot.and_then(|s| s.suffix_hex.as_deref()) {
        Some(h) if !h.is_empty() => parse_hex(h)?,
        _ => vec![],
    };
    let text_to_encode = if norm_cfg.line_endings == "crlf"
        && enc_kind == "tbl"
        && profile.encoding.newline_token == "\n"
    {
        wrapped.text.clone()
    } else {
        apply_line_endings(&wrapped.text, &norm_cfg.line_endings)
    };
    let enc_res = rt.codec_for(profile, &enc_kind)?.encode_and_verify(&text_to_encode)?;
    let literal_tags = rt.codec_for(profile, &enc_kind)?.tags_without_code(&text_to_encode);
    if !literal_tags.is_empty() {
        // Only a warning: engines that parse printf-style tags at run time do want the letters.
        flag(
            "UNMAPPED_TAG",
            IssueSeverity::Warning,
            false,
            format!("No .tbl code for {literal_tags:?}: the game will show the tag as plain text"),
            Some("Add HEX=<TAG> to the .tbl or to encoding.extra_entries, unless the engine reads the tag as text.".into()),
        );
    }
    let mut full_bytes = Vec::with_capacity(prefix.len() + enc_res.bytes.len() + suffix.len());
    full_bytes.extend_from_slice(&prefix);
    full_bytes.extend_from_slice(&enc_res.bytes);
    full_bytes.extend_from_slice(&suffix);

    if !enc_res.unmapped_chars.is_empty() {
        for &ch in &enc_res.unmapped_chars {
            *report.missing_glyph_freq.entry(ch.to_string()).or_insert(0) += 1;
        }
        flag(
            "UNMAPPED_GLYPH",
            IssueSeverity::Error,
            profile.rules.block_on_missing_glyph,
            format!("Encoding '{enc_kind}' cannot encode {:?}", enc_res.unmapped_chars),
            Some("Add to .tbl via insert_font_plan or adjust normalization/diacritics.".into()),
        );
    }
    if enc_res.embedded_terminator {
        flag(
            "EMBEDDED_TERMINATOR",
            IssueSeverity::Error,
            profile.rules.block_on_tag_error,
            "Encoded payload contains the string terminator before the end".into(),
            Some("Remove stray terminator or change encoding.".into()),
        );
    }
    if !enc_res.forbidden_bytes_hit.is_empty() {
        flag(
            "FORBIDDEN_BYTE",
            IssueSeverity::Error,
            profile.rules.block_on_tag_error,
            format!("Encoded payload contains forbidden byte(s): {:02X?}", enc_res.forbidden_bytes_hit),
            None,
        );
    }
    if !enc_res.roundtrip_ok && enc_res.unmapped_chars.is_empty() && !enc_res.embedded_terminator {
        flag(
            "ENCODE_ROUNDTRIP_MISMATCH",
            IssueSeverity::Error,
            profile.rules.block_on_roundtrip_mismatch,
            format!(
                "Encode->decode round-trip failed: {}",
                enc_res.roundtrip_diff.as_deref().unwrap_or("mismatch")
            ),
            Some("Check for ambiguous/overlapping .tbl codes.".into()),
        );
    }

    let max_bytes = slot.and_then(|s| s.max_bytes).or(box_cfg.max_bytes);
    if let Some(mb) = max_bytes
        && full_bytes.len() > mb
    {
        overflow_set.insert(line.line_id.clone());
        flag(
            "BYTE_OVERFLOW",
            IssueSeverity::Error,
            profile.rules.block_on_byte_overflow,
            format!("Encoded size {} bytes exceeds max_bytes {} (+{}B)", full_bytes.len(), mb, full_bytes.len() - mb),
            Some("Shorten string, use DTE/MTE, or relocate via pointer_table target.".into()),
        );
    }
    let max_cu = slot.and_then(|s| s.max_code_units).or(box_cfg.max_code_units);
    if let Some(mcu) = max_cu
        && enc_res.code_units > mcu
    {
        overflow_set.insert(line.line_id.clone());
        flag(
            "CODE_UNIT_OVERFLOW",
            IssueSeverity::Error,
            profile.rules.block_on_byte_overflow,
            format!("Encoded length {} code units exceeds max_code_units {mcu}", enc_res.code_units),
            None,
        );
    }

    // Expansion ratio tracking (CJK -> Western).
    let src_chars = strip_tags(&line.source).chars().filter(|c| !c.is_whitespace()).count();
    let dst_chars = strip_tags(&wrapped.text).chars().filter(|c| !c.is_whitespace()).count();
    let ratio = if src_chars > 0 {
        ((dst_chars as f64 / src_chars as f64) * 100.0).round() / 100.0
    } else {
        1.0
    };
    if src_chars >= 3 && ratio > box_cfg.expansion_warn_ratio {
        flag(
            "HIGH_EXPANSION_RATIO",
            IssueSeverity::Warning,
            false,
            format!(
                "Western text expanded {ratio:.2}x ({src_chars} -> {dst_chars} chars, warn > {:.2}x)",
                box_cfg.expansion_warn_ratio
            ),
            Some("Double-check tight UI/RAM/ROM budgets.".into()),
        );
    }
    if src_chars >= 2 {
        report.top_expansions.push(ExpansionSample {
            line_id: line.line_id.clone(),
            box_name: box_name.clone(),
            src_chars,
            dst_chars,
            ratio,
            byte_len: full_bytes.len(),
        });
    }

    // Custom per-game declarative regex rules.
    for cc in &rt.compiled_checks {
        if cc.scene_re.as_ref().is_some_and(|r| !r.is_match(&sc.id)) {
            continue;
        }
        if cc.line_re.as_ref().is_some_and(|r| !r.is_match(&line.line_id)) {
            continue;
        }
        let is_err = cc.spec.severity.eq_ignore_ascii_case("error");
        let sev = if is_err { IssueSeverity::Error } else { IssueSeverity::Warning };
        if let Some(ref fr) = cc.forbid_re
            && fr.is_match(&wrapped.text)
        {
            flag(&cc.spec.id, sev, is_err, cc.spec.message.clone(), None);
        }
        if let Some(ref rr) = cc.require_re
            && !rr.is_match(&wrapped.text)
        {
            flag(&cc.spec.id, sev, is_err, cc.spec.message.clone(), None);
        }
        if let Some(mr) = cc.spec.max_expansion_ratio
            && src_chars > 0
            && ratio > mr
        {
            flag(
                &cc.spec.id,
                sev,
                is_err,
                format!("{} (ratio {ratio:.2} > {mr:.2})", cc.spec.message),
                None,
            );
        }
    }

    for iss in local_issues {
        push_issue(report, max_issues, iss);
    }

    let line_h = rt
        .font
        .as_ref()
        .map(|f| f.line_height_px)
        .filter(|&h| h > 0)
        .unwrap_or(14);
    let box_w_px = wrapped.max_line_px + box_cfg.padding_px;
    let box_h_px = wrapped.line_count * line_h + box_cfg.padding_v_px;

    Ok(PreparedEntry {
        scene_id: sc.id.clone(),
        line_id: line.line_id.clone(),
        box_name,
        encoding: enc_kind,
        protected: is_protected,
        source: line.source.clone(),
        raw_translation: raw_tr.to_string(),
        normalized_text: normalized,
        wrapped_text: wrapped.text,
        pages: wrapped.pages,
        hex_bytes: format_hex(&full_bytes),
        byte_len: full_bytes.len(),
        payload_len: enc_res.payload_len,
        code_units: enc_res.code_units,
        max_line_px: wrapped.max_line_px,
        max_line_chars: wrapped.max_line_chars,
        line_count: wrapped.line_count,
        page_count: wrapped.page_count,
        box_w_px,
        box_h_px,
        expansion_ratio: ratio,
        normalizations: norm_tags,
        max_bytes,
        ok: line_ok,
    })
}

fn collect_all_tags(text: &str, extra: &[Regex]) -> Vec<String> {
    if extra.is_empty() {
        return extract_tags(text);
    }
    let mut spans: Vec<(usize, usize)> = crate::scanner::extract_tag_spans(text);
    for re in extra {
        for m in re.find_iter(text) {
            spans.push((m.start(), m.end()));
        }
    }
    spans.sort_unstable();
    spans.dedup();
    spans.into_iter().map(|(s, e)| text[s..e].to_string()).collect()
}

fn tag_matches_pattern(tag: &str, pat: &str) -> bool {
    if let Some((pre, suf)) = pat.split_once('*') {
        tag.len() >= pre.len() + suf.len() && tag.starts_with(pre) && tag.ends_with(suf)
    } else {
        tag == pat
    }
}

fn check_tags<F>(
    profile: &InsertionProfile,
    rt: &PreparedRuntime,
    source: &str,
    target: &str,
    flag: &mut F,
) where
    F: FnMut(&str, IssueSeverity, bool, String, Option<&str>),
{
    let tp: &TagProfile = &profile.tags;
    let blk = profile.rules.block_on_tag_error;
    let src_all = collect_all_tags(source, &rt.extra_tag_res);
    let dst_all = collect_all_tags(target, &rt.extra_tag_res);

    let filter = |list: &[String]| -> Vec<String> {
        list.iter()
            .filter(|t| !rt.ignored_tags.contains(*t))
            .cloned()
            .collect()
    };
    let src_f = filter(&src_all);
    let dst_f = filter(&dst_all);
    if counts_map(&src_f) != counts_map(&dst_f) {
        flag(
            "TAG_MISMATCH",
            IssueSeverity::Error,
            blk,
            format!("Tags differ: src={src_f:?} dst={dst_f:?}"),
            Some("Preserve every control code and placeholder (or add layout tags to tags.ignored_tags).".into()),
        );
    }

    if !tp.ordered_tags.is_empty() {
        let keep = |list: &[String]| -> Vec<String> {
            list.iter()
                .filter(|t| tp.ordered_tags.iter().any(|p| tag_matches_pattern(t, p)))
                .cloned()
                .collect()
        };
        let so = keep(&src_all);
        let do_ = keep(&dst_all);
        if so != do_ {
            flag(
                "TAG_ORDER_CHANGED",
                IssueSeverity::Error,
                blk,
                format!("Ordered tags reordered (SOV->SVO risk): src={so:?} dst={do_:?}"),
                Some("Keep non-indexed placeholders in original argument order to avoid printf/engine crash.".into()),
            );
        }
    }

    for [open, close] in &tp.paired_tags {
        let mut depth: i32 = 0;
        let mut unbalanced = false;
        for t in &dst_all {
            if tag_matches_pattern(t, open) {
                depth += 1;
            } else if tag_matches_pattern(t, close) {
                depth -= 1;
                if depth < 0 {
                    unbalanced = true;
                    break;
                }
            }
        }
        if unbalanced || depth != 0 {
            flag(
                "TAG_UNBALANCED_PAIR",
                IssueSeverity::Error,
                blk,
                format!("Unbalanced tag pair '{open}' / '{close}'"),
                None,
            );
        }
    }

    for anchor in &tp.leading_tags {
        if let Some(st) = src_all.first()
            && tag_matches_pattern(st, anchor)
            && !target.starts_with(st.as_str())
        {
            flag(
                "TAG_LEADING_MOVED",
                IssueSeverity::Error,
                blk,
                format!("Leading tag '{st}' must remain at the start of the line"),
                None,
            );
        }
    }
    for anchor in &tp.trailing_tags {
        if let Some(st) = src_all.last()
            && tag_matches_pattern(st, anchor)
            && !target.ends_with(st.as_str())
        {
            flag(
                "TAG_TRAILING_MOVED",
                IssueSeverity::Error,
                blk,
                format!("Trailing tag '{st}' must remain at the end of the line"),
                None,
            );
        }
    }

    if tp.forbid_literal_escapes
        && (target.contains("\\n") || target.contains("\\r") || target.contains("\\t"))
    {
        flag(
            "LITERAL_ESCAPE_LEAK",
            IssueSeverity::Warning,
            false,
            "Contains literal '\\n', '\\r', or '\\t' escape sequence".into(),
            Some("Replace with a real newline or configured newline_token.".into()),
        );
    }
}

/// Glyph coverage & DTE/MTE audit result for `insert_font_plan`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontAuditReport {
    pub encoding: String,
    pub total_unique_chars: usize,
    pub missing_in_encoding: Vec<char>,
    pub missing_in_font_charset: Vec<char>,
    pub used_char_freq: BTreeMap<String, usize>,
    pub spare_tbl_slots: usize,
    pub spare_tbl_preview: Vec<(String, String)>,
    pub dte_candidates: Vec<DteCandidate>,
    pub recommended_western_charset: String,
}

pub fn audit_corpus_glyphs(
    profile: &InsertionProfile,
    codec: &TextCodec,
    font: Option<&FontMetrics>,
    langs: &[TargetLang],
    texts_by_lang: &BTreeMap<TargetLang, Vec<String>>,
    include_es_fr: bool,
    dte_max: usize,
) -> FontAuditReport {
    let mut freq: BTreeMap<char, usize> = BTreeMap::new();
    let mut all_norm: Vec<String> = Vec::new();
    let default_box = profile.boxes.get("default").cloned().unwrap_or_default();
    for (&lang, list) in texts_by_lang {
        let ncfg = profile.normalization.resolved_for(lang.as_str(), &default_box);
        for raw in list {
            let (norm, _) = normalize_text(raw, &ncfg);
            for ch in strip_tags(&norm).chars() {
                if !ch.is_control() {
                    *freq.entry(ch).or_insert(0) += 1;
                }
            }
            all_norm.push(norm);
        }
    }

    let mut target_chars: BTreeSet<char> = freq.keys().copied().collect();
    if target_chars.is_empty() {
        for ch in LATIN_ASCII.chars() {
            target_chars.insert(ch);
        }
    }
    if langs.contains(&TargetLang::PtBr) {
        for ch in LATIN_PT_BR.chars() {
            target_chars.insert(ch);
        }
    }
    if include_es_fr {
        for ch in LATIN_ES_FR.chars() {
            target_chars.insert(ch);
        }
    }

    let missing_in_encoding: Vec<char> = target_chars
        .iter()
        .copied()
        .filter(|&c| !codec.supports_char(c))
        .collect();
    let missing_in_font_charset: Vec<char> = match font {
        Some(fm) if !fm.allowed_charset.is_empty() => target_chars
            .iter()
            .copied()
            .filter(|c| !fm.allowed_charset.contains(c))
            .collect(),
        _ => vec![],
    };

    // Spare single-char `.tbl` slots: entries whose character is never used in the Western corpus.
    let mut spare = Vec::new();
    for (bytes, tok) in &codec.table.decode_map {
        let mut it = tok.chars();
        if let (Some(ch), None) = (it.next(), it.next())
            && !ch.is_ascii()
            && !target_chars.contains(&ch)
            && !is_latin_diacritic(ch)
        {
            spare.push((format_hex(bytes), tok.clone()));
        }
    }
    let spare_tbl_slots = spare.len();
    let spare_tbl_preview = spare.into_iter().take(40).collect();

    let dte_candidates = suggest_dte_entries(
        all_norm.iter().map(String::as_str),
        profile.encoding.unit_bytes,
        dte_max,
        2,
        6,
    );

    let mut rec: BTreeSet<char> = LATIN_ASCII.chars().collect();
    if langs.contains(&TargetLang::PtBr) {
        rec.extend(LATIN_PT_BR.chars());
    }
    if include_es_fr {
        rec.extend(LATIN_ES_FR.chars());
    }
    rec.extend(freq.keys().copied());

    FontAuditReport {
        encoding: profile.encoding.kind.clone(),
        total_unique_chars: freq.len(),
        missing_in_encoding,
        missing_in_font_charset,
        used_char_freq: freq.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        spare_tbl_slots,
        spare_tbl_preview,
        dte_candidates,
        recommended_western_charset: rec.into_iter().collect(),
    }
}

/// Risk finding returned by `insert_rules` after analyzing profile + project scenes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RiskFinding {
    pub id: String,
    pub severity: String,
    pub summary: String,
    pub action: String,
}

pub fn evaluate_project_risks(
    profile: Option<&InsertionProfile>,
    scenes: &[Scene],
    target_langs: &[TargetLang],
    has_font_widths: bool,
    fmv_unapproved: bool,
) -> Vec<RiskFinding> {
    let mut out = Vec::new();
    let has_pt = target_langs.contains(&TargetLang::PtBr);
    let mut multi_var_lines = 0usize;
    let mut total_lines = 0usize;
    let mut lines_with_bounds = 0usize;
    for sc in scenes {
        for l in &sc.lines {
            total_lines += 1;
            if l.max_px.is_some() || l.max_lines.is_some() {
                lines_with_bounds += 1;
            }
            let vars = extract_tags(&l.source)
                .into_iter()
                .filter(|t| crate::lint::is_variable_tag(t))
                .count();
            if vars >= 2 {
                multi_var_lines += 1;
            }
        }
    }
    if multi_var_lines > 0 {
        out.push(RiskFinding {
            id: "SOV_SVO_MULTI_VAR".into(),
            severity: "high".into(),
            summary: format!("{multi_var_lines} line(s) have 2+ variable placeholders (SOV->SVO reordering risk)."),
            action: "Add non-indexed placeholders (%s, %d, <VAR*>) to [tags].ordered_tags in insertion_profile.toml.".into(),
        });
    }
    let Some(p) = profile else {
        out.push(RiskFinding {
            id: "NO_INSERTION_PROFILE".into(),
            severity: "high".into(),
            summary: "No .gametrans/insertion_profile.toml found yet.".into(),
            action: "Run insert_init --preset <platform> before translating/inserting.".into(),
        });
        return out;
    };
    if has_pt && matches!(p.encoding.kind.as_str(), "shift_jis" | "euc_jp" | "ascii") {
        out.push(RiskFinding {
            id: "PT_BR_DIACRITICS_ENCODING".into(),
            severity: "critical".into(),
            summary: format!("pt-BR requires accents (áàâãéêíóôõúç) unsupported natively by '{}'.", p.encoding.kind),
            action: "Use insert_font_plan(generate_remap=true, render_atlas=true) onto spare kanji slots and switch encoding.kind='tbl'.".into(),
        });
    }
    if p.game.writing_direction == "vertical_rl" {
        out.push(RiskFinding {
            id: "VERTICAL_TATEGAKI".into(),
            severity: "critical".into(),
            summary: "Game renders vertical right-to-left text (tategaki).".into(),
            action: "Patch renderer to horizontal LTR or rotate glyphs 90° clockwise; record workaround in [game].quirks.".into(),
        });
    }
    if p.font.mode == "fixed_width" && p.font.needs_vwf_hack {
        out.push(RiskFinding {
            id: "FIXED_WIDTH_EXPANSION".into(),
            severity: "high".into(),
            summary: "Fixed-width CJK font causes ~2x horizontal waste for Latin letters.".into(),
            action: "Prefer a VWF hack, condensed/halfwidth font, or US/EU base ROM when available.".into(),
        });
    }
    if p.wrap.mode == "auto_px" && !has_font_widths && p.font.default_glyph_px == 0 {
        out.push(RiskFinding {
            id: "MISSING_FONT_WIDTHS".into(),
            severity: "high".into(),
            summary: "wrap.mode is 'auto_px' with no .gametrans/font_widths.json or font.default_glyph_px.".into(),
            action: "Extract the game's glyph width table or run insert_font_plan(render_atlas=true).".into(),
        });
    }
    if total_lines > 0 && lines_with_bounds == 0 && p.boxes.len() <= 1 {
        out.push(RiskFinding {
            id: "NO_BOX_LIMITS".into(),
            severity: "medium".into(),
            summary: format!("0/{total_lines} lines carry max_px/max_lines and only 1 box profile is defined."),
            action: "Define [boxes.dialogue], [boxes.menu], [boxes.item] or supply a slot_map.json.".into(),
        });
    }
    let unverified: Vec<&str> = p
        .game
        .quirks
        .iter()
        .filter(|q| q.severity.eq_ignore_ascii_case("critical") && !q.verified)
        .map(|q| q.id.as_str())
        .collect();
    if !unverified.is_empty() {
        out.push(RiskFinding {
            id: "UNVERIFIED_CRITICAL_QUIRKS".into(),
            severity: "critical".into(),
            summary: format!("Unverified critical game quirks: {}", unverified.join(", ")),
            action: "Verify each quirk on the target ROM/engine and flip verified = true.".into(),
        });
    }
    if fmv_unapproved {
        out.push(RiskFinding {
            id: "FMV_UNAPPROVED".into(),
            severity: "high".into(),
            summary: "FMV manifest exists and is not yet approved.".into(),
            action: "Review fmv_review_html and run fmv_apply_edits(approve=true) before final pack.".into(),
        });
    }
    out
}

fn push_issue(report: &mut PrepareReport, max_issues: usize, issue: InsertIssue) {
    *report.counts_by_code.entry(issue.code.clone()).or_insert(0) += 1;
    if issue.blocking {
        report.blocking_errors += 1;
    } else if issue.severity == IssueSeverity::Warning {
        report.warnings += 1;
    }
    if report.issues.len() < max_issues {
        report.issues.push(issue);
    } else {
        report.issues_truncated += 1;
    }
}

fn compile_regex_list(pats: &[String], label: &str) -> Result<Vec<Regex>> {
    pats.iter()
        .map(|p| Regex::new(p).with_context(|| format!("invalid regex '{p}' in {label}")))
        .collect()
}

fn cat_names(c: SceneCategory) -> (&'static str, &'static str) {
    match c {
        SceneCategory::Cutscene => ("cutscene", "cutscene"),
        SceneCategory::Dialogue => ("dialogue", "dialogo"),
        SceneCategory::Ui => ("ui", "ui"),
        SceneCategory::System => ("system", "sistema"),
        SceneCategory::Graphic => ("graphic", "grafico"),
    }
}

fn cat_matches(list: &[String], en: &str, pt: &str) -> bool {
    list.is_empty()
        || list
            .iter()
            .any(|c| c.eq_ignore_ascii_case(en) || c.eq_ignore_ascii_case(pt))
}

fn counts_map(list: &[String]) -> BTreeMap<&str, usize> {
    let mut m = BTreeMap::new();
    for s in list {
        *m.entry(s.as_str()).or_insert(0) += 1;
    }
    m
}

fn dedup_chars(chars: &[char]) -> Vec<char> {
    let mut out = Vec::new();
    for &c in chars {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}
