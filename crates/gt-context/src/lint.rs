use crate::compiler::match_glossary;
use crate::scanner::extract_tags;
use aho_corasick::AhoCorasickBuilder;
use chrono::Utc;
use gt_core::{
    CrutchHitLog, IssueSeverity, LintIssue, LintReport, MergedKnowledge, Scene, TargetLang,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Font glyph width table for real pixel-width simulation (VWF or fixed-width).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FontMetrics {
    pub default_glyph_px: u32,
    pub space_px: u32,
    pub glyph_widths: BTreeMap<char, u32>,
    /// Optional explicit set of supported characters; if non-empty, unknown glyphs raise hard error.
    pub allowed_charset: BTreeSet<char>,
}

impl FontMetrics {
    pub fn glyph_px(&self, ch: char) -> u32 {
        if ch == ' ' {
            return if self.space_px > 0 {
                self.space_px
            } else {
                self.default_glyph_px.max(4)
            };
        }
        self.glyph_widths
            .get(&ch)
            .copied()
            .unwrap_or(self.default_glyph_px.max(8))
    }

    pub fn measure_line_px(&self, line: &str) -> u32 {
        // Strip control tags before measuring visible pixel width.
        let visible = strip_tags(line);
        visible.chars().map(|c| self.glyph_px(c)).sum()
    }

    /// Word-wrap text strictly by real pixel width and report resulting wrapped lines.
    pub fn auto_wrap(&self, text: &str, max_px: u32) -> Vec<String> {
        let mut wrapped = Vec::new();
        for paragraph in text.split('\n') {
            let mut cur = String::new();
            let mut cur_px = 0u32;
            for word in paragraph.split_whitespace() {
                let w_px = self.measure_line_px(word);
                let space = if cur.is_empty() { 0 } else { self.glyph_px(' ') };
                if !cur.is_empty() && cur_px + space + w_px > max_px {
                    wrapped.push(std::mem::take(&mut cur));
                    cur.push_str(word);
                    cur_px = w_px;
                } else {
                    if !cur.is_empty() {
                        cur.push(' ');
                        cur_px += space;
                    }
                    cur.push_str(word);
                    cur_px += w_px;
                }
            }
            wrapped.push(cur);
        }
        wrapped
    }
}

#[derive(Clone, Debug)]
pub struct LintConfig {
    pub font: Option<FontMetrics>,
    /// If true, AI slop / forbidden anachronism hits also fail lint (default false -> warning).
    pub strict_slop_blocking: bool,
    /// Maximum occurrences of the same crutch phrase allowed in the recent scene window.
    pub max_crutch_in_window: u32,
}

impl Default for LintConfig {
    fn default() -> Self {
        Self {
            font: None,
            strict_slop_blocking: false,
            max_crutch_in_window: 3,
        }
    }
}

const BUILTIN_SLOP_EN: &[&str] = &[
    "couldn't help but",
    "a faint smile played",
    "pierced the silence",
    "let out a breath",
    "a testament to",
    "little did they know",
    "it's not just about",
    "sent shivers down",
    "hung heavy in the air",
    "eyes widened in shock",
    "a mixture of",
    "steel yourself",
    "unspoken understanding",
];

const BUILTIN_SLOP_PT: &[&str] = &[
    "não pôde deixar de",
    "um leve sorriso se formou",
    "ecoou pelo silêncio",
    "soltou o ar que nem sabia",
    "um testemunho de",
    "mal sabiam eles",
    "como se o próprio tempo",
    "um misto de",
    "olhos se arregalaram",
    "eu vejo.",
    "não é apenas sobre",
];

const CRUTCHES_EN: &[&str] = &[
    "well, well",
    "honestly,",
    "wait a second",
    "i see.",
    "no way!",
    "hmph",
    "tch",
    "hold on,",
    "that's right,",
];

const CRUTCHES_PT: &[&str] = &[
    "ora, ora",
    "sinceramente,",
    "espera aí",
    "não pode ser!",
    "caramba",
    "humph",
    "entendo.",
    "pois é,",
    "calma lá",
];

/// Split text on `{PAGE}` boundaries, stripping at most one adjacent separator newline
/// (plus horizontal spaces/tabs on that separator line) without discarding intentional blank lines.
fn split_pages(text: &str) -> Vec<&str> {
    let raw: Vec<&str> = text.split("{PAGE}").collect();
    let n = raw.len();
    raw.into_iter()
        .enumerate()
        .map(|(i, mut p)| {
            if i > 0 {
                let rest = p.trim_start_matches([' ', '\t']);
                if let Some(after) = rest.strip_prefix("\r\n").or_else(|| rest.strip_prefix('\n')) {
                    p = after;
                }
            }
            if i + 1 < n {
                let rest = p.trim_end_matches([' ', '\t']);
                if let Some(before) = rest.strip_suffix("\r\n").or_else(|| rest.strip_suffix('\n')) {
                    p = before;
                }
            }
            p
        })
        .filter(|p| n == 1 || !p.is_empty())
        .collect()
}

fn word_boundary_ok(target: &str, start: usize, end: usize, pat: &str) -> bool {
    let Some(first) = pat.chars().next() else {
        return false;
    };
    let Some(last) = pat.chars().next_back() else {
        return false;
    };
    if first.is_alphanumeric()
        && target[..start].chars().next_back().is_some_and(|c| c.is_alphanumeric())
    {
        return false;
    }
    if last.is_alphanumeric()
        && target[end..].chars().next().is_some_and(|c| c.is_alphanumeric())
    {
        return false;
    }
    true
}

/// Run 0-token deterministic technical + VWF + glossary + anti-AI-slop + crutch lint.
pub fn lint_scene(
    scene: &Scene,
    lang: TargetLang,
    translations: &BTreeMap<String, String>,
    knowledge: &MergedKnowledge,
    recent_crutches: &BTreeMap<String, u32>,
    cfg: &LintConfig,
) -> (LintReport, CrutchHitLog) {
    let mut hard_errors = Vec::new();
    let mut style_warnings = Vec::new();
    let mut failing_ids: BTreeSet<String> = BTreeSet::new();
    let mut scene_crutches: BTreeMap<String, u32> = BTreeMap::new();

    // Build case-insensitive slop & anachronism automatons once per scene.
    let mut slop_patterns: Vec<String> = match lang {
        TargetLang::En => BUILTIN_SLOP_EN.iter().map(|s| (*s).to_string()).collect(),
        TargetLang::PtBr => BUILTIN_SLOP_PT.iter().map(|s| (*s).to_string()).collect(),
    };
    match lang {
        TargetLang::En => {
            slop_patterns.extend(knowledge.bible.custom_slop_blacklist_en.iter().cloned());
            slop_patterns.extend(knowledge.bible.forbidden_anachronisms_en.iter().cloned());
        }
        TargetLang::PtBr => {
            slop_patterns.extend(knowledge.bible.custom_slop_blacklist_pt.iter().cloned());
            slop_patterns.extend(knowledge.bible.forbidden_anachronisms_pt.iter().cloned());
        }
    }
    slop_patterns.retain(|s| !s.is_empty());
    let slop_ac = if slop_patterns.is_empty() {
        None
    } else {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .match_kind(aho_corasick::MatchKind::LeftmostLongest)
            .build(&slop_patterns)
            .ok()
    };

    let crutch_list = match lang {
        TargetLang::En => CRUTCHES_EN,
        TargetLang::PtBr => CRUTCHES_PT,
    };
    let crutch_ac = AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .match_kind(aho_corasick::MatchKind::LeftmostLongest)
        .build(crutch_list)
        .ok();

    for line in &scene.lines {
        let Some(target) = translations.get(&line.line_id) else {
            hard_errors.push(LintIssue {
                line_id: line.line_id.clone(),
                code: "MISSING_LINE".into(),
                severity: IssueSeverity::Error,
                message: "Translated line is missing".into(),
                suggestion: None,
            });
            failing_ids.insert(line.line_id.clone());
            continue;
        };

        if target.trim().is_empty() && !line.source.trim().is_empty() {
            hard_errors.push(LintIssue {
                line_id: line.line_id.clone(),
                code: "EMPTY_TRANSLATION".into(),
                severity: IssueSeverity::Error,
                message: "Non-empty source translated to empty string".into(),
                suggestion: None,
            });
            failing_ids.insert(line.line_id.clone());
            continue;
        }

        // 1. Exact control tag / placeholder parity.
        let src_tags = if line.tags.is_empty() {
            extract_tags(&line.source)
        } else {
            line.tags.clone()
        };
        let dst_tags = extract_tags(target);
        if !multiset_equal(&src_tags, &dst_tags) {
            hard_errors.push(LintIssue {
                line_id: line.line_id.clone(),
                code: "TAG_MISMATCH".into(),
                severity: IssueSeverity::Error,
                message: format!("Control tags/placeholders differ: src={src_tags:?} dst={dst_tags:?}"),
                suggestion: Some("Preserve every placeholder/tag identically.".into()),
            });
            failing_ids.insert(line.line_id.clone());
        }

        // 2. Residual CJK leak check.
        if let Some(ch) = find_cjk_char(target) {
            hard_errors.push(LintIssue {
                line_id: line.line_id.clone(),
                code: "RESIDUAL_CJK".into(),
                severity: IssueSeverity::Error,
                message: format!("Untranslated CJK character '{ch}' left in output"),
                suggestion: Some("Translate or adapt all source CJK characters.".into()),
            });
            failing_ids.insert(line.line_id.clone());
        }

        // 3. Real pixel-width (VWF) & max_lines simulation + font charset check.
        if let Some(font) = &cfg.font {
            if !font.allowed_charset.is_empty() {
                let visible = strip_tags(target);
                let bad: Vec<char> = visible
                    .chars()
                    .filter(|c| !c.is_control() && !font.allowed_charset.contains(c))
                    .collect();
                if !bad.is_empty() {
                    hard_errors.push(LintIssue {
                        line_id: line.line_id.clone(),
                        code: "UNSUPPORTED_GLYPH".into(),
                        severity: IssueSeverity::Error,
                        message: format!("Characters missing from game font table: {bad:?}"),
                        suggestion: Some("Inject glyph into font or replace character.".into()),
                    });
                    failing_ids.insert(line.line_id.clone());
                }
            }
            if let Some(max_px) = line.max_px {
                let mut max_page_lines = 0usize;
                let mut width_overflow_found = false;
                for page in split_pages(target) {
                    let wrapped = font.auto_wrap(page, max_px);
                    max_page_lines = max_page_lines.max(wrapped.len());
                    if !width_overflow_found {
                        for wline in &wrapped {
                            let px = font.measure_line_px(wline);
                            if px > max_px {
                                hard_errors.push(LintIssue {
                                    line_id: line.line_id.clone(),
                                    code: "VWF_WIDTH_OVERFLOW".into(),
                                    severity: IssueSeverity::Error,
                                    message: format!("Unbreakable word exceeds box width: {px}px > {max_px}px"),
                                    suggestion: Some("Shorten line while preserving voice/meaning.".into()),
                                });
                                failing_ids.insert(line.line_id.clone());
                                width_overflow_found = true;
                                break;
                            }
                        }
                    }
                }
                if let Some(max_lines) = line.max_lines
                    && max_page_lines > max_lines as usize
                {
                    hard_errors.push(LintIssue {
                        line_id: line.line_id.clone(),
                        code: "VWF_LINE_OVERFLOW".into(),
                        severity: IssueSeverity::Error,
                        message: format!(
                            "Wrapped page uses {max_page_lines} lines (max {max_lines} per page at {max_px}px)"
                        ),
                        suggestion: Some("Tighten phrasing or split with {PAGE} to fit box.".into()),
                    });
                    failing_ids.insert(line.line_id.clone());
                }
            } else if let Some(max_lines) = line.max_lines {
                let max_page_lines: usize = split_pages(target)
                    .into_iter()
                    .map(|p| p.split('\n').count())
                    .max()
                    .unwrap_or(0);
                if max_page_lines > max_lines as usize {
                    hard_errors.push(LintIssue {
                        line_id: line.line_id.clone(),
                        code: "LINE_COUNT_OVERFLOW".into(),
                        severity: IssueSeverity::Error,
                        message: format!("Explicit newlines exceed max_lines ({max_page_lines} > {max_lines} per page)"),
                        suggestion: None,
                    });
                    failing_ids.insert(line.line_id.clone());
                }
            }
        } else if let Some(max_lines) = line.max_lines {
            let max_page_lines: usize = split_pages(target)
                .into_iter()
                .map(|p| p.split('\n').count())
                .max()
                .unwrap_or(0);
            if max_page_lines > max_lines as usize {
                hard_errors.push(LintIssue {
                    line_id: line.line_id.clone(),
                    code: "LINE_COUNT_OVERFLOW".into(),
                    severity: IssueSeverity::Error,
                    message: format!("Explicit newlines exceed max_lines ({max_page_lines} > {max_lines} per page)"),
                    suggestion: None,
                });
                failing_ids.insert(line.line_id.clone());
            }
        }

        // 4. Glossary & Series-locked term compliance check.
        let hit_terms = match_glossary(&line.source, &knowledge.glossary);
        let low_target = target.to_lowercase();
        for term in hit_terms {
            let expected = match lang {
                TargetLang::En => term.en.trim(),
                TargetLang::PtBr => term.pt_br.trim(),
            };
            if expected.is_empty() {
                continue;
            }
            if !low_target.contains(&expected.to_lowercase()) {
                let is_hard = term.locked_by_user || term.scope == gt_core::KnowledgeScope::Series;
                let issue = LintIssue {
                    line_id: line.line_id.clone(),
                    code: if is_hard {
                        "GLOSSARY_LOCKED_VIOLATION".into()
                    } else {
                        "GLOSSARY_DIVERGENCE".into()
                    },
                    severity: if is_hard {
                        IssueSeverity::Error
                    } else {
                        IssueSeverity::Warning
                    },
                    message: format!(
                        "Source term '{}' expects '{}' in {}",
                        term.source,
                        expected,
                        lang.as_str()
                    ),
                    suggestion: Some(format!("Use canonical term '{expected}' (notes: {}).", term.notes)),
                };
                if is_hard {
                    hard_errors.push(issue);
                    failing_ids.insert(line.line_id.clone());
                } else {
                    style_warnings.push(issue);
                }
            }
        }

        // 5. Anti-AI-slop & forbidden anachronisms (0-token, whole-word boundary).
        if let Some(ac) = &slop_ac {
            for m in ac.find_iter(target) {
                let pat = &slop_patterns[m.pattern().as_usize()];
                if !word_boundary_ok(target, m.start(), m.end(), pat) {
                    continue;
                }
                let issue = LintIssue {
                    line_id: line.line_id.clone(),
                    code: "AI_SLOP_OR_ANACHRONISM".into(),
                    severity: if cfg.strict_slop_blocking {
                        IssueSeverity::Error
                    } else {
                        IssueSeverity::Warning
                    },
                    message: format!("Flagged cliché/anachronism '{pat}'"),
                    suggestion: Some("Rewrite with fresh, natural phrasing fitting this game's voice.".into()),
                };
                if cfg.strict_slop_blocking {
                    hard_errors.push(issue);
                    failing_ids.insert(line.line_id.clone());
                } else {
                    style_warnings.push(issue);
                }
            }
        }

        // 6. Sliding-window crutch repetition tracker (whole-word boundary so "watch"/"catch" never hit "tch").
        if let Some(ac) = &crutch_ac {
            for m in ac.find_iter(target) {
                let pat = crutch_list[m.pattern().as_usize()];
                if !word_boundary_ok(target, m.start(), m.end(), pat) {
                    continue;
                }
                let phrase = pat.to_string();
                let cur_count = scene_crutches.entry(phrase.clone()).or_insert(0);
                *cur_count += 1;
                let prev = recent_crutches.get(&phrase).copied().unwrap_or(0);
                if prev + *cur_count > cfg.max_crutch_in_window {
                    style_warnings.push(LintIssue {
                        line_id: line.line_id.clone(),
                        code: "CRUTCH_REPETITION".into(),
                        severity: IssueSeverity::Warning,
                        message: format!(
                            "Conversational crutch '{}' used {}x in recent scenes (limit {})",
                            phrase,
                            prev + *cur_count,
                            cfg.max_crutch_in_window
                        ),
                        suggestion: Some("Vary opening/reaction to avoid repetitive AI cadence.".into()),
                    });
                }
            }
        }
    }

    let report = LintReport {
        scene_id: scene.id.clone(),
        target_lang: lang,
        passed: hard_errors.is_empty(),
        hard_errors,
        style_warnings,
        failing_line_ids: failing_ids.into_iter().collect(),
        checked_at: Utc::now(),
    };
    let crutch_log = CrutchHitLog {
        scene_order: scene.order_index,
        scene_id: scene.id.clone(),
        target_lang: lang,
        hits: scene_crutches,
    };
    (report, crutch_log)
}

fn strip_tags(text: &str) -> String {
    let mut out = text.to_string();
    for tag in extract_tags(text) {
        out = out.replace(&tag, "");
    }
    out
}

fn multiset_equal(a: &[String], b: &[String]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut ca: BTreeMap<&str, usize> = BTreeMap::new();
    let mut cb: BTreeMap<&str, usize> = BTreeMap::new();
    for x in a {
        *ca.entry(x.as_str()).or_insert(0) += 1;
    }
    for x in b {
        *cb.entry(x.as_str()).or_insert(0) += 1;
    }
    ca == cb
}

pub fn find_cjk_char(text: &str) -> Option<char> {
    text.chars().find(|&ch| {
        ('\u{3040}'..='\u{309F}').contains(&ch) // Hiragana
            || ('\u{30A0}'..='\u{30FF}').contains(&ch) // Katakana
            || ('\u{4E00}'..='\u{9FFF}').contains(&ch) // CJK Unified Ideographs
            || ('\u{3400}'..='\u{4DBF}').contains(&ch) // CJK Extension A
            || ('\u{AC00}'..='\u{D7AF}').contains(&ch) // Hangul Syllables
    })
}
