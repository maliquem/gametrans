use super::profile::{BoxProfile, TagProfile, WrapProfile};
use crate::lint::{FontMetrics, is_variable_tag, split_pages_by, split_words_preserving_tags};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WrapResult {
    pub text: String,
    pub pages: Vec<Vec<String>>,
    pub max_line_px: u32,
    pub max_line_chars: u32,
    pub line_count: u32,
    pub page_count: u32,
    pub width_overflow_lines: Vec<String>,
    pub line_overflow: bool,
    pub page_overflow: bool,
}

#[derive(Clone, Copy)]
pub struct WrapLimits {
    pub max_px: Option<u32>,
    pub max_chars: Option<u32>,
    pub max_lines: Option<u32>,
    pub max_pages: Option<u32>,
    pub can_add_pages: bool,
    pub first_line_indent_px: u32,
    pub speaker_line_cost: u32,
}

/// Measure visible character count of a line, expanding inline icon/var tags by configured budgets.
pub fn measure_line_chars(line: &str, tags: &TagProfile) -> u32 {
    let spans = crate::scanner::extract_tag_spans(line);
    let mut total = 0u32;
    let mut pos = 0usize;
    let mut ti = 0usize;
    while pos < line.len() {
        if ti < spans.len() && spans[ti].0 == pos {
            let (s, e) = spans[ti];
            ti += 1;
            let tok = &line[s..e];
            if let Some(&w) = tags.icon_widths_chars.get(tok).or_else(|| tags.var_widths_chars.get(tok)) {
                total += w;
            } else if tags.default_var_chars > 0 && is_variable_tag(tok) {
                total += tags.default_var_chars;
            }
            pos = e;
            continue;
        }
        let next = spans.get(ti).map(|t| t.0).unwrap_or(line.len());
        total += line[pos..next].chars().count() as u32;
        pos = next;
    }
    total
}

/// Wrap and paginate `text` according to `wrap_cfg`, `box_cfg`, `font`, and `tags`.
pub fn wrap_and_measure(
    text: &str,
    wrap_cfg: &WrapProfile,
    box_cfg: &BoxProfile,
    font: Option<&FontMetrics>,
    tags: &TagProfile,
    newline_token: &str,
    page_token: &str,
    limits: WrapLimits,
) -> WrapResult {
    let mode = box_cfg
        .wrap_mode_override
        .as_deref()
        .unwrap_or(&wrap_cfg.mode);
    let nb_set: BTreeSet<&str> = wrap_cfg
        .non_breaking_prefixes
        .iter()
        .map(String::as_str)
        .collect();
    let nl = if newline_token.is_empty() { "\n" } else { newline_token };
    let pt = if page_token.is_empty() { "{PAGE}" } else { page_token };

    let raw_pages = split_pages_by(text, pt);
    let mut out_pages: Vec<Vec<String>> = Vec::new();
    let mut width_overflows = Vec::new();
    let mut max_line_px = 0u32;
    let mut max_line_chars = 0u32;
    let mut max_lines_in_page = 0u32;

    for (pi, raw_page) in raw_pages.iter().enumerate() {
        let mut page_lines: Vec<String> = Vec::new();
        for (para_idx, para) in split_paragraphs(raw_page, nl).into_iter().enumerate() {
            let first_indent = if pi == 0 && para_idx == 0 {
                limits.first_line_indent_px
            } else {
                0
            };
            let lines = match mode {
                "auto_px" => match (font, limits.max_px) {
                    (Some(fm), Some(mp)) => {
                        wrap_paragraph_px(para, mp.max(1), first_indent, fm, wrap_cfg, &nb_set)
                    }
                    _ => vec![para.to_string()],
                },
                "auto_chars" => match limits.max_chars {
                    Some(mc) => wrap_paragraph_chars(para, mc.max(1), tags, wrap_cfg, &nb_set),
                    None => vec![para.to_string()],
                },
                _ => vec![para.to_string()],
            };
            for mut ln in lines {
                if wrap_cfg.strip_trailing_space_per_line {
                    ln = ln.trim_end_matches([' ', '\t']).to_string();
                }
                page_lines.push(ln);
            }
        }
        if page_lines.is_empty() {
            page_lines.push(String::new());
        }

        // Optional auto-pagination when a page overflows `max_lines`.
        let chunks = if wrap_cfg.allow_page_split
            && limits.can_add_pages
            && let Some(ml) = limits.max_lines
            && ml > 0
        {
            let first_cap = if pi == 0 {
                ml.saturating_sub(limits.speaker_line_cost).max(1) as usize
            } else {
                ml as usize
            };
            paginate_lines(page_lines, first_cap, ml as usize)
        } else {
            vec![page_lines]
        };

        for chunk in chunks {
            let effective_lines = chunk.len() as u32
                + if out_pages.is_empty() {
                    limits.speaker_line_cost
                } else {
                    0
                };
            max_lines_in_page = max_lines_in_page.max(effective_lines);
            for (li, ln) in chunk.iter().enumerate() {
                let extra_px = if out_pages.is_empty() && li == 0 {
                    limits.first_line_indent_px
                } else {
                    0
                };
                let ch_w = measure_line_chars(ln, tags);
                max_line_chars = max_line_chars.max(ch_w);
                if let Some(mc) = limits.max_chars
                    && ch_w > mc
                {
                    width_overflows.push(format!("{ch_w} chars > {mc}: '{ln}'"));
                }
                if let Some(fm) = font {
                    let px = fm.measure_line_px(ln) + extra_px;
                    max_line_px = max_line_px.max(px);
                    if let Some(mp) = limits.max_px
                        && px > mp
                    {
                        width_overflows.push(format!("{px}px > {mp}px: '{ln}'"));
                    }
                }
            }
            out_pages.push(chunk);
        }
    }

    let line_overflow = limits
        .max_lines
        .is_some_and(|ml| max_lines_in_page > ml);
    let page_count = out_pages.len() as u32;
    let page_cap = limits.max_pages.or(Some(wrap_cfg.max_pages_default));
    let page_overflow = if !limits.can_add_pages {
        page_count > (raw_pages.len() as u32).max(1)
            || limits.max_pages.is_some_and(|mp| page_count > mp)
    } else {
        page_cap.is_some_and(|mp| page_count > mp)
    };

    let text_out = if mode == "none" || mode == "preserve_manual" {
        text.to_string()
    } else {
        let joined_pages: Vec<String> = out_pages.iter().map(|p| p.join(nl)).collect();
        let page_sep = if nl == "\n" && joined_pages.len() > 1 {
            format!("\n{pt}\n")
        } else {
            pt.to_string()
        };
        joined_pages.join(&page_sep)
    };

    WrapResult {
        text: text_out,
        pages: out_pages,
        max_line_px,
        max_line_chars,
        line_count: max_lines_in_page,
        page_count,
        width_overflow_lines: width_overflows,
        line_overflow,
        page_overflow,
    }
}

fn split_paragraphs<'a>(raw: &'a str, nl: &str) -> Vec<&'a str> {
    if nl == "\n" {
        raw.split('\n').collect()
    } else {
        raw.split(nl).flat_map(|p| p.split('\n')).collect()
    }
}

fn paginate_lines(lines: Vec<String>, first_cap: usize, next_cap: usize) -> Vec<Vec<String>> {
    let mut pages = Vec::new();
    let mut idx = 0;
    while idx < lines.len() {
        let cap = if pages.is_empty() { first_cap } else { next_cap };
        let end = (idx + cap).min(lines.len());
        pages.push(lines[idx..end].to_vec());
        idx = end;
    }
    pages
}

fn glue_non_breaking(words: Vec<&str>, nb: &BTreeSet<&str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        let mut cur = words[i].to_string();
        while i + 1 < words.len() && nb.contains(cur.as_str()) {
            i += 1;
            cur.push(' ');
            cur.push_str(words[i]);
        }
        out.push(cur);
        i += 1;
    }
    out
}

fn wrap_paragraph_px(
    para: &str,
    max_px: u32,
    first_line_indent_px: u32,
    font: &FontMetrics,
    cfg: &WrapProfile,
    nb: &BTreeSet<&str>,
) -> Vec<String> {
    let raw_words = glue_non_breaking(split_words_preserving_tags(para), nb);
    if raw_words.is_empty() {
        return vec![String::new()];
    }
    let words = if cfg.hyphenate {
        split_oversized_words(raw_words, max_px, cfg, |w| font.measure_line_px(w))
    } else {
        raw_words
    };
    if cfg.prefer_balanced && words.len() <= 80 && first_line_indent_px == 0 {
        return wrap_balanced(&words, max_px, |s| font.measure_line_px(s));
    }
    wrap_greedy_indent(&words, max_px, first_line_indent_px, |s| font.measure_line_px(s))
}

fn wrap_paragraph_chars(
    para: &str,
    max_chars: u32,
    tags: &TagProfile,
    cfg: &WrapProfile,
    nb: &BTreeSet<&str>,
) -> Vec<String> {
    let raw_words = glue_non_breaking(split_words_preserving_tags(para), nb);
    if raw_words.is_empty() {
        return vec![String::new()];
    }
    let words = if cfg.hyphenate {
        split_oversized_words(raw_words, max_chars, cfg, |w| measure_line_chars(w, tags))
    } else {
        raw_words
    };
    if cfg.prefer_balanced && words.len() <= 80 {
        return wrap_balanced(&words, max_chars, |s| measure_line_chars(s, tags));
    }
    wrap_greedy(&words, max_chars, |s| measure_line_chars(s, tags))
}

fn wrap_greedy<F: Fn(&str) -> u32>(words: &[String], max_w: u32, measure: F) -> Vec<String> {
    wrap_greedy_indent(words, max_w, 0, measure)
}

fn wrap_greedy_indent<F: Fn(&str) -> u32>(
    words: &[String],
    max_w: u32,
    first_indent: u32,
    measure: F,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for w in words {
        if cur.is_empty() {
            cur.push_str(w);
            continue;
        }
        let line_max = if out.is_empty() {
            max_w.saturating_sub(first_indent).max(1)
        } else {
            max_w
        };
        let cand = format!("{cur} {w}");
        if measure(&cand) > line_max {
            out.push(std::mem::take(&mut cur));
            cur.push_str(w);
        } else {
            cur = cand;
        }
    }
    if !cur.is_empty() || out.is_empty() {
        out.push(cur);
    }
    out
}

/// Knuth-Plass-lite dynamic programming: minimizes line count first, then sum of squared slack.
fn wrap_balanced<F: Fn(&str) -> u32>(words: &[String], max_w: u32, measure: F) -> Vec<String> {
    let n = words.len();
    let mut dp = vec![(usize::MAX / 4, u64::MAX / 4); n + 1];
    let mut next_idx = vec![n; n];
    dp[n] = (0, 0);
    for i in (0..n).rev() {
        let mut line = String::new();
        for j in i..n {
            if j > i {
                line.push(' ');
            }
            line.push_str(&words[j]);
            let w = measure(&line);
            let fits = w <= max_w;
            if !fits && j > i {
                break;
            }
            let slack = if j + 1 == n && fits {
                // Light penalty on final line so it still avoids ugly 1-word orphans when easy.
                (max_w - w) as u64 / 2
            } else if fits {
                (max_w - w) as u64
            } else {
                (w - max_w) as u64 * 10
            };
            let cand = (dp[j + 1].0 + 1, dp[j + 1].1.saturating_add(slack * slack));
            if cand < dp[i] {
                dp[i] = cand;
                next_idx[i] = j + 1;
            }
        }
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let j = next_idx[i];
        out.push(words[i..j].join(" "));
        i = j;
    }
    out
}

fn split_oversized_words<F: Fn(&str) -> u32>(
    words: Vec<String>,
    max_w: u32,
    cfg: &WrapProfile,
    measure: F,
) -> Vec<String> {
    let mut out = Vec::with_capacity(words.len());
    for word in words {
        if measure(&word) <= max_w || !crate::scanner::extract_tag_spans(&word).is_empty() {
            out.push(word);
            continue;
        }
        let chars: Vec<char> = word.chars().collect();
        let min_l = cfg.min_hyphen_left.max(1);
        let min_r = cfg.min_hyphen_right.max(1);
        let mut start = 0;
        while start < chars.len() {
            let rem: String = chars[start..].iter().collect();
            if measure(&rem) <= max_w || chars.len() - start < min_l + min_r {
                out.push(rem);
                break;
            }
            let mut split = start + min_l;
            let mut best = None;
            while split + min_r <= chars.len() {
                let mut piece: String = chars[start..split].iter().collect();
                piece.push('-');
                if measure(&piece) <= max_w {
                    best = Some((split, piece));
                    split += 1;
                } else {
                    break;
                }
            }
            if let Some((sp, piece)) = best {
                out.push(piece);
                start = sp;
            } else {
                out.push(rem);
                break;
            }
        }
    }
    out
}
