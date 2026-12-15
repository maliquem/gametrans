use anyhow::{Context, Result};
use gt_core::{
    GraphicAsset, Scene, SceneCategory, SceneLine, SourceLang, TargetLang, blake3_hex,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScanReport {
    pub scenes: Vec<Scene>,
    pub graphics: Vec<GraphicAsset>,
    pub total_lines: usize,
    pub total_chars: usize,
    pub files_scanned: usize,
    pub categories: BTreeMap<String, usize>,
}

/// Compact editorial sample (<3K tokens) for agent franchise lookup & creative direction discussion.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EditorialSamplePack {
    pub source_lang: SourceLang,
    pub total_scenes: usize,
    pub total_lines: usize,
    pub total_chars: usize,
    pub graphic_assets_count: usize,
    pub top_speakers: Vec<(String, usize)>,
    pub top_cjk_terms: Vec<(String, usize)>,
    pub representative_excerpts: Vec<SampleExcerpt>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampleExcerpt {
    pub reason: String,
    pub scene_id: String,
    pub file_path: String,
    pub category: SceneCategory,
    pub lines: Vec<SampleLine>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampleLine {
    pub line_id: String,
    pub speaker_id: Option<String>,
    pub source: String,
}

const TEXT_EXTS: &[&str] = &["json", "csv", "tsv", "po", "txt"];
const GRAPHIC_EXTS: &[&str] = &["png", "tga", "dds", "bmp", "webp", "tim", "tm2", "tim2"];

/// Parallel exhaustive scan of an extracted game assets directory.
pub fn scan_directory(root: &Path, target_langs: &[TargetLang]) -> Result<ScanReport> {
    let entries: Vec<PathBuf> = WalkDir::new(root)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();

    let mut text_files = Vec::new();
    let mut graphic_files = Vec::new();

    for path in entries {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if TEXT_EXTS.contains(&ext.as_str()) {
            text_files.push(path);
        } else if GRAPHIC_EXTS.contains(&ext.as_str()) {
            graphic_files.push(path);
        }
    }
    text_files.sort();
    graphic_files.sort();

    let parsed_scenes: Vec<Vec<Scene>> = text_files
        .par_iter()
        .enumerate()
        .filter_map(|(idx, path)| {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            parse_text_file(path, &rel, idx as u32 * 100, target_langs).ok()
        })
        .collect();

    let mut scenes: Vec<Scene> = parsed_scenes.into_iter().flatten().collect();
    for (i, sc) in scenes.iter_mut().enumerate() {
        sc.order_index = i as u32;
    }

    let graphics: Vec<GraphicAsset> = graphic_files
        .par_iter()
        .filter_map(|path| {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            let bytes = fs::read(path).ok()?;
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            Some(GraphicAsset {
                path: rel,
                format: ext,
                size_bytes: bytes.len() as u64,
                blake3: blake3::hash(&bytes).to_hex().to_string(),
                has_text: None,
                status: "pendente_ocr".into(),
            })
        })
        .collect();

    let mut total_lines = 0usize;
    let mut total_chars = 0usize;
    let mut categories: BTreeMap<String, usize> = BTreeMap::new();
    for sc in &scenes {
        total_lines += sc.lines.len();
        total_chars += sc.char_count();
        *categories.entry(sc.category.as_str().into()).or_insert(0) += 1;
    }
    if !graphics.is_empty() {
        *categories.entry("grafico".into()).or_insert(0) += graphics.len();
    }

    Ok(ScanReport {
        scenes,
        graphics,
        total_lines,
        total_chars,
        files_scanned: text_files.len() + graphic_files.len(),
        categories,
    })
}

fn infer_category(rel_path: &str) -> (SceneCategory, bool) {
    let low = rel_path.to_ascii_lowercase();
    if low.contains("cutscene")
        || low.contains("opening")
        || low.contains("ending")
        || low.contains("climax")
        || low.contains("main_story")
        || low.contains("event")
    {
        let key = low.contains("opening")
            || low.contains("ending")
            || low.contains("climax")
            || low.contains("cutscene");
        (SceneCategory::Cutscene, key)
    } else if low.contains("ui")
        || low.contains("menu")
        || low.contains("hud")
        || low.contains("item")
        || low.contains("skill")
        || low.contains("equip")
        || low.contains("shop")
    {
        (SceneCategory::Ui, false)
    } else if low.contains("sys")
        || low.contains("error")
        || low.contains("credit")
        || low.contains("config")
        || low.contains("save")
    {
        (SceneCategory::System, false)
    } else {
        (SceneCategory::Dialogue, false)
    }
}

fn read_text_auto_encoding(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if let Ok(s) = std::str::from_utf8(&bytes) {
        return Ok(s.trim_start_matches('\u{feff}').to_string());
    }
    // Fallback to Shift-JIS (common in PS1/PS2 Japanese dumps).
    let (decoded, _, _) = encoding_rs::SHIFT_JIS.decode(&bytes);
    Ok(decoded.into_owned())
}

fn parse_text_file(
    path: &Path,
    rel_path: &str,
    base_order: u32,
    target_langs: &[TargetLang],
) -> Result<Vec<Scene>> {
    let content = read_text_auto_encoding(path)?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let (category, is_key_scene) = infer_category(rel_path);
    let stem = rel_path
        .trim_end_matches(&format!(".{ext}"))
        .replace(['/', ' '], "_");

    match ext.as_str() {
        "json" => parse_json(&content, rel_path, &stem, base_order, category, is_key_scene, target_langs),
        "tsv" => parse_delimited(&content, '\t', rel_path, &stem, base_order, category, is_key_scene, target_langs),
        "csv" => parse_delimited(&content, ',', rel_path, &stem, base_order, category, is_key_scene, target_langs),
        "po" => parse_po(&content, rel_path, &stem, base_order, category, is_key_scene, target_langs),
        _ => parse_plain_txt(&content, rel_path, &stem, base_order, category, is_key_scene, target_langs),
    }
}

const MAX_FLAT_SCENE_LINES: usize = 40;
const MIN_FLAT_CHUNK_LINES: usize = 28;

/// Split oversized flat files (PO, plain TXT, flat JSON array/map, ungrouped CSV/TSV) into natural
/// sub-scenes (`{stem}_p001`, `{stem}_p002`, ...) so LLM JSON responses never truncate on huge files.
/// Files with `<= MAX_FLAT_SCENE_LINES` lines remain a single scene named `stem`.
fn make_chunked_flat_scenes(
    stem: &str,
    file_path: &str,
    base_order: u32,
    arc_id: Option<String>,
    category: SceneCategory,
    is_key_scene: bool,
    lines: Vec<SceneLine>,
    target_langs: &[TargetLang],
) -> Vec<Scene> {
    if lines.len() <= MAX_FLAT_SCENE_LINES {
        return vec![make_scene(
            stem.to_string(),
            file_path.to_string(),
            base_order,
            arc_id,
            category,
            is_key_scene,
            lines,
            target_langs,
        )];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut part = 1usize;
    while start < lines.len() {
        let remaining = lines.len() - start;
        let end = if remaining <= MAX_FLAT_SCENE_LINES {
            lines.len()
        } else {
            let hard_end = start + MAX_FLAT_SCENE_LINES;
            let soft_start = start + MIN_FLAT_CHUNK_LINES;
            // Prefer cutting on speaker change or terminal sentence punctuation in [soft_start..=hard_end].
            let mut best = hard_end;
            for cut in (soft_start..=hard_end).rev() {
                let prev = &lines[cut - 1];
                let next = &lines[cut];
                let speaker_changed = prev.speaker_id != next.speaker_id;
                let sentence_end = prev
                    .source
                    .trim_end()
                    .chars()
                    .next_back()
                    .is_some_and(|c| matches!(c, '。' | '！' | '？' | '.' | '!' | '?'));
                if speaker_changed && sentence_end {
                    best = cut;
                    break;
                }
                if speaker_changed && best == hard_end {
                    best = cut;
                }
            }
            best
        };
        let chunk = lines[start..end].to_vec();
        let sid = format!("{stem}_p{part:03}");
        out.push(make_scene(
            sid,
            file_path.to_string(),
            base_order + (part as u32 - 1),
            arc_id.clone(),
            category,
            is_key_scene,
            chunk,
            target_langs,
        ));
        start = end;
        part += 1;
    }
    out
}

fn make_scene(
    id: String,
    file_path: String,
    order_index: u32,
    arc_id: Option<String>,
    category: SceneCategory,
    is_key_scene: bool,
    lines: Vec<SceneLine>,
    target_langs: &[TargetLang],
) -> Scene {
    let mut joined = String::new();
    for l in &lines {
        joined.push_str(&l.line_id);
        joined.push(':');
        joined.push_str(&l.source);
        joined.push('\n');
    }
    let mut state_by_lang = BTreeMap::new();
    for lang in target_langs {
        state_by_lang.insert(*lang, gt_core::SceneState::Pending);
    }
    Scene {
        id,
        file_path,
        order_index,
        arc_id,
        category,
        is_key_scene,
        lines,
        source_blake3: blake3_hex(&joined),
        state_by_lang,
    }
}

fn parse_json(
    content: &str,
    rel_path: &str,
    stem: &str,
    base_order: u32,
    category: SceneCategory,
    is_key_scene: bool,
    target_langs: &[TargetLang],
) -> Result<Vec<Scene>> {
    let val: serde_json::Value = serde_json::from_str(content)?;

    // Shape A: { "scenes": [ { "id": ..., "arc_id": ..., "lines": [...] } ] }
    if let Some(arr) = val.get("scenes").and_then(|v| v.as_array()) {
        let mut out = Vec::new();
        for (idx, sc) in arr.iter().enumerate() {
            let sid = sc
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("{stem}_s{:03}", idx + 1));
            let arc = sc.get("arc_id").and_then(|v| v.as_str()).map(|s| s.to_string());
            let key = sc
                .get("is_key_scene")
                .and_then(|v| v.as_bool())
                .unwrap_or(is_key_scene);
            let lines = extract_json_lines(sc.get("lines").and_then(|v| v.as_array()));
            if !lines.is_empty() {
                out.push(make_scene(
                    sid,
                    rel_path.into(),
                    base_order + idx as u32,
                    arc,
                    category,
                    key,
                    lines,
                    target_langs,
                ));
            }
        }
        return Ok(out);
    }

    // Shape B: [ { "id"/"line_id", "speaker", "text"/"source"/"original" }, ... ]
    if let Some(arr) = val.as_array() {
        let lines = extract_json_lines(Some(arr));
        if lines.is_empty() {
            return Ok(vec![]);
        }
        return Ok(make_chunked_flat_scenes(
            stem,
            rel_path,
            base_order,
            None,
            category,
            is_key_scene,
            lines,
            target_langs,
        ));
    }

    // Shape C: { "KEY_1": "テキスト", "KEY_2": "..." }
    if let Some(obj) = val.as_object() {
        let mut lines = Vec::new();
        for (idx, (k, v)) in obj.iter().enumerate() {
            if let Some(s) = v.as_str()
                && !s.trim().is_empty()
            {
                lines.push(SceneLine {
                    line_id: k.clone(),
                    speaker_id: None,
                    source: s.to_string(),
                    box_index: idx as u32,
                    max_px: None,
                    max_lines: None,
                    tags: extract_tags(s),
                    notes: None,
                    locked_by_user: false,
                });
            }
        }
        if !lines.is_empty() {
            return Ok(make_chunked_flat_scenes(
                stem,
                rel_path,
                base_order,
                None,
                category,
                is_key_scene,
                lines,
                target_langs,
            ));
        }
    }

    Ok(vec![])
}

fn extract_json_lines(arr: Option<&Vec<serde_json::Value>>) -> Vec<SceneLine> {
    let Some(arr) = arr else { return vec![] };
    let mut lines = Vec::new();
    for (idx, item) in arr.iter().enumerate() {
        if let Some(s) = item.as_str() {
            if !s.trim().is_empty() {
                lines.push(SceneLine {
                    line_id: format!("L{:04}", idx + 1),
                    speaker_id: None,
                    source: s.to_string(),
                    box_index: idx as u32,
                    max_px: None,
                    max_lines: None,
                    tags: extract_tags(s),
                    notes: None,
                    locked_by_user: false,
                });
            }
            continue;
        }
        let Some(obj) = item.as_object() else { continue };
        let source = obj
            .get("source")
            .or_else(|| obj.get("original"))
            .or_else(|| obj.get("text"))
            .or_else(|| obj.get("ja"))
            .or_else(|| obj.get("jp"))
            .or_else(|| obj.get("zh"))
            .or_else(|| obj.get("ko"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if source.trim().is_empty() {
            continue;
        }
        let line_id = obj
            .get("line_id")
            .or_else(|| obj.get("id"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("L{:04}", idx + 1));
        let speaker_id = obj
            .get("speaker_id")
            .or_else(|| obj.get("speaker"))
            .or_else(|| obj.get("name"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string());
        let box_index = obj
            .get("box_index")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32)
            .unwrap_or(idx as u32);
        let max_px = obj.get("max_px").and_then(|v| v.as_u64()).map(|n| n as u32);
        let max_lines = obj.get("max_lines").and_then(|v| v.as_u64()).map(|n| n as u32);
        let notes = obj
            .get("notes")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        lines.push(SceneLine {
            line_id,
            speaker_id,
            source: source.to_string(),
            box_index,
            max_px,
            max_lines,
            tags: extract_tags(source),
            notes,
            locked_by_user: false,
        });
    }
    lines
}

fn parse_delimited(
    content: &str,
    sep: char,
    rel_path: &str,
    stem: &str,
    base_order: u32,
    category: SceneCategory,
    is_key_scene: bool,
    target_langs: &[TargetLang],
) -> Result<Vec<Scene>> {
    let mut rows = content.lines();
    let Some(header_line) = rows.next() else {
        return Ok(vec![]);
    };
    let headers: Vec<String> = split_delimited_row(header_line, sep)
        .into_iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();

    let col = |names: &[&str]| {
        headers
            .iter()
            .position(|h| names.iter().any(|n| h == n))
    };
    let idx_text = col(&["source", "original", "text", "ja", "jp", "zh", "ko"]).unwrap_or(headers.len().saturating_sub(1));
    let idx_id = col(&["line_id", "id", "key"]);
    let idx_speaker = col(&["speaker_id", "speaker", "name", "char"]);
    let idx_scene = col(&["scene_id", "scene"]);
    let idx_max_px = col(&["max_px", "width_px"]);

    let mut by_scene: BTreeMap<String, Vec<SceneLine>> = BTreeMap::new();
    for (r_idx, row) in rows.enumerate() {
        if row.trim().is_empty() {
            continue;
        }
        let cols = split_delimited_row(row, sep);
        let source = cols.get(idx_text).map(|s| s.as_str()).unwrap_or("").trim();
        if source.is_empty() {
            continue;
        }
        let line_id = idx_id
            .and_then(|i| cols.get(i))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("L{:04}", r_idx + 1));
        let speaker_id = idx_speaker
            .and_then(|i| cols.get(i))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let scene_id = idx_scene
            .and_then(|i| cols.get(i))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| stem.to_string());
        let max_px = idx_max_px
            .and_then(|i| cols.get(i))
            .and_then(|s| s.trim().parse::<u32>().ok());

        by_scene.entry(scene_id).or_default().push(SceneLine {
            line_id,
            speaker_id,
            source: source.to_string(),
            box_index: r_idx as u32,
            max_px,
            max_lines: None,
            tags: extract_tags(source),
            notes: None,
            locked_by_user: false,
        });
    }

    let has_explicit_scene_col = idx_scene.is_some();
    let mut out = Vec::new();
    let mut cur_order = base_order;
    for (sid, lines) in by_scene {
        if has_explicit_scene_col {
            out.push(make_scene(
                sid,
                rel_path.into(),
                cur_order,
                None,
                category,
                is_key_scene,
                lines,
                target_langs,
            ));
            cur_order += 1;
        } else {
            let chunks = make_chunked_flat_scenes(
                &sid,
                rel_path,
                cur_order,
                None,
                category,
                is_key_scene,
                lines,
                target_langs,
            );
            cur_order += chunks.len() as u32;
            out.extend(chunks);
        }
    }
    Ok(out)
}

fn split_delimited_row(line: &str, sep: char) -> Vec<String> {
    if sep == '\t' {
        return line.split('\t').map(|s| s.to_string()).collect();
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                cur.push('"');
                chars.next();
            } else {
                in_quotes = !in_quotes;
            }
        } else if c == sep && !in_quotes {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    out.push(cur);
    out
}

fn parse_po(
    content: &str,
    rel_path: &str,
    stem: &str,
    base_order: u32,
    category: SceneCategory,
    is_key_scene: bool,
    target_langs: &[TargetLang],
) -> Result<Vec<Scene>> {
    let mut lines = Vec::new();
    let mut idx = 0usize;
    let mut in_msgid = false;
    let mut cur = String::new();
    let flush = |cur: &mut String, idx: &mut usize, lines: &mut Vec<SceneLine>| {
        if !cur.trim().is_empty() {
            *idx += 1;
            let src = std::mem::take(cur);
            lines.push(SceneLine {
                line_id: format!("PO{:04}", *idx),
                speaker_id: None,
                tags: extract_tags(&src),
                source: src,
                box_index: *idx as u32,
                max_px: None,
                max_lines: None,
                notes: None,
                locked_by_user: false,
            });
        } else {
            cur.clear();
        }
    };

    for raw in content.lines() {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix("msgid ") {
            flush(&mut cur, &mut idx, &mut lines);
            in_msgid = true;
            cur.push_str(&unquote_po(rest));
        } else if trimmed.starts_with("msgstr ") {
            flush(&mut cur, &mut idx, &mut lines);
            in_msgid = false;
        } else if in_msgid && trimmed.starts_with('"') {
            cur.push_str(&unquote_po(trimmed));
        }
    }
    flush(&mut cur, &mut idx, &mut lines);

    if lines.is_empty() {
        return Ok(vec![]);
    }
    Ok(make_chunked_flat_scenes(
        stem,
        rel_path,
        base_order,
        None,
        category,
        is_key_scene,
        lines,
        target_langs,
    ))
}

fn unquote_po(s: &str) -> String {
    let t = s.trim().trim_start_matches('"').trim_end_matches('"');
    t.replace("\\n", "\n").replace("\\\"", "\"")
}

fn parse_plain_txt(
    content: &str,
    rel_path: &str,
    stem: &str,
    base_order: u32,
    category: SceneCategory,
    is_key_scene: bool,
    target_langs: &[TargetLang],
) -> Result<Vec<Scene>> {
    let mut lines = Vec::new();
    for (idx, raw) in content.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        let (speaker_id, source) = if let Some(rest) = trimmed.strip_prefix('[')
            && let Some((sp, text)) = rest.split_once("]:")
        {
            (Some(sp.trim().to_string()), text.trim().to_string())
        } else if let Some((sp, text)) = trimmed.split_once('：')
            && sp.chars().count() <= 16
        {
            (Some(sp.trim().to_string()), text.trim().to_string())
        } else {
            (None, trimmed.to_string())
        };
        if source.is_empty() {
            continue;
        }
        lines.push(SceneLine {
            line_id: format!("L{:04}", idx + 1),
            speaker_id,
            tags: extract_tags(&source),
            source,
            box_index: idx as u32,
            max_px: None,
            max_lines: None,
            notes: None,
            locked_by_user: false,
        });
    }
    if lines.is_empty() {
        return Ok(vec![]);
    }
    Ok(make_chunked_flat_scenes(
        stem,
        rel_path,
        base_order,
        None,
        category,
        is_key_scene,
        lines,
        target_langs,
    ))
}

/// Extract byte spans `(start, end)` of control codes / placeholders in `text`.
pub fn extract_tag_spans(text: &str) -> Vec<(usize, usize)> {
    use std::sync::OnceLock;
    static TAG_RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = TAG_RE.get_or_init(|| {
        regex::Regex::new(
            r"(%[0-9.#\-+]*[sdifuxXo%]|\{[A-Za-z0-9_.:/-]+\}|<[A-Za-z0-9_=/:-]+>|\[[A-Za-z0-9_=/:#+-]+\]|\\x[0-9A-Fa-f]{2})",
        )
        .expect("valid tag regex")
    });
    re.find_iter(text).map(|m| (m.start(), m.end())).collect()
}

/// Extract control codes / placeholders that MUST be preserved verbatim across translation.
pub fn extract_tags(text: &str) -> Vec<String> {
    extract_tag_spans(text)
        .into_iter()
        .map(|(s, e)| text[s..e].to_string())
        .collect()
}

/// Build a compact editorial sampling pack for franchise research & creative direction discussion.
pub fn build_editorial_sample(
    scenes: &[Scene],
    graphics_count: usize,
    source_lang: SourceLang,
    max_excerpts: usize,
) -> EditorialSamplePack {
    let mut speaker_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut cjk_term_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_lines = 0usize;
    let mut total_chars = 0usize;

    for sc in scenes {
        total_lines += sc.lines.len();
        total_chars += sc.char_count();
        for l in &sc.lines {
            if let Some(sp) = &l.speaker_id {
                *speaker_counts.entry(sp.clone()).or_insert(0) += 1;
            }
            for token in extract_cjk_chunks(&l.source) {
                let len = token.chars().count();
                if (2..=6).contains(&len) {
                    *cjk_term_counts.entry(token).or_insert(0) += 1;
                }
            }
        }
    }

    let mut top_speakers: Vec<(String, usize)> = speaker_counts.into_iter().collect();
    top_speakers.sort_by(|a, b| b.1.cmp(&a.1));
    top_speakers.truncate(20);

    let mut top_cjk_terms: Vec<(String, usize)> = cjk_term_counts
        .into_iter()
        .filter(|(_, c)| *c >= 2)
        .collect();
    top_cjk_terms.sort_by(|a, b| b.1.cmp(&a.1));
    top_cjk_terms.truncate(30);

    let mut excerpts: Vec<SampleExcerpt> = Vec::new();
    let mut picked_ids: Vec<String> = Vec::new();

    let push_scene = |reason: &str,
                      sc: &Scene,
                      excerpts: &mut Vec<SampleExcerpt>,
                      picked_ids: &mut Vec<String>| {
        if picked_ids.contains(&sc.id) {
            return;
        }
        picked_ids.push(sc.id.clone());
        excerpts.push(SampleExcerpt {
            reason: reason.into(),
            scene_id: sc.id.clone(),
            file_path: sc.file_path.clone(),
            category: sc.category,
            lines: sc
                .lines
                .iter()
                .take(10)
                .map(|l| SampleLine {
                    line_id: l.line_id.clone(),
                    speaker_id: l.speaker_id.clone(),
                    source: l.source.clone(),
                })
                .collect(),
        });
    };

    if let Some(first) = scenes.first() {
        push_scene("opening_or_first_scene", first, &mut excerpts, &mut picked_ids);
    }
    if let Some(longest) = scenes.iter().max_by_key(|s| s.char_count()) {
        push_scene("richest_dialogue_scene", longest, &mut excerpts, &mut picked_ids);
    }
    if let Some(key_sc) = scenes.iter().find(|s| s.is_key_scene && !picked_ids.contains(&s.id)) {
        push_scene("key_cutscene", key_sc, &mut excerpts, &mut picked_ids);
    }
    if let Some(ui_sc) = scenes
        .iter()
        .find(|s| s.category == SceneCategory::Ui && !picked_ids.contains(&s.id))
    {
        push_scene("ui_menus_sample", ui_sc, &mut excerpts, &mut picked_ids);
    }
    if scenes.len() >= 3 {
        let mid = &scenes[scenes.len() / 2];
        push_scene("midgame_sample", mid, &mut excerpts, &mut picked_ids);
    }
    excerpts.truncate(max_excerpts.max(1));

    EditorialSamplePack {
        source_lang,
        total_scenes: scenes.len(),
        total_lines,
        total_chars,
        graphic_assets_count: graphics_count,
        top_speakers,
        top_cjk_terms,
        representative_excerpts: excerpts,
    }
}

/// Extract contiguous Katakana, Kanji/Hanzi, or Hangul noun-like chunks for glossary discovery.
fn extract_cjk_chunks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_kind = 0u8;
    for ch in text.chars() {
        let kind = if ('\u{30A0}'..='\u{30FF}').contains(&ch) || ch == 'ー' {
            1 // Katakana (names/items/places in JP)
        } else if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
            2 // Kanji / Hanzi
        } else if ('\u{AC00}'..='\u{D7AF}').contains(&ch) {
            3 // Hangul
        } else {
            0
        };
        if kind != 0 && (kind == cur_kind || cur.is_empty()) {
            cur.push(ch);
            cur_kind = kind;
        } else {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if kind != 0 {
                cur.push(ch);
                cur_kind = kind;
            } else {
                cur_kind = 0;
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
