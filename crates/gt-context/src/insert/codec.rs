use super::profile::{EncodingProfile, NormalizationProfile};
use anyhow::{Context, Result, anyhow, bail};
use encoding_rs::{BIG5, EUC_JP, EUC_KR, GB18030, GBK, SHIFT_JIS, WINDOWS_1252};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// Canonical EN + PT-BR + common Western Latin characters used in font remap/planning.
pub const LATIN_ASCII: &str = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~";
pub const LATIN_PT_BR: &str = "ÁÀÂÃÇÉÊÍÓÔÕÚÜáàâãçéêíóôõúüºª«»";
pub const LATIN_ES_FR: &str = "Ññ¿¡ÈËÎÏÔÙÛŸèëîïùûÿŒœÆæßÄÖäö";

/// Decode an uppercase/lowercase hex string (even length, spaces allowed) into raw bytes.
pub fn parse_hex(s: &str) -> Result<Vec<u8>> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace() && *c != '_').collect();
    let clean = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
        .unwrap_or(&clean);
    if !clean.len().is_multiple_of(2) {
        bail!("odd-length hex string '{s}'");
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    for i in (0..clean.len()).step_by(2) {
        let b = u8::from_str_radix(&clean[i..i + 2], 16)
            .with_context(|| format!("invalid hex byte '{}' in '{s}'", &clean[i..i + 2]))?;
        out.push(b);
    }
    Ok(out)
}

pub fn format_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02X}");
    }
    out
}

/// Apply Western-into-Eastern typography, width, punctuation, and diacritics normalization.
/// Returns `(normalized_text, applied_rule_tags)`. Never silently turns accented letters into spaces.
pub fn normalize_text(text: &str, cfg: &NormalizationProfile) -> (String, Vec<String>) {
    let mut s = text.to_string();
    let mut applied = Vec::new();
    let mut mark = |tag: &str| {
        if !applied.iter().any(|x| x == tag) {
            applied.push(tag.to_string());
        }
    };

    if cfg.strip_invisible {
        let next: String = s
            .chars()
            .filter(|c| !matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{00AD}'))
            .collect();
        if next != s {
            s = next;
            mark("strip_invisible");
        }
    }

    // Line endings & non-breaking space.
    let norm_le = s.replace("\r\n", "\n").replace('\r', "\n");
    if norm_le != s {
        s = norm_le;
        mark("line_endings");
    }
    if s.contains('\u{00A0}') {
        s = s.replace('\u{00A0}', " ");
        mark("nbsp_to_space");
    }

    if cfg.fold_smart_quotes {
        let next = s
            .replace(['\u{2018}', '\u{2019}', '\u{2032}'], "'")
            .replace(['\u{201C}', '\u{201D}', '\u{2033}'], "\"");
        if next != s {
            s = next;
            mark("fold_smart_quotes");
        }
    }

    if cfg.fold_dashes != "none" && (s.contains('\u{2014}') || s.contains('\u{2013}') || s.contains('\u{2015}')) {
        let next = s
            .replace(['\u{2014}', '\u{2015}'], &cfg.fold_dashes)
            .replace('\u{2013}', "-");
        if next != s {
            s = next;
            mark("fold_dashes");
        }
    }

    if cfg.fold_ellipsis != "none" && s.contains('\u{2026}') {
        s = s.replace('\u{2026}', &cfg.fold_ellipsis);
        mark("fold_ellipsis");
    }

    if cfg.fold_cjk_punctuation {
        let allow = cfg.allowed_eastern_set();
        let pairs: &[(char, &str)] = &[
            ('\u{3000}', " "),
            ('\u{3001}', ","),
            ('\u{3002}', "."),
            ('\u{300C}', "\""),
            ('\u{300D}', "\""),
            ('\u{300E}', "'"),
            ('\u{300F}', "'"),
            ('\u{30FB}', "."),
            ('\u{FF65}', "."),
            ('\u{3010}', "["),
            ('\u{3011}', "]"),
            ('\u{3014}', "("),
            ('\u{3015}', ")"),
            ('\u{301C}', "~"),
            ('\u{FF5E}', "~"),
        ];
        let mut next = String::with_capacity(s.len());
        let mut changed = false;
        for ch in s.chars() {
            if !allow.contains(&ch)
                && let Some((_, rep)) = pairs.iter().find(|(c, _)| *c == ch)
            {
                next.push_str(rep);
                changed = true;
                continue;
            }
            next.push(ch);
        }
        if changed {
            s = next;
            mark("fold_cjk_punctuation");
        }
    }

    // Apply explicit game-specific replacements longest-key-first, outside control tags.
    if !cfg.replace_map.is_empty() {
        let mut keys: Vec<(&String, &String)> = cfg.replace_map.iter().collect();
        keys.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut next = s.clone();
        for (k, v) in keys {
            if !k.is_empty() && next.contains(k.as_str()) {
                next = replace_outside_tags(&next, k, v);
            }
        }
        if next != s {
            s = next;
            mark("replace_map");
        }
    }

    if cfg.diacritics == "strip" {
        let next = map_chars_outside_tags(&s, strip_latin_diacritic);
        if next != s {
            s = next;
            mark("strip_diacritics");
        }
    }

    match cfg.width_mode.as_str() {
        "to_halfwidth" => {
            let allow = cfg.allowed_eastern_set();
            let next = map_chars_outside_tags(&s, |ch| {
                if allow.contains(&ch) {
                    return ch.to_string();
                }
                to_halfwidth_ascii(ch).to_string()
            });
            if next != s {
                s = next;
                mark("to_halfwidth");
            }
        }
        "to_fullwidth" => {
            let next = map_chars_outside_tags(&s, |ch| to_fullwidth_ascii(ch).to_string());
            if next != s {
                s = next;
                mark("to_fullwidth");
            }
        }
        _ => {}
    }

    if cfg.collapse_spaces {
        let mut next = String::with_capacity(s.len());
        let mut prev_sp = false;
        for ch in s.chars() {
            if ch == ' ' {
                if !prev_sp {
                    next.push(' ');
                }
                prev_sp = true;
            } else {
                prev_sp = false;
                next.push(ch);
            }
        }
        if next != s {
            s = next;
            mark("collapse_spaces");
        }
    }

    if cfg.trim_lines {
        let next = s
            .split('\n')
            .map(|ln| ln.trim())
            .collect::<Vec<_>>()
            .join("\n");
        if next != s {
            s = next;
            mark("trim_lines");
        }
    }

    // Note: keep `\n` during normalization so wrapping/measurement never see stray `\r`;
    // callers invoke `apply_line_endings` after `wrap_and_measure`.
    (s, applied)
}

/// Apply final `line_endings` (`lf` | `crlf` | `strip`) after wrapping and measurement.
pub fn apply_line_endings(text: &str, mode: &str) -> String {
    match mode {
        "crlf" => text.replace('\n', "\r\n"),
        "strip" => text.replace('\n', ""),
        _ => text.to_string(),
    }
}

fn replace_outside_tags(text: &str, needle: &str, replacement: &str) -> String {
    let spans = crate::scanner::extract_tag_spans(text);
    if spans.is_empty() {
        return text.replace(needle, replacement);
    }
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    for (s, e) in spans {
        out.push_str(&text[pos..s].replace(needle, replacement));
        out.push_str(&text[s..e]);
        pos = e;
    }
    out.push_str(&text[pos..].replace(needle, replacement));
    out
}

fn map_chars_outside_tags<F: Fn(char) -> String>(text: &str, f: F) -> String {
    let spans = crate::scanner::extract_tag_spans(text);
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    for (s, e) in spans {
        for ch in text[pos..s].chars() {
            out.push_str(&f(ch));
        }
        out.push_str(&text[s..e]);
        pos = e;
    }
    for ch in text[pos..].chars() {
        out.push_str(&f(ch));
    }
    out
}

pub fn to_halfwidth_ascii(ch: char) -> char {
    if ch == '\u{3000}' {
        return ' ';
    }
    let u = ch as u32;
    if (0xFF01..=0xFF5E).contains(&u) {
        char::from_u32(u - 0xFEE0).unwrap_or(ch)
    } else {
        ch
    }
}

pub fn to_fullwidth_ascii(ch: char) -> char {
    if ch == ' ' {
        return '\u{3000}';
    }
    let u = ch as u32;
    if (0x21..=0x7E).contains(&u) {
        char::from_u32(u + 0xFEE0).unwrap_or(ch)
    } else {
        ch
    }
}

pub fn is_latin_diacritic(ch: char) -> bool {
    matches!(
        ch,
        'Á' | 'À' | 'Â' | 'Ã' | 'Ä' | 'Å'
            | 'á' | 'à' | 'â' | 'ã' | 'ä' | 'å'
            | 'Ç' | 'ç'
            | 'É' | 'È' | 'Ê' | 'Ë'
            | 'é' | 'è' | 'ê' | 'ë'
            | 'Í' | 'Ì' | 'Î' | 'Ï'
            | 'í' | 'ì' | 'î' | 'ï'
            | 'Ñ' | 'ñ'
            | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' | 'Ø'
            | 'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'ø'
            | 'Ú' | 'Ù' | 'Û' | 'Ü'
            | 'ú' | 'ù' | 'û' | 'ü'
            | 'Ý' | 'Ÿ' | 'ý' | 'ÿ'
            | 'Œ' | 'œ' | 'Æ' | 'æ' | 'ß'
            | 'º' | 'ª' | '«' | '»' | '¿' | '¡'
    )
}

pub fn strip_latin_diacritic(ch: char) -> String {
    match ch {
        'Á' | 'À' | 'Â' | 'Ã' | 'Ä' | 'Å' => "A".into(),
        'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => "a".into(),
        'Ç' => "C".into(),
        'ç' => "c".into(),
        'É' | 'È' | 'Ê' | 'Ë' => "E".into(),
        'é' | 'è' | 'ê' | 'ë' => "e".into(),
        'Í' | 'Ì' | 'Î' | 'Ï' => "I".into(),
        'í' | 'ì' | 'î' | 'ï' => "i".into(),
        'Ñ' => "N".into(),
        'ñ' => "n".into(),
        'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => "O".into(),
        'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'ø' => "o".into(),
        'Ú' | 'Ù' | 'Û' | 'Ü' => "U".into(),
        'ú' | 'ù' | 'û' | 'ü' => "u".into(),
        'Ý' | 'Ÿ' => "Y".into(),
        'ý' | 'ÿ' => "y".into(),
        'Œ' => "OE".into(),
        'œ' => "oe".into(),
        'Æ' => "AE".into(),
        'æ' => "ae".into(),
        'ß' => "ss".into(),
        'º' => "o".into(),
        'ª' => "a".into(),
        '«' | '»' => "\"".into(),
        '¿' => "?".into(),
        '¡' => "!".into(),
        other => other.to_string(),
    }
}

/// Parsed Thingy/Atlas `.tbl` table supporting single/multi-byte hex, tags, and DTE/MTE strings.
#[derive(Clone, Debug, Default)]
pub struct CharTable {
    /// Text token (1 char, multi-char DTE/MTE, or `<TAG>`) -> encoded byte sequence.
    pub encode_map: BTreeMap<String, Vec<u8>>,
    /// Encoded byte sequence -> canonical text token.
    pub decode_map: BTreeMap<Vec<u8>, String>,
    pub terminator: Option<Vec<u8>>,
    pub newline: Option<Vec<u8>>,
    pub max_token_len: usize,
    pub max_code_len: usize,
}

impl CharTable {
    pub fn parse_tbl(raw: &str) -> Result<Self> {
        let mut tbl = Self::default();
        for (idx, raw_line) in raw.lines().enumerate() {
            let line = raw_line.trim_end_matches('\r');
            let trimmed = line.trim_start();
            if trimmed.is_empty() || trimmed.starts_with(';') || trimmed.starts_with('#') {
                continue;
            }
            let (marker, rest) = if let Some(r) = trimmed.strip_prefix('/') {
                (Some('/'), r)
            } else if let Some(r) = trimmed.strip_prefix('*') {
                (Some('*'), r)
            } else {
                (None, trimmed)
            };
            let Some((hex_part, val_part)) = rest.split_once('=') else {
                if marker == Some('/') {
                    let bytes = parse_hex(rest.trim())
                        .with_context(|| format!("tbl line {}: invalid terminator", idx + 1))?;
                    tbl.terminator = Some(bytes);
                    continue;
                }
                if marker == Some('*') {
                    let bytes = parse_hex(rest.trim())
                        .with_context(|| format!("tbl line {}: invalid newline", idx + 1))?;
                    tbl.newline = Some(bytes.clone());
                    tbl.insert_pair(bytes, "\n".into());
                    continue;
                }
                bail!("tbl line {}: missing '=' in '{}'", idx + 1, line);
            };
            let bytes = parse_hex(hex_part.trim())
                .with_context(|| format!("tbl line {}: invalid hex '{}'", idx + 1, hex_part))?;
            if bytes.is_empty() {
                bail!("tbl line {}: empty hex code", idx + 1);
            }
            let val = if val_part == "\\n" {
                "\n".to_string()
            } else if val_part == "\\r" {
                "\r".to_string()
            } else if val_part == "\\t" {
                "\t".to_string()
            } else {
                val_part.to_string()
            };
            if marker == Some('/') {
                tbl.terminator = Some(bytes.clone());
            } else if marker == Some('*') {
                tbl.newline = Some(bytes.clone());
            }
            tbl.insert_pair(bytes, val);
        }
        Ok(tbl)
    }

    pub fn insert_pair(&mut self, bytes: Vec<u8>, token: String) {
        if token.is_empty() || bytes.is_empty() {
            return;
        }
        self.max_token_len = self.max_token_len.max(token.len());
        self.max_code_len = self.max_code_len.max(bytes.len());
        // Prefer shortest byte code if a token already maps to an earlier entry (so DTE/primary wins).
        let should_update = self
            .encode_map
            .get(&token)
            .is_none_or(|prev| bytes.len() < prev.len());
        if should_update {
            self.encode_map.insert(token.clone(), bytes.clone());
        }
        self.decode_map.entry(bytes).or_insert(token);
    }

    /// Explicitly override both encode and decode directions (used by `extra_entries` / `dte_table`).
    pub fn upsert_override(&mut self, bytes: Vec<u8>, token: String) {
        if token.is_empty() || bytes.is_empty() {
            return;
        }
        self.max_token_len = self.max_token_len.max(token.len());
        self.max_code_len = self.max_code_len.max(bytes.len());
        if let Some(old_tok) = self.decode_map.insert(bytes.clone(), token.clone())
            && old_tok != token
            && self.encode_map.get(&old_tok).is_some_and(|b| b == &bytes)
        {
            self.encode_map.remove(&old_tok);
        }
        if let Some(old_bytes) = self.encode_map.insert(token.clone(), bytes.clone())
            && old_bytes != bytes
            && self.decode_map.get(&old_bytes).is_some_and(|t| t == &token)
        {
            self.decode_map.remove(&old_bytes);
        }
    }

    pub fn supported_chars(&self) -> BTreeSet<char> {
        self.encode_map
            .keys()
            .filter_map(|k| {
                let mut it = k.chars();
                let first = it.next()?;
                if it.next().is_none() {
                    Some(first)
                } else {
                    None
                }
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct EncodeOutcome {
    pub bytes: Vec<u8>,
    pub payload_len: usize,
    pub code_units: usize,
    pub unmapped_chars: Vec<char>,
    pub forbidden_bytes_hit: Vec<u8>,
    pub embedded_terminator: bool,
    pub roundtrip_ok: bool,
    pub roundtrip_diff: Option<String>,
}

/// Unified text encoder/decoder supporting standard CJK/Western encodings and custom `.tbl` + DTE.
#[derive(Clone, Debug)]
pub struct TextCodec {
    pub cfg: EncodingProfile,
    pub table: CharTable,
    pub terminator: Vec<u8>,
    pub newline_bytes: Option<Vec<u8>>,
    pub page_bytes: Option<Vec<u8>>,
    pub forbidden: BTreeSet<u8>,
}

impl TextCodec {
    pub fn from_profile(cfg: &EncodingProfile, base_dir: &Path) -> Result<Self> {
        let mut table = CharTable::default();
        if let Some(ref p) = cfg.tbl_path {
            let full = super::resolve_rel_path(base_dir, p);
            if full.is_file() {
                let raw = fs::read_to_string(&full)
                    .with_context(|| format!("reading tbl {}", full.display()))?;
                let parsed = CharTable::parse_tbl(&raw)?;
                merge_table(&mut table, parsed);
            } else if cfg.kind == "tbl" && cfg.extra_entries.is_empty() {
                bail!("tbl_path '{}' not found", full.display());
            }
        }
        for fp in &cfg.fallback_tbl_paths {
            let full = super::resolve_rel_path(base_dir, fp);
            if full.is_file() {
                let raw = fs::read_to_string(&full)
                    .with_context(|| format!("reading fallback tbl {}", full.display()))?;
                let parsed = CharTable::parse_tbl(&raw)?;
                merge_table(&mut table, parsed);
            }
        }
        for (hex, tok) in &cfg.extra_entries {
            table.upsert_override(parse_hex(hex)?, tok.clone());
        }
        for (hex, tok) in &cfg.dte_table {
            table.upsert_override(parse_hex(hex)?, tok.clone());
        }
        let terminator = match &cfg.terminator_hex {
            Some(h) if !h.trim().is_empty() => parse_hex(h)?,
            _ => table.terminator.clone().unwrap_or_default(),
        };
        let newline_bytes = match &cfg.newline_hex {
            Some(h) if !h.trim().is_empty() => Some(parse_hex(h)?),
            _ => table.newline.clone(),
        };
        let page_bytes = match &cfg.page_hex {
            Some(h) if !h.trim().is_empty() => Some(parse_hex(h)?),
            _ => None,
        };
        let forbidden = cfg.forbidden_bytes.iter().copied().collect();
        Ok(Self {
            cfg: cfg.clone(),
            table,
            terminator,
            newline_bytes,
            page_bytes,
            forbidden,
        })
    }

    pub fn supports_char(&self, ch: char) -> bool {
        if ch == '\n' || ch == '\r' {
            return true;
        }
        let s = ch.to_string();
        if self.table.encode_map.contains_key(&s) {
            return true;
        }
        match self.cfg.kind.as_str() {
            "utf8" | "utf16le" | "utf16be" => true,
            "ascii" => ch.is_ascii(),
            "tbl" => false,
            other => {
                let Some(enc) = std_encoding(other) else {
                    return false;
                };
                let (_, _, unmapped) = enc.encode(&s);
                !unmapped
            }
        }
    }

    /// Tags with no code in a `.tbl`: they are encoded letter by letter and show up as text in the game.
    pub fn tags_without_code(&self, text: &str) -> Vec<String> {
        if self.cfg.kind != "tbl" {
            return Vec::new();
        }
        crate::scanner::extract_tag_spans(text)
            .into_iter()
            .map(|(s, e)| &text[s..e])
            .filter(|t| {
                !self.table.encode_map.contains_key(*t)
                    && *t != self.cfg.page_token
                    && *t != self.cfg.newline_token
                    && !(self.cfg.allow_raw_escapes
                        && matches!(parse_raw_escape(t, &self.cfg.u16_escape_endian), Ok(Some(_))))
            })
            .map(str::to_string)
            .collect()
    }

    pub fn encode_and_verify(&self, text: &str) -> Result<EncodeOutcome> {
        let mut payload = Vec::with_capacity(text.len() * 2);
        let mut unmapped = Vec::new();
        if self.cfg.bom {
            match self.cfg.kind.as_str() {
                "utf8" => payload.extend_from_slice(&[0xEF, 0xBB, 0xBF]),
                "utf16le" => payload.extend_from_slice(&[0xFF, 0xFE]),
                "utf16be" => payload.extend_from_slice(&[0xFE, 0xFF]),
                _ => {}
            }
        }

        let tag_spans = crate::scanner::extract_tag_spans(text);
        let mut ti = 0usize;
        let mut pos = 0usize;
        let n = text.len();
        while pos < n {
            while ti < tag_spans.len() && tag_spans[ti].1 <= pos {
                ti += 1;
            }
            let rem = &text[pos..];
            // 1. Explicit raw escapes `[RAW:XXXX]`, `{RAW:XXXX}`, `[U+XXXX]`.
            if self.cfg.allow_raw_escapes
                && let Some((consumed, raw_bytes)) = parse_raw_escape(rem, &self.cfg.u16_escape_endian)?
            {
                payload.extend_from_slice(&raw_bytes);
                pos += consumed;
                continue;
            }
            // 2. Explicit page / newline token overrides.
            if let Some(ref pb) = self.page_bytes
                && !self.cfg.page_token.is_empty()
                && rem.starts_with(&self.cfg.page_token)
            {
                payload.extend_from_slice(pb);
                pos += self.cfg.page_token.len();
                continue;
            }
            if let Some(ref nb) = self.newline_bytes
                && !self.cfg.newline_token.is_empty()
                && rem.starts_with(&self.cfg.newline_token)
            {
                payload.extend_from_slice(nb);
                pos += self.cfg.newline_token.len();
                continue;
            }
            // 3. Longest-match from `.tbl` / DTE / `extra_entries`, never slicing across control tags.
            let in_tag = tag_spans.get(ti).copied().filter(|&(s, e)| s <= pos && pos < e);
            if let Some((ts, te)) = in_tag {
                if pos == ts
                    && let Some(code) = self.table.encode_map.get(&text[ts..te])
                {
                    payload.extend_from_slice(code);
                    pos = te;
                    continue;
                }
                // Inside an unmapped tag: permit only single-char table hits (no partial DTE splits).
                let ch_len = rem.chars().next().map_or(1, char::len_utf8);
                if let Some(code) = self.table.encode_map.get(&rem[..ch_len]) {
                    payload.extend_from_slice(code);
                    pos += ch_len;
                    continue;
                }
            } else if self.table.max_token_len > 0 {
                let bound = tag_spans.get(ti).map_or(rem.len(), |&(s, _)| s - pos);
                if let Some((consumed, code)) = longest_table_match(&rem[..bound], &self.table) {
                    payload.extend_from_slice(code);
                    pos += consumed;
                    continue;
                }
            }
            // 4. Single char via standard encoding (or unmapped in pure `tbl` mode).
            let ch = rem.chars().next().ok_or_else(|| anyhow!("EOF in encode"))?;
            let clen = ch.len_utf8();
            if self.cfg.kind == "tbl" {
                if !unmapped.contains(&ch) {
                    unmapped.push(ch);
                }
            } else if let Some(encoded) = encode_std_char(&self.cfg.kind, ch) {
                payload.extend_from_slice(&encoded);
            } else if !unmapped.contains(&ch) {
                unmapped.push(ch);
            }
            pos += clen;
        }

        let interior = if !self.terminator.is_empty() && payload.ends_with(&self.terminator) {
            &payload[..payload.len() - self.terminator.len()]
        } else {
            payload.as_slice()
        };
        let embedded_terminator = self.cfg.forbid_embedded_terminator
            && !self.terminator.is_empty()
            && contains_aligned(interior, &self.terminator, self.cfg.unit_bytes);
        let mut forbidden_hit = Vec::new();
        if !self.forbidden.is_empty() {
            for &b in &payload {
                if self.forbidden.contains(&b) && !forbidden_hit.contains(&b) {
                    forbidden_hit.push(b);
                }
            }
        }

        let payload_len = payload.len();
        let (roundtrip_ok, roundtrip_diff) = if unmapped.is_empty() && !embedded_terminator {
            self.verify_roundtrip(text, &payload)
        } else {
            (false, Some("skipped due to unmapped chars or embedded terminator".into()))
        };

        let mut bytes = payload;
        if !self.terminator.is_empty() && !bytes.ends_with(&self.terminator) {
            bytes.extend_from_slice(&self.terminator);
        }
        let align = self.cfg.string_align.max(1);
        let rem_a = bytes.len() % align;
        if rem_a != 0 {
            bytes.resize(bytes.len() + (align - rem_a), self.cfg.pad_byte);
        }
        let unit = self.cfg.unit_bytes.max(1);
        let code_units = bytes.len().div_ceil(unit);

        Ok(EncodeOutcome {
            bytes,
            payload_len,
            code_units,
            unmapped_chars: unmapped,
            forbidden_bytes_hit: forbidden_hit,
            embedded_terminator,
            roundtrip_ok,
            roundtrip_diff,
        })
    }

    fn verify_roundtrip(&self, original: &str, payload: &[u8]) -> (bool, Option<String>) {
        // Pure std encoding without raw escapes, custom DTE, or custom token overrides: fast exact decode.
        let has_custom = !self.table.decode_map.is_empty()
            || self.newline_bytes.is_some()
            || self.page_bytes.is_some()
            || (self.cfg.allow_raw_escapes
                && (original.contains("[RAW:") || original.contains("{RAW:") || original.contains("[U+")));
        if self.cfg.kind != "tbl" && !has_custom {
            let decoded = match self.decode_std(payload) {
                Ok(s) => s,
                Err(e) => return (false, Some(e.to_string())),
            };
            let ok = decoded == original;
            return (
                ok,
                if ok {
                    None
                } else {
                    Some(format!("decoded '{decoded}' != '{original}'"))
                },
            );
        }
        // Greedy longest-code decode for `.tbl` + DTE + custom overrides.
        let mut dec = String::new();
        let mut i = if self.cfg.bom {
            match self.cfg.kind.as_str() {
                "utf8" if payload.starts_with(&[0xEF, 0xBB, 0xBF]) => 3,
                "utf16le" if payload.starts_with(&[0xFF, 0xFE]) => 2,
                "utf16be" if payload.starts_with(&[0xFE, 0xFF]) => 2,
                _ => 0,
            }
        } else {
            0
        };
        while i < payload.len() {
            let rem = &payload[i..];
            if let Some(ref pb) = self.page_bytes
                && !pb.is_empty()
                && rem.starts_with(pb)
            {
                dec.push_str(&self.cfg.page_token);
                i += pb.len();
                continue;
            }
            if let Some(ref nb) = self.newline_bytes
                && !nb.is_empty()
                && rem.starts_with(nb)
            {
                dec.push_str(&self.cfg.newline_token);
                i += nb.len();
                continue;
            }
            if let Some((clen, tok)) = longest_code_match(rem, &self.table) {
                dec.push_str(tok);
                i += clen;
                continue;
            }
            if self.cfg.kind != "tbl"
                && let Some((clen, ch)) = decode_std_one(&self.cfg.kind, rem)
            {
                dec.push(ch);
                i += clen;
                continue;
            }
            // Fallback raw escape formatting if original used `[RAW:]`/`[U+]`.
            if self.cfg.allow_raw_escapes {
                let u = self.cfg.unit_bytes.min(rem.len()).max(1);
                dec.push_str(&format!("[RAW:{}]", format_hex(&rem[..u])));
                i += u;
            } else {
                return (false, Some(format!("undecodable byte at offset {i}")));
            }
        }
        // Normalize equivalent raw escape casing when comparing with original.
        if dec == original || normalize_raw_escapes_for_cmp(&dec, &self.cfg.u16_escape_endian) == normalize_raw_escapes_for_cmp(original, &self.cfg.u16_escape_endian) {
            (true, None)
        } else {
            (false, Some(format!("decoded '{dec}' != '{original}'")))
        }
    }

    fn decode_std(&self, payload: &[u8]) -> Result<String> {
        match self.cfg.kind.as_str() {
            "utf8" => {
                let body = if self.cfg.bom {
                    payload.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(payload)
                } else {
                    payload
                };
                Ok(std::str::from_utf8(body)?.to_string())
            }
            "ascii" => {
                if !payload.is_ascii() {
                    bail!("non-ASCII byte in ASCII payload");
                }
                Ok(std::str::from_utf8(payload)?.to_string())
            }
            "utf16le" | "utf16be" => {
                let le = self.cfg.kind == "utf16le";
                let body = if self.cfg.bom {
                    payload
                        .strip_prefix(if le { &[0xFF, 0xFE] } else { &[0xFE, 0xFF] })
                        .unwrap_or(payload)
                } else {
                    payload
                };
                if !body.len().is_multiple_of(2) {
                    bail!("odd UTF-16 byte length");
                }
                let units: Vec<u16> = body
                    .chunks_exact(2)
                    .map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) })
                    .collect();
                Ok(String::from_utf16(&units)?)
            }
            other => {
                let enc = std_encoding(other).ok_or_else(|| anyhow!("unknown encoding '{other}'"))?;
                let (cow, _, had_err) = enc.decode(payload);
                if had_err {
                    bail!("malformed {other} sequence");
                }
                Ok(cow.into_owned())
            }
        }
    }
}

fn std_encoding(kind: &str) -> Option<&'static encoding_rs::Encoding> {
    match kind {
        "shift_jis" => Some(SHIFT_JIS),
        "euc_jp" => Some(EUC_JP),
        "gbk" => Some(GBK),
        "gb18030" => Some(GB18030),
        "big5" => Some(BIG5),
        "euc_kr" => Some(EUC_KR),
        "windows_1252" => Some(WINDOWS_1252),
        _ => None,
    }
}

fn encode_std_char(kind: &str, ch: char) -> Option<Vec<u8>> {
    match kind {
        "utf8" => Some(ch.to_string().into_bytes()),
        "ascii" => ch.is_ascii().then(|| vec![ch as u8]),
        "utf16le" | "utf16be" => {
            let mut buf = [0u16; 2];
            let le = kind == "utf16le";
            let slice = ch.encode_utf16(&mut buf);
            let mut out = Vec::with_capacity(slice.len() * 2);
            for &u in slice.iter() {
                out.extend_from_slice(&(if le { u.to_le_bytes() } else { u.to_be_bytes() }));
            }
            Some(out)
        }
        other => {
            let enc = std_encoding(other)?;
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            let (cow, _, unmapped) = enc.encode(s);
            (!unmapped).then(|| cow.into_owned())
        }
    }
}

fn decode_std_one(kind: &str, rem: &[u8]) -> Option<(usize, char)> {
    match kind {
        "utf8" => {
            for len in 1..=4.min(rem.len()) {
                if let Ok(s) = std::str::from_utf8(&rem[..len]) {
                    return s.chars().next().map(|c| (len, c));
                }
            }
            None
        }
        "ascii" => rem.first().filter(|b| b.is_ascii()).map(|&b| (1, b as char)),
        "utf16le" | "utf16be" => {
            let le = kind == "utf16le";
            if rem.len() < 2 {
                return None;
            }
            let u0 = if le { u16::from_le_bytes([rem[0], rem[1]]) } else { u16::from_be_bytes([rem[0], rem[1]]) };
            if (0xD800..=0xDBFF).contains(&u0) && rem.len() >= 4 {
                let u1 = if le { u16::from_le_bytes([rem[2], rem[3]]) } else { u16::from_be_bytes([rem[2], rem[3]]) };
                return String::from_utf16(&[u0, u1]).ok()?.chars().next().map(|c| (4, c));
            }
            char::from_u32(u0 as u32).map(|c| (2, c))
        }
        other => {
            let enc = std_encoding(other)?;
            for len in 1..=4.min(rem.len()) {
                let (cow, _, had_err) = enc.decode(&rem[..len]);
                if !had_err && cow.chars().count() == 1 {
                    return cow.chars().next().map(|c| (len, c));
                }
            }
            None
        }
    }
}

fn merge_table(dst: &mut CharTable, src: CharTable) {
    if dst.terminator.is_none() {
        dst.terminator = src.terminator;
    }
    if dst.newline.is_none() {
        dst.newline = src.newline;
    }
    for (bytes, tok) in src.decode_map {
        dst.insert_pair(bytes, tok);
    }
}

fn longest_table_match<'a>(rem: &str, tbl: &'a CharTable) -> Option<(usize, &'a [u8])> {
    let mut best_len = rem.len().min(tbl.max_token_len);
    while best_len > 0 && !rem.is_char_boundary(best_len) {
        best_len -= 1;
    }
    let mut len = best_len;
    while len > 0 {
        if let Some(code) = tbl.encode_map.get(&rem[..len]) {
            return Some((len, code.as_slice()));
        }
        len -= 1;
        while len > 0 && !rem.is_char_boundary(len) {
            len -= 1;
        }
    }
    None
}

fn longest_code_match<'a>(rem: &[u8], tbl: &'a CharTable) -> Option<(usize, &'a str)> {
    let start = rem.len().min(tbl.max_code_len);
    for len in (1..=start).rev() {
        if let Some(tok) = tbl.decode_map.get(&rem[..len]) {
            return Some((len, tok.as_str()));
        }
    }
    None
}

fn parse_raw_escape(rem: &str, u16_endian: &str) -> Result<Option<(usize, Vec<u8>)>> {
    if let Some(rest) = rem.strip_prefix("[RAW:")
        && let Some(end) = rest.find(']')
    {
        return Ok(Some((5 + end + 1, parse_hex(&rest[..end])?)));
    }
    if let Some(rest) = rem.strip_prefix("{RAW:")
        && let Some(end) = rest.find('}')
    {
        return Ok(Some((5 + end + 1, parse_hex(&rest[..end])?)));
    }
    if let Some(rest) = rem.strip_prefix("[U+")
        && let Some(end) = rest.find(']')
    {
        let code = u16::from_str_radix(rest[..end].trim(), 16)
            .with_context(|| format!("invalid [U+{}] escape", &rest[..end]))?;
        let bytes = if u16_endian == "big" {
            code.to_be_bytes().to_vec()
        } else {
            code.to_le_bytes().to_vec()
        };
        return Ok(Some((3 + end + 1, bytes)));
    }
    Ok(None)
}

fn normalize_raw_escapes_for_cmp(s: &str, u16_endian: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pos = 0;
    while pos < s.len() {
        if let Ok(Some((consumed, bytes))) = parse_raw_escape(&s[pos..], u16_endian) {
            out.push_str(&format!("[RAW:{}]", format_hex(&bytes)));
            pos += consumed;
            continue;
        }
        let ch = s[pos..].chars().next().unwrap();
        out.push(ch);
        pos += ch.len_utf8();
    }
    out
}

fn contains_aligned(haystack: &[u8], needle: &[u8], unit: usize) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let step = unit.max(1);
    let mut i = 0;
    while i + needle.len() <= haystack.len() {
        if &haystack[i..i + needle.len()] == needle {
            return true;
        }
        i += step;
    }
    false
}

/// Suggested DTE/MTE dictionary entry ranked by net bytes saved across the corpus.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DteCandidate {
    pub text: String,
    pub count: usize,
    pub bytes_saved: usize,
}

/// Mine top `max_entries` frequent 2..=`max_len` character n-grams outside tags for DTE/MTE compression.
pub fn suggest_dte_entries<'a>(
    texts: impl IntoIterator<Item = &'a str>,
    unit_bytes: usize,
    max_entries: usize,
    min_len: usize,
    max_len: usize,
) -> Vec<DteCandidate> {
    if max_entries == 0 {
        return vec![];
    }
    let unit = unit_bytes.max(1);
    let lo = min_len.max(2);
    let hi = max_len.clamp(lo, 12);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for raw in texts {
        let visible = crate::lint::strip_tags(raw);
        let chars: Vec<char> = visible.chars().collect();
        for i in 0..chars.len() {
            if chars[i] == '\n' || chars[i] == '\r' {
                continue;
            }
            for len in lo..=hi.min(chars.len() - i) {
                let slice = &chars[i..i + len];
                if slice.iter().any(|&c| c == '\n' || c == '\r' || c.is_control()) {
                    break;
                }
                let gram: String = slice.iter().collect();
                *counts.entry(gram).or_insert(0) += 1;
            }
        }
    }
    let mut cands: Vec<DteCandidate> = counts
        .into_iter()
        .filter_map(|(text, count)| {
            if count < 4 {
                return None;
            }
            let len_chars = text.chars().count();
            let raw_cost = len_chars * unit;
            let saved_per = raw_cost.saturating_sub(unit);
            let saved = count.saturating_mul(saved_per).saturating_sub(raw_cost + unit);
            (saved > 0).then_some(DteCandidate {
                text,
                count,
                bytes_saved: saved,
            })
        })
        .collect();
    cands.sort_by(|a, b| b.bytes_saved.cmp(&a.bytes_saved).then_with(|| a.text.cmp(&b.text)));
    cands.truncate(max_entries);
    cands
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RemapEntry {
    pub ch: char,
    pub code_hex: String,
    pub replaced_token: Option<String>,
}

/// Assign missing Western characters into available hex slots (unused `.tbl` codes or an explicit range).
pub fn build_glyph_remap(
    missing: &[char],
    spare_slots: &[(Vec<u8>, Option<String>)],
) -> Result<(Vec<RemapEntry>, String)> {
    if missing.len() > spare_slots.len() {
        bail!(
            "need {} spare glyph slots for missing chars, only {} available",
            missing.len(),
            spare_slots.len()
        );
    }
    let mut entries = Vec::with_capacity(missing.len());
    let mut tbl = String::from("; Auto-generated by gametrans insert_font_plan\n");
    for (ch, (bytes, prev)) in missing.iter().zip(spare_slots.iter()) {
        let hex = format_hex(bytes);
        if let Some(old) = prev {
            tbl.push_str(&format!("; remapped from '{old}'\n"));
        }
        tbl.push_str(&format!("{hex}={ch}\n"));
        entries.push(RemapEntry {
            ch: *ch,
            code_hex: hex,
            replaced_token: prev.clone(),
        });
    }
    Ok((entries, tbl))
}

/// Generate sequential hex codes from `start_hex..=end_hex` (inclusive), matching `start_hex` byte width.
pub fn expand_hex_slot_range(
    start_hex: &str,
    end_hex: &str,
    big_endian: bool,
    limit: usize,
) -> Result<Vec<Vec<u8>>> {
    let sb = parse_hex(start_hex)?;
    let eb = parse_hex(end_hex)?;
    if sb.is_empty() || sb.len() != eb.len() || sb.len() > 4 {
        bail!("start_hex/end_hex must have equal length 1..=4 bytes");
    }
    let width = sb.len();
    let decode_u = |b: &[u8]| -> u32 {
        let mut v = 0u32;
        if big_endian {
            for &x in b {
                v = (v << 8) | x as u32;
            }
        } else {
            for (i, &x) in b.iter().enumerate() {
                v |= (x as u32) << (i * 8);
            }
        }
        v
    };
    let s = decode_u(&sb);
    let e = decode_u(&eb);
    if e < s {
        bail!("end_hex ({end_hex}) < start_hex ({start_hex})");
    }
    let count = ((e - s) as usize + 1).min(limit);
    let mut out = Vec::with_capacity(count);
    for off in 0..count {
        let v = s + off as u32;
        let mut bytes = vec![0u8; width];
        if big_endian {
            for i in 0..width {
                bytes[width - 1 - i] = ((v >> (i * 8)) & 0xFF) as u8;
            }
        } else {
            for (i, slot) in bytes.iter_mut().enumerate() {
                *slot = ((v >> (i * 8)) & 0xFF) as u8;
            }
        }
        out.push(bytes);
    }
    Ok(out)
}
