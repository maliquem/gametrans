use aho_corasick::AhoCorasick;
use gt_core::{
    CallbackEntry, GlossaryEntry, GoldSample, MergedKnowledge, RelationEdge, Scene, Step1Fidelity,
    VoiceProfile,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrevSceneTail {
    pub scene_id: String,
    pub summary: Option<String>,
    pub last_lines: Vec<String>,
    #[serde(default)]
    pub translated_last_lines: std::collections::BTreeMap<gt_core::TargetLang, Vec<String>>,
}

/// Minimal, surgical context compiled exclusively for one scene (saves 50%-80% input tokens).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurgicalContextPack {
    pub scene_id: String,
    pub series_name: Option<String>,
    pub arc_id: Option<String>,
    pub arc_tone: Option<String>,
    /// Stable prefix eligible for Explicit Context / Prompt Caching on API backends.
    pub cacheable_bible_core: String,
    pub matched_glossary: Vec<GlossaryEntry>,
    pub active_voices: Vec<VoiceProfile>,
    pub active_relations: Vec<RelationEdge>,
    pub matched_gold_samples: Vec<GoldSample>,
    pub active_callbacks: Vec<CallbackEntry>,
    pub prev_scene_tail: Option<PrevSceneTail>,
    #[serde(default)]
    pub approved_memory: Vec<crate::MemoryTurn>,
    #[serde(default)]
    pub variants: Vec<gt_core::TermVariant>,
    /// Empirical input token savings vs. sending full Bible + Glossary + Voices.
    pub full_knowledge_est_tokens: usize,
    pub surgical_est_tokens: usize,
    pub saved_pct: f64,
}

pub fn compile_surgical_context(
    scene: &Scene,
    knowledge: &MergedKnowledge,
    step1: Option<&Step1Fidelity>,
    prev_scene: Option<(&Scene, Option<&Step1Fidelity>)>,
) -> SurgicalContextPack {
    // Concatenate scene text + speaker IDs once for SIMD multi-pattern search.
    let mut haystack = String::with_capacity(scene.char_count() * 4);
    for line in &scene.lines {
        if let Some(sp) = &line.speaker_id {
            haystack.push_str(sp);
            haystack.push(' ');
        }
        haystack.push_str(&line.source);
        haystack.push('\n');
    }

    // 1. Glossary terms hit in this scene via Aho-Corasick.
    let matched_glossary = match_glossary(&haystack, &knowledge.glossary);

    // 2. Voices only for speakers present (or explicitly referenced) in this scene.
    let mut present_speakers: BTreeSet<String> = scene.unique_speakers().into_iter().collect();
    // A listener can be silent for the whole scene. Only accept exact IDs from Step 1.
    if let Some(analysis) = step1 {
        present_speakers.extend(
            analysis.cjk_notes.iter().filter_map(|n| n.addressee.clone()),
        );
    }
    let mut active_voices: Vec<VoiceProfile> = Vec::new();
    let mut active_speaker_ids: BTreeSet<String> = present_speakers.clone();

    for (sp_id, profile) in &knowledge.voices {
        let mentioned = present_speakers.contains(sp_id)
            || (!sp_id.is_empty() && scene.lines.iter().any(|line| {
                line.source.match_indices(sp_id.as_str()).any(|(i, _)| {
                    valid_term_boundary(&line.source, i, i + sp_id.len(), sp_id)
                })
            }));
        if mentioned {
            active_speaker_ids.insert(sp_id.clone());
            active_voices.push(profile.clone());
        }
    }

    // 3. Dynamic relations A -> B resolved for scene's arc_id (falling back to "default").
    let arc = scene.arc_id.as_deref().unwrap_or("default");
    let mut active_relations: Vec<RelationEdge> = Vec::new();
    let mut seen_pairs: BTreeSet<(String, String)> = BTreeSet::new();

    // First pass: exact arc match.
    for edge in &knowledge.relations {
        if edge.arc_id == arc
            && active_speaker_ids.contains(&edge.from_speaker)
            && active_speaker_ids.contains(&edge.to_speaker)
        {
            seen_pairs.insert((edge.from_speaker.clone(), edge.to_speaker.clone()));
            active_relations.push(edge.clone());
        }
    }
    // Second pass: default fallback when no arc-specific override exists.
    for edge in &knowledge.relations {
        if edge.arc_id == "default"
            && active_speaker_ids.contains(&edge.from_speaker)
            && active_speaker_ids.contains(&edge.to_speaker)
            && !seen_pairs.contains(&(edge.from_speaker.clone(), edge.to_speaker.clone()))
        {
            active_relations.push(edge.clone());
        }
    }

    // 4. Active callbacks / foreshadowing / cross-game echoes.
    let active_callbacks = match_callbacks(&haystack, &knowledge.callbacks);

    // 5. Up to 2 approved Gold Samples ("Cenas-Farol") matching the scene_id or tone/category.
    let tone_hint = step1
        .map(|s| s.tone_profile.trim().to_lowercase())
        .unwrap_or_else(|| scene.category.as_str().to_ascii_lowercase());
    let matched_gold_samples = pick_gold_samples(&knowledge.gold_samples, &scene.id, &tone_hint, 2);

    // 6. Contiguous micro-context from the previous scene (~60 tokens).
    let prev_scene_tail = prev_scene.map(|(psc, p_s1)| PrevSceneTail {
        scene_id: psc.id.clone(),
        summary: p_s1.map(|s| s.summary.clone()),
        last_lines: psc
            .lines
            .iter()
            .rev()
            .take(3)
            .rev()
            .map(|l| match &l.speaker_id {
                Some(sp) => format!("[{sp}] {}", l.source),
                None => l.source.clone(),
            })
            .collect(),
        translated_last_lines: std::collections::BTreeMap::new(),
    });

    // 7. Compact cacheable Bible core.
    let b = &knowledge.bible;
    let arc_tone = b.arc_tones.get(arc).or_else(|| b.arc_tones.get("default")).cloned();
    let cacheable_bible_core = format_bible_core(knowledge.series_name.as_deref(), b);

    // Token reduction telemetry.
    let full_est = estimate_json_tokens(knowledge);
    let surgical_est = estimate_str_tokens(&cacheable_bible_core)
        + estimate_json_tokens(&matched_glossary)
        + estimate_json_tokens(&active_voices)
        + estimate_json_tokens(&active_relations)
        + estimate_json_tokens(&matched_gold_samples)
        + estimate_json_tokens(&active_callbacks)
        + estimate_json_tokens(&prev_scene_tail);
    let saved_pct = if full_est > 0 && surgical_est < full_est {
        ((full_est - surgical_est) as f64 / full_est as f64) * 100.0
    } else {
        0.0
    };

    SurgicalContextPack {
        scene_id: scene.id.clone(),
        series_name: knowledge.series_name.clone(),
        arc_id: scene.arc_id.clone(),
        arc_tone,
        cacheable_bible_core,
        approved_memory: Vec::new(),
        variants: knowledge.editorial.variants.iter().filter(|v| {
            matched_glossary.iter().any(|g| g.source == v.source)
                && v.arc_id.as_deref().is_none_or(|a| a == arc)
                && v.scene_id.as_ref().is_none_or(|id| id == &scene.id)
        }).cloned().collect(),
        matched_glossary,
        active_voices,
        active_relations,
        matched_gold_samples,
        active_callbacks,
        prev_scene_tail,
        full_knowledge_est_tokens: full_est,
        surgical_est_tokens: surgical_est,
        saved_pct: (saved_pct * 10.0).round() / 10.0,
    }
}

fn is_katakana_word_char(c: char) -> bool {
    ('\u{30A1}'..='\u{30FA}').contains(&c)
        || c == '\u{30FC}'
        || ('\u{FF66}'..='\u{FF9F}').contains(&c)
}

fn valid_term_boundary(text: &str, start: usize, end: usize, pat: &str) -> bool {
    let Some(first) = pat.chars().next() else {
        return false;
    };
    let Some(last) = pat.chars().next_back() else {
        return false;
    };
    let prev = text[..start].chars().next_back();
    let next = text[end..].chars().next();
    if is_katakana_word_char(first) && prev.is_some_and(is_katakana_word_char) {
        return false;
    }
    if is_katakana_word_char(last) && next.is_some_and(is_katakana_word_char) {
        return false;
    }
    if first.is_ascii_alphanumeric() && prev.is_some_and(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    if last.is_ascii_alphanumeric() && next.is_some_and(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    true
}

pub fn match_glossary(text: &str, glossary: &[GlossaryEntry]) -> Vec<GlossaryEntry> {
    if glossary.is_empty() || text.is_empty() {
        return vec![];
    }
    let mut patterns: Vec<String> = Vec::new();
    let mut owner: Vec<usize> = Vec::new();
    for (idx, g) in glossary.iter().enumerate() {
        if !g.source.is_empty() {
            patterns.push(g.source.clone());
            owner.push(idx);
        }
        for alias in &g.aliases {
            if !alias.is_empty() {
                patterns.push(alias.clone());
                owner.push(idx);
            }
        }
    }
    if patterns.is_empty() {
        return vec![];
    }
    // LeftmostLongest + katakana/ASCII boundary guard prevents Falchion (ファルシオン) matching Lucian (ルシオ) or Long Flail (ロング・フレイル) matching Freya (フレイ).
    let Ok(ac) = AhoCorasick::builder()
        .match_kind(aho_corasick::MatchKind::LeftmostLongest)
        .build(&patterns)
    else {
        return vec![];
    };
    let mut hit_indices = BTreeSet::new();
    for m in ac.find_iter(text) {
        let pat = &patterns[m.pattern().as_usize()];
        if valid_term_boundary(text, m.start(), m.end(), pat) {
            hit_indices.insert(owner[m.pattern().as_usize()]);
        }
    }
    hit_indices.into_iter().map(|i| glossary[i].clone()).collect()
}

pub(crate) fn match_callbacks(text: &str, callbacks: &[CallbackEntry]) -> Vec<CallbackEntry> {
    if callbacks.is_empty() || text.is_empty() {
        return vec![];
    }
    let mut patterns = Vec::new();
    let mut owner = Vec::new();
    for (idx, cb) in callbacks.iter().enumerate() {
        for p in &cb.trigger_phrases {
            if !p.is_empty() {
                patterns.push(p.clone());
                owner.push(idx);
            }
        }
    }
    if patterns.is_empty() {
        return vec![];
    }
    let Ok(ac) = AhoCorasick::builder()
        .match_kind(aho_corasick::MatchKind::LeftmostLongest)
        .build(&patterns)
    else {
        return vec![];
    };
    let mut hit_indices = BTreeSet::new();
    for m in ac.find_iter(text) {
        hit_indices.insert(owner[m.pattern().as_usize()]);
    }
    hit_indices.into_iter().map(|i| callbacks[i].clone()).collect()
}

fn pick_gold_samples(
    samples: &[GoldSample],
    scene_id: &str,
    tone_hint: &str,
    limit: usize,
) -> Vec<GoldSample> {
    let mut scored: Vec<(i32, &GoldSample)> = samples
        .iter()
        .filter(|s| s.approved_by_user)
        .map(|s| {
            let tag = s.mood_tag.trim().to_lowercase();
            let mut score = 0;
            if s.scene_id.as_deref() == Some(scene_id) {
                score += 100;
            }
            if !tag.is_empty() && !tone_hint.is_empty() && tone_hint == tag {
                score += 10;
            }
            for word in tag.split(['_', '-', ' ', ',']) {
                if word.chars().count() >= 3
                    && tone_hint.split(|c: char| !c.is_alphanumeric()).any(|w| w == word)
                {
                    score += 4;
                }
            }
            (score, s)
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0));
    scored
        .into_iter()
        .filter(|(score, _)| *score > 0)
        .take(limit)
        .map(|(_, s)| s.clone())
        .collect()
}

fn format_bible_core(series_name: Option<&str>, b: &gt_core::BibleData) -> String {
    let mut s = String::new();
    if let Some(sn) = series_name {
        s.push_str(&format!("Series: {sn}\n"));
    }
    if !b.tone_overview.is_empty() {
        s.push_str(&format!("Tone: {}\n", b.tone_overview));
    }
    if !b.era_setting.is_empty() {
        s.push_str(&format!("Era/Setting: {}\n", b.era_setting));
    }
    if !b.core_themes.is_empty() {
        s.push_str(&format!("Themes: {}\n", b.core_themes.join(", ")));
    }
    if !b.style_anchors.is_empty() {
        s.push_str(&format!("Style Anchors: {}\n", b.style_anchors.join("; ")));
    }
    if !b.leitmotifs.is_empty() {
        s.push_str(&format!("Leitmotifs: {}\n", b.leitmotifs.join("; ")));
    }
    if !b.prose_guidelines.is_empty() {
        s.push_str(&format!("Prose Rules: {}\n", b.prose_guidelines));
    }
    if !b.en_contractions_policy.is_empty() {
        s.push_str(&format!("EN Contractions: {}\n", b.en_contractions_policy));
    }
    if !b.pt_register_policy.is_empty() {
        s.push_str(&format!("PT-BR Register: {}\n", b.pt_register_policy));
    }
    if !b.cjk_honorifics_policy.is_empty() {
        s.push_str(&format!("CJK Honorifics: {}\n", b.cjk_honorifics_policy));
    }
    if !b.technical_rules.is_empty() {
        s.push_str(&format!("Technical Rules: {}\n", b.technical_rules));
    }
    s
}

fn estimate_str_tokens(s: &str) -> usize {
    (s.chars().count() as f64 / 3.6).ceil() as usize
}

fn estimate_json_tokens<T: Serialize>(v: &T) -> usize {
    serde_json::to_string(v)
        .map(|s| estimate_str_tokens(&s))
        .unwrap_or(0)
}
