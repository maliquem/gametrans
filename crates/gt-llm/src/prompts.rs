use gt_context::SurgicalContextPack;
use gt_core::{
    LintReport, Scene, SourceLang, Step1Fidelity, Step2Localization, Step3Audit, TargetLang,
};

#[derive(Clone, Debug)]
pub struct BuiltPrompt {
    /// Stable prefix (role rules + Bible core) optimized for Explicit Context / Prompt Caching.
    pub system_cacheable: String,
    /// Per-scene surgical payload.
    pub user_prompt: String,
}

fn cjk_playbook(lang: SourceLang) -> &'static str {
    match lang {
        SourceLang::Ja => {
            "JAPANESE (JA) SPECIALIZATION:\n\
            - Resolve zero-anaphora (omitted subjects, objects, addressees) explicitly per line.\n\
            - Decode keigo tiers (sonkeigo/kenjougo/teineigo/tameguchi/cold ironic keigo) into emotional distance & syntax — never mechanical sir/ma'am.\n\
            - Track first/second-person pronouns (ore/boku/watashi/atashi/washi/sessha/omae/kisama) and yakuwarigo/dialects (Kansai-ben, archaic).\n\
            - Unpack giongo/gitaigo onomatopoeia, dry nominal fragments, ellipses, aizuchi, furigana/ateji double meanings, and dajare puns."
        }
        SourceLang::Zh => {
            "CHINESE (ZH) SPECIALIZATION:\n\
            - Decode chengyu (4-char idioms) with literal meaning + idiomatic weight + register (erudite vs. colloquial).\n\
            - Resolve implicit tense, aspect (le/guo/zhe), and paratactic logical links between juxtaposed clauses.\n\
            - Preserve familial/martial/court hierarchy (shixiong/shijie/gongzi/daren) according to the Bible.\n\
            - Unpack poetic parallelism, speaking names, martial techniques, and cultivation/lore terms."
        }
        SourceLang::Ko => {
            "KOREAN (KO) SPECIALIZATION:\n\
            - Track exact speech levels (jondaetmal vs. banmal, hasipsio-che/haeyo-che/hae-che/haera-che).\n\
            - EXPLICITLY flag every mid-scene register_shift (e.g. dropping from jondaetmal to banmal in anger, intimacy, or betrayal).\n\
            - Adapt kinship/social hierarchy (oppa/hyung/noona/unnie/sunbae/nim) naturally per Bible without awkward loanword grafting.\n\
            - Capture topic/emphasis particles (-eun/-neun vs. -i/-ga), ideophones, and emotional subtext (han/jeong/nunchi)."
        }
    }
}

fn format_scene_lines(scene: &Scene) -> String {
    let mut s = String::new();
    for l in &scene.lines {
        let sp = l.speaker_id.as_deref().unwrap_or("NARRATOR");
        let limits = match (l.max_px, l.max_lines) {
            (Some(px), Some(ml)) => format!(" [box={} max_px={px} max_lines={ml}]", l.box_index),
            (Some(px), None) => format!(" [box={} max_px={px}]", l.box_index),
            _ => format!(" [box={}]", l.box_index),
        };
        s.push_str(&format!("{} ({sp}){limits}: {}\n", l.line_id, l.source));
    }
    s
}

/// Step 1 — Fidelity, CJK Structural Analysis, Emotional Beats & Invariants (runs once for EN + PT-BR).
pub fn build_step1_prompt(
    scene: &Scene,
    ctx: &SurgicalContextPack,
    source_lang: SourceLang,
) -> BuiltPrompt {
    let system_cacheable = format!(
        "You are a Master CJK Game Script Analyst (Step 1 — Fidelity & Intention).\n\
        Your output is shared across BOTH English and Brazilian Portuguese localization passes.\n\
        Do NOT translate into final literary prose yet; dissect exact meaning, subtext, emotional temperature, beat shifts, and inviolable invariants.\n\n\
        {}\n\n\
        GAME BIBLE CORE:\n{}\n\
        Return ONLY valid JSON matching:\n\
        {{\"summary\":\"...\",\"tone_profile\":\"e.g. dry_comedy -> sudden_dread\",\"beats\":[{{\"start_line_id\":\"L1\",\"end_line_id\":\"L3\",\"mood\":\"...\",\"pacing_hint\":\"...\"}}],\"invariants\":[\"...\"],\"cjk_notes\":[{{\"line_id\":\"L1\",\"resolved_subject\":\"...\",\"addressee\":\"...\",\"register_level\":\"...\",\"register_shift\":null,\"idiom_or_pun\":null,\"subtext\":\"...\"}}]}}",
        cjk_playbook(source_lang),
        ctx.cacheable_bible_core
    );

    let mut user = format!(
        "SCENE: {} (category={}, key_scene={}, arc={})\n",
        scene.id,
        scene.category.as_str(),
        scene.is_key_scene,
        ctx.arc_id.as_deref().unwrap_or("default")
    );
    if let Some(at) = &ctx.arc_tone {
        user.push_str(&format!("ARC TONE: {at}\n"));
    }
    if let Some(prev) = &ctx.prev_scene_tail {
        user.push_str(&format!(
            "PREVIOUS SCENE TAIL ({}): summary={:?} lines={:?}\n",
            prev.scene_id, prev.summary, prev.last_lines
        ));
    }
    if !ctx.matched_glossary.is_empty() {
        user.push_str("MATCHED GLOSSARY:\n");
        for g in &ctx.matched_glossary {
            user.push_str(&format!("- {} => EN:'{}' | PT-BR:'{}' ({})\n", g.source, g.en, g.pt_br, g.notes));
        }
    }
    if !ctx.active_voices.is_empty() {
        user.push_str("ACTIVE CHARACTER VOICES:\n");
        for v in &ctx.active_voices {
            user.push_str(&format!(
                "- {} (EN:'{}'/PT:'{}'): pronouns={}, formality={}, cadence={}, notes={}\n",
                v.speaker_id, v.display_name_en, v.display_name_pt, v.pronouns_cjk, v.formality, v.cadence, v.notes
            ));
        }
    }
    if !ctx.active_relations.is_empty() {
        user.push_str("SPEAKER RELATIONS (CURRENT ARC):\n");
        for r in &ctx.active_relations {
            user.push_str(&format!(
                "- {} -> {} [{}]: tone={}, EN:'{}', PT:'{}' ({})\n",
                r.from_speaker, r.to_speaker, r.arc_id, r.tone, r.address_en, r.address_pt, r.notes
            ));
        }
    }
    if !ctx.active_callbacks.is_empty() {
        user.push_str("ACTIVE CALLBACKS / FORESHADOWING:\n");
        for cb in &ctx.active_callbacks {
            user.push_str(&format!(
                "- [{:?}] origin={} EN:'{}' | PT-BR:'{}' ({})\n",
                cb.kind, cb.origin_scene_id, cb.canonical_en, cb.canonical_pt_br, cb.notes
            ));
        }
    }
    user.push_str("\nSOURCE LINES:\n");
    user.push_str(&format_scene_lines(scene));

    BuiltPrompt {
        system_cacheable,
        user_prompt: user,
    }
}

/// Step 2 — High-Craft Literary Localizer (EN primary or PT-BR, direct from CJK + Step 1).
pub fn build_step2_prompt(
    scene: &Scene,
    ctx: &SurgicalContextPack,
    step1: &Step1Fidelity,
    lang: TargetLang,
    delta_lint: Option<&LintReport>,
) -> BuiltPrompt {
    let lang_directive = match lang {
        TargetLang::En => {
            "TARGET LANGUAGE: ENGLISH (PRIMARY).\n\
            Write publication-grade, natural, actable English dialogue and prose (think Vagrant Story / Tactics Ogre / 8-4 / XSEED).\n\
            Elevate dry or telegraphic CJK phrasing into vivid, rhythmically sharp English that sounds natively written, NEVER translated.\n\
            Vary sentence length and cadence across comedy, tension, intimacy, and tragedy — zero flat AI monotony, zero AI clichés."
        }
        TargetLang::PtBr => {
            "TARGET LANGUAGE: PORTUGUESE (PT-BR — DIRECT FROM ORIGINAL CJK, NOT A CALQUE OF ENGLISH).\n\
            Write natural, rich, expressive Brazilian Portuguese prose and dialogue with living rhythm and voice contrast.\n\
            Leverage Portuguese register tools (tu/você/senhor, verbal nuance, rhythm) to mirror CJK register shifts.\n\
            Zero 'tradutês', zero AI clichés, zero flat monotony across comedy vs. drama."
        }
    };

    let system_cacheable = format!(
        "You are an Elite Literary Game Localizer (Step 2 — Localization).\n\
        {lang_directive}\n\n\
        ELEVATION CONTRACT:\n\
        1. INVIOLABLE: Never violate Step 1 invariants, facts, foreshadowing, irony direction, or who knows what.\n\
        2. ELEVATE: Rewrite dry/repetitive CJK lines with natural spoken cadence (table-read quality), strong verbs, distinct character voices, and crisp comedic/dramatic timing.\n\
        3. PACING: Respect text-box boundaries (`box=N`) — never spoil a punchline or reveal in an earlier box.\n\
        4. ANTI-MONOTONY: Match every beat shift from Step 1 (`beats`); let comedy snap and tragedy breathe without generic melodrama.\n\
        5. TECHNICAL: Preserve 100% of tags/placeholders verbatim and honor every locked Glossary/Series term.\n\n\
        GAME BIBLE CORE:\n{}\n\
        Return ONLY valid JSON: {{\"lines\":{{\"L001\":\"...\"}},\"translator_notes\":\"...\"}}",
        ctx.cacheable_bible_core
    );

    let mut user = format!(
        "SCENE: {} -> TARGET: {}\nSTEP 1 SUMMARY: {}\nTONE PROFILE: {}\n",
        scene.id,
        lang.as_str(),
        step1.summary,
        step1.tone_profile
    );
    if !step1.beats.is_empty() {
        user.push_str("EMOTIONAL BEATS:\n");
        for b in &step1.beats {
            user.push_str(&format!(
                "- {}..{}: mood={} | pacing={}\n",
                b.start_line_id, b.end_line_id, b.mood, b.pacing_hint
            ));
        }
    }
    if !step1.invariants.is_empty() {
        user.push_str("INVIOLABLE INVARIANTS:\n");
        for inv in &step1.invariants {
            user.push_str(&format!("- {inv}\n"));
        }
    }
    if !step1.cjk_notes.is_empty() {
        user.push_str("CJK STRUCTURAL NOTES:\n");
        for n in &step1.cjk_notes {
            user.push_str(&format!(
                "- {}: subj={:?} to={:?} reg={:?} shift={:?} idiom={:?} subtext={:?}\n",
                n.line_id, n.resolved_subject, n.addressee, n.register_level, n.register_shift, n.idiom_or_pun, n.subtext
            ));
        }
    }
    if !ctx.matched_gold_samples.is_empty() {
        user.push_str("APPROVED GOLD SAMPLES (THIS GAME'S UNIQUE LITERARY DNA):\n");
        for gs in &ctx.matched_gold_samples {
            let gold = match lang {
                TargetLang::En => &gs.en_gold,
                TargetLang::PtBr => &gs.pt_br_gold,
            };
            user.push_str(&format!(
                "- [mood={}] SRC: {} => GOLD({}): {} (why: {})\n",
                gs.mood_tag,
                gs.source_excerpt,
                lang.as_str(),
                gold,
                gs.why_it_works
            ));
        }
    }
    if !ctx.matched_glossary.is_empty() {
        user.push_str("MANDATORY GLOSSARY TERMS:\n");
        for g in &ctx.matched_glossary {
            let t = match lang {
                TargetLang::En => &g.en,
                TargetLang::PtBr => &g.pt_br,
            };
            user.push_str(&format!(
                "- {} => '{}' (locked={}, scope={:?}, notes={})\n",
                g.source, t, g.locked_by_user, g.scope, g.notes
            ));
        }
    }
    if !ctx.active_voices.is_empty() {
        user.push_str("CHARACTER VOICES (MAKE EACH INSTANTLY RECOGNIZABLE):\n");
        for v in &ctx.active_voices {
            let sigs = match lang {
                TargetLang::En => &v.signature_lines_en,
                TargetLang::PtBr => &v.signature_lines_pt,
            };
            user.push_str(&format!(
                "- {} ('{}'/'{}'): formality={}, vocab={}, cadence={}, tics={:?}, en_contractions={:?}, signatures={:?}\n",
                v.speaker_id,
                v.display_name_en,
                v.display_name_pt,
                v.formality,
                v.vocabulary,
                v.cadence,
                v.verbal_tics,
                v.uses_en_contractions,
                sigs
            ));
        }
    }
    if !ctx.active_relations.is_empty() {
        user.push_str("RELATIONS (CURRENT ARC):\n");
        for r in &ctx.active_relations {
            let addr = match lang {
                TargetLang::En => &r.address_en,
                TargetLang::PtBr => &r.address_pt,
            };
            user.push_str(&format!(
                "- {} -> {}: tone={}, address='{}' ({})\n",
                r.from_speaker, r.to_speaker, r.tone, addr, r.notes
            ));
        }
    }
    if !ctx.active_callbacks.is_empty() {
        user.push_str("LOCKED CALLBACKS / ECHOES:\n");
        for cb in &ctx.active_callbacks {
            let canon = match lang {
                TargetLang::En => &cb.canonical_en,
                TargetLang::PtBr => &cb.canonical_pt_br,
            };
            user.push_str(&format!(
                "- [{:?}] echo canonical='{}' ({})\n",
                cb.kind, canon, cb.notes
            ));
        }
    }

    if let Some(lint) = delta_lint {
        user.push_str("\nDELTA REPAIR MODE — FIX ONLY THESE FAILING LINES (KEEP ALL OTHER LINES UNCHANGED):\n");
        for err in &lint.hard_errors {
            user.push_str(&format!(
                "- [{}] {}: {} (hint: {:?})\n",
                err.line_id, err.code, err.message, err.suggestion
            ));
        }
        for warn in &lint.style_warnings {
            user.push_str(&format!(
                "- [WARN {}] {}: {}\n",
                warn.line_id, warn.code, warn.message
            ));
        }
        user.push_str("\nSOURCE LINES TO REPAIR:\n");
        for l in &scene.lines {
            if lint.failing_line_ids.contains(&l.line_id) {
                user.push_str(&format!("{} ({:?}): {}\n", l.line_id, l.speaker_id, l.source));
            }
        }
    } else {
        user.push_str("\nSOURCE LINES:\n");
        user.push_str(&format_scene_lines(scene));
    }

    BuiltPrompt {
        system_cacheable,
        user_prompt: user,
    }
}

/// Step 3 — Technical & Fidelity Auditor (runs AFTER 0-token Rust Lint passes).
pub fn build_step3_prompt(
    scene: &Scene,
    ctx: &SurgicalContextPack,
    step1: &Step1Fidelity,
    step2: &Step2Localization,
    lang: TargetLang,
) -> BuiltPrompt {
    let system_cacheable = format!(
        "You are a Strict Localization Auditor (Step 3 — Fidelity, Voice & Consistency).\n\
        Deterministic tags/VWF/glossary checks already passed in Rust. Focus strictly on:\n\
        1. Semantic fidelity against Step 1 invariants & CJK register shifts.\n\
        2. Character voice distinction and beat-by-beat emotional accuracy (zero monotony).\n\
        3. Publication-grade naturalness in {} (zero tradutês, zero generic AI voice).\n\
        Set `has_real_conflict: true` ONLY if there is an irreconcilable semantic vs. literary conflict requiring Step 4 blind 3-vote tie-breaking.\n\n\
        GAME BIBLE CORE:\n{}\n\
        Return ONLY valid JSON: {{\"approved\":true,\"has_real_conflict\":false,\"issues\":[{{\"line_id\":\"L1\",\"kind\":\"fidelity|voice|tone|style\",\"detail\":\"...\",\"blocks_approval\":false}}],\"summary\":\"...\"}}",
        lang.display_name(),
        ctx.cacheable_bible_core
    );

    let mut user = format!(
        "SCENE: {} ({})\nTONE: {}\nINVARIANTS: {:?}\n\nSIDE-BY-SIDE:\n",
        scene.id,
        lang.as_str(),
        step1.tone_profile,
        step1.invariants
    );
    for l in &scene.lines {
        let tr = step2
            .lines
            .get(&l.line_id)
            .map(|s| s.as_str())
            .unwrap_or("<MISSING>");
        user.push_str(&format!(
            "{} ({}):\n  SRC: {}\n  DST: {}\n",
            l.line_id,
            l.speaker_id.as_deref().unwrap_or("NARRATOR"),
            l.source,
            tr
        ));
    }

    BuiltPrompt {
        system_cacheable,
        user_prompt: user,
    }
}

/// Step 4 — Blind Independent Tie-Break Vote (2x writer + 1x master, zero herd debate).
pub fn build_step4_vote_prompt(
    scene: &Scene,
    ctx: &SurgicalContextPack,
    step1: &Step1Fidelity,
    step2: &Step2Localization,
    step3: &Step3Audit,
    lang: TargetLang,
) -> BuiltPrompt {
    let system_cacheable = format!(
        "You are an Independent Blind Tie-Breaker (Step 4 — 1 of 3 independent votes).\n\
        A real conflict was flagged between Step 1 Fidelity and Step 2 Localization in {}.\n\
        Without seeing other voters, decide the definitive highest-craft lines that satisfy BOTH Step 1 invariants AND natural literary prose.\n\n\
        GAME BIBLE CORE:\n{}\n\
        Return ONLY valid JSON: {{\"chosen_lines\":{{\"L001\":\"...\"}},\"rationale\":\"...\"}}",
        lang.display_name(),
        ctx.cacheable_bible_core
    );

    let mut user = format!(
        "SCENE: {} ({})\nINVARIANTS: {:?}\nCONFLICT ISSUES: {:?}\n\nCONFLICTING LINES:\n",
        scene.id,
        lang.as_str(),
        step1.invariants,
        step3.issues
    );
    let conflict_ids: Vec<&str> = step3.issues.iter().map(|i| i.line_id.as_str()).collect();
    for l in &scene.lines {
        if conflict_ids.is_empty() || conflict_ids.contains(&l.line_id.as_str()) {
            let tr = step2.lines.get(&l.line_id).map(|s| s.as_str()).unwrap_or("");
            user.push_str(&format!(
                "{} ({:?}):\n  SRC: {}\n  CURRENT: {}\n",
                l.line_id, l.speaker_id, l.source, tr
            ));
        }
    }

    BuiltPrompt {
        system_cacheable,
        user_prompt: user,
    }
}
