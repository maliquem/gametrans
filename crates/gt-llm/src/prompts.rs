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

impl BuiltPrompt {
    pub fn with_style_warnings(mut self, lint: &LintReport) -> Self {
        if !lint.style_warnings.is_empty() {
            self.user_prompt.push_str(
                "\nSTYLE FLAGS: Check in context. A deliberate character tic or inflection may be justified.\n",
            );
            for issue in &lint.style_warnings {
                self.user_prompt.push_str(&format!(
                    "- [{}] {}: {}\n",
                    issue.line_id, issue.code, issue.message
                ));
            }
        }
        self
    }

    /// On key scenes when the sibling target language already has a draft, expose it strictly for
    /// factual/reveal parity auditing (never syntactic imitation).
    pub fn with_sibling_parity_reference(
        mut self,
        scene: &Scene,
        sibling_lang: TargetLang,
        sibling_draft: &Step2Localization,
    ) -> Self {
        self.user_prompt.push_str(&format!(
            "\nPARALLEL SIBLING DRAFT ({}) — CHECK FACTUAL, SUBJECT/ADDRESSEE & REVEAL PARITY ONLY (NEVER COPY SYNTAX):\n",
            sibling_lang.as_str()
        ));
        for l in &scene.lines {
            if let Some(txt) = sibling_draft.lines.get(&l.line_id) {
                self.user_prompt
                    .push_str(&format!("- {}: {txt}\n", l.line_id));
            }
        }
        self
    }
}

fn cjk_playbook(lang: SourceLang) -> &'static str {
    match lang {
        SourceLang::Ja => {
            "JAPANESE (JA) SPECIALIZATION:\n\
            - Check omitted subjects, objects and addressees against the surrounding turns.\n\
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

fn source_line(line: &gt_core::SceneLine) -> String {
    let speaker = line.speaker_id.as_deref().unwrap_or("UNSPECIFIED");
    let mut info = format!("{} ({speaker}) [box={}", line.line_id, line.box_index);
    if let Some(px) = line.max_px {
        info.push_str(&format!(" max_px={px}"));
    }
    if let Some(n) = line.max_lines {
        info.push_str(&format!(" max_lines={n}"));
    }
    if let Some(notes) = &line.notes {
        info.push_str(&format!(" notes={notes:?}"));
    }
    format!("{info}]: {}\n", line.source)
}

fn format_scene_lines(scene: &Scene) -> String {
    scene.lines.iter().map(source_line).collect()
}

pub fn analysis_direction(lang: SourceLang) -> String {
    format!(
        "{}\nRecord changes in address, intent, register or subtext by line_id in cjk_notes. \
        Use the exact speaker_id for addressee when known. Leave uncertain subjects or listeners null \
        and describe the ambiguity in subtext. Preserve deliberate omissions and reveal timing in invariants.",
        cjk_playbook(lang)
    )
}

/// Step 1 — Fidelity, CJK Structural Analysis, Emotional Beats & Invariants (runs once for EN + PT-BR).
pub fn build_step1_prompt(
    scene: &Scene,
    ctx: &SurgicalContextPack,
    source_lang: SourceLang,
) -> BuiltPrompt {
    let system_cacheable = format!(
        "GAME BIBLE CORE:\n{}\n\n\
        ROLE — Master CJK Game Script Analyst (Step 1 — Fidelity & Intention):\n\
        Your output is shared across BOTH English and Brazilian Portuguese localization passes.\n\
        Do NOT translate into final literary prose yet; dissect exact meaning, subtext, emotional temperature, beat shifts, and inviolable invariants.\n\n\
        {}\n\n\
        Return ONLY valid JSON matching:\n\
        {{\"summary\":\"...\",\"tone_profile\":\"e.g. dry_comedy -> sudden_dread\",\"beats\":[{{\"start_line_id\":\"L1\",\"end_line_id\":\"L3\",\"mood\":\"...\",\"pacing_hint\":\"...\"}}],\"invariants\":[\"...\"],\"cjk_notes\":[{{\"line_id\":\"L1\",\"resolved_subject\":\"...\",\"addressee\":\"...\",\"register_level\":\"...\",\"register_shift\":null,\"idiom_or_pun\":null,\"subtext\":\"...\"}}]}}",
        ctx.cacheable_bible_core,
        analysis_direction(source_lang),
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
            user.push_str(&format!(
                "- {} => EN:'{}' | PT-BR:'{}' ({})\n",
                g.source, g.en, g.pt_br, g.notes
            ));
        }
    }
    if !ctx.active_voices.is_empty() {
        user.push_str("ACTIVE CHARACTER VOICES:\n");
        for v in &ctx.active_voices {
            user.push_str(&format!(
                "- {} (EN:'{}'/PT:'{}'): pronouns={}, formality={}, cadence={}, notes={}\n",
                v.speaker_id,
                v.display_name_en,
                v.display_name_pt,
                v.pronouns_cjk,
                v.formality,
                v.cadence,
                v.notes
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
    let direction = editorial_direction(lang);
    let system_cacheable = format!(
        "GAME BIBLE CORE:\n{}\n\n\
        ROLE — Game Script Localizer (Step 2):\n\
        Write in {} directly from the CJK original.\n\
        {direction}\n\
        Return every requested line_id exactly once. Preserve tags and placeholders verbatim.\n\
        Note any unresolved ambiguity or justified glossary variation in translator_notes.\n\
        Return ONLY valid JSON: {{\"lines\":{{\"L001\":\"...\"}},\"translator_notes\":\"...\"}}",
        ctx.cacheable_bible_core,
        lang.display_name(),
    );

    let mut user = editorial_context(scene, ctx, step1, lang);
    if let Some(lint) = delta_lint {
        user.push_str("\nDELTA REPAIR MODE — FIX ONLY THESE FAILING LINES (KEEP ALL OTHER LINES UNCHANGED):\n");
        for err in &lint.hard_errors {
            user.push_str(&format!(
                "- [{}] {}: {} (hint: {:?})\n",
                err.line_id, err.code, err.message, err.suggestion
            ));
        }
        user.push_str("\nSOURCE LINES TO REPAIR:\n");
        for l in &scene.lines {
            if lint.failing_line_ids.contains(&l.line_id) {
                user.push_str(&source_line(l));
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

pub fn build_revision_prompt(
    scene: &Scene,
    ctx: &SurgicalContextPack,
    step1: &Step1Fidelity,
    draft: &Step2Localization,
    audit: &Step3Audit,
) -> BuiltPrompt {
    let mut prompt = build_step2_prompt(scene, ctx, step1, draft.target_lang, None);
    prompt.user_prompt.push_str(&format!(
        "\nPREVIOUS DRAFT: {:?}\nTRANSLATOR NOTES: {:?}\nEDITOR: {}\nISSUES: {:?}\n\
        Revise the rejected draft. Resolve blocking issues in context, preserve unaffected lines \
        verbatim and return the complete line map.\n",
        draft.lines, draft.translator_notes, audit.summary, audit.issues
    ));
    prompt
}

/// Shared by MCP agents, writers, auditors and tie-breakers.
pub fn editorial_direction(lang: TargetLang) -> String {
    let local = match lang {
        TargetLang::En => {
            "Use idiomatic spoken English. Let contractions, syntax and forms of address carry distance or intimacy. Avoid invented accents."
        }
        TargetLang::PtBr => {
            "Write directly in Brazilian Portuguese. Choose forms of address (tu, você, o senhor, a senhora), pronouns and contractions by relationship and setting. Avoid English syntax and indiscriminate slang."
        }
    };
    format!(
        "{local}\n\
        Read the exchange aloud in order. Give each speaker a distinct rhythm and vocabulary. \
        Use signature lines as examples, never as a quota for catchphrases.\n\
        Keep deliberate dryness, repetition, hesitation, silence and changes in register. \
        Preserve ambiguity, irony and who knows what. Never add explanations or move a reveal across boxes.\n\
        Follow the Bible, arc relationships and locked or series terms. Weigh other terms in context. \
        Keep UI labels concise and functional."
    )
}

fn editorial_context(
    scene: &Scene,
    ctx: &SurgicalContextPack,
    step1: &Step1Fidelity,
    lang: TargetLang,
) -> String {
    let mut user = format!(
        "SCENE: {} -> TARGET: {}\nSTEP 1 SUMMARY: {}\nTONE PROFILE: {}\n",
        scene.id,
        lang.as_str(),
        step1.summary,
        step1.tone_profile
    );
    user.push_str(&format!(
        "SOURCE: {} | CATEGORY: {} | ARC: {} | ARC TONE: {}\n",
        step1.source_lang.as_str(),
        scene.category.as_str(),
        ctx.arc_id.as_deref().unwrap_or("default"),
        ctx.arc_tone.as_deref().unwrap_or("")
    ));
    if let Some(prev) = &ctx.prev_scene_tail {
        user.push_str(&format!(
            "PRECEDING SCENE (check continuity before relying on it): {:?} {:?}\n",
            prev.summary, prev.last_lines
        ));
        if let Some(tr_prev) = prev.translated_last_lines.get(&lang)
            && !tr_prev.is_empty()
        {
            user.push_str(&format!(
                "PRECEDING SCENE TRANSLATED ({}): {:?}\n",
                lang.as_str(),
                tr_prev
            ));
        }
    }
    for turn in ctx.approved_memory.iter().filter(|turn| turn.lang == lang) {
        user.push_str(&format!("APPROVED EARLIER TURN [{}] {}: {} => {}\n",
            turn.scene_id, turn.speaker, turn.source, turn.text));
    }
    for variant in ctx.variants.iter().filter(|v| v.lang == lang) {
        user.push_str(&format!("APPROVED ALTERNATIVES for {}: {:?}\n", variant.source, variant.forms));
    }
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
                n.line_id,
                n.resolved_subject,
                n.addressee,
                n.register_level,
                n.register_shift,
                n.idiom_or_pun,
                n.subtext
            ));
        }
    }
    if !ctx.matched_gold_samples.is_empty() {
        user.push_str("APPROVED STYLE EXAMPLES:\n");
        for gs in &ctx.matched_gold_samples {
            let gold = match lang {
                TargetLang::En => &gs.en_gold,
                TargetLang::PtBr => &gs.pt_br_gold,
            };
            if gold.trim().is_empty() {
                continue;
            }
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
        user.push_str("GLOSSARY (locked or series = required, others = preferred):\n");
        for g in &ctx.matched_glossary {
            let t = match lang {
                TargetLang::En => &g.en,
                TargetLang::PtBr => &g.pt_br,
            };
            if t.trim().is_empty() {
                continue;
            }
            user.push_str(&format!(
                "- {} (aliases={:?}) => '{}' (locked={}, scope={:?}, notes={})\n",
                g.source, g.aliases, t, g.locked_by_user, g.scope, g.notes
            ));
        }
    }
    if !ctx.active_voices.is_empty() {
        user.push_str("CHARACTER VOICES (MAKE EACH INSTANTLY RECOGNIZABLE):\n");
        for v in &ctx.active_voices {
            let (name, sigs) = match lang {
                TargetLang::En => (&v.display_name_en, &v.signature_lines_en),
                TargetLang::PtBr => (&v.display_name_pt, &v.signature_lines_pt),
            };
            user.push_str(&format!(
                "- {} ('{name}'): formality={}, vocab={}, cadence={}, tics={:?}, pronouns={}, signatures={sigs:?}, notes={}\n",
                v.speaker_id,
                v.formality,
                v.vocabulary,
                v.cadence,
                v.verbal_tics,
                v.pronouns_cjk,
                v.notes
            ));
            if let Some(ref gender) = v.grammatical_gender
                && !gender.trim().is_empty()
            {
                user.push_str(&format!("  grammatical_gender: {gender}\n"));
            }
            if lang == TargetLang::En
                && let Some(use_them) = v.uses_en_contractions
            {
                user.push_str(&format!("  EN contractions: {use_them}\n"));
            }
            if lang == TargetLang::PtBr
                && let Some(use_oral) = v.uses_pt_oral_reductions
            {
                user.push_str(&format!("  PT-BR oral reductions (pra/tá/né): {use_oral}\n"));
            }
        }
    }
    if !ctx.active_relations.is_empty() {
        user.push_str("RELATIONS (CURRENT ARC):\n");
        for r in &ctx.active_relations {
            let addr = match lang {
                TargetLang::En => &r.address_en,
                TargetLang::PtBr => &r.address_pt,
            };
            let pt_pron = if lang == TargetLang::PtBr {
                r.pt_address_pronoun
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|p| format!(", pt_pronoun='{p}'"))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            user.push_str(&format!(
                "- {} -> {}: tone={}, address='{}'{} ({})\n",
                r.from_speaker, r.to_speaker, r.tone, addr, pt_pron, r.notes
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
            if canon.trim().is_empty() {
                continue;
            }
            user.push_str(&format!(
                "- [{:?}] triggers={:?} echo canonical='{}' ({})\n",
                cb.kind, cb.trigger_phrases, canon, cb.notes
            ));
        }
    }

    user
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
        "GAME BIBLE CORE:\n{}\n\n\
        ROLE — Localization Editor for {} (Step 3):\n{}\n\
        Compare the source to the draft independently. Check the whole exchange, then each turn \
        against the voice profile, relationship, timing, terminology and register shifts.\n\
        For each issue cite the line_id, the evidence and a concrete revision in the target language. \
        Mark preferences as nonblocking. Reject if any issue blocks approval. \
        Flag has_real_conflict only for irreconcilable fidelity vs. style conflicts.\n\
        Return ONLY valid JSON: {{\"approved\":true,\"has_real_conflict\":false,\"issues\":[{{\"line_id\":\"L1\",\"kind\":\"fidelity|voice|tone|style\",\"detail\":\"...\",\"blocks_approval\":false}}],\"summary\":\"...\"}}",
        ctx.cacheable_bible_core,
        lang.display_name(),
        editorial_direction(lang),
    );

    let mut user = editorial_context(scene, ctx, step1, lang);
    append_draft(&mut user, scene, step2);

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
        "GAME BIBLE CORE:\n{}\n\n\
        ROLE — Independent Blind Tie-Breaker (Step 4 — 1 of 3 independent votes):\n\
        A real conflict was flagged between Step 1 Fidelity and Step 2 Localization in {}.\n\
        {}\n\
        Without seeing other voters, decide the definitive highest-craft lines that satisfy BOTH Step 1 invariants AND natural literary prose.\n\
        Return ONLY valid JSON: {{\"chosen_lines\":{{\"L001\":\"...\"}},\"rationale\":\"...\"}}",
        ctx.cacheable_bible_core,
        lang.display_name(),
        editorial_direction(lang),
    );

    let mut user = editorial_context(scene, ctx, step1, lang);
    user.push_str(&format!(
        "CONFLICT ISSUES: {:?}\nReturn only the cited line IDs. Other turns are context.\n",
        step3.issues
    ));
    append_draft(&mut user, scene, step2);

    BuiltPrompt {
        system_cacheable,
        user_prompt: user,
    }
}

fn append_draft(user: &mut String, scene: &Scene, draft: &Step2Localization) {
    if let Some(notes) = &draft.translator_notes {
        user.push_str(&format!("TRANSLATOR NOTES: {notes}\n"));
    }
    user.push_str("\nSIDE-BY-SIDE:\n");
    for line in &scene.lines {
        user.push_str(&source_line(line));
        let text = draft
            .lines
            .get(&line.line_id)
            .map(String::as_str)
            .unwrap_or("<MISSING>");
        user.push_str(&format!("  DST: {text}\n"));
    }
}
