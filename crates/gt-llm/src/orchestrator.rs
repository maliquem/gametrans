use crate::backend::{build_batch_jsonl_line, extract_json_payload, http_client, invoke_role};
use crate::config::{ApiProvider, ProvidersConfig, RoleTarget};
use crate::prompts::{
    build_revision_prompt, build_step1_prompt, build_step2_prompt, build_step3_prompt,
    build_step4_vote_prompt,
};
use anyhow::{Result, anyhow};
use chrono::Utc;
use gt_context::{LintConfig, route_context, lint_scene};
use gt_core::{
    AuditIssue, BlindVote, CjkLineNote, EmotionalBeat, ProjectDb, SceneState, Step1Fidelity,
    Step2Localization, Step3Audit, Step4Tiebreak, TargetLang,
};

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneRunSummary {
    pub scene_id: String,
    pub step1_ran: bool,
    pub lang_results: BTreeMap<String, String>,
    pub lint_retries_used: u32,
    pub step4_triggered: bool,
}

/// Returns true when a scene requires `role.key_writer` (`gemini-4-neon-high`):
/// either `scene.is_key_scene` is true OR Step 1 detected poetry / homophonic wordplay
/// (`kakekotoba`, `shuangguan`, `duilian`, `tanka`, `haiku`, `pansori`, `gikun`, puns, verse).
pub fn scene_needs_key_writer(scene: &gt_core::Scene, step1: Option<&Step1Fidelity>) -> bool {
    if scene.is_key_scene {
        return true;
    }
    let Some(s1) = step1 else {
        return false;
    };
    const MARKERS: &[&str] = &[
        "kakekotoba",
        "shuangguan",
        "duilian",
        "tanka",
        "haiku",
        "waka",
        "kanshi",
        "pansori",
        "sijo",
        "gikun",
        "homophon",
        "homofon",
        "homófon",
        "wordplay",
        "trocadilho",
        "double entendre",
        "poema",
        "poesia",
        "poetry",
        "couplet",
    ];
    let has_marker = |text: &str| {
        let low = text.to_lowercase();
        MARKERS.iter().any(|m| low.contains(m))
    };
    if has_marker(&s1.tone_profile) || has_marker(&s1.summary) {
        return true;
    }
    if s1.invariants.iter().any(|inv| has_marker(inv)) {
        return true;
    }
    s1.cjk_notes.iter().any(|n| {
        n.idiom_or_pun.as_deref().is_some_and(has_marker)
            || n.subtext.as_deref().is_some_and(has_marker)
    })
}

/// Execute the strictly locked pipeline (P1 -> P2 -> Lint + Delta -> P3 -> P4 on conflict) for 1 scene.
pub async fn run_scene_locked(
    db: &ProjectDb,
    cfg: &ProvidersConfig,
    lint_cfg: &LintConfig,
    scene_id: &str,
    langs: &[TargetLang],
    max_lint_retries: u32,
) -> Result<SceneRunSummary> {
    let client = http_client()?;
    let meta = db.get_meta()?;
    let scene = db.get_scene(scene_id)?;
    let all_scenes = db.list_scenes()?;
    let knowledge = db.merged_knowledge()?;

    // ---- STEP 1: Fidelity & CJK Structural Analysis (shared across EN + PT-BR) ----
    let mut step1_ran = false;
    let step1 = match db.get_step1(&scene.id)? {
        Some(existing) => existing,
        None => {
            let ctx = route_context(db, &all_scenes, &scene, &knowledge, None)?;
            let prompt = build_step1_prompt(&scene, &ctx, meta.source_lang);
            let resp = invoke_role(&client, &cfg.writer, &prompt, 4096).await?;
            let val = extract_json_payload(&resp.text)?;
            let s1 = Step1Fidelity {
                scene_id: scene.id.clone(),
                source_lang: meta.source_lang,
                summary: val["summary"].as_str().unwrap_or_default().to_string(),
                tone_profile: val["tone_profile"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string(),
                beats: serde_json::from_value::<Vec<EmotionalBeat>>(val["beats"].clone())?,
                invariants: serde_json::from_value::<Vec<String>>(val["invariants"].clone())?,
                cjk_notes: serde_json::from_value::<Vec<CjkLineNote>>(val["cjk_notes"].clone())?,
                model_used: resp.model_used,
                created_at: Utc::now(),
            };
            db.submit_step1(s1.clone())?;
            step1_ran = true;
            s1
        }
    };

    let ctx = route_context(db, &all_scenes, &scene, &knowledge, Some(&step1))?;

    let mut lang_results = BTreeMap::new();
    let mut lint_retries_used = 0u32;
    let mut step4_triggered = false;

    for &lang in langs {
        let cur_state = scene
            .state_by_lang
            .get(&lang)
            .copied()
            .unwrap_or(SceneState::Pending);
        if matches!(cur_state, SceneState::Reviewed | SceneState::Audited)
            || (cur_state == SceneState::Step4Conflict
                && db.get_step4(&scene.id, lang)?.is_some_and(|vote| vote.needs_user_decision))
        {
            lang_results.insert(lang.as_str().into(), cur_state.as_str().into());
            continue;
        }

        // ---- STEP 2: Literary Localizer (role.key_writer on key/poetic/wordplay scenes, role.writer on general) ----
        let use_key_writer = scene_needs_key_writer(&scene, Some(&step1));
        let s2_target = if use_key_writer {
            &cfg.key_writer
        } else {
            &cfg.writer
        };

        let previous = db.get_step2(&scene.id, lang)?;
        let rejection = db.get_step3(&scene.id, lang)?
            .filter(|a| !a.approved && !a.has_real_conflict);
        let mut attempt = previous.as_ref().map_or(0, |s| s.attempt);
        let mut current_lines = match (previous, rejection) {
            (Some(existing), None) => existing.lines,
            (draft, feedback) => {
                let prompt = match (draft, feedback) {
                    (Some(d), Some(a)) => build_revision_prompt(&scene, &ctx, &step1, &d, &a),
                    _ => build_step2_prompt(&scene, &ctx, &step1, lang, None),
                };
                attempt += 1;
                let resp = invoke_role(&client, s2_target, &prompt, 6144).await?;
                let val = extract_json_payload(&resp.text)?;
                let lines: BTreeMap<String, String> =
                    serde_json::from_value(val["lines"].clone())
                        .map_err(|e| anyhow!("Step 2 JSON missing valid `lines` map: {e}"))?;
                let s2 = Step2Localization {
                    scene_id: scene.id.clone(),
                    target_lang: lang,
                    lines: lines.clone(),
                    translator_notes: val["translator_notes"].as_str().map(|s| s.to_string()),
                    model_used: resp.model_used,
                    attempt,
                    created_at: Utc::now(),
                };
                db.submit_step2(s2)?;
                lines
            }
        };

        // ---- 0-TOKEN RUST LINT + SURGICAL DELTA REPAIR LOOP ----
        let recent_crutches = db.recent_crutch_counts(lang, scene.order_index, 12)?;
        let (mut report, mut crutch_log) =
            lint_scene(&scene, lang, &current_lines, &knowledge, &recent_crutches, lint_cfg);
        db.record_lint(report.clone())?;

        for _ in 0..max_lint_retries {
            if report.passed {
                break;
            }
            attempt += 1;
            lint_retries_used += 1;
            let mut prompt = build_step2_prompt(&scene, &ctx, &step1, lang, Some(&report));
            for id in &report.failing_line_ids {
                if let Some(text) = current_lines.get(id) {
                    prompt.user_prompt.push_str(&format!("CURRENT {id}: {text:?}\n"));
                }
            }
            let resp = invoke_role(&client, s2_target, &prompt, 4096).await?;
            let val = extract_json_payload(&resp.text)?;
            let patched: BTreeMap<String, String> =
                serde_json::from_value(val["lines"].clone())?;
            for (k, v) in patched {
                if report.failing_line_ids.contains(&k) {
                    current_lines.insert(k, v);
                }
            }
            db.submit_step2(Step2Localization {
                scene_id: scene.id.clone(),
                target_lang: lang,
                lines: current_lines.clone(),
                translator_notes: val["translator_notes"].as_str().map(|s| s.to_string()),
                model_used: resp.model_used,
                attempt,
                created_at: Utc::now(),
            })?;
            let next =
                lint_scene(&scene, lang, &current_lines, &knowledge, &recent_crutches, lint_cfg);
            report = next.0;
            crutch_log = next.1;
            db.record_lint(report.clone())?;
        }
        db.record_crutch_hits(&crutch_log)?;

        if !report.passed {
            lang_results.insert(
                lang.as_str().into(),
                format!("lint_falhou ({} erros)", report.hard_errors.len()),
            );
            continue;
        }

        // ---- STEP 3: Technical & Fidelity Auditor (role.fast) ----
        let s2_saved = db.get_step2(&scene.id, lang)?.unwrap();
        // A resumed tie-break must not silently replace the previous audit.
        let audit = if cur_state == SceneState::Step4Conflict
            && let Some(saved) = db.get_step3(&scene.id, lang)?.filter(|a| a.has_real_conflict)
        {
            saved
        } else {
            let mut p3 = build_step3_prompt(&scene, &ctx, &step1, &s2_saved, lang)
                .with_style_warnings(&report);
            let key = gt_context::blind_key(&s2_saved);
            let mut feedback = db.editorial::<String>(&key)?;
            if knowledge.editorial.blind_review && feedback.is_none() {
                let reading = crate::BuiltPrompt {
                    system_cacheable: format!("{} Return a JSON object with a feedback string.",gt_context::BLIND_TASK),
                    user_prompt: gt_context::blind_lines(&scene, &s2_saved).to_string(),
                };
                let review = invoke_role(&client, &cfg.fast, &reading, 1536).await?.text;
                anyhow::ensure!(!review.trim().is_empty(), "empty blind reading");
                db.save_editorial(&key, &review)?;
                feedback = Some(review);
            }
            if let Some(notes) = feedback {
                p3.user_prompt.push_str(&format!("\nBlind reader observations to verify against source: {notes:?}"));
            }
            if use_key_writer {
                let other_lang = match lang {
                    TargetLang::En => TargetLang::PtBr,
                    TargetLang::PtBr => TargetLang::En,
                };
                if let Some(sib_s2) = db.get_step2(&scene.id, other_lang)? {
                    p3 = p3.with_sibling_parity_reference(&scene, other_lang, &sib_s2);
                }
            }
            let s3_target = if use_key_writer {
                &cfg.key_writer
            } else {
                &cfg.fast
            };
            let r3 = invoke_role(&client, s3_target, &p3, 2048).await?;
            let v3 = extract_json_payload(&r3.text)?;
            let audit = Step3Audit {
                scene_id: scene.id.clone(),
                target_lang: lang,
                approved: serde_json::from_value(v3["approved"].clone())?,
                has_real_conflict: serde_json::from_value(v3["has_real_conflict"].clone())?,
                issues: serde_json::from_value::<Vec<AuditIssue>>(v3["issues"].clone())?,
                summary: v3["summary"].as_str().unwrap_or("").to_string(),
                model_used: r3.model_used,
                created_at: Utc::now(),
            };
            db.submit_step3(audit.clone())?;
            audit
        };

        // ---- STEP 4: Demand-only Blind 3-Vote Tie-Breaker (2x key_writer + 1x master) ----
        if audit.has_real_conflict {
            step4_triggered = true;
            let p4 = build_step4_vote_prompt(&scene, &ctx, &step1, &s2_saved, &audit, lang);
            let (v_w1, v_w2, v_m) = tokio::try_join!(
                invoke_role(&client, &cfg.key_writer, &p4, 4096),
                invoke_role(&client, &cfg.key_writer, &p4, 4096),
                invoke_role(&client, &cfg.master, &p4, 4096),
            )?;

            let mut votes = Vec::new();
            for (role_lbl, resp) in [("key_writer_1", v_w1), ("key_writer_2", v_w2), ("master", v_m)] {
                let v = extract_json_payload(&resp.text)?;
                let chosen: BTreeMap<String, String> =
                    serde_json::from_value(v["chosen_lines"].clone())?;
                votes.push(BlindVote {
                    voter_role: role_lbl.into(),
                    model_used: resp.model_used,
                    chosen_lines: chosen,
                    rationale: v["rationale"].as_str().unwrap_or("").to_string(),
                });
            }

            let (winning_lines, needs_user) = tally_blind_votes(&votes);
            let sc_final = db.submit_step4(Step4Tiebreak {
                scene_id: scene.id.clone(),
                target_lang: lang,
                votes,
                winning_lines,
                needs_user_decision: needs_user,
                created_at: Utc::now(),
            }, |scene, draft| {
                lint_scene(scene, lang, &draft.lines, &knowledge, &recent_crutches, lint_cfg)
            })?;
            let final_st = sc_final
                .state_by_lang
                .get(&lang)
                .copied()
                .unwrap_or(SceneState::Step4Conflict);
            lang_results.insert(lang.as_str().into(), final_st.as_str().into());
        } else {
            let state = if audit.approved { SceneState::Reviewed } else { SceneState::Step1Done };
            lang_results.insert(lang.as_str().into(), state.as_str().into());
        }
    }

    Ok(SceneRunSummary {
        scene_id: scene.id,
        step1_ran,
        lang_results,
        lint_retries_used,
        step4_triggered,
    })
}

/// Majority tally across 3 independent blind votes; breaks 3-way split in favor of master or flags user.
fn tally_blind_votes(votes: &[BlindVote]) -> (BTreeMap<String, String>, bool) {
    let mut keys: Vec<String> = Vec::new();
    for v in votes {
        for k in v.chosen_lines.keys() {
            if !keys.contains(k) {
                keys.push(k.clone());
            }
        }
    }
    let mut winners = BTreeMap::new();
    let mut any_three_way_split = false;

    for k in keys {
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for v in votes {
            if let Some(txt) = v.chosen_lines.get(&k) {
                *counts.entry(txt.as_str()).or_insert(0) += 1;
            }
        }
        if let Some((&best, &c)) = counts.iter().max_by_key(|&(_, c)| *c) {
            if c >= 2 {
                winners.insert(k, best.to_string());
            } else {
                // 3-way split: keep master vote as tentative and flag for user review.
                any_three_way_split = true;
                if let Some(m) = votes
                    .iter()
                    .find(|v| v.voter_role == "master")
                    .and_then(|v| v.chosen_lines.get(&k))
                {
                    winners.insert(k, m.clone());
                } else {
                    winners.insert(k, best.to_string());
                }
            }
        }
    }
    (winners, any_three_way_split)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchExportSummary {
    pub stage: String,
    pub jsonl_path: String,
    pub request_count: usize,
    pub provider: String,
    pub model: String,
}

/// Export pending scenes as a Batch API JSONL file (~50% cheaper on Gemini/Anthropic/OpenAI).
pub fn export_stage_batch_jsonl(
    db: &ProjectDb,
    cfg: &ProvidersConfig,
    stage: &str,
    out_path: &Path,
) -> Result<BatchExportSummary> {
    let meta = db.get_meta()?;
    let scenes = db.list_scenes()?;
    let knowledge = db.merged_knowledge()?;
    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }

    let role = match stage {
        "step1" => &cfg.writer,
        "step2_general" => &cfg.writer,
        "step2_key" => &cfg.key_writer,
        "step3" | "step3_general" => &cfg.fast,
        "step3_key" => &cfg.key_writer,
        other => {
            return Err(anyhow!(
                "unknown batch stage '{other}'; use step1|step2_general|step2_key|step3|step3_general|step3_key"
            ));
        }
    };
    let (provider, model) = match role {
        RoleTarget::Api {
            provider, model, ..
        } => (*provider, model.as_str()),
        RoleTarget::Cli { .. } => (ApiProvider::Gemini, "cli-role-override-gemini"),
    };

    let mut file = File::create(out_path)?;
    let mut count = 0usize;

    for sc in &scenes {

        match stage {
            "step1" => {
                if db.get_step1(&sc.id)?.is_some() {
                    continue;
                }
                let ctx = route_context(db, &scenes, sc, &knowledge, None)?;
                let prompt = build_step1_prompt(sc, &ctx, meta.source_lang);
                let line = build_batch_jsonl_line(&format!("step1|{}", sc.id), provider, model, &prompt, 4096);
                writeln!(file, "{}", serde_json::to_string(&line)?)?;
                count += 1;
            }
            "step2_general" | "step2_key" => {
                let Some(s1) = db.get_step1(&sc.id)? else {
                    continue; // Anti-shortcut: never batch Step 2 without persisted Step 1!
                };
                let want_key = stage == "step2_key";
                if scene_needs_key_writer(sc, Some(&s1)) != want_key {
                    continue;
                }
                let ctx = route_context(db, &scenes, sc, &knowledge, Some(&s1))?;
                for &lang in &meta.target_langs {
                    let prompt = match db.get_step2(&sc.id, lang)? {
                        None => build_step2_prompt(sc, &ctx, &s1, lang, None),
                        Some(draft) => {
                            let Some(audit) = db.get_step3(&sc.id, lang)?
                                .filter(|a| !a.approved && !a.has_real_conflict)
                            else {
                                continue;
                            };
                            build_revision_prompt(sc, &ctx, &s1, &draft, &audit)
                        }
                    };
                    let cid = format!("step2|{}|{}", sc.id, lang.as_str());
                    let line = build_batch_jsonl_line(&cid, provider, model, &prompt, 6144);
                    writeln!(file, "{}", serde_json::to_string(&line)?)?;
                    count += 1;
                }
            }
            "step3" | "step3_general" | "step3_key" => {
                let Some(s1) = db.get_step1(&sc.id)? else {
                    continue;
                };
                let is_key = scene_needs_key_writer(sc, Some(&s1));
                if stage == "step3_general" && is_key {
                    continue;
                }
                if stage == "step3_key" && !is_key {
                    continue;
                }
                let ctx = route_context(db, &scenes, sc, &knowledge, Some(&s1))?;
                for &lang in &meta.target_langs {
                    let Some(s2) = db.get_step2(&sc.id, lang)? else {
                        continue;
                    };
                    // Anti-shortcut: only batch Step 3 when deterministic Rust Lint has passed!
                    let Some(lint) = db.get_lint(&sc.id, lang)?.filter(|l| l.passed) else {
                        continue;
                    };
                    if db.get_step3(&sc.id, lang)?.is_some() {
                        continue;
                    }
                    let mut prompt = build_step3_prompt(sc, &ctx, &s1, &s2, lang)
                        .with_style_warnings(&lint);
                    if is_key {
                        let other_lang = match lang {
                            TargetLang::En => TargetLang::PtBr,
                            TargetLang::PtBr => TargetLang::En,
                        };
                        if let Some(sib) = db.get_step2(&sc.id, other_lang)? {
                            prompt = prompt.with_sibling_parity_reference(sc, other_lang, &sib);
                        }
                    }
                    if let Some(notes) = db.editorial::<String>(&gt_context::blind_key(&s2))? {
                        prompt.user_prompt.push_str(&format!("\nBlind reader observations to verify against source: {notes:?}"));
                    } else if knowledge.editorial.blind_review {
                        continue;
                    }
                    let cid = format!("step3|{}|{}", sc.id, lang.as_str());
                    let line = build_batch_jsonl_line(&cid, provider, model, &prompt, 2048);
                    writeln!(file, "{}", serde_json::to_string(&line)?)?;
                    count += 1;
                }
            }
            _ => {}
        }
    }

    Ok(BatchExportSummary {
        stage: stage.into(),
        jsonl_path: out_path.to_string_lossy().into_owned(),
        request_count: count,
        provider: format!("{provider:?}"),
        model: model.into(),
    })
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BatchImportSummary {
    pub jsonl_path: String,
    pub total_lines_read: usize,
    pub imported_step1: usize,
    pub imported_step2: usize,
    pub imported_step3: usize,
    pub lint_passed: usize,
    pub lint_failed: usize,
    pub skipped_or_failed: usize,
    pub errors: Vec<String>,
}

fn parse_batch_response_line(line: &str) -> Result<(String, String, String)> {
    let v: serde_json::Value = serde_json::from_str(line.trim())?;
    let custom_id = v
        .get("custom_id")
        .or_else(|| v.get("key"))
        .and_then(|x| x.as_str())
        .ok_or_else(|| anyhow!("batch JSONL row missing 'custom_id' or 'key'"))?
        .to_string();

    // 1. Gemini Batch output: {"key":"...", "response": {"candidates":[{"content":{"parts":[{"text":"..."}]}}], "modelVersion":"..."}}
    if let Some(resp) = v.get("response") {
        if let Some(txt) = resp
            .pointer("/candidates/0/content/parts/0/text")
            .and_then(|x| x.as_str())
        {
            let model = resp
                .get("modelVersion")
                .and_then(|x| x.as_str())
                .unwrap_or("batch_gemini")
                .to_string();
            return Ok((custom_id, txt.to_string(), model));
        }
        // 2. OpenAI Batch output: {"custom_id":"...", "response": {"status_code": 200, "body": {"model":"...", "choices":[{"message":{"content":"..."}}]}}}
        if let Some(txt) = resp
            .pointer("/body/choices/0/message/content")
            .and_then(|x| x.as_str())
        {
            let model = resp
                .pointer("/body/model")
                .and_then(|x| x.as_str())
                .unwrap_or("batch_openai")
                .to_string();
            return Ok((custom_id, txt.to_string(), model));
        }
    }

    // 3. Anthropic Message Batches output: {"custom_id":"...", "result": {"type":"succeeded", "message":{"model":"...", "content":[{"text":"..."}]}}}
    if let Some(txt) = v
        .pointer("/result/message/content/0/text")
        .and_then(|x| x.as_str())
    {
        let model = v
            .pointer("/result/message/model")
            .and_then(|x| x.as_str())
            .unwrap_or("batch_anthropic")
            .to_string();
        return Ok((custom_id, txt.to_string(), model));
    }

    // 4. Direct unwrapped response fallback: {"custom_id":"...", "text":"..."}
    if let Some(txt) = v.get("text").and_then(|x| x.as_str()) {
        let model = v
            .get("model")
            .and_then(|x| x.as_str())
            .unwrap_or("batch_import")
            .to_string();
        return Ok((custom_id, txt.to_string(), model));
    }

    Err(anyhow!("unrecognized or failed Batch API response envelope for '{custom_id}'"))
}

/// Ingest a completed Batch API response JSONL (Gemini, Anthropic, or OpenAI) through the strict
/// anti-shortcut state machine (`Step 1`, `Step 2 + 0-token Rust Lint`, `Step 3`).
pub fn import_stage_batch_jsonl(
    db: &ProjectDb,
    lint_cfg: &LintConfig,
    jsonl_path: &Path,
) -> Result<BatchImportSummary> {
    let raw = fs::read_to_string(jsonl_path)
        .map_err(|e| anyhow!("reading batch JSONL {}: {e}", jsonl_path.display()))?;
    let meta = db.get_meta()?;
    let knowledge = db.merged_knowledge()?;
    let mut summary = BatchImportSummary {
        jsonl_path: jsonl_path.to_string_lossy().into_owned(),
        ..Default::default()
    };

    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        summary.total_lines_read += 1;
        let row_res = (|| -> Result<()> {
            let (cid, text, model_used) = parse_batch_response_line(trimmed)?;
            let parts: Vec<&str> = cid.split('|').collect();
            let val = extract_json_payload(&text)?;
            match parts.as_slice() {
                ["step1", scene_id] => {
                    let s1 = Step1Fidelity {
                        scene_id: (*scene_id).to_string(),
                        source_lang: meta.source_lang,
                        summary: val["summary"].as_str().unwrap_or_default().to_string(),
                        tone_profile: val["tone_profile"].as_str().unwrap_or_default().to_string(),
                        beats: serde_json::from_value(
                            val.get("beats").cloned().unwrap_or_else(|| serde_json::json!([])),
                        )?,
                        invariants: serde_json::from_value(
                            val.get("invariants")
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!([])),
                        )?,
                        cjk_notes: serde_json::from_value(
                            val.get("cjk_notes")
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!([])),
                        )?,
                        model_used,
                        created_at: Utc::now(),
                    };
                    db.submit_step1(s1)?;
                    summary.imported_step1 += 1;
                }
                ["step2", scene_id, lang_str] => {
                    let lang = TargetLang::parse(lang_str)
                        .ok_or_else(|| anyhow!("invalid target_lang '{lang_str}' in '{cid}'"))?;
                    let prev_attempt = db
                        .get_step2(scene_id, lang)?
                        .map_or(0, |d| d.attempt);
                    let lines: BTreeMap<String, String> =
                        serde_json::from_value(val["lines"].clone())
                            .map_err(|e| anyhow!("Step 2 missing `lines` map in '{cid}': {e}"))?;
                    let s2 = Step2Localization {
                        scene_id: (*scene_id).to_string(),
                        target_lang: lang,
                        lines: lines.clone(),
                        translator_notes: val["translator_notes"].as_str().map(str::to_string),
                        model_used,
                        attempt: prev_attempt + 1,
                        created_at: Utc::now(),
                    };
                    let sc = db.submit_step2(s2)?;
                    let recent = db.recent_crutch_counts(lang, sc.order_index, 12)?;
                    let (rep, clog) =
                        lint_scene(&sc, lang, &lines, &knowledge, &recent, lint_cfg);
                    let passed = rep.passed;
                    db.record_lint(rep)?;
                    db.record_crutch_hits(&clog)?;
                    summary.imported_step2 += 1;
                    if passed {
                        summary.lint_passed += 1;
                    } else {
                        summary.lint_failed += 1;
                    }
                }
                ["step3", scene_id, lang_str] => {
                    let lang = TargetLang::parse(lang_str)
                        .ok_or_else(|| anyhow!("invalid target_lang '{lang_str}' in '{cid}'"))?;
                    if knowledge.editorial.blind_review {
                        let draft = db
                            .get_step2(scene_id, lang)?
                            .ok_or_else(|| anyhow!("missing Step 2 for '{cid}'"))?;
                        anyhow::ensure!(
                            db.editorial::<String>(&gt_context::blind_key(&draft))?.is_some(),
                            "blind_review feedback missing for '{cid}'"
                        );
                    }
                    let audit = Step3Audit {
                        scene_id: (*scene_id).to_string(),
                        target_lang: lang,
                        approved: serde_json::from_value(val["approved"].clone())?,
                        has_real_conflict: serde_json::from_value(
                            val.get("has_real_conflict")
                                .cloned()
                                .unwrap_or(serde_json::Value::Bool(false)),
                        )?,
                        issues: serde_json::from_value(
                            val.get("issues")
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!([])),
                        )?,
                        summary: val["summary"].as_str().unwrap_or("").to_string(),
                        model_used,
                        created_at: Utc::now(),
                    };
                    db.submit_step3(audit)?;
                    summary.imported_step3 += 1;
                }
                _ => return Err(anyhow!("unsupported custom_id format '{cid}'")),
            }
            Ok(())
        })();
        if let Err(e) = row_res {
            summary.skipped_or_failed += 1;
            if summary.errors.len() < 50 {
                summary.errors.push(format!("row {}: {e:#}", idx + 1));
            }
        }
    }
    Ok(summary)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VwfShortenReport {
    pub target_lang: TargetLang,
    pub scenes_checked: usize,
    pub lines_shortened: usize,
    pub remaining_overflows: usize,
    pub iterations_used: u32,
    /// Approved scenes whose text changed: the old draft and verdict went to the history.
    pub review_again: Vec<String>,
}

/// Match all deterministic VWF / line-count overflow codes emitted by `gt_context::lint_scene`.
fn is_vwf_overflow_code(code: &str) -> bool {
    matches!(
        code,
        "VWF_WIDTH_OVERFLOW"
            | "VWF_LINE_OVERFLOW"
            | "LINE_COUNT_OVERFLOW"
            | "WIDTH_OVERFLOW"
            | "LINE_OVERFLOW"
            | "PAGE_OVERFLOW"
            | "BYTE_OVERFLOW"
            | "CODE_UNIT_OVERFLOW"
    )
}

/// `/inserir-iso` Phase 4 VWF auto-shortening loop: sends ONLY overflowing lines (`VWF_WIDTH_OVERFLOW` /
/// `VWF_LINE_OVERFLOW` / `LINE_COUNT_OVERFLOW`) to `role.writer` (preserving Bible/Glossary/tags) until 0 overflows!
pub async fn shorten_vwf_overflows(
    db: &ProjectDb,
    cfg: &ProvidersConfig,
    lint_cfg: &LintConfig,
    lang: TargetLang,
    max_rounds: u32,
) -> Result<VwfShortenReport> {
    let client = http_client()?;
    let knowledge = db.merged_knowledge()?;
    let scenes = db.list_scenes()?;

    let mut scenes_checked = 0usize;
    let mut lines_shortened = 0usize;
    let mut remaining_overflows = 0usize;
    let mut iterations_used = 0u32;
    let mut review_again = Vec::new();

    for sc in &scenes {
        let Some(mut s2) = db.get_step2(&sc.id, lang)? else {
            continue;
        };
        scenes_checked += 1;
        let approved = matches!(
            sc.state_by_lang.get(&lang),
            Some(SceneState::Reviewed | SceneState::Audited)
        );
        let recent = db.recent_crutch_counts(lang, sc.order_index, 12)?;

        for round in 1..=max_rounds.max(1) {
            let (rep, _) = lint_scene(sc, lang, &s2.lines, &knowledge, &recent, lint_cfg);
            let overflow_issues: Vec<_> = rep
                .hard_errors
                .iter()
                .filter(|e| is_vwf_overflow_code(&e.code))
                .collect();

            if overflow_issues.is_empty() {
                db.record_lint(rep)?;
                break;
            }
            iterations_used += 1;

            let s1 = db.get_step1(&sc.id)?;
            let ctx = route_context(db, &scenes, sc, &knowledge, s1.as_ref())?;

            // Collect ONLY the overflowing lines + their scoped voice/glossary/note metadata so compliant lines spend 0 tokens!
            let mut prompt_lines = Vec::new();
            let mut speakers_hit = std::collections::BTreeSet::new();
            let mut joined_src = String::new();
            for iss in &overflow_issues {
                let src_line = sc.lines.iter().find(|l| l.line_id == iss.line_id);
                if let Some(sl) = src_line {
                    joined_src.push_str(&sl.source);
                    joined_src.push('\n');
                    if let Some(ref sp) = sl.speaker_id {
                        speakers_hit.insert(sp.clone());
                    }
                }
                let cjk_note = s1.as_ref().and_then(|st| {
                    st.cjk_notes
                        .iter()
                        .find(|n| n.line_id == iss.line_id)
                });
                let cur_txt = s2.lines.get(&iss.line_id).cloned().unwrap_or_default();
                prompt_lines.push(serde_json::json!({
                    "line_id": iss.line_id,
                    "speaker_id": src_line.and_then(|l| l.speaker_id.as_deref()),
                    "source": src_line.map(|l| l.source.as_str()).unwrap_or(""),
                    "current_translation": cur_txt,
                    "max_px": src_line.and_then(|l| l.max_px),
                    "max_lines": src_line.and_then(|l| l.max_lines),
                    "required_tags": src_line.map(|l| l.tags.clone()).unwrap_or_default(),
                    "cjk_note": cjk_note,
                    "issue": iss.message,
                }));
            }

            let mut guardrails = String::new();
            if let Some(ref st) = s1
                && !st.invariants.is_empty()
            {
                guardrails.push_str(&format!("SCENE INVARIANTS: {:?}\n", st.invariants));
            }
            let scoped_glossary = gt_context::match_glossary(&joined_src, &knowledge.glossary);
            if !scoped_glossary.is_empty() {
                guardrails.push_str("REQUIRED GLOSSARY FOR THESE LINES:\n");
                for g in &scoped_glossary {
                    let term = match lang {
                        TargetLang::En => &g.en,
                        TargetLang::PtBr => &g.pt_br,
                    };
                    if !term.trim().is_empty() {
                        guardrails.push_str(&format!(
                            "- {} => '{}' (locked={})\n",
                            g.source, term, g.locked_by_user
                        ));
                    }
                }
            }
            for v in ctx.active_voices.iter().filter(|v| speakers_hit.contains(&v.speaker_id)) {
                guardrails.push_str(&format!(
                    "VOICE {}: formality={}, cadence={}, gender={:?}, notes={}\n",
                    v.speaker_id, v.formality, v.cadence, v.grammatical_gender, v.notes
                ));
            }

            let prompt = crate::prompts::BuiltPrompt {
                system_cacheable: format!(
                    "GAME BIBLE CORE:\n{}\n\n\
ROLE — Precision Game Localization Editor for {}:\n\
Tighten ONLY the overflowing text lines below so they fit inside their exact pixel/line/byte budget \
without losing meaning, character voice, grammatical gender, glossary terms, or control tags.\n\
Never alter tags verbatim. Output strict JSON: {{\"lines\": {{\"<line_id>\": \"<shorter line>\"}}}}.",
                    ctx.cacheable_bible_core,
                    lang.display_name()
                ),
                user_prompt: format!(
                    "Round {round} VWF overflow tightening for scene '{}'.\n{}Shorten each line crisply:\n{}",
                    sc.id,
                    guardrails,
                    serde_json::to_string_pretty(&prompt_lines)?
                ),
            };

            let target_role = if scene_needs_key_writer(sc, s1.as_ref()) {
                &cfg.key_writer
            } else {
                &cfg.writer
            };
            let resp = invoke_role(&client, target_role, &prompt, 2048).await?;
            // An unreadable reply changes nothing: the scene keeps its draft and its verdict.
            let patched: BTreeMap<String, String> = extract_json_payload(&resp.text)
                .and_then(|val| Ok(serde_json::from_value(val["lines"].clone())?))
                .unwrap_or_default();
            let mut changed = false;
            for (k, v) in patched {
                if overflow_issues.iter().any(|issue| issue.line_id == k)
                    && !v.trim().is_empty()
                    && let Some(current) = s2.lines.get_mut(&k)
                    && *current != v
                {
                    *current = v;
                    lines_shortened += 1;
                    changed = true;
                }
            }
            if changed {
                s2.attempt += 1;
                s2.model_used = resp.model_used;
                s2.created_at = Utc::now();
                db.submit_step2(s2.clone())?;
                if approved && !review_again.contains(&sc.id) {
                    review_again.push(sc.id.clone());
                }
            }

            let (post_rep, _) = lint_scene(sc, lang, &s2.lines, &knowledge, &recent, lint_cfg);
            let still_bad = post_rep
                .hard_errors
                .iter()
                .filter(|e| is_vwf_overflow_code(&e.code))
                .count();
            db.record_lint(post_rep)?;
            if still_bad == 0 {
                break;
            }
            if round == max_rounds.max(1) {
                remaining_overflows += still_bad;
            }
        }
    }

    Ok(VwfShortenReport {
        target_lang: lang,
        scenes_checked,
        lines_shortened,
        remaining_overflows,
        iterations_used,
        review_again,
    })
}

#[cfg(test)]
mod tests {
    use super::is_vwf_overflow_code;

    #[test]
    fn vwf_overflow_codes_include_byte_and_code_unit_overflow() {
        assert!(is_vwf_overflow_code("BYTE_OVERFLOW"));
        assert!(is_vwf_overflow_code("CODE_UNIT_OVERFLOW"));
        assert!(is_vwf_overflow_code("VWF_WIDTH_OVERFLOW"));
        assert!(!is_vwf_overflow_code("TAG_ORDER_CHANGED"));
    }
}
