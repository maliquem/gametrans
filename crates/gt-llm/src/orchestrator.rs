use crate::backend::{build_batch_jsonl_line, extract_json_payload, invoke_role};
use crate::config::{ApiProvider, ProvidersConfig, RoleTarget};
use crate::prompts::{
    build_step1_prompt, build_step2_prompt, build_step3_prompt, build_step4_vote_prompt,
};
use anyhow::{Result, anyhow};
use chrono::Utc;
use gt_context::{LintConfig, compile_surgical_context, lint_scene};
use gt_core::{
    AuditIssue, BlindVote, CjkLineNote, EmotionalBeat, ProjectDb, SceneState, Step1Fidelity,
    Step2Localization, Step3Audit, Step4Tiebreak, TargetLang,
};
use reqwest::Client;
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

/// Execute the strictly locked pipeline (P1 -> P2 -> Lint + Delta -> P3 -> P4 on conflict) for 1 scene.
pub async fn run_scene_locked(
    db: &ProjectDb,
    cfg: &ProvidersConfig,
    lint_cfg: &LintConfig,
    scene_id: &str,
    langs: &[TargetLang],
    max_lint_retries: u32,
) -> Result<SceneRunSummary> {
    let client = Client::new();
    let meta = db.get_meta()?;
    let scene = db.get_scene(scene_id)?;
    let all_scenes = db.list_scenes()?;
    let knowledge = db.merged_knowledge()?;

    let prev_scene = all_scenes
        .iter()
        .position(|s| s.id == scene.id)
        .and_then(|i| i.checked_sub(1))
        .map(|i| &all_scenes[i]);
    let prev_s1 = match prev_scene {
        Some(ps) => db.get_step1(&ps.id)?,
        None => None,
    };

    // ---- STEP 1: Fidelity & CJK Structural Analysis (shared across EN + PT-BR) ----
    let mut step1_ran = false;
    let step1 = match db.get_step1(&scene.id)? {
        Some(existing) => existing,
        None => {
            let ctx = compile_surgical_context(
                &scene,
                &knowledge,
                None,
                prev_scene.map(|ps| (ps, prev_s1.as_ref())),
            );
            let prompt = build_step1_prompt(&scene, &ctx, meta.source_lang);
            let resp = invoke_role(&client, &cfg.writer, &prompt, 4096).await?;
            let val = extract_json_payload(&resp.text)?;
            let s1 = Step1Fidelity {
                scene_id: scene.id.clone(),
                source_lang: meta.source_lang,
                summary: val["summary"].as_str().unwrap_or("Scene analysis").to_string(),
                tone_profile: val["tone_profile"]
                    .as_str()
                    .unwrap_or("neutral")
                    .to_string(),
                beats: serde_json::from_value::<Vec<EmotionalBeat>>(val["beats"].clone())
                    .unwrap_or_default(),
                invariants: serde_json::from_value::<Vec<String>>(val["invariants"].clone())
                    .unwrap_or_default(),
                cjk_notes: serde_json::from_value::<Vec<CjkLineNote>>(val["cjk_notes"].clone())
                    .unwrap_or_default(),
                model_used: resp.model_used,
                created_at: Utc::now(),
            };
            db.submit_step1(s1.clone())?;
            step1_ran = true;
            s1
        }
    };

    let ctx = compile_surgical_context(
        &scene,
        &knowledge,
        Some(&step1),
        prev_scene.map(|ps| (ps, prev_s1.as_ref())),
    );

    let mut lang_results = BTreeMap::new();
    let mut lint_retries_used = 0u32;
    let mut step4_triggered = false;

    for &lang in langs {
        let cur_state = scene
            .state_by_lang
            .get(&lang)
            .copied()
            .unwrap_or(SceneState::Pending);
        if cur_state == SceneState::Reviewed || cur_state == SceneState::Audited {
            lang_results.insert(lang.as_str().into(), cur_state.as_str().into());
            continue;
        }

        // ---- STEP 2: Literary Localizer (role.master on key_scene, role.writer on general) ----
        let s2_target = if scene.is_key_scene {
            &cfg.master
        } else {
            &cfg.writer
        };

        let mut current_lines = match db.get_step2(&scene.id, lang)? {
            Some(existing) => existing.lines,
            None => {
                let prompt = build_step2_prompt(&scene, &ctx, &step1, lang, None);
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
                    attempt: 1,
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

        let mut attempt = 1u32;
        while !report.passed && attempt <= max_lint_retries {
            attempt += 1;
            lint_retries_used += 1;
            let prompt = build_step2_prompt(&scene, &ctx, &step1, lang, Some(&report));
            let resp = invoke_role(&client, s2_target, &prompt, 4096).await?;
            let val = extract_json_payload(&resp.text)?;
            let patched: BTreeMap<String, String> =
                serde_json::from_value(val["lines"].clone()).unwrap_or_default();
            for (k, v) in patched {
                current_lines.insert(k, v);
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
        let p3 = build_step3_prompt(&scene, &ctx, &step1, &s2_saved, lang);
        let r3 = invoke_role(&client, &cfg.fast, &p3, 2048).await?;
        let v3 = extract_json_payload(&r3.text)?;
        let audit = Step3Audit {
            scene_id: scene.id.clone(),
            target_lang: lang,
            approved: v3["approved"].as_bool().unwrap_or(false),
            has_real_conflict: v3["has_real_conflict"].as_bool().unwrap_or(false),
            issues: serde_json::from_value::<Vec<AuditIssue>>(v3["issues"].clone())
                .unwrap_or_default(),
            summary: v3["summary"].as_str().unwrap_or("").to_string(),
            model_used: r3.model_used,
            created_at: Utc::now(),
        };
        let sc_after_s3 = db.submit_step3(audit.clone())?;
        let st_after_s3 = sc_after_s3
            .state_by_lang
            .get(&lang)
            .copied()
            .unwrap_or(SceneState::Pending);

        // ---- STEP 4: Demand-only Blind 3-Vote Tie-Breaker (2x writer + 1x master) ----
        if st_after_s3 == SceneState::Step4Conflict {
            step4_triggered = true;
            let p4 = build_step4_vote_prompt(&scene, &ctx, &step1, &s2_saved, &audit, lang);
            let (v_w1, v_w2, v_m) = tokio::try_join!(
                invoke_role(&client, &cfg.writer, &p4, 4096),
                invoke_role(&client, &cfg.writer, &p4, 4096),
                invoke_role(&client, &cfg.master, &p4, 4096),
            )?;

            let mut votes = Vec::new();
            for (role_lbl, resp) in [("writer_1", v_w1), ("writer_2", v_w2), ("master", v_m)] {
                let v = extract_json_payload(&resp.text)?;
                let chosen: BTreeMap<String, String> =
                    serde_json::from_value(v["chosen_lines"].clone()).unwrap_or_default();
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
            })?;
            let final_st = sc_final
                .state_by_lang
                .get(&lang)
                .copied()
                .unwrap_or(SceneState::Step4Conflict);
            lang_results.insert(lang.as_str().into(), final_st.as_str().into());
        } else {
            lang_results.insert(lang.as_str().into(), st_after_s3.as_str().into());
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
        "step2_key" => &cfg.master,
        "step3" => &cfg.fast,
        other => return Err(anyhow!("unknown batch stage '{other}'; use step1|step2_general|step2_key|step3")),
    };
    let (provider, model) = match role {
        RoleTarget::Api {
            provider, model, ..
        } => (*provider, model.as_str()),
        RoleTarget::Cli { .. } => (ApiProvider::Gemini, "cli-role-override-gemini"),
    };

    let mut file = File::create(out_path)?;
    let mut count = 0usize;

    for (idx, sc) in scenes.iter().enumerate() {
        let prev = idx.checked_sub(1).map(|i| &scenes[i]);
        let prev_s1 = match prev {
            Some(ps) => db.get_step1(&ps.id)?,
            None => None,
        };

        match stage {
            "step1" => {
                if db.get_step1(&sc.id)?.is_some() {
                    continue;
                }
                let ctx = compile_surgical_context(
                    sc,
                    &knowledge,
                    None,
                    prev.map(|p| (p, prev_s1.as_ref())),
                );
                let prompt = build_step1_prompt(sc, &ctx, meta.source_lang);
                let line = build_batch_jsonl_line(&format!("step1|{}", sc.id), provider, model, &prompt, 4096);
                writeln!(file, "{}", serde_json::to_string(&line)?)?;
                count += 1;
            }
            "step2_general" | "step2_key" => {
                let want_key = stage == "step2_key";
                if sc.is_key_scene != want_key {
                    continue;
                }
                let Some(s1) = db.get_step1(&sc.id)? else {
                    continue; // Anti-shortcut: never batch Step 2 without persisted Step 1!
                };
                let ctx = compile_surgical_context(
                    sc,
                    &knowledge,
                    Some(&s1),
                    prev.map(|p| (p, prev_s1.as_ref())),
                );
                for &lang in &meta.target_langs {
                    if db.get_step2(&sc.id, lang)?.is_some() {
                        continue;
                    }
                    let prompt = build_step2_prompt(sc, &ctx, &s1, lang, None);
                    let cid = format!("step2|{}|{}", sc.id, lang.as_str());
                    let line = build_batch_jsonl_line(&cid, provider, model, &prompt, 6144);
                    writeln!(file, "{}", serde_json::to_string(&line)?)?;
                    count += 1;
                }
            }
            "step3" => {
                let Some(s1) = db.get_step1(&sc.id)? else {
                    continue;
                };
                let ctx = compile_surgical_context(
                    sc,
                    &knowledge,
                    Some(&s1),
                    prev.map(|p| (p, prev_s1.as_ref())),
                );
                for &lang in &meta.target_langs {
                    let Some(s2) = db.get_step2(&sc.id, lang)? else {
                        continue;
                    };
                    // Anti-shortcut: only batch Step 3 when deterministic Rust Lint has passed!
                    if !db.get_lint(&sc.id, lang)?.map(|l| l.passed).unwrap_or(false) {
                        continue;
                    }
                    if db.get_step3(&sc.id, lang)?.is_some() {
                        continue;
                    }
                    let prompt = build_step3_prompt(sc, &ctx, &s1, &s2, lang);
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VwfShortenReport {
    pub target_lang: TargetLang,
    pub scenes_checked: usize,
    pub lines_shortened: usize,
    pub remaining_overflows: usize,
    pub iterations_used: u32,
}

/// Match all deterministic VWF / line-count overflow codes emitted by `gt_context::lint_scene`.
fn is_vwf_overflow_code(code: &str) -> bool {
    matches!(
        code,
        "VWF_WIDTH_OVERFLOW" | "VWF_LINE_OVERFLOW" | "LINE_COUNT_OVERFLOW"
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
    let client = Client::new();
    let knowledge = db.merged_knowledge()?;
    let scenes = db.list_scenes()?;

    let mut scenes_checked = 0usize;
    let mut lines_shortened = 0usize;
    let mut remaining_overflows = 0usize;
    let mut iterations_used = 0u32;

    for sc in &scenes {
        let Some(mut s2) = db.get_step2(&sc.id, lang)? else {
            continue;
        };
        scenes_checked += 1;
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

            // Collect ONLY the overflowing lines so compliant lines spend 0 tokens!
            let mut prompt_lines = Vec::new();
            for iss in &overflow_issues {
                let src_line = sc.lines.iter().find(|l| l.line_id == iss.line_id);
                let cur_txt = s2.lines.get(&iss.line_id).cloned().unwrap_or_default();
                prompt_lines.push(serde_json::json!({
                    "line_id": iss.line_id,
                    "source": src_line.map(|l| l.source.as_str()).unwrap_or(""),
                    "current_translation": cur_txt,
                    "max_px": src_line.and_then(|l| l.max_px),
                    "max_lines": src_line.and_then(|l| l.max_lines),
                    "required_tags": src_line.map(|l| l.tags.clone()).unwrap_or_default(),
                    "issue": iss.message,
                }));
            }

            let prompt = crate::prompts::BuiltPrompt {
                system_cacheable: format!(
                    "You are a precision game localization editor for {}. Tighten ONLY the overflowing text lines below \
so they fit inside their exact pixel/line budget without losing meaning, character voice, glossary terms, or control tags. \
Never alter tags verbatim. Output strict JSON: {{\"lines\": {{\"<line_id>\": \"<shorter line>\"}}}}.",
                    lang.display_name()
                ),
                user_prompt: format!(
                    "Round {round} VWF overflow tightening for scene '{}'. Shorten each line crisply:\n{}",
                    sc.id,
                    serde_json::to_string_pretty(&prompt_lines)?
                ),
            };

            let resp = invoke_role(&client, &cfg.writer, &prompt, 2048).await?;
            let val = extract_json_payload(&resp.text)?;
            let patched: BTreeMap<String, String> =
                serde_json::from_value(val["lines"].clone()).unwrap_or_default();
            for (k, v) in patched {
                if s2.lines.contains_key(&k) {
                    s2.lines.insert(k, v);
                    lines_shortened += 1;
                }
            }
            s2.attempt += 1;
            s2.model_used = resp.model_used;
            s2.created_at = Utc::now();
            db.submit_step2(s2.clone())?;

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
    })
}
