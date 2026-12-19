use crate::editorial_html::{draft_lines_hash, generate_editorial_html};
use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use gt_context::{
    EditorialSamplePack, FontMetrics, LintConfig, build_editorial_sample, compute_vitality_report,
    lint_scene, route_context, scan_directory, sync_inventory_markdown_only, sync_project_markdown,
    sync_series_markdown,
};
use gt_core::{
    BackupKind, BibleData, CallbackEntry, GlossaryEntry, GoldSample, KnowledgeScope, ProjectDb,
    ProjectMeta, RelationEdge, RoleExecutionMode, SceneState, SeriesDb, SeriesMeta, SourceLang,
    Step1Fidelity, Step2Localization, Step3Audit, Step4Tiebreak, TargetLang, VoiceProfile,
    estimate_project_cost,
};
use gt_llm::{
    ProvidersConfig, RoleTarget, export_stage_batch_jsonl, import_stage_batch_jsonl,
    is_provider_unavailable, run_scene_locked,
};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

static LAST_INV_SYNC: OnceLock<Mutex<BTreeMap<PathBuf, Instant>>> = OnceLock::new();

fn maybe_sync_inventory_debounced(db: &ProjectDb, docs_dir: &Path, force: bool) {
    let map_lock = LAST_INV_SYNC.get_or_init(|| Mutex::new(BTreeMap::new()));
    let now = Instant::now();
    if !force
        && let Ok(guard) = map_lock.lock()
        && let Some(&prev) = guard.get(docs_dir)
        && now.duration_since(prev) < Duration::from_secs(2)
    {
        return;
    }
    if sync_inventory_markdown_only(db, docs_dir).is_ok()
        && let Ok(mut guard) = map_lock.lock()
    {
        guard.insert(docs_dir.to_path_buf(), now);
    }
}
use gt_prisma::{
    BackupSyncResult, create_and_deliver_backup_pack, default_prisma_backup_root, restore_backup_pack,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub fn project_db_path(project_dir: &Path) -> PathBuf {
    project_dir.join(".gametrans").join("project.redb")
}

pub fn providers_cfg_path(project_dir: &Path) -> PathBuf {
    project_dir.join(".gametrans").join("gametrans.toml")
}

pub fn font_metrics_path(project_dir: &Path) -> PathBuf {
    project_dir.join(".gametrans").join("font_widths.json")
}

pub fn load_lint_config(project_dir: &Path, strict_slop: bool) -> LintConfig {
    let font = font_metrics_path(project_dir);
    let parsed_font = fs::read_to_string(&font)
        .ok()
        .and_then(|s| serde_json::from_str::<FontMetrics>(&s).ok());
    let mut cfg = LintConfig {
        font: parsed_font,
        strict_slop_blocking: strict_slop,
        max_crutch_in_window: 3,
        ..Default::default()
    };
    crate::insert_ops::apply_profile_to_lint_cfg(project_dir, &mut cfg);
    cfg
}

pub fn op_series_init(
    series_dir: &Path,
    slug: &str,
    name: &str,
    source_lang: SourceLang,
    target_langs: Vec<TargetLang>,
    description: &str,
) -> Result<Value> {
    let db_path = series_dir.join("series.redb");
    let sdb = SeriesDb::open(&db_path)?;
    let now = Utc::now();
    let meta = SeriesMeta {
        slug: slug.into(),
        name: name.into(),
        source_lang,
        target_langs,
        description: description.into(),
        games: vec![],
        created_at: now,
        updated_at: now,
    };
    sdb.init_meta(&meta)?;
    let docs = sync_series_markdown(&sdb, series_dir)?;
    Ok(json!({
        "series_slug": slug,
        "series_db": db_path.to_string_lossy(),
        "markdown_files": docs
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn op_project_init(
    project_dir: &Path,
    slug: &str,
    name: &str,
    source_lang: SourceLang,
    target_langs: Vec<TargetLang>,
    source_dir: &Path,
    series_db_path: Option<&Path>,
    backup_dir: Option<&Path>,
) -> Result<Value> {
    let db_path = project_db_path(project_dir);
    let db = ProjectDb::open(&db_path)?;
    let docs_dir = project_dir.join("docs").join("traducao");

    let mut series_slug = None;
    let mut series_path_str = None;
    if let Some(sp) = series_db_path {
        let sdb = SeriesDb::open(sp)?;
        if let Some(sm) = sdb.get_meta()? {
            series_slug = Some(sm.slug);
            sdb.register_game(slug)?;
        }
        series_path_str = Some(sp.to_string_lossy().into_owned());
    }

    let now = Utc::now();
    let meta = ProjectMeta {
        slug: slug.into(),
        name: name.into(),
        series_slug: series_slug.clone(),
        series_db_path: series_path_str,
        source_lang,
        target_langs,
        source_dir: source_dir.to_string_lossy().into_owned(),
        docs_dir: docs_dir.to_string_lossy().into_owned(),
        backup_dir: backup_dir.map(|p| p.to_string_lossy().into_owned()),
        creative_direction_approved: false,
        cost_approved: false,
        created_at: now,
        updated_at: now,
    };
    db.save_meta(&meta)?;

    let cfg_path = providers_cfg_path(project_dir);
    if !cfg_path.exists() {
        ProvidersConfig::default().save(&cfg_path)?;
    }
    let docs = sync_project_markdown(&db, &docs_dir)?;

    Ok(json!({
        "project_slug": slug,
        "project_db": db_path.to_string_lossy(),
        "providers_config": cfg_path.to_string_lossy(),
        "series_linked": series_slug,
        "markdown_files": docs
    }))
}

pub fn op_project_scan(project_dir: &Path, source_dir_override: Option<&Path>) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let src_dir = source_dir_override
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&meta.source_dir));

    let report = scan_directory(&src_dir, &meta.target_langs)
        .with_context(|| format!("scanning {}", src_dir.display()))?;
    crate::editorial::track(&db)?;
    let saved_scenes = db.upsert_scenes(&report.scenes)?;
    let reopened = crate::editorial::track(&db)?;
    let saved_graphics = db.upsert_graphic_assets(&report.graphics)?;
    let docs = sync_project_markdown(&db, Path::new(&meta.docs_dir))?;

    Ok(json!({
        "files_scanned": report.files_scanned,
        "scenes_indexed": saved_scenes,
        "reopened": reopened,
        "total_lines": report.total_lines,
        "total_chars": report.total_chars,
        "graphic_assets": saved_graphics,
        "categories": report.categories,
        "markdown_synced": docs
    }))
}

pub fn op_project_sample(project_dir: &Path, max_excerpts: usize) -> Result<EditorialSamplePack> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let scenes = db.list_scenes()?;
    let graphics = db.list_graphic_assets()?;
    Ok(build_editorial_sample(
        &scenes,
        graphics.len(),
        meta.source_lang,
        max_excerpts,
    ))
}

pub fn op_project_status(project_dir: &Path) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    Ok(serde_json::to_value(db.status_summary()?)?)
}

/// Models of the roles that spend API credit. CLI and local roles are free.
fn paid_models(roles: &[&RoleTarget]) -> Vec<String> {
    let mut paid: Vec<_> = roles
        .iter()
        .filter(|r| r.execution_mode() == RoleExecutionMode::ApiCredit)
        .map(|r| r.display_model())
        .collect();
    paid.sort();
    paid.dedup();
    paid
}

const COST_APPROVED_MODELS: &str = "cost_approved_models";

/// Refuse to spend API credit on a model whose cost the user did not approve.
pub fn ensure_cost_approved(db: &ProjectDb, roles: &[&RoleTarget]) -> Result<()> {
    let approved: Vec<String> = db.editorial(COST_APPROVED_MODELS)?.unwrap_or_default();
    let mut missing = paid_models(roles);
    missing.retain(|m| !approved.contains(m));
    if missing.is_empty() {
        return Ok(());
    }
    Err(anyhow!(
        "this spends API credit ({}) and the cost was not approved yet: check `gametrans estimate`, then run `gametrans estimate --approve` (MCP: cost_estimate with approve=true)",
        missing.join(", ")
    ))
}

pub fn op_cost_estimate(project_dir: &Path, approve: bool) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let mut meta = db.get_meta()?;
    let scenes = db.list_scenes()?;
    let cfg = ProvidersConfig::load_or_default(&providers_cfg_path(project_dir))?;
    let roles = [
        &cfg.fast,
        &cfg.writer,
        &cfg.key_writer,
        &cfg.master,
        &cfg.vision_ocr,
        &cfg.image_edit,
    ];
    if approve {
        db.save_editorial(COST_APPROVED_MODELS, &paid_models(&roles))?;
        meta.cost_approved = true;
        meta.updated_at = Utc::now();
        db.save_meta(&meta)?;
    }
    let pricing = cfg.to_pricing_table();
    let est = estimate_project_cost(&scenes, meta.source_lang, &meta.target_langs, &pricing);
    let mut out = serde_json::to_value(est)?;
    out["paid_models"] = json!(paid_models(&roles));
    out["cost_approved"] = json!(ensure_cost_approved(&db, &roles).is_ok());
    Ok(out)
}

pub fn op_providers_config(project_dir: &Path, patch: Option<Value>) -> Result<Value> {
    let path = providers_cfg_path(project_dir);
    let mut cfg = ProvidersConfig::load_or_default(&path)?;
    if let Some(p) = patch {
        if let Some(v) = p.get("fast") {
            cfg.fast = serde_json::from_value::<RoleTarget>(v.clone())?;
        }
        if let Some(v) = p.get("writer") {
            cfg.writer = serde_json::from_value::<RoleTarget>(v.clone())?;
        }
        if let Some(v) = p.get("key_writer") {
            cfg.key_writer = serde_json::from_value::<RoleTarget>(v.clone())?;
        }
        if let Some(v) = p.get("master") {
            cfg.master = serde_json::from_value::<RoleTarget>(v.clone())?;
        }
        if let Some(v) = p.get("vision_ocr") {
            cfg.vision_ocr = serde_json::from_value::<RoleTarget>(v.clone())?;
        }
        if let Some(v) = p.get("image_edit") {
            cfg.image_edit = serde_json::from_value::<RoleTarget>(v.clone())?;
        }
        if let Some(r) = p.get("usd_to_brl").and_then(|x| x.as_f64()) {
            cfg.usd_to_brl = r;
        }
        cfg.save(&path)?;
    }
    Ok(serde_json::to_value(cfg)?)
}

pub fn op_bible_sync(
    project_dir: &Path,
    bible: Option<BibleData>,
    voices: Vec<VoiceProfile>,
    relations: Vec<RelationEdge>,
    callbacks: Vec<CallbackEntry>,
    to_series: bool,
    allow_override_locked: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let mut reopened = crate::editorial::track(&db)?;
    let meta = db.get_meta()?;

    if to_series {
        let sdb = db
            .open_linked_series()?
            .ok_or_else(|| anyhow!("project is not linked to a series"))?;
        if let Some(b) = bible {
            sdb.save_bible(&b)?;
        }
        for v in voices {
            sdb.write_voice(v, allow_override_locked)?;
        }
        for r in relations {
            sdb.upsert_relation(r)?;
        }
        for c in callbacks {
            sdb.upsert_callback(c)?;
        }
        let series_dir = sdb.path().parent().unwrap_or(Path::new("."));
        let sdocs = sync_series_markdown(&sdb, series_dir)?;
        // Drop series DB handle before merged_knowledge() re-opens it inside sync_project_markdown.
        drop(sdb);
        reopened.extend(crate::editorial::track(&db)?);
        let pdocs = sync_project_markdown(&db, Path::new(&meta.docs_dir))?;
        return Ok(json!({"reopened":reopened,  "scope": "series", "series_docs": sdocs, "project_docs": pdocs }));
    }

    if let Some(b) = bible {
        db.save_bible(&b)?;
    }
    for v in voices {
        db.upsert_voice(v, allow_override_locked)?;
    }
    for r in relations {
        db.upsert_relation(r)?;
    }
    for c in callbacks {
        db.upsert_callback(c)?;
    }
    reopened.extend(crate::editorial::track(&db)?);
    let docs = sync_project_markdown(&db, Path::new(&meta.docs_dir))?;
    Ok(json!({"reopened":reopened,  "scope": "game", "project_docs": docs }))
}

pub fn op_glossary_upsert(
    project_dir: &Path,
    entries: Vec<GlossaryEntry>,
    allow_override_locked: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let mut reopened = crate::editorial::track(&db)?;
    let meta = db.get_meta()?;
    let mut inserted = 0usize;
    for mut e in entries {
        if e.scope == KnowledgeScope::Series
            && let Some(sdb) = db.open_linked_series()?
        {
            sdb.write_glossary(e, allow_override_locked)?;
            inserted += 1;
            continue;
        }
        e.scope = KnowledgeScope::Game;
        db.upsert_glossary(e, allow_override_locked)?;
        inserted += 1;
    }
    reopened.extend(crate::editorial::track(&db)?);
    let docs = sync_project_markdown(&db, Path::new(&meta.docs_dir))?;
    Ok(json!({"reopened":reopened,  "upserted": inserted, "markdown_synced": docs }))
}

pub fn op_promote_to_series(
    project_dir: &Path,
    terms: &[String],
    speakers: &[String],
    lock: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let mut reopened = crate::editorial::track(&db)?;
    let meta = db.get_meta()?;
    let mut promoted_terms = Vec::new();
    let mut promoted_voices = Vec::new();
    for t in terms {
        let e = db.promote_glossary_to_series(t, lock)?;
        promoted_terms.push(e.source);
    }
    for s in speakers {
        let v = db.promote_voice_to_series(s, lock)?;
        promoted_voices.push(v.speaker_id);
    }
    if let Some(sdb) = db.open_linked_series()? {
        let sdir = sdb.path().parent().unwrap_or(Path::new("."));
        let _ = sync_series_markdown(&sdb, sdir);
    }
    reopened.extend(crate::editorial::track(&db)?);
    let _ = sync_project_markdown(&db, Path::new(&meta.docs_dir));
    Ok(json!({"reopened":reopened,
        "promoted_terms": promoted_terms,
        "promoted_voices": promoted_voices,
        "locked": lock
    }))
}

pub fn op_gold_samples(project_dir: &Path, upsert: Vec<GoldSample>) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let mut reopened = crate::editorial::track(&db)?;
    for g in upsert {
        db.upsert_gold_sample(g)?;
    }
    reopened.extend(crate::editorial::track(&db)?);
    let all = db.list_gold_samples()?;
    Ok(json!({"reopened":reopened,  "count": all.len(), "gold_samples": all }))
}

pub fn op_scene_context(project_dir: &Path, scene_id: &str) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let scene = db.get_scene(scene_id)?;
    let all = db.list_scenes()?;
    let s1 = db.get_step1(&scene.id)?;
    let knowledge = db.merged_knowledge()?;
    let pack = route_context(&db, &all, &scene, &knowledge, s1.as_ref())?;
    let mut val = serde_json::to_value(pack)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("category".into(), serde_json::to_value(scene.category)?);
        obj.insert("is_key_scene".into(), serde_json::Value::Bool(scene.is_key_scene));
        obj.insert("lines".into(), serde_json::to_value(&scene.lines)?);
        if let Some(hints) = crate::insert_ops::scene_insertion_hints(project_dir, &scene) {
            obj.insert("insertion_hints".into(), hints);
        }
    }
    Ok(val)
}

/// Pull the next scene needing work along with its exact required step and surgical context.
fn with_insertion_hints(project_dir: &Path, sc: &gt_core::Scene, mut val: Value) -> Value {
    if let Some(hints) = crate::insert_ops::scene_insertion_hints(project_dir, sc)
        && let Some(obj) = val.as_object_mut()
    {
        obj.insert("insertion_hints".into(), hints);
    }
    val
}

#[derive(Clone, Debug, Default)]
pub struct SceneNextOptions<'a> {
    pub lang_filter: Option<TargetLang>,
    pub scene_id: Option<&'a str>,
    pub agent_id: Option<&'a str>,
    pub lease_secs: Option<u64>,
    pub exclude_scenes: Vec<String>,
    pub limit: usize,
}

#[allow(dead_code)]
pub fn op_scene_next(project_dir: &Path, lang_filter: Option<TargetLang>) -> Result<Value> {
    op_scene_next_ext(
        project_dir,
        SceneNextOptions {
            lang_filter,
            limit: 1,
            ..Default::default()
        },
    )
}

pub fn op_scene_next_ext(project_dir: &Path, opts: SceneNextOptions<'_>) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let scenes = db.list_scenes()?;
    let knowledge = db.merged_knowledge()?;
    let langs: Vec<TargetLang> = match opts.lang_filter {
        Some(l) => vec![l],
        None => meta.target_langs.clone(),
    };
    let max_items = opts.limit.max(1);
    let want_lease = opts.agent_id.is_some() || opts.lease_secs.unwrap_or(0) > 0;
    let effective_agent = opts.agent_id.unwrap_or("mcp_agent");
    let ttl = opts.lease_secs.unwrap_or(300).max(5);

    let try_take_task = |task_key: &str,
                         scene_id: &str,
                         step: &str,
                         tlang: Option<TargetLang>,
                         mut payload: Value|
     -> Result<Option<Value>> {
        if db.is_leased_by_other(task_key, opts.agent_id)? {
            return Ok(None);
        }
        if want_lease {
            let Some(lease) =
                db.try_claim_lease(task_key, scene_id, step, tlang, effective_agent, ttl)?
            else {
                return Ok(None);
            };
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("lease".into(), serde_json::to_value(lease)?);
            }
        }
        Ok(Some(payload))
    };

    let mut picked: Vec<Value> = Vec::new();

    for sc in &scenes {
        if picked.len() >= max_items {
            break;
        }
        if let Some(wanted) = opts.scene_id
            && sc.id != wanted
        {
            continue;
        }
        if opts.exclude_scenes.iter().any(|x| x == &sc.id) {
            continue;
        }

        if db.get_step1(&sc.id)?.is_none() {
            let tkey = format!("{}|step1", sc.id);
            let ctx = route_context(&db, &scenes, sc, &knowledge, None)?;
            let item = with_insertion_hints(
                project_dir,
                sc,
                json!({
                    "next_step": "step1",
                    "source_lang": meta.source_lang,
                    "editorial_direction": gt_llm::analysis_direction(meta.source_lang),
                    "recommended_role": "writer",
                    "scene": sc,
                    "context": ctx
                }),
            );
            if let Some(claimed) = try_take_task(&tkey, &sc.id, "step1", None, item)? {
                picked.push(claimed);
            }
            continue;
        }

        let s1 = db.get_step1(&sc.id)?.unwrap();
        let ctx = route_context(&db, &scenes, sc, &knowledge, Some(&s1))?;
        for &lang in &langs {
            if picked.len() >= max_items {
                break;
            }
            let st = sc
                .state_by_lang
                .get(&lang)
                .copied()
                .unwrap_or(SceneState::Pending);
            match st {
                SceneState::Pending | SceneState::Step1Done | SceneState::LintFailed => {
                    let tkey = format!("{}|step2|{}", sc.id, lang.as_str());
                    let lint = db.get_lint(&sc.id, lang)?;
                    let previous = db.get_step2(&sc.id, lang)?;
                    let archived: Option<Step2Localization> =
                        db.editorial(&format!("previous/{}|{}", sc.id, lang.as_str()))?;
                    let rejection = db
                        .get_step3(&sc.id, lang)?
                        .filter(|a| !a.approved && !a.has_real_conflict);
                    let use_key = gt_llm::scene_needs_key_writer(sc, Some(&s1));
                    let item = with_insertion_hints(
                        project_dir,
                        sc,
                        json!({
                            "next_step": "step2",
                            "editorial_direction": gt_llm::editorial_direction(lang),
                            "previous_step2": previous.or(archived),
                            "previous_audit": rejection,
                            "target_lang": lang,
                            "recommended_role": if use_key { "key_writer" } else { "writer" },
                            "scene": sc,
                            "step1": s1,
                            "previous_lint": lint,
                            "context": ctx
                        }),
                    );
                    if let Some(claimed) = try_take_task(&tkey, &sc.id, "step2", Some(lang), item)? {
                        picked.push(claimed);
                    }
                }
                SceneState::Step2Done | SceneState::LintPassed => {
                    let s2 = db.get_step2(&sc.id, lang)?;
                    let draft = s2.as_ref().context("missing Step 2")?;
                    let key = gt_context::blind_key(draft);
                    let feedback: Option<String> = db.editorial(&key)?;
                    if knowledge.editorial.blind_review && feedback.is_none() {
                        let tkey = format!("{}|blind|{}", sc.id, lang.as_str());
                        let item = json!({
                            "next_step": "blind",
                            "scene_id": sc.id,
                            "target_lang": lang,
                            "task": gt_context::BLIND_TASK,
                            "draft_id": key,
                            "reading": gt_context::blind_lines(sc, draft)
                        });
                        if let Some(claimed) =
                            try_take_task(&tkey, &sc.id, "blind", Some(lang), item)?
                        {
                            picked.push(claimed);
                        }
                        continue;
                    }
                    let tkey = format!("{}|step3|{}", sc.id, lang.as_str());
                    let use_key = gt_llm::scene_needs_key_writer(sc, Some(&s1));
                    let sibling_draft = if use_key {
                        let other = match lang {
                            TargetLang::En => TargetLang::PtBr,
                            TargetLang::PtBr => TargetLang::En,
                        };
                        db.get_step2(&sc.id, other)?
                    } else {
                        None
                    };
                    let item = with_insertion_hints(
                        project_dir,
                        sc,
                        json!({
                            "next_step": "step3",
                            "blind_feedback": feedback,
                            "editorial_direction": gt_llm::editorial_direction(lang),
                            "lint": db.get_lint(&sc.id, lang)?,
                            "target_lang": lang,
                            "recommended_role": if use_key { "key_writer" } else { "fast" },
                            "sibling_parity_draft": sibling_draft,
                            "scene": sc,
                            "step1": s1,
                            "step2": s2,
                            "context": ctx
                        }),
                    );
                    if let Some(claimed) = try_take_task(&tkey, &sc.id, "step3", Some(lang), item)? {
                        picked.push(claimed);
                    }
                }
                SceneState::Step4Conflict => {
                    if db
                        .get_step4(&sc.id, lang)?
                        .is_some_and(|v| v.needs_user_decision)
                    {
                        continue;
                    }
                    let tkey = format!("{}|step4|{}", sc.id, lang.as_str());
                    let s2 = db.get_step2(&sc.id, lang)?;
                    let s3 = db.get_step3(&sc.id, lang)?;
                    let item = with_insertion_hints(
                        project_dir,
                        sc,
                        json!({
                            "next_step": "step4",
                            "editorial_direction": gt_llm::editorial_direction(lang),
                            "target_lang": lang,
                            "recommended_role": "2x_key_writer_1x_master",
                            "scene": sc,
                            "step1": s1,
                            "step2": s2,
                            "step3": s3,
                            "previous_tiebreak": db.get_step4(&sc.id, lang)?,
                            "context": ctx
                        }),
                    );
                    if let Some(claimed) = try_take_task(&tkey, &sc.id, "step4", Some(lang), item)? {
                        picked.push(claimed);
                    }
                }
                SceneState::Step3Done | SceneState::Reviewed | SceneState::Audited => {}
            }
        }
    }

    if picked.is_empty() {
        maybe_sync_inventory_debounced(&db, Path::new(&meta.docs_dir), true);
        return Ok(json!({
            "next_step": "global_pass_ready",
            "message": "All unlocked scenes completed Steps 1-3 (and 4 if needed)."
        }));
    }
    if max_items == 1 {
        return Ok(picked.into_iter().next().unwrap());
    }
    let mut head = picked[0].clone();
    if let Some(obj) = head.as_object_mut() {
        obj.insert("batch_count".into(), json!(picked.len()));
        obj.insert("batch_items".into(), json!(picked));
    }
    Ok(head)
}

/// Submit Step 1, Step 2 (automatically runs 0-token Rust Lint!), Step 3, or Step 4.
pub fn op_scene_submit_step(project_dir: &Path, step: &str, payload: Value) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    match step {
        "step1" => {
            let s1: Step1Fidelity = serde_json::from_value(payload)?;
            let sc = db.submit_step1(s1)?;
            maybe_sync_inventory_debounced(&db, Path::new(&meta.docs_dir), false);
            Ok(json!({ "accepted": "step1", "scene_id": sc.id, "states": sc.state_by_lang }))
        }
        "step2" => {
            let s2: Step2Localization = serde_json::from_value(payload)?;
            let sc = db.submit_step2(s2.clone())?;
            let knowledge = db.merged_knowledge()?;
            let recent = db.recent_crutch_counts(s2.target_lang, sc.order_index, 12)?;
            let lint_cfg = load_lint_config(project_dir, false);
            let (report, crutch_log) =
                lint_scene(&sc, s2.target_lang, &s2.lines, &knowledge, &recent, &lint_cfg);
            let sc_after = db.record_lint(report.clone())?;
            db.record_crutch_hits(&crutch_log)?;
            maybe_sync_inventory_debounced(&db, Path::new(&meta.docs_dir), false);
            Ok(json!({
                "accepted": "step2",
                "scene_id": sc_after.id,
                "target_lang": s2.target_lang,
                "state": sc_after.state_by_lang.get(&s2.target_lang),
                "lint": report
            }))
        }
        "step3" => {
            let s3: Step3Audit = serde_json::from_value(payload)?;
            if db.merged_knowledge()?.editorial.blind_review {
                let draft=db.get_step2(&s3.scene_id,s3.target_lang)?.context("missing Step 2")?;
                anyhow::ensure!(db.editorial::<String>(&gt_context::blind_key(&draft))?.is_some(),"submit editorial feedback for this draft first");
            }
            let lang = s3.target_lang;
            let sc = db.submit_step3(s3)?;
            maybe_sync_inventory_debounced(&db, Path::new(&meta.docs_dir), false);
            Ok(json!({
                "accepted": "step3",
                "scene_id": sc.id,
                "target_lang": lang,
                "state": sc.state_by_lang.get(&lang)
            }))
        }
        "step4" => {
            let s4: Step4Tiebreak = serde_json::from_value(payload)?;
            let lang = s4.target_lang;
            let knowledge = db.merged_knowledge()?;
            let recent = db.recent_crutch_counts(lang, db.get_scene(&s4.scene_id)?.order_index, 12)?;
            let cfg = load_lint_config(project_dir, false);
            let sc = db.submit_step4(s4, |scene, draft| {
                lint_scene(scene, lang, &draft.lines, &knowledge, &recent, &cfg)
            })?;
            maybe_sync_inventory_debounced(&db, Path::new(&meta.docs_dir), false);
            Ok(json!({
                "accepted": "step4",
                "scene_id": sc.id,
                "target_lang": lang,
                "state": sc.state_by_lang.get(&lang)
            }))
        }
        "mark_audited" => {
            let scene_id = payload["scene_id"]
                .as_str()
                .ok_or_else(|| anyhow!("missing scene_id"))?;
            let lang: TargetLang = serde_json::from_value(payload["target_lang"].clone())?;
            let sc = db.mark_audited(scene_id, lang)?;
            maybe_sync_inventory_debounced(&db, Path::new(&meta.docs_dir), true);
            Ok(json!({ "accepted": "mark_audited", "scene_id": sc.id, "state": sc.state_by_lang.get(&lang) }))
        }
        other => Err(anyhow!("unknown step '{other}'; expected step1|step2|step3|step4|mark_audited")),
    }
}

pub fn op_text_lint(
    project_dir: &Path,
    scene_id: Option<&str>,
    lang: TargetLang,
    strict_slop: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let knowledge = db.merged_knowledge()?;
    let lint_cfg = load_lint_config(project_dir, strict_slop);
    let scenes = match scene_id {
        Some(id) => vec![db.get_scene(id)?],
        None => db.list_scenes()?,
    };

    let mut reports = Vec::new();
    let mut total_errors = 0usize;
    let mut total_warnings = 0usize;

    for sc in scenes {
        let Some(s2) = db.get_step2(&sc.id, lang)? else {
            continue;
        };
        let recent = db.recent_crutch_counts(lang, sc.order_index, 12)?;
        let (rep, log) = lint_scene(&sc, lang, &s2.lines, &knowledge, &recent, &lint_cfg);
        total_errors += rep.hard_errors.len();
        total_warnings += rep.style_warnings.len();
        db.record_lint(rep.clone())?;
        db.record_crutch_hits(&log)?;
        if !rep.passed || !rep.style_warnings.is_empty() || scene_id.is_some() {
            reports.push(rep);
        }
    }

    Ok(json!({
        "target_lang": lang,
        "total_hard_errors": total_errors,
        "total_style_warnings": total_warnings,
        "reports": reports
    }))
}

pub fn op_vitality_report(project_dir: &Path, lang: TargetLang) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let scenes = db.list_scenes()?;
    let mut s1_map = BTreeMap::new();
    let mut s2_map = BTreeMap::new();
    for sc in &scenes {
        if let Some(s1) = db.get_step1(&sc.id)? {
            s1_map.insert(sc.id.clone(), s1);
        }
        if let Some(s2) = db.get_step2(&sc.id, lang)? {
            s2_map.insert(sc.id.clone(), s2);
        }
    }
    let report = compute_vitality_report(&scenes, &s1_map, &s2_map, lang);
    Ok(serde_json::to_value(report)?)
}

#[allow(dead_code)]
pub async fn op_batch_run(
    project_dir: &Path,
    mode: &str,
    stage: Option<&str>,
    limit_scenes: usize,
) -> Result<Value> {
    op_batch_run_ext(project_dir, mode, stage, limit_scenes, None).await
}

pub async fn op_batch_run_ext(
    project_dir: &Path,
    mode: &str,
    stage: Option<&str>,
    limit_scenes: usize,
    jsonl_path: Option<&Path>,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let cfg = ProvidersConfig::load_or_default(&providers_cfg_path(project_dir))?;

    if mode == "export_jsonl" {
        let st = stage.unwrap_or("step1");
        let out = jsonl_path.map(PathBuf::from).unwrap_or_else(|| {
            project_dir
                .join(".gametrans")
                .join("batches")
                .join(format!("{}_{st}.jsonl", meta.slug))
        });
        let summary = export_stage_batch_jsonl(&db, &cfg, st, &out)?;
        return Ok(serde_json::to_value(summary)?);
    }

    if mode == "import_jsonl" {
        let st = stage.unwrap_or("step1");
        let inp = jsonl_path.map(PathBuf::from).unwrap_or_else(|| {
            project_dir
                .join(".gametrans")
                .join("batches")
                .join(format!("{}_{st}_output.jsonl", meta.slug))
        });
        let lint_cfg = load_lint_config(project_dir, false);
        let summary = import_stage_batch_jsonl(&db, &lint_cfg, &inp)?;
        let _ = sync_inventory_markdown_only(&db, Path::new(&meta.docs_dir));
        return Ok(serde_json::to_value(summary)?);
    }

    ensure_cost_approved(&db, &[&cfg.fast, &cfg.writer, &cfg.key_writer, &cfg.master])?;

    let lint_cfg = load_lint_config(project_dir, false);
    let mut queue = Vec::new();
    let mut awaiting_user = Vec::new();
    for sc in db.list_scenes()? {
        let mut open = false;
        let mut waiting = false;
        for &lang in &meta.target_langs {
            match sc.state_by_lang.get(&lang) {
                Some(SceneState::Reviewed | SceneState::Audited) => {}
                Some(SceneState::Step4Conflict)
                    if db.get_step4(&sc.id, lang)?.is_some_and(|v| v.needs_user_decision) =>
                {
                    waiting = true;
                }
                _ => open = true,
            }
        }
        if open {
            let last_attempt: i64 = db.editorial(&batch_attempt_key(&sc.id))?.unwrap_or(0);
            queue.push((last_attempt, sc.id));
        } else if waiting {
            awaiting_user.push(sc.id);
        }
    }
    // Story order, but scenes an earlier run could not finish go last, so they never hold the rest.
    queue.sort_by_key(|(last_attempt, _)| *last_attempt);

    let mut results = Vec::new();
    let mut failed = Vec::new();
    let mut stopped_early = false;
    for (_, id) in queue.into_iter().take(limit_scenes.max(1)) {
        db.save_editorial(&batch_attempt_key(&id), &Utc::now().timestamp_millis())?;
        match run_scene_locked(&db, &cfg, &lint_cfg, &id, &meta.target_langs, 2).await {
            Ok(r) => results.push(r),
            Err(err) => {
                failed.push(json!({ "scene_id": id, "error": format!("{err:#}") }));
                if is_provider_unavailable(&err) {
                    stopped_early = true;
                    break;
                }
            }
        }
    }
    let _ = sync_project_markdown(&db, Path::new(&meta.docs_dir));
    if results.is_empty() && !failed.is_empty() {
        return Err(anyhow!("no scene could be processed: {}", serde_json::to_string(&failed)?));
    }
    Ok(json!({
        "processed_scenes": results.len(),
        "results": results,
        "failed_scenes": failed,
        "stopped_early": stopped_early,
        "awaiting_user_decision": awaiting_user
    }))
}

fn batch_attempt_key(scene_id: &str) -> String {
    format!("batch_attempt/{scene_id}")
}

pub fn op_review_editorial_html(
    project_dir: &Path,
    only_key_or_conflicts: bool,
    limit: usize,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let out = Path::new(&meta.docs_dir).join(format!("revisao_editorial_{}.html", meta.slug));
    let (path, count) = generate_editorial_html(&db, &out, only_key_or_conflicts, limit)?;
    Ok(json!({ "html_path": path, "scenes_included": count }))
}

/// Parse an optional `target_lang` string (`"en"` | `"pt-BR"`), rejecting non-empty invalid values.
pub fn parse_opt_target_lang(raw: Option<&str>) -> Result<Option<TargetLang>> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    TargetLang::parse(s)
        .map(Some)
        .ok_or_else(|| anyhow!("invalid target_lang '{s}' (use en|pt-BR)"))
}

/// Import human editorial decisions from `revisao_editorial_<slug>.tsv` (supports both per-lang 5-col
/// TSV with anti-stale `draft_hash` and legacy 3-col TSV).
pub fn op_review_editorial_import_tsv(
    project_dir: &Path,
    tsv_path: &Path,
    filter_lang: Option<TargetLang>,
) -> Result<Value> {
    let raw = fs::read_to_string(tsv_path)
        .with_context(|| format!("reading editorial review TSV {}", tsv_path.display()))?;
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let knowledge = db.merged_knowledge()?;
    let lint_cfg = load_lint_config(project_dir, false);

    let mut lines = raw.lines();
    let Some(header) = lines.next() else {
        return Ok(json!({
            "approved_count": 0,
            "rejected_count": 0,
            "pending_skipped": 0,
            "ignored_rows": []
        }));
    };
    let headers: Vec<String> = header
        .trim_start_matches('\u{feff}')
        .split('\t')
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let col = |names: &[&str]| headers.iter().position(|h| names.iter().any(|n| h == n));
    let idx_scene = col(&["scene_id", "cena", "id"]).unwrap_or(0);
    let idx_lang = col(&["target_lang", "lang", "idioma"]);
    let idx_status = col(&["status", "decisao"]).unwrap_or(1);
    let idx_hash = col(&["draft_hash", "hash"]);
    let idx_reason = col(&["justificativa", "reason", "feedback", "nota"]).unwrap_or(headers.len().saturating_sub(1));

    let mut approved_count = 0usize;
    let mut rejected_count = 0usize;
    let mut pending_skipped = 0usize;
    let mut ignored_rows = Vec::new();

    for (row_no, row) in lines.enumerate() {
        if row.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = row.split('\t').collect();
        let scene_id = cols.get(idx_scene).copied().unwrap_or("").trim();
        let status = cols.get(idx_status).copied().unwrap_or("").trim().to_ascii_lowercase();
        let expected_hash = idx_hash.and_then(|i| cols.get(i)).copied().unwrap_or("").trim();
        let reason = cols.get(idx_reason).copied().unwrap_or("").trim();

        if scene_id.is_empty() {
            ignored_rows.push(json!({ "row": row_no + 2, "reason": "missing_scene_id" }));
            continue;
        }
        if matches!(status.as_str(), "" | "pending" | "pendente") {
            pending_skipped += 1;
            continue;
        }
        let Ok(sc) = db.get_scene(scene_id) else {
            ignored_rows.push(json!({ "row": row_no + 2, "scene_id": scene_id, "reason": "unknown_scene" }));
            continue;
        };

        let target_langs: Vec<TargetLang> = if let Some(il) = idx_lang {
            let lstr = cols.get(il).copied().unwrap_or("").trim();
            match TargetLang::parse(lstr) {
                Some(parsed) => {
                    if let Some(fl) = filter_lang
                        && fl != parsed
                    {
                        ignored_rows.push(json!({
                            "row": row_no + 2,
                            "scene_id": scene_id,
                            "target_lang": lstr,
                            "reason": "filtered_other_lang"
                        }));
                        continue;
                    }
                    vec![parsed]
                }
                None => {
                    ignored_rows.push(json!({
                        "row": row_no + 2,
                        "scene_id": scene_id,
                        "target_lang": lstr,
                        "reason": "invalid_target_lang"
                    }));
                    continue;
                }
            }
        } else {
            match filter_lang {
                Some(fl) => vec![fl],
                None => meta.target_langs.clone(),
            }
        };

        for lang in target_langs {
            let Some(s2) = db.get_step2(scene_id, lang)? else {
                ignored_rows.push(json!({
                    "row": row_no + 2,
                    "scene_id": scene_id,
                    "target_lang": lang,
                    "reason": "missing_step2_draft"
                }));
                continue;
            };
            let cur_hash = draft_lines_hash(&s2);
            if !expected_hash.is_empty() && expected_hash != cur_hash {
                ignored_rows.push(json!({
                    "row": row_no + 2,
                    "scene_id": scene_id,
                    "target_lang": lang,
                    "reason": "stale_draft_changed_since_html"
                }));
                continue;
            }

            if matches!(status.as_str(), "aprovado" | "approved" | "ok") {
                if db.get_step1(scene_id)?.is_none() {
                    ignored_rows.push(json!({
                        "row": row_no + 2,
                        "scene_id": scene_id,
                        "target_lang": lang,
                        "reason": "missing_step1"
                    }));
                    continue;
                }
                let recent = db.recent_crutch_counts(lang, sc.order_index, 12)?;
                let (rep, clog) = lint_scene(&sc, lang, &s2.lines, &knowledge, &recent, &lint_cfg);
                db.record_lint(rep.clone())?;
                db.record_crutch_hits(&clog)?;
                if !rep.passed {
                    ignored_rows.push(json!({
                        "row": row_no + 2,
                        "scene_id": scene_id,
                        "target_lang": lang,
                        "reason": "lint_failed",
                        "hard_errors": rep.hard_errors.len()
                    }));
                    continue;
                }
                let apply_res: Result<()> = (|| {
                    let cur_state = db
                        .get_scene(scene_id)?
                        .state_by_lang
                        .get(&lang)
                        .copied()
                        .unwrap_or(SceneState::Pending);
                    if !matches!(cur_state, SceneState::Reviewed | SceneState::Audited) {
                        if matches!(
                            cur_state,
                            SceneState::Step4Conflict | SceneState::Step1Done
                        ) {
                            // Clear prior conflict or Step 3 rejection by advancing the human-approved draft.
                            let mut s2_clean = s2.clone();
                            s2_clean.attempt += 1;
                            db.submit_step2(s2_clean)?;
                            db.record_lint(rep)?;
                        }
                        db.submit_step3(Step3Audit {
                            scene_id: scene_id.to_string(),
                            target_lang: lang,
                            approved: true,
                            has_real_conflict: false,
                            issues: vec![],
                            summary: if reason.is_empty() {
                                "Approved via editorial HTML TSV.".into()
                            } else {
                                reason.to_string()
                            },
                            model_used: "human_editorial_tsv".into(),
                            created_at: Utc::now(),
                        })?;
                    }
                    db.mark_audited(scene_id, lang)?;
                    Ok(())
                })();
                match apply_res {
                    Ok(()) => approved_count += 1,
                    Err(e) => ignored_rows.push(json!({
                        "row": row_no + 2,
                        "scene_id": scene_id,
                        "target_lang": lang,
                        "reason": format!("gate_error:{e}")
                    })),
                }
            } else if matches!(status.as_str(), "recusado" | "ajustar" | "rejected") {
                match db.reject_for_editorial_revision(scene_id, lang, reason, "human_editorial_tsv") {
                    Ok(_) => rejected_count += 1,
                    Err(e) => ignored_rows.push(json!({
                        "row": row_no + 2,
                        "scene_id": scene_id,
                        "target_lang": lang,
                        "reason": format!("reject_error:{e}")
                    })),
                }
            } else {
                ignored_rows.push(json!({
                    "row": row_no + 2,
                    "scene_id": scene_id,
                    "target_lang": lang,
                    "reason": format!("unknown_status:{status}")
                }));
            }
        }
    }

    let _ = sync_inventory_markdown_only(&db, Path::new(&meta.docs_dir));
    Ok(json!({
        "tsv_path": tsv_path.to_string_lossy(),
        "approved_count": approved_count,
        "rejected_count": rejected_count,
        "pending_skipped": pending_skipped,
        "ignored_rows": ignored_rows
    }))
}

/// Export finalized translation packs (EN & PT-BR JSON + Markdown docs) and auto-backup via Prisma!
/// Only reviewed or audited scenes go out, unless `include_drafts`; the others come back in `left_out`.
pub fn op_export_translation_pack(
    project_dir: &Path,
    out_dir: Option<&Path>,
    auto_backup_prisma: bool,
    include_drafts: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let export_root = out_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| project_dir.join("dist").join("traducao"));
    fs::create_dir_all(&export_root)?;

    let scenes = db.list_scenes()?;
    let mut exported_files = Vec::new();
    let mut exported_scenes = BTreeMap::new();
    let mut left_out = BTreeMap::new();

    for &lang in &meta.target_langs {
        let mut by_scene = BTreeMap::new();
        let mut drafts = Vec::new();
        for sc in &scenes {
            let Some(s2) = db.get_step2(&sc.id, lang)? else {
                continue;
            };
            let reviewed = matches!(
                sc.state_by_lang.get(&lang),
                Some(SceneState::Reviewed | SceneState::Audited)
            );
            if reviewed || include_drafts {
                by_scene.insert(sc.id.clone(), s2.lines);
            } else {
                drafts.push(sc.id.clone());
            }
        }
        exported_scenes.insert(lang.as_str(), by_scene.len());
        left_out.insert(lang.as_str(), drafts);
        let file_path = export_root.join(format!("{}_{}.json", meta.slug, lang.as_str()));
        fs::write(&file_path, serde_json::to_string_pretty(&by_scene)?)?;
        exported_files.push(file_path.to_string_lossy().into_owned());
    }

    let docs = sync_project_markdown(&db, Path::new(&meta.docs_dir))?;
    let prev = db
        .list_backups()?
        .into_iter()
        .rev()
        .find(|r| r.kind == BackupKind::Translation);
    // Drop `ProjectDb` so Windows releases the exclusive redb lock before zipping `project.redb`!
    drop(db);

    let mut backup: Option<BackupSyncResult> = None;

    if auto_backup_prisma {
        let mut include = vec![
            project_db_path(project_dir),
            PathBuf::from(&meta.docs_dir),
            export_root.clone(),
        ];
        if let Some(ref sp) = meta.series_db_path {
            let p = PathBuf::from(sp);
            if let Some(sdir) = p.parent() {
                include.push(sdir.to_path_buf());
            }
        }
        let dest_root = meta
            .backup_dir
            .as_ref()
            .map(PathBuf::from)
            .unwrap_or_else(default_prisma_backup_root);
        let res = create_and_deliver_backup_pack(
            &meta.slug,
            BackupKind::Translation,
            project_dir,
            &include,
            &dest_root,
            prev,
            false,
        )?;
        if !res.skipped_unchanged {
            let db2 = ProjectDb::open(project_db_path(project_dir))?;
            db2.record_backup(&res.receipt)?;
        }
        backup = Some(res);
    }

    Ok(json!({
        "export_dir": export_root.to_string_lossy(),
        "exported_files": exported_files,
        "exported_scenes": exported_scenes,
        "left_out": left_out,
        "docs_synced": docs,
        "prisma_backup": backup
    }))
}

pub fn op_backup_sync(
    project_dir: &Path,
    kind: BackupKind,
    extra_paths: &[PathBuf],
    dest_override: Option<&Path>,
    force: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let prev = db
        .list_backups()?
        .into_iter()
        .rev()
        .find(|r| r.kind == kind);
    drop(db);

    let mut include = vec![PathBuf::from(&meta.docs_dir)];
    match kind {
        BackupKind::Full => include.push(project_dir.join(".gametrans")),
        BackupKind::Textures => {
            include.push(project_db_path(project_dir));
            include.extend(crate::tex_ops::texture_backup_paths(project_dir)?);
        }
        BackupKind::Translation | BackupKind::Series => include.push(project_db_path(project_dir)),
    }
    let dist_dir = project_dir.join("dist");
    if dist_dir.exists() {
        include.push(dist_dir);
    }
    if matches!(kind, BackupKind::Series | BackupKind::Full)
        && let Some(ref sp) = meta.series_db_path
        && let Some(sdir) = Path::new(sp).parent()
    {
        include.push(sdir.to_path_buf());
    }
    include.extend(extra_paths.iter().cloned());

    let dest_root = dest_override
        .map(PathBuf::from)
        .or_else(|| meta.backup_dir.as_ref().map(PathBuf::from))
        .unwrap_or_else(default_prisma_backup_root);

    let res =
        create_and_deliver_backup_pack(&meta.slug, kind, project_dir, &include, &dest_root, prev, force)?;
    if !res.skipped_unchanged {
        let db2 = ProjectDb::open(project_db_path(project_dir))?;
        db2.record_backup(&res.receipt)?;
    }
    Ok(serde_json::to_value(res)?)
}

/// Verify a backup pack and unpack it into a new folder.
pub fn op_backup_restore(pack: &Path, out_dir: &Path) -> Result<Value> {
    let report = restore_backup_pack(pack, out_dir)?;
    let mut out = serde_json::to_value(report)?;
    let db_path = project_db_path(out_dir);
    if db_path.is_file() {
        // The database stores absolute paths, so the folder only works as a project in its old place.
        let docs_dir = PathBuf::from(ProjectDb::open(&db_path)?.get_meta()?.docs_dir);
        let original = docs_dir.ancestors().nth(2).unwrap_or(&docs_dir).to_path_buf();
        let here = std::fs::canonicalize(out_dir)?;
        if std::fs::canonicalize(&original).ok() != Some(here) {
            out["warning"] = json!(format!(
                "this project lived in {}: move the restored folder there before using it, its images are recorded with that path",
                original.display()
            ));
        }
    } else {
        out["warning"] = json!("pack without .gametrans/project.redb (older format): put each file back by hand");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gt_core::{Scene, SceneCategory, SceneLine};
    use gt_llm::ApiProvider;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::{TempDir, tempdir};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// OpenAI-compatible server that answers with `replies` in order, then repeats the last one.
    async fn mock_api(replies: Vec<&'static str>) -> (String, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut req = Vec::new();
                let mut buf = [0u8; 8192];
                loop {
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    req.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&req).to_ascii_lowercase();
                    let done = text.split_once("\r\n\r\n").is_some_and(|(head, body)| {
                        let len = head.split("content-length: ").nth(1).and_then(|v| v.lines().next()?.parse().ok());
                        body.len() >= len.unwrap_or(0usize)
                    });
                    if n == 0 || done {
                        break;
                    }
                }
                let i = seen.fetch_add(1, Ordering::SeqCst).min(replies.len() - 1);
                let body = json!({ "choices": [{ "message": { "content": replies[i] } }] }).to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        (url, calls)
    }

    fn project(url: &str, is_local: bool) -> TempDir {
        let dir = tempdir().unwrap();
        let p = dir.path();
        op_project_init(p, "t", "T", SourceLang::Ja, vec![TargetLang::En], &p.join("src"), None, None).unwrap();
        let role = RoleTarget::Api {
            provider: ApiProvider::OpenAiCompat,
            model: "mock".into(),
            api_key_env: "GAMETRANS_TEST_KEY_NOT_SET".into(),
            base_url: Some(url.into()),
            use_batch: false,
            use_context_cache: false,
            temperature: None,
            is_local,
        };
        let mut cfg = ProvidersConfig::default();
        cfg.fast = role.clone();
        cfg.writer = role.clone();
        cfg.key_writer = role.clone();
        cfg.master = role.clone();
        cfg.vision_ocr = role;
        cfg.save(&providers_cfg_path(p)).unwrap();
        let scenes: Vec<Scene> = ["s1", "s2"]
            .iter()
            .enumerate()
            .map(|(i, id)| Scene {
                id: id.to_string(),
                file_path: "a.txt".into(),
                order_index: i as u32,
                arc_id: None,
                category: SceneCategory::Ui,
                is_key_scene: false,
                lines: vec![SceneLine {
                    line_id: "L1".into(),
                    speaker_id: None,
                    source: "開始".into(),
                    box_index: 0,
                    max_px: None,
                    max_lines: None,
                    tags: vec![],
                    notes: None,
                    locked_by_user: false,
                }],
                source_blake3: id.to_string(),
                state_by_lang: BTreeMap::from([(TargetLang::En, SceneState::Pending)]),
            })
            .collect();
        ProjectDb::open(project_db_path(p)).unwrap().upsert_scenes(&scenes).unwrap();
        dir
    }

    const STEP1: &str = r#"{"summary":"Menu","tone_profile":"ui","beats":[],"invariants":[],"cjk_notes":[]}"#;
    const STEP2: &str = r#"{"lines":{"L1":"Start"}}"#;
    const STEP3: &str = r#"{"approved":true,"has_real_conflict":false,"issues":[],"summary":"ok"}"#;

    #[tokio::test]
    async fn batch_goes_on_after_a_scene_that_fails() {
        let (url, _) = mock_api(vec!["not json", STEP1, STEP2, STEP3]).await;
        let dir = project(&url, true);
        let rep = op_batch_run(dir.path(), "run", None, 5).await.unwrap();
        assert_eq!(rep["failed_scenes"][0]["scene_id"], "s1", "{rep}");
        assert_eq!(rep["results"][0]["scene_id"], "s2", "{rep}");
        assert_eq!(rep["stopped_early"], false);

        // Even one scene at a time, the one that fails does not hold the next.
        let (url, _) = mock_api(vec!["not json", STEP1, STEP2, STEP3]).await;
        let dir = project(&url, true);
        assert!(op_batch_run(dir.path(), "run", None, 1).await.is_err());
        let rep = op_batch_run(dir.path(), "run", None, 1).await.unwrap();
        assert_eq!(rep["results"][0]["scene_id"], "s2", "{rep}");
    }

    #[tokio::test]
    async fn export_leaves_drafts_out_unless_asked() {
        const REJECTED: &str =
            r#"{"approved":false,"has_real_conflict":false,"issues":[],"summary":"tone"}"#;
        let (url, _) = mock_api(vec![STEP1, STEP2, STEP3, STEP1, STEP2, REJECTED]).await;
        let dir = project(&url, true);
        op_batch_run(dir.path(), "run", None, 2).await.unwrap();
        let export = |drafts| {
            let rep = op_export_translation_pack(dir.path(), None, false, drafts).unwrap();
            let pack: BTreeMap<String, Value> =
                serde_json::from_str(&fs::read_to_string(rep["exported_files"][0].as_str().unwrap()).unwrap())
                    .unwrap();
            (pack.into_keys().collect::<Vec<_>>(), rep["left_out"]["en"].clone())
        };
        assert_eq!(export(false), (vec!["s1".to_string()], json!(["s2"])));
        assert_eq!(export(true), (vec!["s1".to_string(), "s2".to_string()], json!([])));
    }

    #[tokio::test]
    async fn paid_api_needs_the_cost_approval() {
        let (url, calls) = mock_api(vec![STEP1]).await;
        let dir = project(&url, false);
        let err = op_batch_run(dir.path(), "run", None, 5).await.unwrap_err();
        assert!(err.to_string().contains("estimate --approve"), "{err}");

        assert_eq!(op_cost_estimate(dir.path(), false).unwrap()["cost_approved"], false);
        assert_eq!(op_cost_estimate(dir.path(), true).unwrap()["cost_approved"], true);
        // Now it gets as far as the missing key, which stops the batch at the first scene.
        let err = op_batch_run(dir.path(), "run", None, 5).await.unwrap_err().to_string();
        assert!(err.contains("missing environment variable"), "{err}");
        assert!(!err.contains("s2"), "{err}");
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        // Another model has another price: the approval does not carry over.
        let cfg_path = providers_cfg_path(dir.path());
        let mut cfg = ProvidersConfig::load_or_default(&cfg_path).unwrap();
        if let RoleTarget::Api { model, .. } = &mut cfg.master {
            *model = "expensive".into();
        }
        cfg.save(&cfg_path).unwrap();
        let err = op_batch_run(dir.path(), "run", None, 5).await.unwrap_err().to_string();
        assert!(err.contains("(expensive)"), "{err}");
    }

    #[tokio::test]
    async fn ocr_does_not_pay_twice_for_the_same_texture() {
        let (url, calls) = mock_api(vec![r#"{"has_text":true,"lines":[{"text":"開始","confidence":0.9}]}"#]).await;
        let dir = project(&url, true);
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();
        let spec = gt_tex::TypographySpec {
            text: "NEW GAME".into(),
            clear_mode: gt_tex::ClearMode::Transparent,
            ..Default::default()
        };
        gt_tex::render_typography_tier1(&image::RgbaImage::new(160, 48), &spec)
            .unwrap()
            .save(src.join("title.png"))
            .unwrap();
        let extract = || crate::tex_ops::op_tex_extract(dir.path(), Some(&src), false, None, None, None).unwrap();
        // A confidence above 1 sends everything to Stage 2, whether or not the local OCR is installed.
        let ocr = |ingest, force| crate::tex_ops::op_tex_ocr_run(dir.path(), true, 2.0, 10, ingest, force);
        extract();
        let first = ocr(false, false).await.unwrap();
        assert_eq!(first["confirmed_with_text"], 1, "{first}");
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Extracting again keeps the reading, and it can still become a scene for free.
        extract();
        let again = ocr(true, false).await.unwrap();
        assert_eq!(again["already_read"], 1, "{again}");
        assert_eq!(again["scenes_ingested"], 1, "{again}");
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        ocr(true, true).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}
