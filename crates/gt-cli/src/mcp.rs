use crate::{fmv_ops, insert_ops, ops, tex_ops, vision_ops};
use anyhow::{Result, anyhow};
use gt_core::{
    BackupKind, BibleData, CallbackEntry, ColorLockMode, GlossaryEntry, GoldSample, RelationEdge,
    SourceLang, TargetLang, TargetRuntime, TextureTypeId, TileReusePolicy, UpscaleEngine,
    VoiceProfile,
};
use gt_tex::{ExportOptions, TypographySpec, UpscalePlanOptions};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum McpProfile {
    #[default]
    Full,
    Editorial,
    Textures,
    Fmv,
    Insert,
}

impl McpProfile {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "full" | "all" => Ok(Self::Full),
            "editorial" | "writer" | "auditor" | "translation" | "traducao" => Ok(Self::Editorial),
            "textures" | "tex" | "ocr" | "upscale" => Ok(Self::Textures),
            "fmv" | "undub" | "audio" => Ok(Self::Fmv),
            "insert" | "iso" | "disc" | "inserir-iso" => Ok(Self::Insert),
            other => Err(anyhow!(
                "unknown MCP profile '{other}'; use full|editorial|textures|fmv|insert"
            )),
        }
    }

    pub fn allows(self, tool_name: &str) -> bool {
        match self {
            Self::Full => true,
            Self::Editorial => matches!(
                tool_name,
                "editorial"
                    | "series_init"
                    | "project_init"
                    | "project_scan"
                    | "project_sample"
                    | "project_status"
                    | "cost_estimate"
                    | "providers_config"
                    | "bible_sync"
                    | "glossary_upsert"
                    | "glossary_promote_to_series"
                    | "gold_samples_manage"
                    | "scene_context_pack"
                    | "scene_next"
                    | "scene_submit_step"
                    | "text_lint"
                    | "vitality_report"
                    | "batch_run"
                    | "review_editorial_html"
                    | "export_translation_pack"
                    | "vwf_shorten_overflows"
                    | "backup_sync"
            ),
            Self::Textures => matches!(
                tool_name,
                "project_status"
                    | "cost_estimate"
                    | "providers_config"
                    | "tex_extract"
                    | "tex_assemble"
                    | "tex_disassemble"
                    | "tex_classify"
                    | "tex_ocr_run"
                    | "tex_recreate"
                    | "tex_upscale_plan"
                    | "tex_upscale_run_wave"
                    | "tex_upscale_ingest"
                    | "tex_review_html"
                    | "tex_review_import_tsv"
                    | "tex_colab_pack"
                    | "tex_export_pack"
                    | "insert_qa_vision"
                    | "backup_sync"
            ),
            Self::Fmv => matches!(
                tool_name,
                "project_status"
                    | "project_scan"
                    | "scene_next"
                    | "scene_submit_step"
                    | "text_lint"
                    | "fmv_init"
                    | "fmv_align"
                    | "fmv_review_html"
                    | "fmv_apply_edits"
            ),
            Self::Insert => matches!(
                tool_name,
                "project_status"
                    | "text_lint"
                    | "vwf_shorten_overflows"
                    | "export_translation_pack"
                    | "tex_export_pack"
                    | "insert_init"
                    | "insert_rules"
                    | "insert_font_plan"
                    | "insert_prepare"
                    | "insert_apply"
                    | "insert_qa_vision"
                    | "disc_pack"
                    | "backup_sync"
            ),
        }
    }
}

/// Lightweight MCP stdio JSON-RPC 2.0 server (compatible with Antigravity, Claude Code, Codex, Gemini CLI).
pub async fn serve_stdio(profile: McpProfile) -> Result<()> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader = BufReader::new(stdin).lines();

    while let Some(line) = reader.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                write_line(&mut stdout, &err).await?;
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications have no id and require no reply.
        if id.is_none() {
            continue;
        }
        let id = id.unwrap();

        let reply = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "gametrans",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions_for(profile) }
            }),
            "tools/call" => {
                let name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                match dispatch_tool(name, args).await {
                    Ok(val) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": serde_json::to_string_pretty(&val)? }]
                        }
                    }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "isError": true,
                            "content": [{ "type": "text", "text": format!("ERROR: {e}") }]
                        }
                    }),
                }
            }
            other => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Method not found: {other}") }
            }),
        };

        write_line(&mut stdout, &reply).await?;
    }
    Ok(())
}

async fn write_line(stdout: &mut tokio::io::Stdout, val: &Value) -> Result<()> {
    let mut s = serde_json::to_string(val)?;
    s.push('\n');
    stdout.write_all(s.as_bytes()).await?;
    stdout.flush().await?;
    Ok(())
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("missing required string parameter '{key}'"))
}

fn parse_langs(args: &Value) -> Vec<TargetLang> {
    args.get("target_langs")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().and_then(TargetLang::parse))
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![TargetLang::En, TargetLang::PtBr])
}

async fn dispatch_tool(name: &str, args: Value) -> Result<Value> {
    match name {
        "editorial" => crate::editorial::run(Path::new(req_str(&args,"project_dir")?),args.clone()),
        "series_init" => {
            let dir = Path::new(req_str(&args, "series_dir")?);
            let slug = req_str(&args, "slug")?;
            let title = req_str(&args, "name")?;
            let src = SourceLang::parse(args.get("source_lang").and_then(|v| v.as_str()).unwrap_or("ja"))
                .ok_or_else(|| anyhow!("invalid source_lang (use ja|zh|ko)"))?;
            let desc = args.get("description").and_then(|v| v.as_str()).unwrap_or("");
            ops::op_series_init(dir, slug, title, src, parse_langs(&args), desc)
        }
        "project_init" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let slug = req_str(&args, "slug")?;
            let title = req_str(&args, "name")?;
            let src = SourceLang::parse(args.get("source_lang").and_then(|v| v.as_str()).unwrap_or("ja"))
                .ok_or_else(|| anyhow!("invalid source_lang (use ja|zh|ko)"))?;
            let sdir = Path::new(req_str(&args, "source_dir")?);
            let series_db = args.get("series_db_path").and_then(|v| v.as_str()).map(Path::new);
            let backup_dir = args.get("backup_dir").and_then(|v| v.as_str()).map(Path::new);
            ops::op_project_init(pdir, slug, title, src, parse_langs(&args), sdir, series_db, backup_dir)
        }
        "project_scan" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let src = args.get("source_dir").and_then(|v| v.as_str()).map(Path::new);
            ops::op_project_scan(pdir, src)
        }
        "project_sample" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let max = args.get("max_excerpts").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
            Ok(serde_json::to_value(ops::op_project_sample(pdir, max)?)?)
        }
        "project_status" => ops::op_project_status(Path::new(req_str(&args, "project_dir")?)),
        "cost_estimate" => ops::op_cost_estimate(
            Path::new(req_str(&args, "project_dir")?),
            args.get("approve").and_then(|v| v.as_bool()).unwrap_or(false),
        ),
        "providers_config" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let patch = args.get("patch").cloned();
            ops::op_providers_config(pdir, patch)
        }
        "bible_sync" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let bible: Option<BibleData> = args
                .get("bible")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?;
            let voices: Vec<VoiceProfile> = args
                .get("voices")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let relations: Vec<RelationEdge> = args
                .get("relations")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let callbacks: Vec<CallbackEntry> = args
                .get("callbacks")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let to_series = args.get("to_series").and_then(|v| v.as_bool()).unwrap_or(false);
            let override_locked = args.get("allow_override_locked").and_then(Value::as_bool).unwrap_or(false);
            ops::op_bible_sync(pdir, bible, voices, relations, callbacks, to_series, override_locked)
        }
        "glossary_upsert" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let entries: Vec<GlossaryEntry> = serde_json::from_value(
                args.get("entries").cloned().unwrap_or_else(|| json!([])),
            )?;
            let override_locked = args
                .get("allow_override_locked")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            ops::op_glossary_upsert(pdir, entries, override_locked)
        }
        "glossary_promote_to_series" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let terms: Vec<String> = serde_json::from_value(
                args.get("terms").cloned().unwrap_or_else(|| json!([])),
            )?;
            let speakers: Vec<String> = serde_json::from_value(
                args.get("speakers").cloned().unwrap_or_else(|| json!([])),
            )?;
            let lock = args.get("lock").and_then(|v| v.as_bool()).unwrap_or(true);
            ops::op_promote_to_series(pdir, &terms, &speakers, lock)
        }
        "gold_samples_manage" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let upsert: Vec<GoldSample> = serde_json::from_value(
                args.get("samples").cloned().unwrap_or_else(|| json!([])),
            )?;
            ops::op_gold_samples(pdir, upsert)
        }
        "scene_context_pack" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let sid = req_str(&args, "scene_id")?;
            ops::op_scene_context(pdir, sid)
        }
        "scene_next" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let lang = args
                .get("target_lang")
                .and_then(|v| v.as_str())
                .and_then(TargetLang::parse);
            let scene_id = args
                .get("scene_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let agent_id = args
                .get("agent_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let lease_secs = args.get("lease_secs").and_then(|v| v.as_u64());
            let exclude_scenes: Vec<String> = args
                .get("exclude_scenes")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            ops::op_scene_next_ext(
                pdir,
                ops::SceneNextOptions {
                    lang_filter: lang,
                    scene_id,
                    agent_id,
                    lease_secs,
                    exclude_scenes,
                    limit,
                },
            )
        }
        "scene_submit_step" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let step = req_str(&args, "step")?;
            let payload = args.get("payload").cloned().unwrap_or_else(|| json!({}));
            ops::op_scene_submit_step(pdir, step, payload)
        }
        "text_lint" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let sid = args.get("scene_id").and_then(|v| v.as_str());
            let lang = TargetLang::parse(args.get("target_lang").and_then(|v| v.as_str()).unwrap_or("en"))
                .ok_or_else(|| anyhow!("invalid target_lang (en|pt-BR)"))?;
            let strict = args.get("strict_slop").and_then(|v| v.as_bool()).unwrap_or(false);
            ops::op_text_lint(pdir, sid, lang, strict)
        }
        "vitality_report" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let lang = TargetLang::parse(args.get("target_lang").and_then(|v| v.as_str()).unwrap_or("en"))
                .ok_or_else(|| anyhow!("invalid target_lang (en|pt-BR)"))?;
            ops::op_vitality_report(pdir, lang)
        }
        "batch_run" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("run");
            let stage = args.get("stage").and_then(|v| v.as_str());
            let limit = args.get("limit_scenes").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
            let jsonl_path = args
                .get("jsonl_path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(Path::new);
            ops::op_batch_run_ext(pdir, mode, stage, limit, jsonl_path).await
        }
        "review_editorial_html" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            if let Some(tsv) = args
                .get("import_tsv_path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                let lang = ops::parse_opt_target_lang(args.get("target_lang").and_then(|v| v.as_str()))?;
                return ops::op_review_editorial_import_tsv(pdir, Path::new(tsv), lang);
            }
            let only_key = args
                .get("only_key_or_conflicts")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(50) as usize;
            ops::op_review_editorial_html(pdir, only_key, limit)
        }
        "export_translation_pack" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let out = args.get("out_dir").and_then(|v| v.as_str()).map(Path::new);
            let auto_bk = args
                .get("auto_backup_prisma")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let drafts = args.get("include_drafts").and_then(|v| v.as_bool()).unwrap_or(false);
            ops::op_export_translation_pack(pdir, out, auto_bk, drafts)
        }
        "backup_sync" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let kind = match args.get("kind").and_then(|v| v.as_str()).unwrap_or("translation") {
                "textures" => BackupKind::Textures,
                "series" => BackupKind::Series,
                "full" => BackupKind::Full,
                _ => BackupKind::Translation,
            };
            let extra: Vec<PathBuf> = args
                .get("extra_paths")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(PathBuf::from)).collect())
                .unwrap_or_default();
            let dest = args.get("dest_dir").and_then(|v| v.as_str()).map(Path::new);
            let force = args.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
            ops::op_backup_sync(pdir, kind, &extra, dest, force)
        }
        "backup_restore" => ops::op_backup_restore(
            Path::new(req_str(&args, "pack_path")?),
            Path::new(req_str(&args, "out_dir")?),
        ),
        "tex_extract" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let src = args.get("source_path").and_then(|v| v.as_str()).map(Path::new);
            let carve = args
                .get("carve_unknown_binaries")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let prof = args
                .get("container_profile")
                .and_then(|v| v.as_str())
                .map(Path::new);
            let tiles = args
                .get("tiles_config")
                .and_then(|v| v.as_str())
                .map(Path::new);
            let ete = args
                .get("legacy_ete_manifest")
                .and_then(|v| v.as_str())
                .map(Path::new);
            tex_ops::op_tex_extract(pdir, src, carve, prof, tiles, ete)
        }
        "tex_ocr_run" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let s2 = args
                .get("enable_stage2_vision")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let min_c = args
                .get("min_stage1_confidence")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.82) as f32;
            let max_s2 = args
                .get("max_stage2_calls")
                .and_then(|v| v.as_u64())
                .unwrap_or(200) as usize;
            let ingest = args
                .get("ingest_to_scenes")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let force = args.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
            tex_ops::op_tex_ocr_run(pdir, s2, min_c, max_s2, ingest, force).await
        }
        "tex_recreate" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let mode = args
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("tier1_rust");
            let key = args.get("layout_key").and_then(|v| v.as_str());
            let lang = TargetLang::parse(
                args.get("target_lang")
                    .and_then(|v| v.as_str())
                    .unwrap_or("en"),
            )
            .ok_or_else(|| anyhow!("invalid target_lang (use en|pt-BR)"))?;
            let txt = args.get("text_override").and_then(|v| v.as_str());
            let typo: Option<TypographySpec> = args
                .get("typography")
                .cloned()
                .map(serde_json::from_value)
                .transpose()?;
            let hint = args.get("style_hint").and_then(|v| v.as_str());
            let sub = args
                .get("submitted_png_path")
                .and_then(|v| v.as_str())
                .map(Path::new);
            let extra = tex_ops::RecreateExtraOpts {
                preset: args.get("preset").and_then(|v| v.as_str()),
                font_presets_path: args
                    .get("font_presets_path")
                    .and_then(|v| v.as_str())
                    .map(Path::new),
                series_id: args.get("series_id").and_then(|v| v.as_str()),
                scale: args.get("scale").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                charset: args.get("charset").and_then(|v| v.as_str()),
                grid_cols: args.get("grid_cols").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                grid_rows: args.get("grid_rows").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                cell_w: args.get("cell_w").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                cell_h: args.get("cell_h").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                out_png: args.get("out_png").and_then(|v| v.as_str()).map(Path::new),
            };
            tex_ops::op_tex_recreate_ext(pdir, mode, key, lang, txt, typo, hint, sub, extra).await
        }
        "tex_review_html" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let lang = TargetLang::parse(
                args.get("target_lang")
                    .and_then(|v| v.as_str())
                    .unwrap_or("en"),
            )
            .ok_or_else(|| anyhow!("invalid target_lang (use en|pt-BR)"))?;
            let round = args.get("round").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
            let only_pend = args
                .get("only_pending_or_rejected")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            tex_ops::op_tex_review_html(pdir, lang, round, only_pend)
        }
        "tex_review_import_tsv" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let lang = TargetLang::parse(
                args.get("target_lang")
                    .and_then(|v| v.as_str())
                    .unwrap_or("en"),
            )
            .ok_or_else(|| anyhow!("invalid target_lang (use en|pt-BR)"))?;
            let tsv = Path::new(req_str(&args, "tsv_path")?);
            tex_ops::op_tex_review_import_tsv(pdir, lang, tsv)
        }
        "tex_colab_pack" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let action = args
                .get("action")
                .and_then(|v| v.as_str())
                .unwrap_or("export_upload");
            let hd = args
                .get("colab_hd_path")
                .and_then(|v| v.as_str())
                .map(Path::new);
            tex_ops::op_tex_colab_pack(pdir, action, hd)
        }
        "tex_export_pack" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let lang = args
                .get("target_lang")
                .and_then(|v| v.as_str())
                .and_then(TargetLang::parse);
            let out = args.get("out_dir").and_then(|v| v.as_str()).map(Path::new);
            let req_ok = args
                .get("require_approved")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let auto_bk = args
                .get("auto_backup_prisma")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let target_runtime = args
                .get("target_runtime")
                .and_then(|v| v.as_str())
                .and_then(TargetRuntime::parse)
                .unwrap_or(TargetRuntime::Emulator);
            let scale = args.get("scale").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let reuse_policy = args
                .get("reuse_policy")
                .and_then(|v| v.as_str())
                .and_then(TileReusePolicy::parse)
                .unwrap_or(TileReusePolicy::WarnFirst);
            let preserve_tree = args
                .get("preserve_tree")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            tex_ops::op_tex_export_pack(
                pdir,
                lang,
                out,
                req_ok,
                auto_bk,
                ExportOptions {
                    target_runtime,
                    scale,
                    reuse_policy,
                    preserve_tree,
                },
            )
        }
        "tex_assemble" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("config");
            let tiles = args.get("tiles_config").and_then(|v| v.as_str()).map(Path::new);
            let prefix = args.get("folder_prefix").and_then(|v| v.as_str());
            let gid = args.get("group_id").and_then(|v| v.as_str());
            let cols = args.get("cols").and_then(|v| v.as_u64()).map(|v| v as u32);
            let previews = args
                .get("write_previews")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            tex_ops::op_tex_assemble(pdir, mode, tiles, prefix, gid, cols, previews)
        }
        "tex_disassemble" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let key = req_str(&args, "layout_key")?;
            let lang = TargetLang::parse(
                args.get("target_lang")
                    .and_then(|v| v.as_str())
                    .unwrap_or("en"),
            )
            .ok_or_else(|| anyhow!("invalid target_lang (use en|pt-BR)"))?;
            let img = args.get("image_path").and_then(|v| v.as_str()).map(Path::new);
            let out = args.get("out_dir").and_then(|v| v.as_str()).map(Path::new);
            let scale = args.get("scale").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let reuse_policy = args
                .get("reuse_policy")
                .and_then(|v| v.as_str())
                .and_then(TileReusePolicy::parse)
                .unwrap_or(TileReusePolicy::WarnFirst);
            let preserve_tree = args
                .get("preserve_tree")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            tex_ops::op_tex_disassemble(pdir, key, lang, img, out, scale, reuse_policy, preserve_tree)
        }
        "vwf_shorten_overflows" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let lang = TargetLang::parse(
                args.get("target_lang")
                    .and_then(|v| v.as_str())
                    .unwrap_or("en"),
            )
            .ok_or_else(|| anyhow!("invalid target_lang (use en|pt-BR)"))?;
            let max_r = args
                .get("max_rounds")
                .and_then(|v| v.as_u64())
                .unwrap_or(3) as u32;
            tex_ops::op_vwf_shorten(pdir, lang, max_r).await
        }
        "tex_upscale_plan" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let lang = TargetLang::parse(
                args.get("target_lang")
                    .and_then(|v| v.as_str())
                    .unwrap_or("en"),
            )
            .ok_or_else(|| anyhow!("invalid target_lang (use en|pt-BR)"))?;
            let scale = args.get("scale").and_then(|v| v.as_u64()).unwrap_or(4) as u32;
            let wave_size = args.get("wave_size").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
            let pilot_only = args
                .get("pilot_only")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let only_rejected = args
                .get("only_rejected")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let include_3d = args
                .get("include_3d")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let include_sprites = args
                .get("include_sprites")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let mut type_overrides = BTreeMap::new();
            if let Some(obj) = args.get("type_overrides").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    if let Some(t) = v.as_str().and_then(TextureTypeId::parse) {
                        type_overrides.insert(k.clone(), t);
                    }
                }
            }
            let mut engine_overrides = BTreeMap::new();
            if let Some(obj) = args.get("engine_overrides").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    if let Some(e) = v.as_str().and_then(UpscaleEngine::parse) {
                        engine_overrides.insert(k.clone(), e);
                    }
                }
            }
            let target_runtime = args
                .get("target_runtime")
                .and_then(|v| v.as_str())
                .and_then(TargetRuntime::parse)
                .unwrap_or(TargetRuntime::Emulator);
            let color_lock = args
                .get("color_lock")
                .and_then(|v| v.as_str())
                .and_then(ColorLockMode::parse)
                .unwrap_or(ColorLockMode::Auto);
            let mut series_overrides = BTreeMap::new();
            if let Some(obj) = args.get("series_overrides").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    if let Some(s) = v.as_str() {
                        series_overrides.insert(k.clone(), s.to_string());
                    }
                }
            }
            let mut series_anchors = BTreeMap::new();
            if let Some(obj) = args.get("series_anchors").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    if let Some(s) = v.as_str() {
                        series_anchors.insert(k.clone(), s.to_string());
                    }
                }
            }
            let auto_anchor_approved = args
                .get("auto_anchor_approved")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let chunk_size = args.get("chunk_size").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
            let max_single_shot_1x = args
                .get("max_single_shot_1x")
                .and_then(|v| v.as_u64())
                .unwrap_or(512) as u32;
            let macro_overlap_1x = args
                .get("macro_overlap_1x")
                .and_then(|v| v.as_u64())
                .unwrap_or(64) as u32;
            let image_size = args.get("image_size").and_then(|v| v.as_str()).map(str::to_string);
            tex_ops::op_tex_upscale_plan(
                pdir,
                UpscalePlanOptions {
                    target_lang: lang,
                    scale,
                    wave_size,
                    pilot_only,
                    only_rejected,
                    include_3d,
                    include_sprites,
                    type_overrides,
                    engine_overrides,
                    target_runtime,
                    color_lock,
                    series_overrides,
                    series_anchors,
                    auto_anchor_approved,
                    chunk_size,
                    max_single_shot_1x,
                    macro_overlap_1x,
                    image_size,
                },
            )
        }
        "tex_classify" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let mut type_overrides = BTreeMap::new();
            if let Some(obj) = args.get("type_overrides").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    if let Some(t) = v.as_str().and_then(TextureTypeId::parse) {
                        type_overrides.insert(k.clone(), t);
                    }
                }
            }
            let mut engine_overrides = BTreeMap::new();
            if let Some(obj) = args.get("engine_overrides").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    if let Some(e) = v.as_str().and_then(UpscaleEngine::parse) {
                        engine_overrides.insert(k.clone(), e);
                    }
                }
            }
            tex_ops::op_tex_classify(pdir, type_overrides, engine_overrides)
        }
        "tex_upscale_run_wave" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let wave_index = args.get("wave_index").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
            let provider = args
                .get("provider")
                .and_then(|v| v.as_str())
                .unwrap_or("antigravity_workflow");
            let auto_ingest = args
                .get("auto_ingest")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let delay_ms = args.get("delay_ms").and_then(|v| v.as_u64()).unwrap_or(800);
            tex_ops::op_tex_upscale_run_wave(pdir, wave_index, provider, auto_ingest, delay_ms).await
        }
        "tex_upscale_ingest" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let mut pairs = Vec::new();
            if let Some(arr) = args.get("results").and_then(|v| v.as_array()) {
                for item in arr {
                    let aid = item
                        .get("atlas_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let outp = item
                        .get("output_path")
                        .or_else(|| item.get("raw_output_path"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if !aid.is_empty() && !outp.is_empty() {
                        pairs.push((aid.to_string(), outp.to_string()));
                    }
                }
            }
            let mut layout_pairs = Vec::new();
            if let Some(arr) = args.get("layout_results").and_then(|v| v.as_array()) {
                for item in arr {
                    let lk = item
                        .get("layout_key")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let outp = item
                        .get("output_path")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    if lk.is_empty() || outp.is_empty() {
                        anyhow::bail!("layout_results items require non-empty layout_key and output_path");
                    }
                    layout_pairs.push((lk.to_string(), outp.to_string()));
                }
            }
            let layout_dir = args.get("layout_dir").and_then(|v| v.as_str()).map(Path::new);
            let ingest_cached = args
                .get("ingest_cached")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let force_reingest = args
                .get("force_reingest")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let color_lock = args
                .get("color_lock")
                .and_then(|v| v.as_str())
                .and_then(ColorLockMode::parse);
            let model_used = args.get("model_used").and_then(|v| v.as_str());
            if !layout_pairs.is_empty() || layout_dir.is_some() {
                if !pairs.is_empty() || ingest_cached {
                    anyhow::bail!("cannot combine `layout_dir`/`layout_results` with `results`/`ingest_cached`");
                }
                let lang_str = args.get("lang").and_then(|v| v.as_str()).unwrap_or("en");
                let lang = TargetLang::parse(lang_str)
                    .ok_or_else(|| anyhow!("invalid lang '{lang_str}'"))?;
                let scale = parse_optional_u32(&args, "scale")?.unwrap_or(4);
                tex_ops::op_tex_ingest_layouts(
                    pdir,
                    &layout_pairs,
                    layout_dir,
                    lang,
                    scale,
                    force_reingest,
                    color_lock,
                    model_used,
                )
            } else {
                tex_ops::op_tex_upscale_ingest(pdir, &pairs, ingest_cached, force_reingest, color_lock, model_used)
            }
        }
        "fmv_init" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let fmvs_val = if let Some(ip) = args.get("input_path").and_then(|v| v.as_str()) {
                let raw: Value = serde_json::from_str(&std::fs::read_to_string(ip)?)?;
                raw.get("fmvs").cloned().unwrap_or(raw)
            } else {
                args.get("fmvs")
                    .cloned()
                    .ok_or_else(|| anyhow!("provide 'fmvs' array or 'input_path'"))?
            };
            let fmvs: Vec<fmv_ops::FmvEntry> = serde_json::from_value(fmvs_val)?;
            let prefix = args.get("scene_prefix").and_then(|v| v.as_str());
            let slang = args.get("source_lang").and_then(|v| v.as_str());
            fmv_ops::op_fmv_init(pdir, fmvs, prefix, slang)
        }
        "fmv_align" => {
            let pdir = PathBuf::from(req_str(&args, "project_dir")?);
            let opts = fmv_ops::FmvAlignOptions {
                mode: args.get("mode").and_then(|v| v.as_str()).unwrap_or("all").into(),
                model: args.get("model").and_then(|v| v.as_str()).unwrap_or("large-v3").into(),
                slugs: args.get("slugs").and_then(|v| v.as_str()).map(String::from),
                blocks_path: args.get("blocks_path").and_then(|v| v.as_str()).map(PathBuf::from),
                python_bin: args.get("python_bin").and_then(|v| v.as_str()).map(PathBuf::from),
                use_demucs: args.get("use_demucs").and_then(|v| v.as_bool()).unwrap_or(true),
                pad_before: args.get("pad_before").and_then(|v| v.as_f64()).unwrap_or(0.08),
                pad_after: args.get("pad_after").and_then(|v| v.as_f64()).unwrap_or(0.18),
                min_gap_frames: args.get("min_gap_frames").and_then(|v| v.as_u64()).unwrap_or(1) as u32,
                slice_suspects: args.get("slice_suspects").and_then(|v| v.as_bool()).unwrap_or(true),
                setup_venv: args.get("setup_venv").and_then(|v| v.as_bool()).unwrap_or(false),
            };
            tokio::task::spawn_blocking(move || fmv_ops::op_fmv_align(&pdir, &opts))
                .await
                .map_err(|e| anyhow!("fmv_align task join error: {e}"))?
        }
        "fmv_review_html" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let out = args.get("out_path").and_then(|v| v.as_str()).map(Path::new);
            fmv_ops::op_fmv_review_html(pdir, out)
        }
        "fmv_apply_edits" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let inline: BTreeMap<String, fmv_ops::FmvCueEdit> = match args.get("edits") {
                Some(v) if !v.is_null() => serde_json::from_value(v.clone())?,
                _ => BTreeMap::new(),
            };
            let ep = args.get("edits_path").and_then(|v| v.as_str()).map(Path::new);
            let approve = args.get("approve").and_then(|v| v.as_bool());
            let allow_unapproved = args
                .get("allow_unapproved")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            fmv_ops::op_fmv_apply_edits(pdir, inline, ep, approve, allow_unapproved)
        }
        "insert_init" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let preset = args.get("preset").and_then(|v| v.as_str()).unwrap_or("custom");
            let ip = args.get("input_path").and_then(|v| v.as_str()).map(Path::new);
            let pjson = args.get("profile").filter(|v| !v.is_null()).cloned();
            let sp = args.get("series_profile").and_then(|v| v.as_str()).map(Path::new);
            let overwrite = args.get("overwrite").and_then(|v| v.as_bool()).unwrap_or(false);
            let validate_only = args.get("validate_only").and_then(|v| v.as_bool()).unwrap_or(false);
            let write_guide = args.get("write_guide").and_then(|v| v.as_bool()).unwrap_or(true);
            insert_ops::op_insert_init(pdir, preset, ip, pjson, sp, overwrite, validate_only, write_guide)
        }
        "insert_rules" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let inc = args.get("include_guide").and_then(|v| v.as_bool()).unwrap_or(false);
            insert_ops::op_insert_rules(pdir, inc)
        }
        "insert_font_plan" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let langs: Vec<TargetLang> = args
                .get("target_langs")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|v| v.as_str().and_then(TargetLang::parse)).collect())
                .unwrap_or_default();
            let include_es_fr = args.get("include_es_fr").and_then(|v| v.as_bool()).unwrap_or(false);
            let dte_max = args.get("dte_max").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
            let generate_remap = args.get("generate_remap").and_then(|v| v.as_bool()).unwrap_or(false);
            let start_hex = args.get("start_hex").and_then(|v| v.as_str());
            let end_hex = args.get("end_hex").and_then(|v| v.as_str());
            let hex_le = args.get("hex_little_endian").and_then(|v| v.as_bool()).unwrap_or(false);
            let render_atlas = args.get("render_atlas").and_then(|v| v.as_bool()).unwrap_or(false);
            let font_path = args.get("font_path").and_then(|v| v.as_str()).map(Path::new);
            let cell_w = args.get("cell_w").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let cell_h = args.get("cell_h").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let cols = args.get("cols").and_then(|v| v.as_u64()).unwrap_or(16) as u32;
            let bpp = args.get("bpp").and_then(|v| v.as_u64()).unwrap_or(0) as u8;
            let msb_first = args.get("msb_first").and_then(|v| v.as_bool()).unwrap_or(true);
            let out_dir = args.get("out_dir").and_then(|v| v.as_str()).map(Path::new);
            insert_ops::op_insert_font_plan(
                pdir,
                langs,
                include_es_fr,
                dte_max,
                generate_remap,
                start_hex,
                end_hex,
                hex_le,
                render_atlas,
                font_path,
                cell_w,
                cell_h,
                cols,
                bpp,
                msb_first,
                out_dir,
            )
        }
        "insert_prepare" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let lang = TargetLang::parse(
                args.get("target_lang").and_then(|v| v.as_str()).unwrap_or("en"),
            )
            .ok_or_else(|| anyhow!("invalid target_lang (use en|pt-BR)"))?;
            let pp = args.get("profile_path").and_then(|v| v.as_str()).map(Path::new);
            let sm = args.get("slot_map_path").and_then(|v| v.as_str()).map(Path::new);
            let tp = args.get("translations_path").and_then(|v| v.as_str()).map(Path::new);
            let out = args.get("out_dir").and_then(|v| v.as_str()).map(Path::new);
            let draft = args.get("allow_draft").and_then(|v| v.as_bool()).unwrap_or(false);
            let max_i = args.get("max_issues").and_then(|v| v.as_u64()).unwrap_or(500) as usize;
            insert_ops::op_insert_prepare(pdir, lang, pp, sm, tp, out, draft, max_i)
        }
        "insert_apply" => {
            let pdir = Path::new(req_str(&args, "project_dir")?);
            let lang = TargetLang::parse(
                args.get("target_lang").and_then(|v| v.as_str()).unwrap_or("en"),
            )
            .ok_or_else(|| anyhow!("invalid target_lang (use en|pt-BR)"))?;
            let prep = args.get("prepared_path").and_then(|v| v.as_str()).map(Path::new);
            let tids = args.get("target_ids").and_then(|v| v.as_str());
            let dry = args.get("dry_run").and_then(|v| v.as_bool()).unwrap_or(false);
            let draft = args.get("allow_draft").and_then(|v| v.as_bool()).unwrap_or(false);
            insert_ops::op_insert_apply(pdir, lang, prep, tids, dry, draft)
        }
        "disc_pack" => {
            let obj_map = |key: &str| -> BTreeMap<String, PathBuf> {
                args.get(key)
                    .and_then(|v| v.as_object())
                    .map(|o| {
                        o.iter()
                            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), PathBuf::from(s))))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let str_vec = |key: &str| -> Vec<String> {
                args.get(key)
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default()
            };
            let dp = insert_ops::DiscPackArgs {
                action: req_str(&args, "action")?.to_string(),
                project_dir: args.get("project_dir").and_then(|v| v.as_str()).map(PathBuf::from),
                source_image: args.get("source_image").and_then(|v| v.as_str()).map(PathBuf::from),
                output_image: args.get("output_image").and_then(|v| v.as_str()).map(PathBuf::from),
                reference_image: args.get("reference_image").and_then(|v| v.as_str()).map(PathBuf::from),
                modified_image: args.get("modified_image").and_then(|v| v.as_str()).map(PathBuf::from),
                patch_path: args.get("patch_path").and_then(|v| v.as_str()).map(PathBuf::from),
                form1: obj_map("form1_replacements"),
                raw: obj_map("raw_replacements"),
                fixed_lba_files: str_vec("fixed_lba_files"),
                raw_unchanged_files: str_vec("raw_unchanged_files"),
                preserve_sector_count: args.get("preserve_sector_count").and_then(|v| v.as_bool()),
                generate_cue: args.get("generate_cue").and_then(|v| v.as_bool()),
                expected_sectors: parse_optional_u32(&args, "expected_sectors")?,
                max_ecc_sectors: parse_optional_u32(&args, "max_ecc_sectors")?,
                xdelta3_bin: args.get("xdelta3_bin").and_then(|v| v.as_str()).map(PathBuf::from),
                skip_vision_gate: args.get("skip_vision_gate").and_then(|v| v.as_bool()).unwrap_or(false),
                agy_vision_bin: args.get("agy_vision_bin").and_then(|v| v.as_str()).map(PathBuf::from),
            };
            tokio::task::spawn_blocking(move || insert_ops::op_disc_pack(dp))
                .await
                .map_err(|e| anyhow!("disc_pack task join error: {e}"))?
        }
        "insert_qa_vision" => {
            let str_vec = |key: &str| -> Vec<String> {
                args.get(key)
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default()
            };
            let path_vec = |key: &str| -> Vec<PathBuf> {
                str_vec(key).into_iter().map(PathBuf::from).collect()
            };
            let roi = parse_optional_roi(args.get("roi"))?;
            let max_samples = match args.get("max_samples") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let n = v
                        .as_u64()
                        .ok_or_else(|| anyhow!("max_samples must be a non-negative integer"))?;
                    Some(usize::try_from(n).map_err(|_| anyhow!("max_samples out of range: {n}"))?)
                }
            };
            let page_index = parse_optional_u32(&args, "page_index")?;
            let border_inset_px = parse_optional_u32(&args, "border_inset_px")?;
            let allow_eastern_chars = args.get("allow_eastern_chars").and_then(|v| {
                if let Some(s) = v.as_str() {
                    Some(s.to_string())
                } else {
                    v.as_array().map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join("")
                    })
                }
            });
            let qa = vision_ops::InsertQaVisionArgs {
                action: req_str(&args, "action")?.to_string(),
                project_dir: args.get("project_dir").and_then(|v| v.as_str()).map(PathBuf::from),
                project_id: args.get("project_id").and_then(|v| v.as_str()).map(String::from),
                target_lang: args.get("target_lang").and_then(|v| v.as_str()).map(String::from),
                source_lang: args.get("source_lang").and_then(|v| v.as_str()).map(String::from),
                prepared_json_path: args.get("prepared_json_path").and_then(|v| v.as_str()).map(PathBuf::from),
                binary_path: args.get("binary_path").and_then(|v| v.as_str()).map(PathBuf::from),
                binary_blake3: args.get("binary_blake3").and_then(|v| v.as_str()).map(String::from),
                ledger_path: args.get("ledger_path").and_then(|v| v.as_str()).map(PathBuf::from),
                out_dir: args.get("out_dir").and_then(|v| v.as_str()).map(PathBuf::from),
                gallery_path: args.get("gallery_path").and_then(|v| v.as_str()).map(PathBuf::from),
                max_samples,
                register_in_ledger: args.get("register_in_ledger").and_then(|v| v.as_bool()).unwrap_or(true),
                manifest_path: args.get("manifest_path").and_then(|v| v.as_str()).map(PathBuf::from),
                manifests: path_vec("manifests"),
                image_path: args.get("image_path").and_then(|v| v.as_str()).map(PathBuf::from),
                qa_scene_id: args.get("qa_scene_id").and_then(|v| v.as_str()).map(String::from),
                scene_id: args.get("scene_id").and_then(|v| v.as_str()).map(String::from),
                line_id: args.get("line_id").and_then(|v| v.as_str()).map(String::from),
                page_index,
                expected_text: args.get("expected_text").and_then(|v| v.as_str()).map(String::from),
                source_text: args.get("source_text").and_then(|v| v.as_str()).map(String::from),
                roi,
                border_inset_px,
                role: args.get("role").and_then(|v| v.as_str()).map(String::from),
                platform_alpha_mode: args.get("platform_alpha_mode").and_then(|v| v.as_str()).map(String::from),
                reference_untranslated_path: args.get("reference_untranslated_path").and_then(|v| v.as_str()).map(PathBuf::from),
                font_atlas_path: args.get("font_atlas_path").and_then(|v| v.as_str()).map(PathBuf::from),
                font_widths_path: args.get("font_widths_path").and_then(|v| v.as_str()).map(PathBuf::from),
                source_glyph_sheets: path_vec("source_glyph_sheets"),
                fmv_manifest_path: args.get("fmv_manifest_path").and_then(|v| v.as_str()).map(PathBuf::from),
                audio_wav_path: args.get("audio_wav_path").and_then(|v| v.as_str()).map(PathBuf::from),
                audio_time_ms: args.get("audio_time_ms").and_then(|v| v.as_u64()),
                allow_eastern_chars,
                enable_paddle_ocr: args.get("enable_paddle_ocr").and_then(|v| v.as_bool()).unwrap_or(true),
                ocr_models_dir: args.get("ocr_models_dir").and_then(|v| v.as_str()).map(PathBuf::from),
                profile: args.get("profile").and_then(|v| v.as_str()).map(String::from),
                exec_command: str_vec("exec_command"),
                reason: args.get("reason").and_then(|v| v.as_str()).map(String::from),
                waived_by: args.get("waived_by").and_then(|v| v.as_str()).map(String::from),
                agy_vision_bin: args.get("agy_vision_bin").and_then(|v| v.as_str()).map(PathBuf::from),
            };
            tokio::task::spawn_blocking(move || vision_ops::op_insert_qa_vision(qa))
                .await
                .map_err(|e| anyhow!("insert_qa_vision task join error: {e}"))?
        }
        other => Err(anyhow!("unknown MCP tool '{other}'")),
    }
}

fn parse_optional_u32(args: &Value, key: &str) -> Result<Option<u32>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| anyhow!("{key} must be a non-negative integer"))?;
            u32::try_from(n)
                .map(Some)
                .map_err(|_| anyhow!("{key} out of u32 range: {n}"))
        }
    }
}

fn parse_optional_roi(val: Option<&Value>) -> Result<Option<[u32; 4]>> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) if arr.len() == 4 => {
            let mut out = [0u32; 4];
            for (i, item) in arr.iter().enumerate() {
                let n = item
                    .as_u64()
                    .ok_or_else(|| anyhow!("roi must be a 4-integer array [x, y, w, h]"))?;
                out[i] = u32::try_from(n)
                    .map_err(|_| anyhow!("roi coordinate out of u32 range: {n}"))?;
            }
            Ok(Some(out))
        }
        Some(_) => Err(anyhow!("roi must be a 4-integer array [x, y, w, h]")),
    }
}

fn tool_definitions_for(profile: McpProfile) -> Value {
    let all = tool_definitions();
    if profile == McpProfile::Full {
        return all;
    }
    let filtered: Vec<Value> = all
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|t| {
            t.get("name")
                .and_then(Value::as_str)
                .is_some_and(|n| profile.allows(n))
        })
        .collect();
    Value::Array(filtered)
}

fn tool_definitions() -> Value {
    json!([
        {
            "name":"editorial",
            "description":"Manage narrative continuity, glossary variants, blind readings, A/B scoring, and editorial TSV import. configure replaces supplied sections. parents maps scene IDs to earlier scene IDs or null. variants entries require source, lang, forms and optional scene_id/arc_id. blind returns a target-only reading. Send feedback with draft_id before Step 3 when enabled. compare/ballot/score/result run blinded A/B evaluation. impact selectively reopens changed scenes/languages. previous retrieves archived draft. import_tsv ingests revisao_editorial_<slug>.tsv (with draft_hash staleness check).",
            "inputSchema":{"type":"object","required":["project_dir","action"],"properties":{
                "project_dir":{"type":"string"},"action":{"enum":["configure","settings","impact","previous","blind","feedback","compare","ballot","score","result","import_tsv"]},
                "scene_id":{"type":"string"},"target_lang":{"enum":["en","pt-BR"]},"parents":{"type":"object"},"variants":{"type":"array"},
                "blind_review":{"type":"boolean"},"draft_id":{"type":"string"},"feedback":{"type":"string"},
                "id":{"type":"string"},"first":{"type":"object"},"second":{"type":"object"},"scores":{"type":"object"},
                "line_id":{"type":"string"},"evidence":{"type":"string"},"tsv_path":{"type":"string"}
            }}
        },
        {
            "name": "series_init",
            "description": "Initialize a shared Series/Universe redb database + Bible/Glossary Markdown for sequels/trilogies.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "series_dir": {"type":"string"},
                    "slug": {"type":"string"},
                    "name": {"type":"string"},
                    "source_lang": {"type":"string", "enum":["ja","zh","ko"]},
                    "target_langs": {"type":"array", "items":{"type":"string"}},
                    "description": {"type":"string"}
                },
                "required": ["series_dir","slug","name"]
            }
        },
        {
            "name": "project_init",
            "description": "Initialize a game translation project (redb + gametrans.toml), optionally linked to a shared Series DB.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "slug": {"type":"string"},
                    "name": {"type":"string"},
                    "source_lang": {"type":"string", "enum":["ja","zh","ko"]},
                    "target_langs": {"type":"array", "items":{"type":"string"}},
                    "source_dir": {"type":"string"},
                    "series_db_path": {"type":"string"},
                    "backup_dir": {"type":"string"}
                },
                "required": ["project_dir","slug","name","source_dir"]
            }
        },
        {
            "name": "project_scan",
            "description": "Exhaustive parallel scan of game scripts and graphic assets; updates redb and docs/traducao/inventario.md.",
            "inputSchema": {
                "type": "object",
                "properties": { "project_dir": {"type":"string"}, "source_dir": {"type":"string"} },
                "required": ["project_dir"]
            }
        },
        {
            "name": "project_sample",
            "description": "Extract a compact (<3K token) editorial sample pack (excerpts, top speakers, recurring CJK terms) for franchise check and creative direction discussion with the user.",
            "inputSchema": {
                "type": "object",
                "properties": { "project_dir": {"type":"string"}, "max_excerpts": {"type":"integer"} },
                "required": ["project_dir"]
            }
        },
        {
            "name": "project_status",
            "description": "Compact project progress summary across all scenes, target languages, series terms and last Prisma backup.",
            "inputSchema": {
                "type": "object",
                "properties": { "project_dir": {"type":"string"} },
                "required": ["project_dir"]
            }
        },
        {
            "name": "cost_estimate",
            "description": "Estimate US$/R$ Standard vs Batch (US$ 0.00 for CLI/local roles) before running batch translation. Tools that spend API credit refuse to run until the user approves the cost.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "approve": {"type":"boolean", "description":"Record the user's approval to spend API credit with the models configured now. Only after the user said yes to the estimate."}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "providers_config",
            "description": "Read or update multi-provider role routing (fast=gemini-helium-medium, writer=gemini-helium-high, key_writer=gemini-4-neon-high, master=gemini-4-carbon-high, vision_ocr, image_edit; supports API credit or direct CLI).",
            "inputSchema": {
                "type": "object",
                "properties": { "project_dir": {"type":"string"}, "patch": {"type":"object"} },
                "required": ["project_dir"]
            }
        },
        {
            "name": "bible_sync",
            "description": "Update Localization Bible, character voices, arc-specific relations, or callbacks (for game or shared series) and sync Markdown.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "bible": {"type":"object"},
                    "voices": {"type":"array"},
                    "relations": {"type":"array"},
                    "callbacks": {"type":"array"},
                    "to_series": {"type":"boolean"},
                    "allow_override_locked": {"type":"boolean", "description":"Explicitly replace a locked voice in the selected scope. Locked series profiles take precedence over game profiles."}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "glossary_upsert",
            "description": "Insert/update aligned CJK -> EN + PT-BR glossary terms (protects user/series-locked terms unless allow_override_locked=true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "entries": {"type":"array"},
                    "allow_override_locked": {"type":"boolean"}
                },
                "required": ["project_dir","entries"]
            }
        },
        {
            "name": "glossary_promote_to_series",
            "description": "Promote game glossary terms and/or character voices to the shared Series DB so sequels stay 100% consistent.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "terms": {"type":"array", "items":{"type":"string"}},
                    "speakers": {"type":"array", "items":{"type":"string"}},
                    "lock": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "gold_samples_manage",
            "description": "Upsert or list user-approved Gold Standard calibration scenes (Cenas-Farol) defining this game's unique literary DNA.",
            "inputSchema": {
                "type": "object",
                "properties": { "project_dir": {"type":"string"}, "samples": {"type":"array"} },
                "required": ["project_dir"]
            }
        },
        {
            "name": "scene_context_pack",
            "description": "Compile surgical context for one scene via Aho-Corasick (only hit terms, active voices/relations, matching Gold Samples, callbacks, prev_scene_tail).",
            "inputSchema": {
                "type": "object",
                "properties": { "project_dir": {"type":"string"}, "scene_id": {"type":"string"} },
                "required": ["project_dir","scene_id"]
            }
        },
        {
            "name": "scene_next",
            "description": "Return the next scene(s), required step, editorial_direction and context. Pass agent_id (and optional lease_secs) when running parallel subagents so each claims an atomic lease without collisions; pass limit>1 to pull a batch of independent scene steps in one call.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "scene_id": {"type":"string"},
                    "agent_id": {"type":"string"},
                    "lease_secs": {"type":"integer"},
                    "exclude_scenes": {"type":"array", "items":{"type":"string"}},
                    "limit": {"type":"integer"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "scene_submit_step",
            "description": "Submit Step 1, complete Step 2 (auto-lint), Step 3, Step 4 or mark_audited. Set approved=false for any blocker or conflict. Every issue needs a valid line_id. All three Step 4 votes and winning_lines must cover exactly the cited IDs. Winners are linted before replacement.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "step": {"type":"string", "enum":["step1","step2","step3","step4","mark_audited"]},
                    "payload": {"type":"object"}
                },
                "required": ["project_dir","step","payload"]
            }
        },
        {
            "name": "text_lint",
            "description": "Run 0-token deterministic Rust lint (tags, VWF pixel width, charset, residual CJK, glossary/series lock, AI slop, sliding-window crutches).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "scene_id": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "strict_slop": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "vitality_report",
            "description": "0-token global anti-monotony report (per-speaker lexical diversity, mood rhythm contrast, repeated trigrams, and blinded Removed-Label Voice Test).",
            "inputSchema": {
                "type": "object",
                "properties": { "project_dir": {"type":"string"}, "target_lang": {"type":"string"} },
                "required": ["project_dir"]
            }
        },
        {
            "name": "batch_run",
            "description": "Run locked translation pipeline via configured API/CLI backends (mode='run'), export 50%-off Batch API JSONL (mode='export_jsonl'), or ingest completed Gemini/Anthropic/OpenAI Batch API response JSONL through all FSM/lint gates (mode='import_jsonl').",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "mode": {"type":"string", "enum":["run","export_jsonl","import_jsonl"]},
                    "stage": {"type":"string", "enum":["step1","step2_general","step2_key","step3","step3_general","step3_key"]},
                    "limit_scenes": {"type":"integer"},
                    "jsonl_path": {"type":"string"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "review_editorial_html",
            "description": "Generate standalone dark-theme HTML side-by-side editorial review (CJK | Step 1 | EN | PT-BR) with per-language approval/rejection and anti-stale TSV export, OR pass import_tsv_path to apply a reviewed TSV back into project.redb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "only_key_or_conflicts": {"type":"boolean"},
                    "limit": {"type":"integer"},
                    "import_tsv_path": {"type":"string"},
                    "target_lang": {"type":"string"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "export_translation_pack",
            "description": "Export EN & PT-BR translation packs (reviewed and audited scenes only; the others are listed in left_out) + Markdown docs and automatically trigger Google Drive backup via Prisma.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "out_dir": {"type":"string"},
                    "auto_backup_prisma": {"type":"boolean"},
                    "include_drafts": {"type":"boolean", "description":"Also export drafts and rejected scenes. Default false."}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "backup_sync",
            "description": "Package and send translation, texture (paid images included), series, or full pack (the whole project) to Prisma for automatic Google Drive backup (deduplicated by BLAKE3).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "kind": {"type":"string", "enum":["translation","textures","series","full"]},
                    "extra_paths": {"type":"array", "items":{"type":"string"}},
                    "dest_dir": {"type":"string"},
                    "force": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "backup_restore",
            "description": "Verify a backup pack (.zip) and unpack it into a new or empty folder. Never overwrites existing files.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "pack_path": {"type":"string"},
                    "out_dir": {"type":"string", "description":"New or empty folder. Use the project's original path to keep working on it."}
                },
                "required": ["pack_path", "out_dir"]
            }
        },
        {
            "name": "tex_extract",
            "description": "Native pure-Rust texture extractor (replacing ETE): ISO9660/UDF, PS1 BIN+CUE Mode 2, TIM/TM2/DDS/PNG/TGA, carver, CLUT silhouette clustering, tile assembly, and manifest_texturas.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "source_path": {"type":"string"},
                    "carve_unknown_binaries": {"type":"boolean"},
                    "container_profile": {"type":"string"},
                    "tiles_config": {"type":"string"},
                    "legacy_ete_manifest": {"type":"string"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "tex_ocr_run",
            "description": "2-stage CJK OCR on unique representative layouts: Stage 0 0-token pre-filter -> Stage 1 local PaddleOCR -> Stage 2 surgical crops to Qwen VL / Gemini Vision; ingests confirmed texts into redb scenes. Layouts already read are skipped unless force=true.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "enable_stage2_vision": {"type":"boolean"},
                    "min_stage1_confidence": {"type":"number"},
                    "max_stage2_calls": {"type":"integer"},
                    "ingest_to_scenes": {"type":"boolean"},
                    "force": {"type":"boolean", "description":"Read again what was already read; pays for Stage 2 again."}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "tex_recreate",
            "description": "Hybrid texture recreation: tier1_rust (cosmic-text+tiny-skia with optional font_presets.toml), tier1_batch (render whole series_id with one preset), sdf_font (Euclidean SDF 2x..8x bitmap font upscaler), font_grid (uniform TrueType T8 atlas with EN+PT-BR accents), tier2_aistudio, tier3_next_job / tier3_submit.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "mode": {"type":"string", "enum":["tier1_rust","tier1_batch","sdf_font","font_grid","tier2_aistudio","tier3_next_job","tier3_submit"]},
                    "layout_key": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "text_override": {"type":"string"},
                    "typography": {"type":"object"},
                    "preset": {"type":"string"},
                    "font_presets_path": {"type":"string"},
                    "series_id": {"type":"string"},
                    "scale": {"type":"integer"},
                    "charset": {"type":"string"},
                    "grid_cols": {"type":"integer"},
                    "grid_rows": {"type":"integer"},
                    "cell_w": {"type":"integer"},
                    "cell_h": {"type":"integer"},
                    "out_png": {"type":"string"},
                    "style_hint": {"type":"string"},
                    "submitted_png_path": {"type":"string"}
                },
                "required": ["project_dir","mode"]
            }
        },
        {
            "name": "tex_review_html",
            "description": "Generate standalone dark-theme texture conference HTML (/ocr pattern: checkerboard RGBA, assembled full-screen tiles, Pedido anterior on Round 2+, TSV export).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "round": {"type":"integer"},
                    "only_pending_or_rejected": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "tex_review_import_tsv",
            "description": "Import conference TSV for target_lang: freeze approved layouts and re-queue ONLY rejected layouts carrying justificativa to previous_feedback. Rows reviewed on an image that has changed since are not applied and come back in ignored_rows.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "tsv_path": {"type":"string"}
                },
                "required": ["project_dir","tsv_path"]
            }
        },
        {
            "name": "tex_colab_pack",
            "description": "Export lightweight Colab upload zip (no AI models) OR run 0-token post-Colab HD/16:9 audit (100% RGBA8, coverage, 4x center fidelity).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "action": {"type":"string", "enum":["export_upload","audit_hd"]},
                    "colab_hd_path": {"type":"string"}
                },
                "required": ["project_dir","action"]
            }
        },
        {
            "name": "tex_export_pack",
            "description": "Export 3-track texture packs (Trilha A 1x native 4:3/TIM/TM2, Trilha B HD 4:3 for emulator/iso or tiled scenes, Trilha C full 16:9 + wings + recomp_widescreen_manifest.json when target_runtime=recomp) + export_manifest.json + Prisma backup.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "out_dir": {"type":"string"},
                    "require_approved": {"type":"boolean"},
                    "auto_backup_prisma": {"type":"boolean"},
                    "target_runtime": {"type":"string", "enum":["iso","emulator","recomp"]},
                    "scale": {"type":"integer"},
                    "reuse_policy": {"type":"string", "enum":["warn_first","warn_last","average","error"]},
                    "preserve_tree": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "tex_assemble",
            "description": "Assemble fragmented pre-rendered scenario tiles without re-extracting PNGs: mode=config (.toml/.json/.tsv with layer/anim/rotate_deg/preserve_alpha), mode=probe_grid (uniform sequential folder border-continuity), or mode=vram_auto (regex + 2D VRAM stitching). Emits cyan grid-overlay previews and seam scores.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "mode": {"type":"string", "enum":["config","probe_grid","vram_auto"]},
                    "tiles_config": {"type":"string"},
                    "folder_prefix": {"type":"string"},
                    "group_id": {"type":"string"},
                    "cols": {"type":"integer"},
                    "write_previews": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "tex_disassemble",
            "description": "Checked disassembly of one assembled upscaled layout back into individual game tiles/sheets with inverse flip/rotation, 4:3 center crop, optional preserve_alpha, reused-tile conflict policy, and pixel-exact roundtrip verification.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "layout_key": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "image_path": {"type":"string"},
                    "out_dir": {"type":"string"},
                    "scale": {"type":"integer"},
                    "reuse_policy": {"type":"string", "enum":["warn_first","warn_last","average","error"]},
                    "preserve_tree": {"type":"boolean"}
                },
                "required": ["project_dir","layout_key"]
            }
        },
        {
            "name": "vwf_shorten_overflows",
            "description": "/inserir-iso VWF overflow auto-shortening loop: sends ONLY lines exceeding max_px/max_lines to role.writer until 0 overflows.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "max_rounds": {"type":"integer"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "tex_upscale_plan",
            "description": "Economical Nano Banana 3 upscale planner: target_runtime gate (default emulator=no 16:9; recomp=16:9), series_id packing + STYLE ANCHOR, dominant palette hex lock, native aspect ratios, overlapping macro-tiling for large scenes, BLAKE3 cache, and fault-tolerant chunked/checkpointed run_workflow wave scripts (up to 50 jobs/wave, chunks 1..12).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "scale": {"type":"integer"},
                    "wave_size": {"type":"integer"},
                    "chunk_size": {"type":"integer"},
                    "pilot_only": {"type":"boolean"},
                    "only_rejected": {"type":"boolean"},
                    "include_3d": {"type":"boolean"},
                    "include_sprites": {"type":"boolean"},
                    "target_runtime": {"type":"string", "enum":["iso","emulator","recomp"]},
                    "color_lock": {"type":"string", "enum":["auto","off","global","wavelet","strict"]},
                    "type_overrides": {"type":"object"},
                    "engine_overrides": {"type":"object"},
                    "series_overrides": {"type":"object"},
                    "series_anchors": {"type":"object"},
                    "auto_anchor_approved": {"type":"boolean"},
                    "max_single_shot_1x": {"type":"integer"},
                    "macro_overlap_1x": {"type":"integer"},
                    "image_size": {"type":"string", "enum":["1K","2K","4K"]}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "tex_classify",
            "description": "Classify extracted/assembled textures into T1..T8, Sprite, or Skip3D and export physically separated category folders (keeping sprites isolated from upscaling).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "type_overrides": {"type":"object"},
                    "engine_overrides": {"type":"object"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "tex_upscale_run_wave",
            "description": "Execute a planned Nano Banana 3 wave via AI Studio API (rate-limited + retry + immutable cache + optional auto_ingest) OR return compact run_workflow wave packet for Antigravity image-generator (1 wakeup/wave).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "wave_index": {"type":"integer"},
                    "provider": {"type":"string", "enum":["antigravity_workflow","aistudio_api"]},
                    "auto_ingest": {"type":"boolean"},
                    "delay_ms": {"type":"integer"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "tex_upscale_ingest",
            "description": "0-token deterministic post-processing of NB3 atlas outputs: edge-only chroma despill + ATST (<20->0), SAD shift alignment, macro-tile cosine-feather stitching, OKLab color-lock (tunable at 0 quota via force_reingest + color_lock), CLUT propagation, combined QA (UV IoU, ΔE, ΔL, mask_residue, seam_jump), and BLAKE3 cache.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "atlas_id": {"type":"string"},
                                "output_path": {"type":"string"}
                            },
                            "required": ["atlas_id","output_path"]
                        }
                    },
                    "layout_results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "layout_key": {"type":"string"},
                                "output_path": {"type":"string"}
                            },
                            "required": ["layout_key","output_path"]
                        }
                    },
                    "layout_dir": {"type":"string"},
                    "lang": {"type":"string"},
                    "scale": {"type":"integer"},
                    "ingest_cached": {"type":"boolean"},
                    "force_reingest": {"type":"boolean"},
                    "color_lock": {"type":"string", "enum":["auto","off","global","wavelet","strict"]},
                    "model_used": {"type":"string"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "fmv_init",
            "description": "MANDATORY Undub/FMV step 1: register voiced FMVs (prefer lossless WAV audio to avoid ~26ms MP3 seek delay), exact FPS, dimensions, and optional draft cues into .gametrans/fmv/manifest.json. Never ask an LLM to guess timestamps on full audio files.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "fmvs": {"type":"array", "items":{"type":"object"}},
                    "input_path": {"type":"string"},
                    "scene_prefix": {"type":"string"},
                    "source_lang": {"type":"string"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "fmv_align",
            "description": "MANDATORY Undub/FMV step 2: run Demucs (htdemucs) vocal separation + independent Whisper (fp16, LayerNorm fp32 for 6 GB GPUs) scan + Silero VAD block-windowed forced alignment (with raw-audio fallback on shouts/whispers) and slice short MP3s of any suspect cues for quick audition. Requires shared audio_venv (set GAMETRANS_AUDIO_PYTHON or pass setup_venv=true).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "mode": {"type":"string", "enum":["separate","scan","align","all"]},
                    "model": {"type":"string"},
                    "slugs": {"type":"string"},
                    "blocks_path": {"type":"string"},
                    "python_bin": {"type":"string"},
                    "use_demucs": {"type":"boolean"},
                    "pad_before": {"type":"number"},
                    "pad_after": {"type":"number"},
                    "min_gap_frames": {"type":"integer"},
                    "slice_suspects": {"type":"boolean"},
                    "setup_venv": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "fmv_review_html",
            "description": "MANDATORY Undub/FMV step 3: generate standalone HTML audio+subtitle preview (with ±0.1s nudges, loop cue, Omitir/skip toggle, and JSON export) for user approval before burning subtitles into FMVs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "out_path": {"type":"string"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "fmv_apply_edits",
            "description": "MANDATORY Undub/FMV step 4: import user timing/skip JSON edits (preserving skipped line_ids so project.redb never shifts), validate strict frame-level non-overlap, export project_scan-compatible fmv_scenes.json, and (gated on approve=true) emit fmv_index.json + per-language SRTs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "edits": {"type":"object"},
                    "edits_path": {"type":"string"},
                    "approve": {"type":"boolean"},
                    "allow_unapproved": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "insert_init",
            "description": "Create or validate `.gametrans/insertion_profile.toml` capturing Western-into-Eastern insertion rules and per-game quirks (with 8 platform presets and optional series_profile inheritance). Automatically hooked into text_lint and scene_context_pack.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "preset": {"type":"string", "enum":["ps1_sjis_jp","ps1_custom_tbl","ps2_sjis_iso","ps2_utf8_iso","retro_8_16bit","handheld_nds_psp","pc_utf8","custom"]},
                    "input_path": {"type":"string"},
                    "profile": {"type":"object"},
                    "series_profile": {"type":"string"},
                    "overwrite": {"type":"boolean"},
                    "validate_only": {"type":"boolean"},
                    "write_guide": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "insert_rules",
            "description": "Read-only Western-into-Eastern insertion advisor: returns profile validation, per-game quirks, auto-detected risks (PT-BR accents in Shift-JIS, tategaki vertical text, SOV->SVO multi-var order, fixed-width expansion, unverified critical quirks, unapproved FMV), and optionally the full embedded guide Markdown.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "include_guide": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "insert_font_plan",
            "description": "Audit corpus glyph usage & missing chars against encoding/font, rank DTE/MTE compression candidates, optionally remap missing Western glyphs into spare .tbl slots or a hex range, and optionally render a TrueType RGBA atlas + measured tight VWF font_widths.json + raw 1/2/4/8bpp packed tiles.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "target_langs": {"type":"array", "items":{"type":"string"}},
                    "include_es_fr": {"type":"boolean"},
                    "dte_max": {"type":"integer"},
                    "generate_remap": {"type":"boolean"},
                    "start_hex": {"type":"string"},
                    "end_hex": {"type":"string"},
                    "hex_little_endian": {"type":"boolean"},
                    "render_atlas": {"type":"boolean"},
                    "font_path": {"type":"string"},
                    "cell_w": {"type":"integer"},
                    "cell_h": {"type":"integer"},
                    "cols": {"type":"integer"},
                    "bpp": {"type":"integer", "enum":[1,2,4,8]},
                    "msb_first": {"type":"boolean"},
                    "out_dir": {"type":"string"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "insert_prepare",
            "description": "Deterministic 0-token Western-into-Eastern insertion pass: normalizes typography/width/diacritics, validates tag parity/order/pairs/anchors/eastern leaks/custom per-game regex checks, performs pixel/char/balanced/page wrapping, encodes (UTF-8/UTF-16/Shift-JIS/EUC-JP/GBK/GB18030/Big5/EUC-KR/Win-1252/ASCII/.tbl+DTE+raw escapes) with round-trip verification, enforces global gates (unreviewed scenes, critical quirks, FMV approval), and emits report_<lang>.json + gated prepared_<lang>.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "profile_path": {"type":"string"},
                    "slot_map_path": {"type":"string"},
                    "translations_path": {"type":"string"},
                    "out_dir": {"type":"string"},
                    "allow_draft": {"type":"boolean"},
                    "max_issues": {"type":"integer"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "insert_apply",
            "description": "Apply gated prepared_<lang>.json into declarative [[targets]] (fixed_slots, pointer_table u16/u24/u32/i32 LE/BE with shift/bias/or_mask/deduplicate/reserved_ranges/size_field, length_prefixed, or json_map) with optional zlib/lzss/rle round-trip compression, read-only source guard, dry_run, and mandatory pointer/payload read-back verification.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "prepared_path": {"type":"string"},
                    "target_ids": {"type":"string"},
                    "dry_run": {"type":"boolean"},
                    "allow_draft": {"type":"boolean"}
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "disc_pack",
            "description": "Streaming disc-image and patch tool: inspect (ISO9660/UDF/MODE2-2352), rebuild (raw-aware ISO9660 preserving Form 2 XA/STR/IKI bit-for-bit, shifting interleaved subdirs + L/M path tables, fixed_lba_files lock, ECMA-130 EDC/ECC/MSF regeneration, .cue output), verify (sync/MSF/EDC/ECC, fixed LBAs, raw_unchanged_files bit-for-bit with wildcard *), or xdelta (xdelta3 encode + mandatory BLAKE3 decode round-trip).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type":"string", "enum":["inspect","rebuild","verify","xdelta"]},
                    "project_dir": {"type":"string"},
                    "source_image": {"type":"string"},
                    "output_image": {"type":"string"},
                    "reference_image": {"type":"string"},
                    "modified_image": {"type":"string"},
                    "patch_path": {"type":"string"},
                    "form1_replacements": {"type":"object"},
                    "raw_replacements": {"type":"object"},
                    "fixed_lba_files": {"type":"array", "items":{"type":"string"}},
                    "raw_unchanged_files": {"type":"array", "items":{"type":"string"}},
                    "preserve_sector_count": {"type":"boolean"},
                    "generate_cue": {"type":"boolean"},
                    "expected_sectors": {"type":"integer"},
                    "max_ecc_sectors": {"type":"integer"},
                    "xdelta3_bin": {"type":"string"},
                    "skip_vision_gate": {"type":"boolean"},
                    "agy_vision_bin": {"type":"string"}
                },
                "required": ["action"]
            }
        },
        {
            "name": "insert_qa_vision",
            "description": "Bridge to agy-vision (av-l10n) deterministic localization QA & anti-shortcut ledger (.gametrans/vision/qa_ledger.redb): plan (generate sampling checkpoints from prepared_<lang>.json with auto-discovered font_atlas/font_widths/allow_eastern_chars/alpha_mode/source_glyph_sheets/fmv_manifest), check (stateless PNG/manifest l10n audit), run_scene (link screenshot PNG via qa_scene_id + image_path and update ledger), run_batch, status (suite-status with binary BLAKE3 staleness check), waive, gallery (build gallery.html), and ocr_status.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type":"string", "enum":["plan","check","run_scene","run_batch","status","waive","gallery","ocr_status"]},
                    "project_dir": {"type":"string"},
                    "project_id": {"type":"string"},
                    "target_lang": {"type":"string"},
                    "source_lang": {"type":"string"},
                    "prepared_json_path": {"type":"string"},
                    "binary_path": {"type":"string"},
                    "binary_blake3": {"type":"string"},
                    "ledger_path": {"type":"string"},
                    "out_dir": {"type":"string"},
                    "gallery_path": {"type":"string"},
                    "max_samples": {"type":"integer"},
                    "register_in_ledger": {"type":"boolean"},
                    "manifest_path": {"type":"string"},
                    "manifests": {"type":"array", "items":{"type":"string"}},
                    "image_path": {"type":"string"},
                    "qa_scene_id": {"type":"string"},
                    "scene_id": {"type":"string"},
                    "line_id": {"type":"string"},
                    "page_index": {"type":"integer"},
                    "expected_text": {"type":"string"},
                    "source_text": {"type":"string"},
                    "roi": {"type":"array", "items":{"type":"integer"}, "minItems": 4, "maxItems": 4},
                    "border_inset_px": {"type":"integer"},
                    "role": {"type":"string"},
                    "platform_alpha_mode": {"type":"string"},
                    "reference_untranslated_path": {"type":"string"},
                    "font_atlas_path": {"type":"string"},
                    "font_widths_path": {"type":"string"},
                    "source_glyph_sheets": {"type":"array", "items":{"type":"string"}},
                    "fmv_manifest_path": {"type":"string"},
                    "audio_wav_path": {"type":"string"},
                    "audio_time_ms": {"type":"integer"},
                    "allow_eastern_chars": {"type":"string"},
                    "enable_paddle_ocr": {"type":"boolean"},
                    "ocr_models_dir": {"type":"string"},
                    "profile": {"type":"string", "enum":["full","visual","audio","l10n"]},
                    "exec_command": {"type":"array", "items":{"type":"string"}},
                    "reason": {"type":"string"},
                    "waived_by": {"type":"string"},
                    "agy_vision_bin": {"type":"string"}
                },
                "required": ["action"]
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_optional_roi_handles_null_and_rejects_u32_overflow() {
        assert_eq!(parse_optional_roi(None).unwrap(), None);
        assert_eq!(parse_optional_roi(Some(&Value::Null)).unwrap(), None);
        assert_eq!(
            parse_optional_roi(Some(&json!([10, 20, 300, 40]))).unwrap(),
            Some([10, 20, 300, 40])
        );
        assert!(parse_optional_roi(Some(&json!([1, 2, 3]))).is_err());
        assert!(parse_optional_roi(Some(&json!([0, 0, 4_294_967_296u64, 10]))).is_err());
    }

    #[test]
    fn parse_optional_u32_handles_null_and_rejects_overflow() {
        let obj = json!({"ok": 7, "nil": null, "huge": 4_294_967_296u64});
        assert_eq!(parse_optional_u32(&obj, "missing").unwrap(), None);
        assert_eq!(parse_optional_u32(&obj, "nil").unwrap(), None);
        assert_eq!(parse_optional_u32(&obj, "ok").unwrap(), Some(7));
        assert!(parse_optional_u32(&obj, "huge").is_err());
    }
}
