use crate::ops::{ensure_cost_approved, load_lint_config, project_db_path, providers_cfg_path};
use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use gt_core::{
    BackupKind, ChromaMode, ColorLockMode, LayoutReviewStatus, Nb3CacheEntry, ProjectDb,
    RecreationTier, TargetLang, TextureJob, TextureLayout, TextureTypeId,
    TileReusePolicy, UpscaleEngine,
};
use gt_llm::{
    ProvidersConfig, http_client, invoke_image_edit, invoke_image_edit_with_opts, shorten_vwf_overflows,
};
use gt_ocr::{OcrRunOptions, run_ocr_pipeline};
use gt_prisma::{BackupSyncResult, create_and_deliver_backup_pack, default_prisma_backup_root};
use gt_tex::{
    DEFAULT_ATST_CUTOFF, ExportOptions, ExtractOptions, TilesConfig, TypographySpec,
    UpscalePlanOptions, audit_colab_hd_pack, bleed_alpha_rgb, build_upscale_plan,
    classify_and_separate_textures, cluster_textures_to_layouts, detect_and_assemble_tiles,
    disassemble_single_layout, enforce_atst_cutoff, export_colab_upload_zip,
    export_dual_track_with_opts, extract_textures, generate_texture_conference_html,
    import_legacy_ete_manifest, import_review_tsv, ingest_direct_layouts, load_font_preset,
    load_tiles_config, measure_uv_qa, probe_uniform_grid, propagate_clut_variant,
    recover_rgba_from_reference, render_truetype_font_grid, render_typography_tier1,
    unpack_and_qa_atlas_with_opts, upscale_bitmap_font_sdf, validate_rgba_hygiene,
    write_assembly_grid_preview, write_qa_report,
};

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn textures_work_dir(project_dir: &Path) -> PathBuf {
    project_dir.join(".gametrans").join("textures")
}

/// Everything in the texture folder that cannot be rebuilt for free: paid images, translations and
/// manifests. Folders that `tex_extract` or `tex_upscale_plan` recreate (`atlas_inputs`) stay out.
pub fn texture_backup_paths(project_dir: &Path) -> Result<Vec<PathBuf>> {
    let work_dir = textures_work_dir(project_dir);
    if !work_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut paths = Vec::new();
    for entry in fs::read_dir(work_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if ["extracted_png", "extracted_native", "assembled_orig"]
            .iter()
            .any(|d| name == *d)
        {
            continue;
        }
        let path = entry.path();
        if name == "upscale" && path.is_dir() {
            collect_upscale_backup_paths(&path, &mut paths)?;
        } else {
            paths.push(path);
        }
    }
    Ok(paths)
}

fn collect_upscale_backup_paths(upscale_dir: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
    for lang_entry in fs::read_dir(upscale_dir)? {
        let lang_entry = lang_entry?;
        let lang_path = lang_entry.path();
        if !lang_path.is_dir() {
            paths.push(lang_path);
            continue;
        }
        for sub_entry in fs::read_dir(lang_path)? {
            let sub_entry = sub_entry?;
            let sub_name = sub_entry.file_name();
            if sub_name != "atlas_inputs" && sub_name != "inputs" {
                paths.push(sub_entry.path());
            }
        }
    }
    Ok(())
}

/// Phase 2: Native pure-Rust texture extraction (ISO/BIN+CUE/game.toml/carver/dumps) or legacy ETE manifest import.
pub fn op_tex_extract(
    project_dir: &Path,
    source_path: Option<&Path>,
    carve_unknown_binaries: bool,
    container_profile: Option<&Path>,
    tiles_config: Option<&Path>,
    legacy_ete_manifest: Option<&Path>,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let work_dir = textures_work_dir(project_dir);
    fs::create_dir_all(&work_dir)?;

    if let Some(ete_path) = legacy_ete_manifest {
        let textures = import_legacy_ete_manifest(ete_path)?;
        let layouts = cluster_textures_to_layouts(&textures, &[]);
        db.upsert_textures(&textures)?;
        db.upsert_layouts(&layouts)?;
        return Ok(json!({
            "mode": "legacy_ete_import",
            "textures_imported": textures.len(),
            "layouts_clustered": layouts.len()
        }));
    }

    let src = source_path
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&meta.source_dir));
    let opts = ExtractOptions {
        game_slug: meta.slug.clone(),
        carve_unknown_binaries,
        container_profile: container_profile.map(PathBuf::from),
        tiles_config: tiles_config.map(PathBuf::from),
    };
    let report = extract_textures(&src, &work_dir, &opts)?;
    db.replace_textures_and_layouts(&report.textures, &report.layouts)?;

    Ok(json!({
        "source": src.to_string_lossy(),
        "textures_extracted": report.textures.len(),
        "unique_layouts": report.layouts.len(),
        "tile_assemblies": report.tile_assemblies.len(),
        "outpaint_169_candidates": report.outpaint_169_count,
        "manifest_texturas": report.manifest_path,
        "manifest_outpaint_169": report.outpaint_manifest_path
    }))
}

/// Phase 2: 2-Stage CJK OCR (0-token pre-filter -> Stage 1 local PaddleOCR -> Stage 2 Qwen VL / Gemini Vision crops).
pub async fn op_tex_ocr_run(
    project_dir: &Path,
    enable_stage2_vision: bool,
    min_stage1_confidence: f32,
    max_stage2_calls: usize,
    ingest_to_scenes: bool,
    force: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let providers = ProvidersConfig::load_or_default(&providers_cfg_path(project_dir))?;
    if enable_stage2_vision {
        ensure_cost_approved(&db, &[&providers.vision_ocr])
            .context("OCR Stage 2 (turn it off with stage2_vision=false to read only with the local OCR)")?;
    }
    let ocr_dir = textures_work_dir(project_dir).join("ocr");

    let opts = OcrRunOptions {
        source_lang: meta.source_lang,
        enable_stage2_vision,
        min_stage1_confidence,
        max_stage2_calls,
        ingest_to_scenes,
        force,
    };
    let report = run_ocr_pipeline(&db, &providers, &ocr_dir, &opts).await?;
    Ok(serde_json::to_value(report)?)
}

#[derive(Clone, Debug, Default)]
pub struct RecreateExtraOpts<'a> {
    pub preset: Option<&'a str>,
    pub font_presets_path: Option<&'a Path>,
    pub series_id: Option<&'a str>,
    pub scale: u32,
    pub charset: Option<&'a str>,
    pub grid_cols: u32,
    pub grid_rows: u32,
    pub cell_w: u32,
    pub cell_h: u32,
    pub out_png: Option<&'a Path>,
}

/// Phase 3: Hybrid Texture Recreation:
/// - `tier1_rust`: deterministic 0-token Rust typography (`cosmic-text` + `tiny-skia`, optional `font_presets.toml`)
/// - `tier1_batch`: render an entire `series_id` with one shared `preset` / `TypographySpec`
/// - `sdf_font`: crisp Euclidean SDF 2x..8x bitmap-font upscaler (`T8`, 0 NB3 calls)
/// - `font_grid`: uniform pixel-aligned TrueType `T8` atlas generator (EN + PT-BR accents)
/// - `tier2_aistudio` / `tier3_next_job` / `tier3_submit`
fn resolve_typography_spec(
    project_dir: &Path,
    typography: Option<TypographySpec>,
    extra: &RecreateExtraOpts<'_>,
) -> Result<TypographySpec> {
    if let Some(mut spec) = typography {
        if let Some(pname) = extra.preset.or(spec.preset_name.as_deref()) {
            let p = extra
                .font_presets_path
                .map(PathBuf::from)
                .unwrap_or_else(|| project_dir.join("font_presets.toml"));
            if extra.preset.is_some() || extra.font_presets_path.is_some() || p.exists() {
                let mut base = load_font_preset(&p, pname)?;
                if !spec.text.is_empty() {
                    base.text = spec.text;
                }
                if spec.bbox.is_some() {
                    base.bbox = spec.bbox;
                }
                if spec.fixed_font_px.is_some() {
                    base.fixed_font_px = spec.fixed_font_px;
                }
                return Ok(base);
            }
        }
        spec.preset_name = extra.preset.map(str::to_string).or(spec.preset_name);
        return Ok(spec);
    }
    if let Some(pname) = extra.preset {
        let p = extra
            .font_presets_path
            .map(PathBuf::from)
            .unwrap_or_else(|| project_dir.join("font_presets.toml"));
        return load_font_preset(&p, pname);
    }
    Ok(TypographySpec::default())
}

#[allow(clippy::too_many_arguments)]
pub async fn op_tex_recreate_ext(
    project_dir: &Path,
    mode: &str,
    layout_key: Option<&str>,
    target_lang: TargetLang,
    text_override: Option<&str>,
    typography: Option<TypographySpec>,
    style_hint: Option<&str>,
    submitted_png_path: Option<&Path>,
    extra: RecreateExtraOpts<'_>,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let work_dir = textures_work_dir(project_dir);
    let trans_dir = work_dir.join("translated").join(target_lang.as_str());
    let prop_dir = work_dir.join("propagated").join(target_lang.as_str());
    fs::create_dir_all(&trans_dir)?;
    fs::create_dir_all(&prop_dir)?;

    let knowledge = db.merged_knowledge()?;

    match mode {
        "tier1_rust" => {
            let key = layout_key
                .ok_or_else(|| anyhow!("mode 'tier1_rust' requires 'layout_key'"))?;
            let mut lyt = db
                .get_layout(key)?
                .ok_or_else(|| anyhow!("texture layout '{key}' not found"))?;
            let translated_text = resolve_layout_target_text(&db, &lyt, target_lang, text_override)?;

            let orig_path = layout_orig_path(&lyt);
            let orig_img = image::open(orig_path)
                .with_context(|| format!("opening original layout {orig_path}"))?
                .to_rgba8();

            let mut spec = resolve_typography_spec(project_dir, typography, &extra)?;
            spec.text = translated_text.clone();
            let rendered = render_typography_tier1(&orig_img, &spec)?;
            let hygiene = validate_rgba_hygiene(&rendered, lyt.has_alpha, lyt.ps2_alpha);

            let out_png = trans_dir.join(format!("{}_r{}.png", lyt.key, lyt.round_for(target_lang)));
            rendered.save(&out_png)?;

            let propagated = propagate_all_variants(&lyt, &orig_img, &rendered, &prop_dir)?;
            update_layout_translation(
                &mut lyt,
                target_lang,
                translated_text,
                &out_png,
                spec.font_family.clone(),
                RecreationTier::RustTypography,
                propagated.clone(),
            );
            db.upsert_layout(&lyt)?;

            Ok(json!({
                "tier": "tier1_rust",
                "layout_key": lyt.key,
                "translated_png": out_png.to_string_lossy(),
                "rgba_hygiene": hygiene,
                "propagated_variants": propagated.len()
            }))
        }
        "tier2_aistudio" => {
            let key = layout_key
                .ok_or_else(|| anyhow!("mode 'tier2_aistudio' requires 'layout_key'"))?;
            let mut lyt = db
                .get_layout(key)?
                .ok_or_else(|| anyhow!("texture layout '{key}' not found"))?;
            let translated_text = resolve_layout_target_text(&db, &lyt, target_lang, text_override)?;

            let orig_path = layout_orig_path(&lyt);
            let orig_bytes = fs::read(orig_path)?;
            let orig_img = image::load_from_memory(&orig_bytes)?.to_rgba8();

            let edit_prompt = build_nano_banana_prompt(
                &meta.name,
                &lyt,
                &translated_text,
                target_lang,
                &knowledge.bible.style_anchors,
                style_hint,
            );

            let cfg = ProvidersConfig::load_or_default(&providers_cfg_path(project_dir))?;
            ensure_cost_approved(&db, &[&cfg.image_edit])?;
            let client = http_client()?;
            let resp = invoke_image_edit(&client, &cfg.image_edit, &orig_bytes, &edit_prompt).await?;
            let raw_path = trans_dir.join(format!("{}_r{}_raw.png", lyt.key, lyt.round_for(target_lang)));
            let raw_edited = decode_paid_image(&resp.image_bytes, &raw_path)?;

            // Mandatory 0-token Rust post-processing: RGBA recovery + ATST cutoff + anti-halo bleed + UV QA!
            let cleaned = recover_rgba_from_reference(&raw_edited, &orig_img);
            let hygiene = validate_rgba_hygiene(&cleaned, lyt.has_alpha, lyt.ps2_alpha);
            let uv_diff_path = work_dir
                .join("uv_diff")
                .join(target_lang.as_str())
                .join(format!("{}_uv_diff.png", lyt.key));
            let uv_qa = measure_uv_qa(
                &orig_img,
                &cleaned,
                if lyt.has_alpha { ChromaMode::Green } else { ChromaMode::Opaque },
                if lyt.has_alpha {
                    Some(uv_diff_path.as_path())
                } else {
                    None
                },
            )?;
            lyt.uv_qa_by_lang.insert(target_lang, uv_qa.clone());

            let out_png = trans_dir.join(format!("{}_r{}.png", lyt.key, lyt.round_for(target_lang)));
            cleaned.save(&out_png)?;

            let propagated = propagate_all_variants(&lyt, &orig_img, &cleaned, &prop_dir)?;
            update_layout_translation(
                &mut lyt,
                target_lang,
                translated_text,
                &out_png,
                format!("AI Studio ({})", resp.model_used),
                RecreationTier::AiStudioNanoBanana,
                propagated.clone(),
            );
            db.upsert_layout(&lyt)?;

            Ok(json!({
                "tier": "tier2_aistudio",
                "model_used": resp.model_used,
                "layout_key": lyt.key,
                "translated_png": out_png.to_string_lossy(),
                "rgba_hygiene": hygiene,
                "uv_qa": uv_qa,
                "propagated_variants": propagated.len(),
                "api_notes": resp.notes
            }))
        }
        "tier3_next_job" => {
            let layouts = db.list_layouts()?;
            let next = if let Some(k) = layout_key {
                layouts.into_iter().find(|l| l.key == k)
            } else {
                layouts.into_iter().find(|l| {
                    let st = l.review_status_for(target_lang);
                    st != LayoutReviewStatus::Approved
                        && (l.translated_path_for(target_lang).is_none()
                            || st == LayoutReviewStatus::Rejected)
                })
            };

            let Some(lyt) = next else {
                return Ok(json!({
                    "has_job": false,
                    "message": "No pending or rejected texture layouts left for Tier 3 Nano Banana."
                }));
            };

            let translated_text =
                resolve_layout_target_text(&db, &lyt, target_lang, text_override)
                    .unwrap_or_else(|_| lyt.source_text.clone());
            let orig_path = layout_orig_path(&lyt).to_string();
            let round = lyt.round_for(target_lang);
            let expected_out = trans_dir
                .join(format!("{}_r{}_raw.png", lyt.key, round))
                .to_string_lossy()
                .into_owned();
            let prompt_brief = build_nano_banana_prompt(
                &meta.name,
                &lyt,
                &translated_text,
                target_lang,
                &knowledge.bible.style_anchors,
                style_hint,
            );
            let job = TextureJob {
                job_id: format!("job_{}_{}_r{}", lyt.key, target_lang.as_str(), round),
                layout_key: lyt.key.clone(),
                target_lang,
                tier: RecreationTier::AntigravityNanoBanana,
                status: "dispatched_to_agent".into(),
                prompt_brief: prompt_brief.clone(),
                input_png: orig_path.clone(),
                expected_output_png: expected_out.clone(),
                updated_at: Utc::now(),
            };
            db.upsert_tex_job(&job)?;

            Ok(json!({
                "has_job": true,
                "tier": "tier3_antigravity_nano_banana",
                "instructions": "Invoke Antigravity's `image-generator` (Nano Banana) subagent using `input_png` as reference and `prompt_brief`, then call `tex_recreate` with mode='tier3_submit' and the saved PNG path.",
                "job": job,
                "layout_dims": [lyt.width, lyt.height],
                "has_alpha": lyt.has_alpha,
                "ps2_alpha": lyt.ps2_alpha,
                "previous_feedback": lyt.previous_feedback_for(target_lang)
            }))
        }
        "tier3_submit" => {
            let key = layout_key
                .ok_or_else(|| anyhow!("mode 'tier3_submit' requires 'layout_key'"))?;
            let sub_png = submitted_png_path
                .ok_or_else(|| anyhow!("mode 'tier3_submit' requires 'submitted_png_path'"))?;
            let mut lyt = db
                .get_layout(key)?
                .ok_or_else(|| anyhow!("texture layout '{key}' not found"))?;

            let orig_path = layout_orig_path(&lyt).to_string();
            let orig_img = image::open(&orig_path)?.to_rgba8();
            let edited_img = image::open(sub_png)
                .with_context(|| format!("opening submitted PNG {}", sub_png.display()))?
                .to_rgba8();

            // Mandatory 0-token Rust post-processing: RGBA recovery + ATST cutoff + anti-halo bleed + UV QA!
            let mut cleaned = recover_rgba_from_reference(&edited_img, &orig_img);
            if lyt.has_alpha {
                enforce_atst_cutoff(&mut cleaned, DEFAULT_ATST_CUTOFF);
            }
            bleed_alpha_rgb(&mut cleaned, 6);
            let hygiene = validate_rgba_hygiene(&cleaned, lyt.has_alpha, lyt.ps2_alpha);
            let uv_diff_path = work_dir
                .join("uv_diff")
                .join(target_lang.as_str())
                .join(format!("{}_uv_diff.png", lyt.key));
            let uv_qa = measure_uv_qa(
                &orig_img,
                &cleaned,
                if lyt.has_alpha { ChromaMode::Green } else { ChromaMode::Opaque },
                if lyt.has_alpha {
                    Some(uv_diff_path.as_path())
                } else {
                    None
                },
            )?;
            lyt.uv_qa_by_lang.insert(target_lang, uv_qa.clone());

            let round = lyt.round_for(target_lang);
            let out_png = trans_dir.join(format!("{}_r{}.png", lyt.key, round));
            cleaned.save(&out_png)?;

            let translated_text =
                resolve_layout_target_text(&db, &lyt, target_lang, text_override)
                    .unwrap_or_else(|_| lyt.source_text.clone());
            let propagated = propagate_all_variants(&lyt, &orig_img, &cleaned, &prop_dir)?;
            update_layout_translation(
                &mut lyt,
                target_lang,
                translated_text,
                &out_png,
                "Nano Banana (Antigravity)".into(),
                RecreationTier::AntigravityNanoBanana,
                propagated.clone(),
            );
            db.upsert_layout(&lyt)?;

            db.upsert_tex_job(&TextureJob {
                job_id: format!("job_{}_{}_r{}", lyt.key, target_lang.as_str(), round),
                layout_key: lyt.key.clone(),
                target_lang,
                tier: RecreationTier::AntigravityNanoBanana,
                status: "completed_cleaned".into(),
                prompt_brief: String::new(),
                input_png: orig_path.to_string(),
                expected_output_png: out_png.to_string_lossy().into_owned(),
                updated_at: Utc::now(),
            })?;

            Ok(json!({
                "tier": "tier3_submit",
                "layout_key": lyt.key,
                "cleaned_png": out_png.to_string_lossy(),
                "rgba_hygiene": hygiene,
                "uv_qa": uv_qa,
                "propagated_variants": propagated.len()
            }))
        }
        "tier1_batch" => {
            let sid = extra
                .series_id
                .ok_or_else(|| anyhow!("mode 'tier1_batch' requires 'series_id'"))?;
            let base_spec = resolve_typography_spec(project_dir, typography, &extra)?;
            let mut layouts = db.list_layouts()?;
            let mut rendered_keys = Vec::new();
            for lyt in layouts.iter_mut() {
                if lyt.series_id.as_deref() != Some(sid) {
                    continue;
                }
                let Ok(txt) = resolve_layout_target_text(&db, lyt, target_lang, text_override) else {
                    continue;
                };
                // Prefer an already-upscaled clean plate when present, else original 1x.
                let base_path = lyt
                    .translated_path_for(target_lang)
                    .filter(|p| lyt.upscale_engine == UpscaleEngine::Nb3CleanPlate && Path::new(p).exists())
                    .unwrap_or_else(|| layout_orig_path(lyt))
                    .to_string();
                let base_img = image::open(&base_path)?.to_rgba8();
                let mut spec = base_spec.clone();
                spec.text = txt.clone();
                let rendered = render_typography_tier1(&base_img, &spec)?;
                let out_png = trans_dir.join(format!("{}_r{}.png", lyt.key, lyt.round_for(target_lang)));
                rendered.save(&out_png)?;
                let orig_img = image::open(layout_orig_path(lyt))?.to_rgba8();
                let propagated = propagate_all_variants(lyt, &orig_img, &rendered, &prop_dir)?;
                update_layout_translation(
                    lyt,
                    target_lang,
                    txt,
                    &out_png,
                    spec.preset_name
                        .clone()
                        .unwrap_or_else(|| spec.font_family.clone()),
                    RecreationTier::RustTypography,
                    propagated,
                );
                rendered_keys.push(lyt.key.clone());
            }
            db.upsert_layouts(&layouts)?;
            Ok(json!({
                "tier": "tier1_batch",
                "series_id": sid,
                "preset": base_spec.preset_name,
                "rendered_count": rendered_keys.len(),
                "layout_keys": rendered_keys
            }))
        }
        "sdf_font" => {
            let key = layout_key.ok_or_else(|| anyhow!("mode 'sdf_font' requires 'layout_key'"))?;
            let mut lyt = db
                .get_layout(key)?
                .ok_or_else(|| anyhow!("texture layout '{key}' not found"))?;
            let orig_img = image::open(layout_orig_path(&lyt))?.to_rgba8();
            let sc = if extra.scale > 0 { extra.scale } else { 4 };
            let up = upscale_bitmap_font_sdf(&orig_img, sc);
            let out_png = trans_dir.join(format!("{}_r{}.png", lyt.key, lyt.round_for(target_lang)));
            up.save(&out_png)?;
            let propagated = propagate_all_variants(&lyt, &orig_img, &up, &prop_dir)?;
            let path_str = out_png.to_string_lossy().into_owned();
            lyt.translated_path = Some(path_str.clone());
            lyt.translated_paths.insert(target_lang, path_str.clone());
            lyt.font_used = format!("SDF Bitmap {sc}x");
            lyt.recreation_tier = RecreationTier::RustTypography;
            lyt.upscale_engine = UpscaleEngine::SdfFont;
            lyt.review_status = LayoutReviewStatus::Pending;
            lyt.review_status_by_lang.insert(target_lang, LayoutReviewStatus::Pending);
            lyt.propagated_variants = propagated.clone();
            lyt.propagated_variants_by_lang.insert(target_lang, propagated.clone());
            db.upsert_layout(&lyt)?;
            Ok(json!({
                "tier": "sdf_font",
                "layout_key": lyt.key,
                "scale": sc,
                "width": up.width(),
                "height": up.height(),
                "output_png": path_str,
                "propagated_variants": propagated.len()
            }))
        }
        "font_grid" => {
            let spec = resolve_typography_spec(project_dir, typography, &extra)?;
            let charset = extra.charset.unwrap_or(
                " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~ÁÂÃÀÇÉÊÍÓÔÕÚáâãàçéêíóôõú",
            );
            let cols = if extra.grid_cols > 0 { extra.grid_cols } else { 16 };
            let rows = if extra.grid_rows > 0 {
                extra.grid_rows
            } else {
                (charset.chars().count() as u32).div_ceil(cols).max(1)
            };
            let cell_w = if extra.cell_w > 0 { extra.cell_w } else { 64 };
            let cell_h = if extra.cell_h > 0 { extra.cell_h } else { 64 };
            let atlas = render_truetype_font_grid(charset, cols, rows, cell_w, cell_h, &spec)?;
            let out_p = extra
                .out_png
                .map(PathBuf::from)
                .unwrap_or_else(|| trans_dir.join(format!("font_grid_{}x{}.png", cols, rows)));
            if let Some(parent) = out_p.parent() {
                fs::create_dir_all(parent)?;
            }
            atlas.save(&out_p)?;
            Ok(json!({
                "tier": "font_grid",
                "output_png": out_p.to_string_lossy(),
                "width": atlas.width(),
                "height": atlas.height(),
                "cols": cols,
                "rows": rows,
                "cell_w": cell_w,
                "cell_h": cell_h,
                "glyphs": charset.chars().count()
            }))
        }
        other => Err(anyhow!(
            "unknown tex_recreate mode '{other}'; use tier1_rust|tier1_batch|sdf_font|font_grid|tier2_aistudio|tier3_next_job|tier3_submit"
        )),
    }
}

/// Phase 3: Generate standalone `/ocr` dark-theme side-by-side conference HTML (always showing assembled images).
pub fn op_tex_review_html(
    project_dir: &Path,
    target_lang: TargetLang,
    round: u32,
    only_pending_or_rejected: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let layouts = db.list_layouts()?;
    let out_path = Path::new(&meta.docs_dir).join(format!(
        "conferencia_texturas_{}_{}_rodada{}.html",
        meta.slug,
        target_lang.as_str(),
        round
    ));
    let (html_path, count) = generate_texture_conference_html(
        &meta.name,
        &meta.slug,
        target_lang,
        round,
        &layouts,
        only_pending_or_rejected,
        &out_path,
    )?;
    Ok(json!({
        "html_path": html_path,
        "round": round,
        "layouts_included": count,
        "tip": "Call mostrar_atalhos (agy-toolkit_windows) with html_path so the user opens it in 1 click."
    }))
}

/// Phase 3: Import TSV exported from conference HTML (freeze approved, re-queue only rejected with `justificativa`).
pub fn op_tex_review_import_tsv(
    project_dir: &Path,
    target_lang: TargetLang,
    tsv_path: &Path,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let mut layouts = db.list_layouts()?;
    let summary = import_review_tsv(tsv_path, target_lang, &mut layouts)?;
    db.upsert_layouts(&layouts)?;
    Ok(serde_json::to_value(summary)?)
}

/// Phase 3: Lightweight Colab HD/16:9 upload zip export OR 0-token post-Colab HD pack audit.
pub fn op_tex_colab_pack(
    project_dir: &Path,
    action: &str,
    colab_hd_path: Option<&Path>,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let work_dir = textures_work_dir(project_dir);
    let textures = db.list_textures()?;

    match action {
        "export_upload" => {
            let out_zip = project_dir
                .join("dist")
                .join("colab")
                .join(format!("{}_colab_upload.zip", meta.slug));
            let (zip_path, file_count) = export_colab_upload_zip(
                &work_dir.join("manifest_texturas.json"),
                &work_dir.join("manifest_outpaint_169.json"),
                &textures,
                &out_zip,
            )?;
            Ok(json!({
                "action": "export_upload",
                "zip_path": zip_path.to_string_lossy(),
                "file_count": file_count,
                "note": "Lightweight upload pack (manifest + source PNGs only; zero AI models bundled)."
            }))
        }
        "audit_hd" => {
            let hd_path = colab_hd_path
                .ok_or_else(|| anyhow!("action 'audit_hd' requires 'colab_hd_path' (.zip or dir)"))?;
            let report = audit_colab_hd_pack(hd_path, &textures)?;
            Ok(serde_json::to_value(report)?)
        }
        other => Err(anyhow!("unknown colab action '{other}'; use export_upload|audit_hd")),
    }
}

/// Phase 3/4: Export Dual-Track `/inserir-iso` texture packs (Trilha A 1x native TIM/TM2/sliced + Trilha B 4x HD)
/// for one or all target languages AND automatically trigger Prisma Google Drive backup (`BackupKind::Textures`)!
#[allow(clippy::too_many_arguments)]
pub fn op_tex_export_pack(
    project_dir: &Path,
    target_lang: Option<TargetLang>,
    out_dir: Option<&Path>,
    require_approved: bool,
    auto_backup_prisma: bool,
    opts: ExportOptions,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let layouts = db.list_layouts()?;
    let textures = db.list_textures()?;
    let export_root = out_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| project_dir.join("dist").join("texturas"));

    let langs: Vec<TargetLang> = match target_lang {
        Some(l) => vec![l],
        None => meta.target_langs.clone(),
    };
    let mut dual_by_lang = serde_json::Map::new();
    let mut first_dual = None;
    let mut native_missing = std::collections::BTreeSet::new();
    for lang in langs {
        let rep = export_dual_track_with_opts(&layouts, &textures, lang, &export_root, require_approved, opts)?;
        native_missing.extend(rep.native_missing.iter().cloned());
        if first_dual.is_none() {
            first_dual = Some(rep.clone());
        }
        dual_by_lang.insert(lang.as_str().to_string(), serde_json::to_value(rep)?);
    }
    let prev = db
        .list_backups()?
        .into_iter()
        .rev()
        .find(|r| r.kind == BackupKind::Textures);
    // Drop ProjectDb before zipping so Windows releases exclusive redb lock!
    drop(db);

    let mut backup: Option<BackupSyncResult> = None;
    if auto_backup_prisma {
        let mut include = vec![export_root.clone(), project_db_path(project_dir)];
        include.extend(texture_backup_paths(project_dir)?);
        let dest_root = meta
            .backup_dir
            .as_ref()
            .map(PathBuf::from)
            .unwrap_or_else(default_prisma_backup_root);
        let res = create_and_deliver_backup_pack(
            &meta.slug,
            BackupKind::Textures,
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

    let mut out = json!({
        "dual_track": first_dual,
        "dual_track_by_lang": dual_by_lang,
        "prisma_backup": backup
    });
    if !native_missing.is_empty() {
        out["warning"] = json!(format!(
            "{} texture(s) have no .tim/.tm2 in this export and the game would keep the original picture: run tex_extract again and export once more (see native_missing and roundtrip_warnings)",
            native_missing.len()
        ));
    }
    Ok(out)
}

/// Phase 4: `/inserir-iso` VWF overflow auto-shortening loop (sends ONLY overflowing lines to `role.writer`).
pub async fn op_vwf_shorten(
    project_dir: &Path,
    target_lang: TargetLang,
    max_rounds: u32,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let cfg = ProvidersConfig::load_or_default(&providers_cfg_path(project_dir))?;
    let mut needs_key = false;
    for sc in &db.list_scenes()? {
        let s1 = db.get_step1(&sc.id)?;
        if gt_llm::scene_needs_key_writer(sc, s1.as_ref()) {
            needs_key = true;
            break;
        }
    }
    if needs_key {
        ensure_cost_approved(&db, &[&cfg.writer, &cfg.key_writer])?;
    } else {
        ensure_cost_approved(&db, &[&cfg.writer])?;
    }
    let lint_cfg = load_lint_config(project_dir, false);
    let rep = shorten_vwf_overflows(&db, &cfg, &lint_cfg, target_lang, max_rounds).await?;
    Ok(serde_json::to_value(rep)?)
}

/// Classify extracted/assembled textures into T1..T8 / Sprite / Skip3D and separate into category folders.
pub fn op_tex_classify(
    project_dir: &Path,
    type_overrides: BTreeMap<String, TextureTypeId>,
    engine_overrides: BTreeMap<String, UpscaleEngine>,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let textures = db.list_textures()?;
    let mut layouts = db.list_layouts()?;
    let out_dir = textures_work_dir(project_dir).join("classified");

    let report = classify_and_separate_textures(
        &textures,
        &mut layouts,
        &type_overrides,
        &engine_overrides,
        &out_dir,
    )?;
    db.upsert_layouts(&layouts)?;
    Ok(serde_json::to_value(report)?)
}

/// Assemble fragmented pre-rendered scenario tiles WITHOUT re-extracting all raw PNGs.
/// Modes: `config` (TOML/JSON/TSV), `probe_grid` (uniform sequential folder), `vram_auto` (regex + 2D VRAM).
pub fn op_tex_assemble(
    project_dir: &Path,
    mode: &str,
    tiles_config: Option<&Path>,
    folder_prefix: Option<&str>,
    group_id: Option<&str>,
    cols: Option<u32>,
    write_previews: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let work_dir = textures_work_dir(project_dir);
    let assembled_dir = work_dir.join("assembled_orig");
    let preview_dir = work_dir.join("assembly_previews");
    fs::create_dir_all(&assembled_dir)?;
    let mut textures = db.list_textures()?;
    for t in &mut textures {
        t.tile_group_id = None;
    }

    let mut probe_info = None;
    let cfg_opt = match mode {
        "config" => {
            let p = tiles_config
                .ok_or_else(|| anyhow!("tex_assemble mode 'config' requires 'tiles_config' (.toml/.json/.tsv)"))?;
            Some(load_tiles_config(p)?)
        }
        "probe_grid" => {
            let prefix = folder_prefix.unwrap_or("").replace('\\', "/");
            let mut subset: Vec<_> = textures
                .iter()
                .filter(|t| {
                    let norm = t.source_path.replace('\\', "/");
                    prefix.is_empty() || norm.starts_with(&prefix) || norm.contains(&prefix)
                })
                .cloned()
                .collect();
            subset.sort_by(|a, b| a.source_path.cmp(&b.source_path).then_with(|| a.id.cmp(&b.id)));
            let gid = group_id.unwrap_or("probed_scene");
            let res = probe_uniform_grid(&subset, cols, gid)?;
            let rule = res.rule.clone();
            probe_info = Some(serde_json::to_value(&res)?);
            Some(TilesConfig { groups: vec![rule] })
        }
        "vram_auto" => None,
        other => anyhow::bail!("unknown tex_assemble mode '{other}'; use config|probe_grid|vram_auto"),
    };

    let specs = detect_and_assemble_tiles(&mut textures, cfg_opt.as_ref(), &assembled_dir)?;
    let layouts = cluster_textures_to_layouts(&textures, &specs);
    db.replace_textures_and_layouts(&textures, &layouts)?;

    let mut previews = Vec::new();
    let mut groups_json = Vec::new();
    for s in &specs {
        let preview_entry = if write_previews {
            let pp = preview_dir.join(format!("{}_grid.png", s.group_id));
            let jump = write_assembly_grid_preview(s, &pp)?;
            previews.push(pp.to_string_lossy().into_owned());
            Some((pp.to_string_lossy().into_owned(), jump))
        } else {
            None
        };
        groups_json.push(json!({
            "group_id": s.group_id,
            "width": s.width,
            "height": s.height,
            "slices": s.slices.len(),
            "assembled_orig_path": s.assembled_orig_path,
            "grid_preview_path": preview_entry.as_ref().map(|x| &x.0),
            "max_seam_jump": preview_entry.as_ref().map(|x| x.1),
        }));
    }

    Ok(json!({
        "mode": mode,
        "tile_assemblies": specs.len(),
        "unique_layouts": layouts.len(),
        "probe": probe_info,
        "groups": groups_json,
        "previews": previews
    }))
}

/// Disassemble one upscaled assembled scenario back into individual tiles/sheets with roundtrip check.
#[allow(clippy::too_many_arguments)]
pub fn op_tex_disassemble(
    project_dir: &Path,
    layout_key: &str,
    target_lang: TargetLang,
    image_path: Option<&Path>,
    out_dir: Option<&Path>,
    scale: u32,
    reuse_policy: TileReusePolicy,
    preserve_tree: bool,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let lyt = db
        .get_layout(layout_key)?
        .ok_or_else(|| anyhow!("layout '{layout_key}' not found"))?;
    let spec = lyt
        .tile_assembly
        .as_ref()
        .ok_or_else(|| anyhow!("layout '{layout_key}' has no tile_assembly"))?;
    let img_p = image_path
        .map(PathBuf::from)
        .or_else(|| lyt.translated_path_for(target_lang).map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from(&spec.assembled_orig_path));
    let assembled_img = image::open(&img_p)
        .with_context(|| format!("opening assembled image {}", img_p.display()))?
        .to_rgba8();
    let textures = db.list_textures()?;
    let dest = out_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| project_dir.join("dist").join("disassembled").join(&spec.group_id));
    disassemble_single_layout(
        &assembled_img,
        Some(&lyt),
        spec,
        &textures,
        scale,
        &dest,
        reuse_policy,
        preserve_tree,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn op_tex_upscale_plan(
    project_dir: &Path,
    opts: UpscalePlanOptions,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let meta = db.get_meta()?;
    let knowledge = db.merged_knowledge()?;
    let textures = db.list_textures()?;
    let mut layouts = db.list_layouts()?;

    let existing_cache: BTreeMap<String, Nb3CacheEntry> = db
        .list_nb3_cache()?
        .into_iter()
        .map(|c| (c.cache_key.clone(), c))
        .collect();

    let upscale_dir = textures_work_dir(project_dir)
        .join("upscale")
        .join(opts.target_lang.as_str());

    let report = build_upscale_plan(
        &meta.name,
        &meta.slug,
        &knowledge.bible.style_anchors,
        &textures,
        &mut layouts,
        &existing_cache,
        &upscale_dir,
        &opts,
    )?;

    db.upsert_layouts(&layouts)?;
    db.replace_atlas_jobs_for_lang(opts.target_lang, &report.atlas_jobs)?;

    Ok(json!({
        "game_slug": report.game_slug,
        "target_lang": report.target_lang.as_str(),
        "target_runtime": report.target_runtime.as_str(),
        "color_lock": report.color_lock.as_str(),
        "pilot_only": report.pilot_only,
        "total_textures": report.total_textures,
        "unique_layouts": report.unique_layouts,
        "nb3_layouts": report.nb3_layouts,
        "truetype_layouts": report.truetype_layouts,
        "sdf_font_layouts": report.sdf_font_layouts,
        "sprites_layouts": report.sprites_layouts,
        "skipped_3d_layouts": report.skipped_3d_layouts,
        "exact_hash_dedup_saved": report.exact_hash_dedup_saved,
        "clut_variants_saved": report.clut_variants_saved,
        "nb3_atlas_jobs_total": report.nb3_atlas_jobs_total,
        "macro_tile_jobs": report.macro_tile_jobs,
        "nb3_cached_hits": report.nb3_cached_hits,
        "nb3_calls_needed": report.nb3_calls_needed,
        "calls_saved_vs_naive_pct": report.calls_saved_vs_naive_pct,
        "series_groups": report.series_groups,
        "plan_json_path": report.plan_json_path,
        "catalog_tsv_path": report.catalog_tsv_path,
        "atlas_map_path": report.atlas_map_path,
        "cache_index_path": report.cache_index_path,
        "waves": report.waves,
        "classifications": report.classifications,
        "next_step": if report.pilot_only {
            "Run wave 1 via `run_workflow(ScriptPath=waves[0].workflow_script_path)` (or `tex_upscale_run_wave`), then `tex_upscale_ingest`, then `tex_review_html` for Step 1 Pilot Sample approval before launching full waves."
        } else {
            "Execute each wave via `run_workflow(ScriptPath=...)` (1 wakeup/wave) or `tex_upscale_run_wave(provider='aistudio_api')`, then `tex_upscale_ingest`, then `tex_review_html`."
        }
    }))
}

/// Execute a planned Nano Banana 3 wave via AI Studio API (with rate-limiting, exponential backoff & cache)
/// OR return the compact `run_workflow` wave dispatch packet for Antigravity native `image-generator` (1 wakeup/wave).
pub async fn op_tex_upscale_run_wave(
    project_dir: &Path,
    wave_index: u32,
    provider: &str,
    auto_ingest: bool,
    delay_ms: u64,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let all_jobs = db.list_atlas_jobs()?;
    let mut wave_jobs: Vec<_> = all_jobs
        .into_iter()
        .filter(|j| j.wave_index == wave_index)
        .collect();
    if wave_jobs.is_empty() {
        return Err(anyhow!(
            "no atlas jobs found for wave_index={wave_index}; run `tex_upscale_plan` first"
        ));
    }

    let target_lang = wave_jobs[0].target_lang;
    let upscale_dir = textures_work_dir(project_dir)
        .join("upscale")
        .join(target_lang.as_str());

    match provider {
        "antigravity_workflow" => {
            let script_path = upscale_dir
                .join("waves")
                .join(format!("wave_{wave_index:02}.py"));
            let mut dispatched = Vec::new();
            let mut cached = Vec::new();
            for j in &mut wave_jobs {
                if j.cached_hit || db.get_nb3_cache(&j.cache_key)?.is_some() {
                    cached.push(j.atlas_id.clone());
                    continue;
                }
                j.status = "dispatched".into();
                j.updated_at = Utc::now();
                db.upsert_atlas_job(j)?;
                dispatched.push(json!({
                    "atlas_id": j.atlas_id,
                    "grid": format!("{}x{}", j.grid_cols, j.grid_rows),
                    "cells": j.cells.len(),
                    "chroma_mode": j.chroma_mode.as_str(),
                    "input_png": j.input_png
                }));
            }
            Ok(json!({
                "provider": "antigravity_workflow",
                "wave_index": wave_index,
                "workflow_script_path": script_path.to_string_lossy(),
                "dispatched_count": dispatched.len(),
                "cached_skipped": cached.len(),
                "jobs": dispatched,
                "instructions": "Run `run_workflow(ScriptPath=workflow_script_path)` to execute the entire wave in parallel with 1 wakeup, then pass the returned `results` array directly to `tex_upscale_ingest`."
            }))
        }
        "aistudio_api" => {
            let cfg = ProvidersConfig::load_or_default(&providers_cfg_path(project_dir))?;
            ensure_cost_approved(&db, &[&cfg.image_edit])?;
            let client = http_client()?;
            let mut completed_pairs: Vec<(String, String)> = Vec::new();
            let mut cache_hits = 0usize;
            let mut api_calls = 0usize;
            let mut last_model = "NanoBanana 3".to_string();

            for (idx, job) in wave_jobs.iter_mut().enumerate() {
                // Check immutable BLAKE3 cache first -> 0 quota burned!
                if let Some(hit) = db.get_nb3_cache(&job.cache_key)?
                    && Path::new(&hit.raw_output_path).exists()
                {
                    job.cached_hit = true;
                    job.status = "cached".into();
                    job.expected_raw_output = hit.raw_output_path.clone();
                    db.upsert_atlas_job(job)?;
                    completed_pairs.push((job.atlas_id.clone(), hit.raw_output_path));
                    cache_hits += 1;
                    continue;
                }

                if idx > 0 && delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }

                let input_bytes = fs::read(&job.input_png)
                    .with_context(|| format!("reading atlas input {}", job.input_png))?;
                let anchor_bytes = job
                    .anchor_png
                    .as_deref()
                    .and_then(|p| fs::read(p).ok());
                let extra_refs: Vec<&[u8]> = anchor_bytes.as_deref().into_iter().collect();

                let resp = invoke_image_edit_with_opts(
                    &client,
                    &cfg.image_edit,
                    &input_bytes,
                    &extra_refs,
                    &job.prompt,
                    job.aspect_ratio.as_deref(),
                    job.image_size.as_deref(),
                )
                .await?;
                api_calls += 1;
                last_model = resp.model_used.clone();

                let raw_path = PathBuf::from(&job.expected_raw_output);
                if let Some(parent) = raw_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                // Decode & save as lossless PNG so cache is immune to JPEG re-compression artifacts.
                decode_paid_image(&resp.image_bytes, &raw_path)?.save(&raw_path)?;

                let raw_str = raw_path.to_string_lossy().into_owned();
                db.put_nb3_cache(&Nb3CacheEntry {
                    cache_key: job.cache_key.clone(),
                    atlas_id: job.atlas_id.clone(),
                    raw_output_path: raw_str.clone(),
                    model_used: resp.model_used.clone(),
                    created_at: Utc::now(),
                })?;
                job.status = "generated".into();
                job.updated_at = Utc::now();
                db.upsert_atlas_job(job)?;
                completed_pairs.push((job.atlas_id.clone(), raw_str));
            }

            let ingest_summary = if auto_ingest && !completed_pairs.is_empty() {
                drop(db);
                Some(op_tex_upscale_ingest(
                    project_dir,
                    &completed_pairs,
                    false,
                    false,
                    None,
                    Some(&last_model),
                )?)
            } else {
                None
            };

            Ok(json!({
                "provider": "aistudio_api",
                "wave_index": wave_index,
                "api_calls_made": api_calls,
                "cache_hits_reused": cache_hits,
                "completed_atlases": completed_pairs.len(),
                "ingested": ingest_summary
            }))
        }
        other => Err(anyhow!(
            "unknown upscale wave provider '{other}'; use antigravity_workflow|aistudio_api"
        )),
    }
}

/// Deterministic 0-token ingestion of raw NB3 outputs (`[(atlas_id, raw_output_path)]`):
/// - Stores lossless PNG copy in immutable `redb` BLAKE3 cache + `cache_index.json`
/// - Runs `extract_rgba_clean` (adaptive chroma despill + strict `ATST alpha < 20 -> 0`)
/// - Unpacks packed grid cells back to exact `orig_w*scale x orig_h*scale` (or 16:9 `wide_w*scale x orig_h*scale`)
/// - Propagates CLUT color variants preserving HD luminance
/// - Computes `UV IoU`, `bbox_shift_pct`, `atst_noise_pixels`, `uv_diff.png`, and writes `qa_report.json`!
pub fn op_tex_upscale_ingest(
    project_dir: &Path,
    results: &[(String, String)],
    ingest_cached: bool,
    force_reingest: bool,
    color_lock_override: Option<ColorLockMode>,
    model_used: Option<&str>,
) -> Result<Value> {
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let work_dir = textures_work_dir(project_dir);
    let mut layouts = db.list_layouts()?;
    let model_label = model_used.unwrap_or("NanoBanana 3").to_string();

    let mut pairs: Vec<(String, String)> = results.to_vec();
    if ingest_cached || force_reingest {
        for job in db.list_atlas_jobs()? {
            let eligible = (force_reingest || (ingest_cached && job.cached_hit && job.status != "ingested"))
                && Path::new(&job.expected_raw_output).exists()
                && !pairs.iter().any(|(id, _)| id == &job.atlas_id);
            if eligible {
                pairs.push((job.atlas_id, job.expected_raw_output));
            }
        }
    }

    if pairs.is_empty() {
        return Err(anyhow!(
            "no atlas results provided to ingest (pass `results` or set `ingest_cached=true`)"
        ));
    }

    let mut ingested_cells = Vec::new();
    let mut touched_langs = std::collections::BTreeSet::new();

    for (atlas_id, raw_src) in &pairs {
        let mut job = db
            .get_atlas_job(atlas_id)?
            .ok_or_else(|| anyhow!("atlas job '{atlas_id}' not found in project.redb"))?;

        let lang = job.target_lang;
        touched_langs.insert(lang);
        let upscale_dir = work_dir.join("upscale").join(lang.as_str());
        let raw_cache_dir = upscale_dir.join("raw_nb3");
        let trans_dir = work_dir.join("translated").join(lang.as_str());
        let prop_dir = work_dir.join("propagated").join(lang.as_str());
        let uv_diff_dir = work_dir.join("uv_diff").join(lang.as_str());
        fs::create_dir_all(&raw_cache_dir)?;

        // Convert incoming `.jpg`/`.png` to lossless PNG inside project cache so it never disappears or degrades.
        let cached_png = raw_cache_dir.join(format!("{}_raw.png", job.atlas_id));
        let src_p = Path::new(raw_src);
        if src_p != cached_png {
            let im = image::open(src_p)
                .with_context(|| format!("opening raw NB3 output {}", src_p.display()))?
                .to_rgba8();
            im.save(&cached_png)?;
        }

        let cached_str = cached_png.to_string_lossy().into_owned();
        db.put_nb3_cache(&Nb3CacheEntry {
            cache_key: job.cache_key.clone(),
            atlas_id: job.atlas_id.clone(),
            raw_output_path: cached_str.clone(),
            model_used: model_label.clone(),
            created_at: Utc::now(),
        })?;

        let macro_dir = upscale_dir.join("macro_parts");
        let cells = unpack_and_qa_atlas_with_opts(
            &job,
            &cached_png,
            &mut layouts,
            &trans_dir,
            &prop_dir,
            &uv_diff_dir,
            &macro_dir,
            color_lock_override,
        )?;

        // Before the job counts as ingested: a failure in the next one must not lose this one.
        db.upsert_layouts(&layouts)?;
        job.expected_raw_output = cached_str;
        job.status = "ingested".into();
        job.updated_at = Utc::now();
        db.upsert_atlas_job(&job)?;
        ingested_cells.extend(cells);
    }

    // Refresh `cache_index.json` and write `qa_report.json` per touched language.
    let cache_map: BTreeMap<String, Nb3CacheEntry> = db
        .list_nb3_cache()?
        .into_iter()
        .map(|c| (c.cache_key.clone(), c))
        .collect();

    let mut qa_reports = BTreeMap::new();
    for lang in touched_langs {
        let upscale_dir = work_dir.join("upscale").join(lang.as_str());
        fs::write(
            upscale_dir.join("cache_index.json"),
            serde_json::to_string_pretty(&cache_map)?,
        )?;
        let qa_path = write_qa_report(&layouts, lang, &upscale_dir.join("qa_report.json"))?;
        qa_reports.insert(lang.as_str().to_string(), qa_path.to_string_lossy().into_owned());
    }

    let qa_ok = ingested_cells.iter().filter(|c| c.qa.status == "ok").count();
    let qa_inspect = ingested_cells.iter().filter(|c| c.qa.status == "inspect").count();
    let qa_pending_macro = ingested_cells
        .iter()
        .filter(|c| c.qa.status.starts_with("pending_macro_"))
        .count();
    let qa_alert = ingested_cells.len() - qa_ok - qa_inspect - qa_pending_macro;

    Ok(json!({
        "atlases_ingested": pairs.len(),
        "layouts_updated": ingested_cells.len(),
        "qa_ok": qa_ok,
        "qa_inspect": qa_inspect,
        "qa_pending_macro": qa_pending_macro,
        "qa_alert": qa_alert,
        "qa_reports": qa_reports,
        "cells": ingested_cells,
        "next_step": "Run `tex_review_html` and call `mostrar_atalhos` so the user approves or rejects every upscaled texture before packing."
    }))
}

/// Deterministic 0-token ingestion of whole-layout upscaled PNGs (`<layout_key>.png` directory
/// and/or explicit `layout_key=path` pairs) without atlas chroma packing.
#[allow(clippy::too_many_arguments)]
pub fn op_tex_ingest_layouts(
    project_dir: &Path,
    layout_results: &[(String, String)],
    layout_dir: Option<&Path>,
    lang: TargetLang,
    scale: u32,
    force_reingest: bool,
    color_lock_override: Option<ColorLockMode>,
    model_used: Option<&str>,
) -> Result<Value> {
    if !(1..=8).contains(&scale) {
        return Err(anyhow!("invalid scale {scale}: expected 1..=8"));
    }
    let db = ProjectDb::open(project_db_path(project_dir))?;
    let work_dir = textures_work_dir(project_dir);
    let mut layouts = db.list_layouts()?;
    let known_keys: std::collections::HashSet<String> =
        layouts.iter().map(|l| l.key.clone()).collect();
    let model_label = model_used.unwrap_or("Direct Upscale");

    let mut matched: BTreeMap<String, PathBuf> = BTreeMap::new();
    if let Some(dir) = layout_dir {
        if !dir.is_dir() {
            return Err(anyhow!("layout_dir does not exist or is not a directory: {}", dir.display()));
        }
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let is_png = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("png"));
            if !is_png {
                continue;
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && known_keys.contains(stem)
            {
                matched.insert(stem.to_string(), path);
            }
        }
    }
    for (lk, raw_path) in layout_results {
        matched.insert(lk.clone(), PathBuf::from(raw_path));
    }

    if matched.is_empty() {
        return Err(anyhow!(
            "no matching layout PNGs found to ingest (pass `--layout-dir` or `--layout-result`)"
        ));
    }

    let items: Vec<(String, PathBuf)> = matched.into_iter().collect();
    let upscale_dir = work_dir.join("upscale").join(lang.as_str());
    let trans_dir = work_dir.join("translated").join(lang.as_str());
    let prop_dir = work_dir.join("propagated").join(lang.as_str());
    let uv_diff_dir = work_dir.join("uv_diff").join(lang.as_str());

    let report = ingest_direct_layouts(
        &mut layouts,
        &items,
        lang,
        scale,
        force_reingest,
        color_lock_override,
        model_label,
        &trans_dir,
        &prop_dir,
        &uv_diff_dir,
    )?;

    db.upsert_layouts(&layouts)?;
    let qa_path = write_qa_report(&layouts, lang, &upscale_dir.join("qa_report.json"))?;
    let qa_ok = report.cells.iter().filter(|c| c.qa.status == "ok").count();
    let qa_inspect = report.cells.iter().filter(|c| c.qa.status == "inspect").count();
    let qa_alert = report.cells.len() - qa_ok - qa_inspect;

    Ok(json!({
        "layouts_matched": items.len(),
        "layouts_updated": report.cells.len(),
        "skipped_approved_count": report.skipped_approved.len(),
        "qa_ok": qa_ok,
        "qa_inspect": qa_inspect,
        "qa_alert": qa_alert,
        "qa_report": qa_path.to_string_lossy(),
        "next_step": "Generate deduplicated HTML review forms and call `mostrar_atalhos` so the user approves or rejects each layout."
    }))
}

// ---- Helpers ----

/// Decode an image the API already charged for; bytes that do not decode are kept beside `raw_path`.
fn decode_paid_image(bytes: &[u8], raw_path: &Path) -> Result<image::RgbaImage> {
    image::load_from_memory(bytes).map(|img| img.to_rgba8()).or_else(|err| {
        let kept = raw_path.with_extension("recebido.bin");
        if let Some(parent) = kept.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&kept, bytes)?;
        Err(anyhow!("the API returned an image that cannot be decoded ({err}); it was kept in {}", kept.display()))
    })
}

fn layout_orig_path(lyt: &TextureLayout) -> &str {
    lyt.tile_assembly
        .as_ref()
        .map(|ts| ts.assembled_orig_path.as_str())
        .unwrap_or(lyt.arquivo_rep.as_str())
}

fn resolve_layout_target_text(
    db: &ProjectDb,
    lyt: &TextureLayout,
    lang: TargetLang,
    override_txt: Option<&str>,
) -> Result<String> {
    if let Some(t) = override_txt
        && !t.trim().is_empty()
    {
        return Ok(t.trim().to_string());
    }
    match lang {
        TargetLang::En => {
            if let Some(ref t) = lyt.translated_en
                && !t.trim().is_empty()
            {
                return Ok(t.clone());
            }
        }
        TargetLang::PtBr => {
            if let Some(ref t) = lyt.translated_pt_br
                && !t.trim().is_empty()
            {
                return Ok(t.clone());
            }
        }
    }
    // Check if an ingested Graphic scene already completed Step 2!
    let sid = format!("gfx_{}", lyt.key);
    if let Some(s2) = db.get_step2(&sid, lang)? {
        let joined = s2
            .lines
            .values()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if !joined.is_empty() {
            return Ok(joined);
        }
    }
    if !lyt.source_text.trim().is_empty() {
        return Ok(lyt.source_text.clone());
    }
    Err(anyhow!(
        "no translated text available for layout '{}' ({}); pass `text_override` or translate scene `gfx_{}` first",
        lyt.key,
        lang.as_str(),
        lyt.key
    ))
}

fn build_nano_banana_prompt(
    game_name: &str,
    lyt: &TextureLayout,
    translated_text: &str,
    lang: TargetLang,
    style_anchors: &[String],
    style_hint: Option<&str>,
) -> String {
    let anchors = if style_anchors.is_empty() {
        "faithful to original game art direction".into()
    } else {
        style_anchors.join(", ")
    };
    let feedback = lyt
        .previous_feedback_for(lang)
        .filter(|s| !s.trim().is_empty())
        .map(|f| format!("\nMANDATORY ADJUSTMENT FROM PREVIOUS ROUND: {f}"))
        .unwrap_or_default();
    let extra = style_hint
        .filter(|s| !s.trim().is_empty())
        .map(|h| format!("\nExtra style hint: {h}"))
        .unwrap_or_default();
    let alpha_rule = if lyt.has_alpha {
        "Preserve transparent background cleanly without adding boxes, solid backdrops, or halos."
    } else {
        "Preserve the exact original background illustration, borders, and lighting outside the text region."
    };

    format!(
        "Localize this game texture from '{game_name}' into {lang_name}. \
Replace the original text ('{orig}') with the exact translated text: '{translated_text}'. \
Keep identical canvas dimensions ({w}x{h}), margins, alignment, typography mood ({anchors}), color palette, outline/shadow weight, and framing. \
{alpha_rule}{extra}{feedback}",
        lang_name = lang.display_name(),
        orig = lyt.source_text.replace('\n', " / "),
        w = lyt.width,
        h = lyt.height
    )
}

fn propagate_all_variants(
    lyt: &TextureLayout,
    orig_rep: &image::RgbaImage,
    translated_rep: &image::RgbaImage,
    prop_dir: &Path,
) -> Result<Vec<String>> {
    // Tiled assemblies are split back into pieces via `reslice_tiles` during export — never CLUT-tint slices against the full canvas!
    if lyt.tile_assembly.is_some() {
        return Ok(Vec::new());
    }
    let mut out_paths = Vec::new();
    for (idx, var_path) in lyt.variantes.iter().enumerate() {
        if var_path == &lyt.arquivo_rep {
            continue;
        }
        if let Ok(ov) = image::open(var_path) {
            let ov_rgba = ov.to_rgba8();
            if ov_rgba.dimensions() != orig_rep.dimensions() {
                continue;
            }
            let prop_img = propagate_clut_variant(orig_rep, &ov_rgba, translated_rep);
            let p = prop_dir.join(format!("{}_var{idx}.png", lyt.key));
            prop_img.save(&p)?;
            out_paths.push(p.to_string_lossy().into_owned());
        }
    }
    Ok(out_paths)
}

fn update_layout_translation(
    lyt: &mut TextureLayout,
    lang: TargetLang,
    text: String,
    out_png: &Path,
    font_used: String,
    tier: RecreationTier,
    propagated: Vec<String>,
) {
    let path_str = out_png.to_string_lossy().into_owned();
    match lang {
        TargetLang::En => lyt.translated_en = Some(text),
        TargetLang::PtBr => lyt.translated_pt_br = Some(text),
    }
    lyt.translated_path = Some(path_str.clone());
    lyt.translated_paths.insert(lang, path_str.clone());
    if let Some(ref mut ts) = lyt.tile_assembly {
        ts.assembled_trans_path = Some(path_str);
    }
    lyt.font_used = font_used;
    lyt.recreation_tier = tier;
    lyt.review_status = LayoutReviewStatus::Pending;
    lyt.review_status_by_lang
        .insert(lang, LayoutReviewStatus::Pending);
    lyt.propagated_variants = propagated.clone();
    lyt.propagated_variants_by_lang.insert(lang, propagated);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn texture_backup_paths_excludes_regenerable_dirs_and_keeps_paid_outputs() {
        let dir = tempdir().unwrap();
        let tex = dir.path().join(".gametrans").join("textures");
        for rel in [
            "extracted_png",
            "extracted_native",
            "assembled_orig",
            "translated/en",
            "upscale/en/atlas_inputs",
            "upscale/en/inputs",
            "upscale/en/raw_nb3",
        ] {
            fs::create_dir_all(tex.join(rel)).unwrap();
        }
        fs::write(tex.join("upscale/en/plan.json"), "{}").unwrap();
        fs::write(tex.join("upscale/en/raw_nb3/a.png"), "ok").unwrap();
        fs::write(tex.join("upscale/en/atlas_inputs/in.png"), "skip").unwrap();

        let kept: Vec<String> = texture_backup_paths(dir.path())
            .unwrap()
            .into_iter()
            .map(|p| p.strip_prefix(&tex).unwrap().to_string_lossy().replace('\\', "/"))
            .collect();

        assert!(kept.contains(&"translated".into()));
        assert!(kept.contains(&"upscale/en/raw_nb3".into()));
        assert!(kept.contains(&"upscale/en/plan.json".into()));
        assert!(!kept.iter().any(|p| p.contains("atlas_inputs") || p.ends_with("/inputs") || p.starts_with("extracted_") || p == "assembled_orig"));
    }

    #[test]
    fn op_tex_ingest_layouts_scans_dir_applies_override_and_writes_qa_report() {
        let dir = tempdir().unwrap();
        let db = ProjectDb::open(project_db_path(dir.path())).unwrap();
        let orig1 = dir.path().join("orig1.png");
        let orig2 = dir.path().join("orig2.png");
        image::RgbaImage::from_pixel(8, 8, image::Rgba([80, 90, 100, 255]))
            .save(&orig1)
            .unwrap();
        image::RgbaImage::from_pixel(8, 8, image::Rgba([120, 60, 40, 255]))
            .save(&orig2)
            .unwrap();

        let make_db_lyt = |id: u32, key: &str, p: &Path| TextureLayout {
            id,
            key: key.into(),
            description: String::new(),
            rep_texture_id: key.into(),
            arquivo_rep: p.to_string_lossy().into_owned(),
            variantes: Vec::new(),
            width: 8,
            height: 8,
            has_alpha: false,
            ps2_alpha: false,
            font_used: String::new(),
            tile_assembly: None,
            extra_tile_assemblies: Vec::new(),
            classification_locked: false,
            source_text: String::new(),
            translated_en: None,
            translated_pt_br: None,
            translated_path: None,
            translated_paths: BTreeMap::new(),
            recreation_tier: RecreationTier::default(),
            review_status: LayoutReviewStatus::Pending,
            review_status_by_lang: BTreeMap::new(),
            round: 1,
            round_by_lang: BTreeMap::new(),
            previous_feedback: None,
            previous_feedback_by_lang: BTreeMap::new(),
            latest_feedback: None,
            propagated_variants: Vec::new(),
            propagated_variants_by_lang: BTreeMap::new(),
            texture_type: TextureTypeId::T1Art,
            upscale_engine: UpscaleEngine::Nb3,
            is_169_outpaint: false,
            anchor_x: 0,
            wide_w: 0,
            uv_qa_by_lang: BTreeMap::new(),
            series_id: None,
            display_aspect: None,
        };
        db.upsert_layouts(&[
            make_db_lyt(1, "lyt_one", &orig1),
            make_db_lyt(2, "lyt_two", &orig2),
        ])
        .unwrap();
        drop(db);

        let out_dir = dir.path().join("colab_out");
        fs::create_dir_all(&out_dir).unwrap();
        image::RgbaImage::from_pixel(32, 32, image::Rgba([80, 90, 100, 255]))
            .save(out_dir.join("lyt_one.png"))
            .unwrap();
        image::RgbaImage::from_pixel(32, 32, image::Rgba([0, 0, 0, 255]))
            .save(out_dir.join("unknown_key.png"))
            .unwrap();
        let override_p = dir.path().join("override_two.png");
        image::RgbaImage::from_pixel(32, 32, image::Rgba([120, 60, 40, 255]))
            .save(&override_p)
            .unwrap();

        assert!(
            op_tex_ingest_layouts(
                dir.path(),
                &[],
                Some(&dir.path().join("missing")),
                TargetLang::En,
                4,
                false,
                None,
                None
            )
            .is_err()
        );
        assert!(
            op_tex_ingest_layouts(
                dir.path(),
                &[],
                Some(&out_dir),
                TargetLang::En,
                0,
                false,
                None,
                None
            )
            .is_err()
        );

        let rep = op_tex_ingest_layouts(
            dir.path(),
            &[("lyt_two".into(), override_p.to_string_lossy().into_owned())],
            Some(&out_dir),
            TargetLang::En,
            4,
            false,
            None,
            Some("Riven + SeedVR2"),
        )
        .unwrap();
        assert_eq!(rep["layouts_matched"], 2);
        assert_eq!(rep["layouts_updated"], 2);
        assert!(Path::new(rep["qa_report"].as_str().unwrap()).exists());
    }
}
