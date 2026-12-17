use crate::fmv_ops::atomic_write;
use crate::ops::{font_metrics_path, project_db_path};
use anyhow::{Context, Result, anyhow, bail};
use gt_context::FontMetrics;
use gt_context::insert::{
    ByteRange, GlobalGateContext, InsertionProfile, PRESET_NAMES, PreparedEntry, PreparedIndex, SlotOverride,
    TextCodec, TranslationLookup, apply_binary_target, apply_json_map, audit_corpus_glyphs,
    build_effective_font, build_glyph_remap, evaluate_project_risks, expand_hex_slot_range,
    insertion_dir, insertion_profile_path, is_safe_id, load_profile_merged, load_slot_list,
    prepare_insertion, resolve_rel_path, serialize_profile_toml, untranslated_ranges,
};
use gt_core::{ProjectDb, Scene, SceneCategory, SceneLine, SceneState, TargetLang, blake3_hex};
use gt_tex::disc_write::{RebuildOptions, VerifyOptions, inspect_disc, rebuild_iso9660, verify_disc};
use gt_tex::font_pack::{FontPackSpec, build_font_atlas_and_pack};
use gt_tex::{
    ClearMode, TypographySpec, compress_and_verify_roundtrip, decompress_by_name,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const INSERTION_GUIDE_MD: &str = include_str!("../../../docs/REGRAS_INSERCAO_OCIDENTAL.md");

fn fmv_manifest_state(project_dir: &Path) -> (bool, bool) {
    let p = project_dir.join(".gametrans").join("fmv").join("manifest.json");
    let Ok(raw) = fs::read_to_string(&p) else {
        return (false, false);
    };
    let approved = serde_json::from_str::<Value>(&raw)
        .ok()
        .and_then(|v| v.get("approved").and_then(Value::as_bool))
        .unwrap_or(false);
    (true, approved)
}

fn load_font_for_profile(project_dir: &Path, profile: &InsertionProfile) -> Option<FontMetrics> {
    if let Some(ref rel) = profile.font.metrics_path {
        let p = resolve_rel_path(project_dir, rel);
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(fm) = serde_json::from_str::<FontMetrics>(&raw)
        {
            return Some(fm);
        }
    }
    if let Ok(raw) = fs::read_to_string(font_metrics_path(project_dir))
        && let Ok(fm) = serde_json::from_str::<FontMetrics>(&raw)
    {
        return Some(fm);
    }
    let planned = insertion_dir(project_dir)
        .join("font_plan")
        .join("font_widths.json");
    fs::read_to_string(&planned)
        .ok()
        .and_then(|s| serde_json::from_str::<FontMetrics>(&s).ok())
}

/// Optional compact profile hook used by `ops::load_lint_config`.
pub(crate) fn apply_profile_to_lint_cfg(project_dir: &Path, cfg: &mut gt_context::LintConfig) {
    let p = insertion_profile_path(project_dir);
    let Ok(profile) = load_profile_merged(&p) else {
        return;
    };
    if cfg.font.is_none()
        && let Some(fm) = load_font_for_profile(project_dir, &profile)
    {
        cfg.font = Some(fm);
    }
    if let Some(eff) = build_effective_font(&profile, cfg.font.clone()) {
        cfg.font = Some(eff);
    }
    for t in &profile.tags.ignored_tags {
        cfg.ignored_tags.insert(t.clone());
    }
    if profile.wrap.allow_page_split && !profile.encoding.page_token.is_empty() {
        cfg.ignored_tags.insert(profile.encoding.page_token.clone());
    }
    for ch in profile.normalization.allowed_eastern_set() {
        cfg.allow_eastern_chars.insert(ch);
    }
    if profile.normalization.width_mode == "to_fullwidth" {
        cfg.allow_fullwidth_ascii = true;
    }
    let default_slots = insertion_dir(project_dir).join("slots.json");
    if default_slots.is_file()
        && let Ok(slots) = load_slot_list(&default_slots)
    {
        cfg.insertion_slots = slots;
    }
    cfg.insertion_profile = Some((profile, project_dir.to_path_buf()));
}

/// Optional compact insertion hints injected into `op_scene_context` when a profile exists.
pub(crate) fn scene_insertion_hints(project_dir: &Path, scene: &Scene) -> Option<Value> {
    let p = insertion_profile_path(project_dir);
    let profile = load_profile_merged(&p).ok()?;
    let (box_name, box_rule) = profile.resolve_box(scene.category, &scene.id, "", None);
    let quirks: Vec<Value> = profile
        .game
        .quirks
        .iter()
        .filter(|q| !q.verified || q.severity.eq_ignore_ascii_case("critical"))
        .map(|q| {
            json!({
                "id": q.id,
                "severity": q.severity,
                "summary": q.summary,
                "rule": q.rule,
                "verified": q.verified
            })
        })
        .collect();
    Some(json!({
        "platform": profile.game.platform,
        "base_rom_region": profile.game.base_rom_region,
        "writing_direction": profile.game.writing_direction,
        "encoding": profile.encoding.kind,
        "width_mode": box_rule.width_mode_override.as_deref().unwrap_or(&profile.normalization.width_mode),
        "diacritics": box_rule.diacritics_override.as_deref().unwrap_or(&profile.normalization.diacritics),
        "box_name": box_name,
        "max_px": box_rule.max_px,
        "max_chars": box_rule.max_chars,
        "max_lines": box_rule.max_lines,
        "max_pages": box_rule.max_pages,
        "max_bytes": box_rule.max_bytes,
        "can_add_pages": box_rule.can_add_pages,
        "ordered_tags": profile.tags.ordered_tags,
        "ignored_tags": profile.tags.ignored_tags,
        "active_quirks": quirks,
    }))
}

fn load_profile_or_err(project_dir: &Path, override_path: Option<&Path>) -> Result<(PathBuf, InsertionProfile)> {
    let p = override_path
        .map(PathBuf::from)
        .unwrap_or_else(|| insertion_profile_path(project_dir));
    if !p.is_file() {
        bail!(
            "insertion profile not found at {} (run insert_init first)",
            p.display()
        );
    }
    let prof = load_profile_merged(&p)?;
    Ok((p, prof))
}

#[allow(clippy::too_many_arguments)]
pub fn op_insert_init(
    project_dir: &Path,
    preset: &str,
    input_path: Option<&Path>,
    profile_json: Option<Value>,
    series_profile: Option<&Path>,
    overwrite: bool,
    validate_only: bool,
    write_guide: bool,
) -> Result<Value> {
    let out_path = insertion_profile_path(project_dir);
    if validate_only {
        let (p, prof) = load_profile_or_err(project_dir, input_path)?;
        let (errors, warnings) = prof.validate();
        return Ok(json!({
            "profile_path": p.to_string_lossy(),
            "valid": errors.is_empty(),
            "errors": errors,
            "warnings": warnings,
        }));
    }
    if out_path.exists() && !overwrite {
        bail!(
            "insertion profile already exists at {} (pass overwrite=true to replace)",
            out_path.display()
        );
    }

    let (slug, title, source_lang) = if project_db_path(project_dir).is_file() {
        let db = ProjectDb::open(project_db_path(project_dir))?;
        let meta = db.get_meta()?;
        (meta.slug, meta.name, meta.source_lang.as_str().to_string())
    } else {
        let s = project_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("game")
            .to_string();
        (s.clone(), s, "ja".into())
    };

    let mut profile = if let Some(ip) = input_path {
        load_profile_merged(ip)?
    } else if let Some(val) = profile_json {
        serde_json::from_value::<InsertionProfile>(val)
            .context("parsing profile JSON object")?
    } else {
        InsertionProfile::from_preset(preset, &slug, &title, &source_lang)?
    };
    if let Some(sp) = series_profile {
        profile.series_profile = Some(sp.to_string_lossy().into_owned());
    }
    let (errors, warnings) = profile.validate();
    if !errors.is_empty() {
        bail!("invalid insertion profile: {}", errors.join("; "));
    }

    let toml_body = serialize_profile_toml(&profile)?;
    atomic_write(&out_path, toml_body.as_bytes())?;

    let mut guide_path = None;
    if write_guide {
        let gp = project_dir.join("docs").join("traducao").join("regras_insercao.md");
        atomic_write(&gp, INSERTION_GUIDE_MD.as_bytes())?;
        guide_path = Some(gp.to_string_lossy().into_owned());
    }

    Ok(json!({
        "profile_path": out_path.to_string_lossy(),
        "preset": profile.preset,
        "available_presets": PRESET_NAMES,
        "encoding": profile.encoding.kind,
        "boxes": profile.boxes.keys().collect::<Vec<_>>(),
        "quirks_count": profile.game.quirks.len(),
        "guide_path": guide_path,
        "warnings": warnings,
    }))
}

pub fn op_insert_rules(project_dir: &Path, include_guide: bool) -> Result<Value> {
    let prof_path = insertion_profile_path(project_dir);
    let profile = if prof_path.is_file() {
        Some(load_profile_merged(&prof_path)?)
    } else {
        None
    };
    let (scenes, target_langs) = if project_db_path(project_dir).is_file() {
        let db = ProjectDb::open(project_db_path(project_dir))?;
        let meta = db.get_meta()?;
        (db.list_scenes()?, meta.target_langs)
    } else {
        (vec![], vec![TargetLang::En, TargetLang::PtBr])
    };
    let has_fw = profile
        .as_ref()
        .and_then(|p| load_font_for_profile(project_dir, p))
        .is_some()
        || font_metrics_path(project_dir).is_file();
    let (fmv_present, fmv_approved) = fmv_manifest_state(project_dir);
    let risks = evaluate_project_risks(
        profile.as_ref(),
        &scenes,
        &target_langs,
        has_fw,
        fmv_present && !fmv_approved,
    );
    let quirks = profile
        .as_ref()
        .map(|p| p.game.quirks.clone())
        .unwrap_or_default();
    let (profile_errors, profile_warnings) = profile
        .as_ref()
        .map(InsertionProfile::validate)
        .unwrap_or_default();

    let mut out = json!({
        "profile_present": profile.is_some(),
        "profile_path": prof_path.to_string_lossy(),
        "available_presets": PRESET_NAMES,
        "profile_errors": profile_errors,
        "profile_warnings": profile_warnings,
        "risks": risks,
        "quirks": quirks,
        "fmv_manifest_present": fmv_present,
        "fmv_approved": fmv_approved,
        "has_font_widths": has_fw,
        "workflow": [
            "insert_init",
            "insert_rules",
            "insert_font_plan",
            "insert_prepare",
            "vwf_shorten_overflows (if overflow_line_ids non-empty)",
            "insert_apply (or game-specific adapter reading prepared_<lang>.json)",
            "disc_pack(rebuild) -> disc_pack(verify) -> smoke test -> disc_pack(xdelta)"
        ]
    });
    if include_guide {
        out["guide_markdown"] = Value::String(INSERTION_GUIDE_MD.to_string());
    }
    Ok(out)
}

fn load_scenes_and_translations(
    project_dir: &Path,
    lang: TargetLang,
    translations_path: Option<&Path>,
) -> Result<(Vec<Scene>, TranslationLookup, bool)> {
    let mut tr_map = TranslationLookup::default();
    let has_db = project_db_path(project_dir).is_file();
    let scenes = if has_db {
        let db = ProjectDb::open(project_db_path(project_dir))?;
        let list = db.list_scenes()?;
        for sc in &list {
            if let Some(s2) = db.get_step2(&sc.id, lang)? {
                for (lid, txt) in s2.lines {
                    tr_map.insert_scoped(sc.id.clone(), lid, txt);
                }
            }
        }
        list
    } else {
        vec![]
    };

    if let Some(tp) = translations_path {
        let raw = fs::read_to_string(tp)
            .with_context(|| format!("reading translations JSON {}", tp.display()))?;
        let val: Value = serde_json::from_str(&raw)?;
        load_translations_json(&val, &mut tr_map);
    }

    if scenes.is_empty() && !tr_map.is_empty() {
        let mut st = BTreeMap::new();
        st.insert(lang, SceneState::Reviewed);
        if !tr_map.by_scene.is_empty() {
            let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for (sid, lid) in tr_map.by_scene.keys() {
                grouped.entry(sid.clone()).or_default().push(lid.clone());
            }
            let built: Vec<Scene> = grouped
                .into_iter()
                .enumerate()
                .map(|(oi, (sid, lids))| Scene {
                    id: sid.clone(),
                    file_path: "external.json".into(),
                    order_index: oi as u32,
                    arc_id: None,
                    category: SceneCategory::Dialogue,
                    is_key_scene: false,
                    lines: lids
                        .into_iter()
                        .enumerate()
                        .map(|(i, lid)| SceneLine {
                            line_id: lid,
                            speaker_id: None,
                            source: String::new(),
                            box_index: i as u32,
                            max_px: None,
                            max_lines: None,
                            tags: vec![],
                            notes: None,
                            locked_by_user: false,
                        })
                        .collect(),
                    source_blake3: blake3_hex(&sid),
                    state_by_lang: st.clone(),
                })
                .collect();
            return Ok((built, tr_map, false));
        }
        let lines = tr_map
            .flat
            .keys()
            .enumerate()
            .map(|(i, lid)| SceneLine {
                line_id: lid.clone(),
                speaker_id: None,
                source: String::new(),
                box_index: i as u32,
                max_px: None,
                max_lines: None,
                tags: vec![],
                notes: None,
                locked_by_user: false,
            })
            .collect();
        return Ok((
            vec![Scene {
                id: "external".into(),
                file_path: "external.json".into(),
                order_index: 0,
                arc_id: None,
                category: SceneCategory::Dialogue,
                is_key_scene: false,
                lines,
                source_blake3: blake3_hex("external"),
                state_by_lang: st,
            }],
            tr_map,
            false,
        ));
    }
    Ok((scenes, tr_map, has_db && translations_path.is_none()))
}

fn load_translations_json(val: &Value, out: &mut TranslationLookup) {
    let Some(obj) = val.as_object() else { return };
    for (k, v) in obj {
        if let Some(s) = v.as_str() {
            out.insert_flat(k.clone(), s.to_string());
        } else if let Some(inner) = v.as_object() {
            for (lid, lv) in inner {
                if let Some(s) = lv.as_str() {
                    out.insert_scoped(k.clone(), lid.clone(), s.to_string());
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn op_insert_prepare(
    project_dir: &Path,
    lang: TargetLang,
    profile_path: Option<&Path>,
    slot_map_path: Option<&Path>,
    translations_path: Option<&Path>,
    out_dir: Option<&Path>,
    allow_draft: bool,
    max_issues: usize,
) -> Result<Value> {
    let (_, profile) = load_profile_or_err(project_dir, profile_path)?;
    let (perrs, pwarns) = profile.validate();
    if !perrs.is_empty() {
        bail!("invalid insertion profile: {}", perrs.join("; "));
    }
    let slots = match slot_map_path {
        Some(p) => load_slot_list(p)?,
        None => Vec::new(),
    };
    let (scenes, tr_map, check_review) =
        load_scenes_and_translations(project_dir, lang, translations_path)?;
    let font = load_font_for_profile(project_dir, &profile);
    let (fmv_present, fmv_approved) = fmv_manifest_state(project_dir);
    let gate_ctx = GlobalGateContext {
        fmv_manifest_present: fmv_present,
        fmv_approved,
        check_review_state: check_review,
        max_issues_in_report: if max_issues == 0 { 500 } else { max_issues },
    };

    let (report, entries) = prepare_insertion(
        &profile,
        project_dir,
        lang,
        &scenes,
        &tr_map,
        &slots,
        font,
        &gate_ctx,
    )?;

    let dir = out_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| insertion_dir(project_dir));
    let report_path = dir.join(format!("report_{}.json", lang.as_str()));
    atomic_write(&report_path, (serde_json::to_string_pretty(&report)? + "\n").as_bytes())?;

    let mut prepared_path = None;
    let export_blocked = !report.gate_passed && !allow_draft;
    if !export_blocked {
        let pp = dir.join(format!("prepared_{}.json", lang.as_str()));
        let payload = json!({
            "target_lang": lang.as_str(),
            "gate_passed": report.gate_passed,
            "draft": !report.gate_passed,
            "encoding": profile.encoding.kind,
            "total_entries": entries.len(),
            "entries": entries,
        });
        atomic_write(&pp, (serde_json::to_string_pretty(&payload)? + "\n").as_bytes())?;
        prepared_path = Some(pp.to_string_lossy().into_owned());
    }

    Ok(json!({
        "target_lang": lang.as_str(),
        "passed": report.passed,
        "gate_passed": report.gate_passed,
        "export_blocked": export_blocked,
        "total_lines": report.total_lines,
        "encoded_lines": report.encoded_lines,
        "missing_translations": report.missing_translations,
        "protected_lines": report.protected_lines,
        "blocking_errors": report.blocking_errors,
        "warnings": report.warnings,
        "total_bytes": report.total_bytes,
        "max_line_bytes": report.max_line_bytes,
        "counts_by_code": report.counts_by_code,
        "missing_glyph_freq": report.missing_glyph_freq,
        "overflow_count": report.overflow_line_ids.len(),
        "overflow_line_ids_sample": report.overflow_line_ids.iter().take(30).collect::<Vec<_>>(),
        "unreviewed_scenes_count": report.unreviewed_scenes.len(),
        "unverified_critical_quirks": report.unverified_critical_quirks,
        "fmv_unapproved": report.fmv_unapproved,
        "profile_warnings": pwarns,
        "report_path": report_path.to_string_lossy(),
        "prepared_path": prepared_path,
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn op_insert_font_plan(
    project_dir: &Path,
    langs: Vec<TargetLang>,
    include_es_fr: bool,
    dte_max: usize,
    generate_remap: bool,
    start_hex: Option<&str>,
    end_hex: Option<&str>,
    hex_little_endian: bool,
    render_atlas: bool,
    font_path: Option<&Path>,
    cell_w: u32,
    cell_h: u32,
    cols: u32,
    bpp: u8,
    msb_first: bool,
    out_dir: Option<&Path>,
) -> Result<Value> {
    let (_, profile) = load_profile_or_err(project_dir, None)?;
    let codec = TextCodec::from_profile(&profile.encoding, project_dir)?;
    let font = load_font_for_profile(project_dir, &profile);
    let active_langs = if langs.is_empty() {
        vec![TargetLang::En, TargetLang::PtBr]
    } else {
        langs
    };
    let mut texts_by_lang: BTreeMap<TargetLang, Vec<String>> = BTreeMap::new();
    if project_db_path(project_dir).is_file() {
        let db = ProjectDb::open(project_db_path(project_dir))?;
        let scenes = db.list_scenes()?;
        for &l in &active_langs {
            let mut list = Vec::new();
            for sc in &scenes {
                if let Some(s2) = db.get_step2(&sc.id, l)? {
                    list.extend(s2.lines.into_values());
                }
            }
            texts_by_lang.insert(l, list);
        }
    }

    let audit = audit_corpus_glyphs(
        &profile,
        &codec,
        font.as_ref(),
        &active_langs,
        &texts_by_lang,
        include_es_fr,
        dte_max,
    );
    let dir = out_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| insertion_dir(project_dir).join("font_plan"));
    let audit_path = dir.join("font_audit.json");
    atomic_write(&audit_path, (serde_json::to_string_pretty(&audit)? + "\n").as_bytes())?;

    let mut remap_tbl_path = None;
    let mut remap_json_path = None;
    let mut remap_count = 0usize;
    if generate_remap {
        let mut missing = audit.missing_in_encoding.clone();
        for &c in &audit.missing_in_font_charset {
            if !missing.contains(&c) {
                missing.push(c);
            }
        }
        let spare: Vec<(Vec<u8>, Option<String>)> = if let (Some(sh), Some(eh)) = (start_hex, end_hex) {
            // `.tbl` / Shift-JIS hex ranges (e.g. 889F..88FC) are written big-endian by convention.
            expand_hex_slot_range(sh, eh, !hex_little_endian, missing.len().max(1024))?
                .into_iter()
                .map(|b| (b, None))
                .collect()
        } else {
            let used: BTreeSet<char> = audit
                .used_char_freq
                .keys()
                .filter_map(|s| s.chars().next())
                .collect();
            codec
                .table
                .decode_map
                .iter()
                .filter_map(|(bytes, tok)| {
                    let mut it = tok.chars();
                    let ch = it.next()?;
                    (it.next().is_none() && !ch.is_ascii() && !used.contains(&ch))
                        .then(|| (bytes.clone(), Some(tok.clone())))
                })
                .collect()
        };
        let (entries, tbl_text) = build_glyph_remap(&missing, &spare)?;
        remap_count = entries.len();
        let tp = dir.join("remapped.tbl");
        let jp = dir.join("glyph_remap.json");
        atomic_write(&tp, tbl_text.as_bytes())?;
        atomic_write(&jp, (serde_json::to_string_pretty(&entries)? + "\n").as_bytes())?;
        remap_tbl_path = Some(tp.to_string_lossy().into_owned());
        remap_json_path = Some(jp.to_string_lossy().into_owned());
    }

    let mut atlas_png_path = None;
    let mut atlas_bin_path = None;
    let mut widths_path = None;
    if render_atlas {
        let cw = if cell_w > 0 { cell_w } else { profile.font.cell_w.max(12) };
        let ch = if cell_h > 0 { cell_h } else { profile.font.cell_h.max(12) };
        let use_cols = cols.max(16);
        let n_chars = audit.recommended_western_charset.chars().count() as u32;
        let rows = n_chars.div_ceil(use_cols).max(1);
        let use_bpp = if bpp > 0 { bpp } else { if profile.font.bpp > 0 { profile.font.bpp } else { 4 } };
        let mut typo = TypographySpec {
            outline_px: 0,
            shadow_dx: 0,
            shadow_dy: 0,
            bold: false,
            color_top: [255, 255, 255, 255],
            color_bottom: None,
            clear_mode: ClearMode::Transparent,
            ..Default::default()
        };
        if let Some(fp) = font_path {
            typo.font_path = Some(fp.to_string_lossy().into_owned());
        } else if let Some(ref fp) = profile.font.ttf_path {
            typo.font_path = Some(fp.clone());
        }
        let res = build_font_atlas_and_pack(
            &FontPackSpec {
                charset: audit.recommended_western_charset.clone(),
                cols: use_cols,
                rows,
                cell_w: cw,
                cell_h: ch,
                bpp: use_bpp,
                msb_first,
                alpha_threshold: 96,
                advance_pad_px: 1,
                space_px: profile.font.space_px,
            },
            &typo,
        )?;
        fs::create_dir_all(&dir)?;
        let png_p = dir.join("font_atlas.png");
        res.atlas.save(&png_p)?;
        let bin_p = dir.join(format!("font_atlas_{use_bpp}bpp.bin"));
        atomic_write(&bin_p, &res.raw_tiles)?;
        let fm = FontMetrics {
            default_glyph_px: res.default_glyph_px,
            space_px: res.space_px,
            glyph_widths: res.glyph_widths,
            allowed_charset: audit.recommended_western_charset.chars().collect(),
            tracking_px: profile.font.tracking_px,
            line_height_px: if profile.font.line_height_px > 0 {
                profile.font.line_height_px
            } else {
                ch
            },
            ..Default::default()
        };
        let wp = dir.join("font_widths.json");
        atomic_write(&wp, (serde_json::to_string_pretty(&fm)? + "\n").as_bytes())?;
        atlas_png_path = Some(png_p.to_string_lossy().into_owned());
        atlas_bin_path = Some(bin_p.to_string_lossy().into_owned());
        widths_path = Some(wp.to_string_lossy().into_owned());
    }

    Ok(json!({
        "encoding": audit.encoding,
        "total_unique_chars": audit.total_unique_chars,
        "missing_in_encoding": audit.missing_in_encoding,
        "missing_in_font_charset": audit.missing_in_font_charset,
        "spare_tbl_slots": audit.spare_tbl_slots,
        "dte_candidates_count": audit.dte_candidates.len(),
        "dte_top": audit.dte_candidates.iter().take(15).collect::<Vec<_>>(),
        "audit_path": audit_path.to_string_lossy(),
        "remap_count": remap_count,
        "remap_tbl_path": remap_tbl_path,
        "remap_json_path": remap_json_path,
        "atlas_png_path": atlas_png_path,
        "atlas_bin_path": atlas_bin_path,
        "font_widths_path": widths_path,
    }))
}

fn same_canonical_path(a: &Path, b: &Path) -> bool {
    if let (Ok(ca), Ok(cb)) = (fs::canonicalize(a), fs::canonicalize(b)) {
        return ca == cb;
    }
    let norm = |p: &Path| {
        let abs = if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir().unwrap_or_default().join(p)
        };
        let parent = abs
            .parent()
            .and_then(|d| fs::canonicalize(d).ok())
            .unwrap_or_else(|| abs.parent().unwrap_or(Path::new(".")).to_path_buf());
        (parent, abs.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
    };
    norm(a) == norm(b)
}

fn blake3_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut h = blake3::Hasher::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().to_hex().to_string())
}

struct PatchedFile {
    src: PathBuf,
    dst: PathBuf,
    /// `None` for `json_map` targets, which never share their output.
    compression: Option<String>,
    bytes: Vec<u8>,
    written: Vec<ByteRange>,
}

pub fn op_insert_apply(
    project_dir: &Path,
    lang: TargetLang,
    prepared_path: Option<&Path>,
    target_ids: Option<&str>,
    dry_run: bool,
    allow_draft: bool,
) -> Result<Value> {
    let (_, profile) = load_profile_or_err(project_dir, None)?;
    if profile.targets.is_empty() {
        bail!("no [[targets]] configured in insertion_profile.toml (for custom engines, have your per-game adapter read prepared_<lang>.json)");
    }
    let pp = prepared_path
        .map(PathBuf::from)
        .unwrap_or_else(|| insertion_dir(project_dir).join(format!("prepared_{}.json", lang.as_str())));
    let raw = fs::read_to_string(&pp)
        .with_context(|| format!("reading prepared file {} (run insert_prepare first)", pp.display()))?;
    let pval: Value = serde_json::from_str(&raw)?;
    let gate_passed = pval.get("gate_passed").and_then(Value::as_bool).unwrap_or(false);
    if !gate_passed && !allow_draft {
        bail!(
            "refusing insert_apply: {} has gate_passed=false (fix report errors or pass allow_draft=true for pilot test)",
            pp.display()
        );
    }
    let entries: Vec<PreparedEntry> = serde_json::from_value(
        pval.get("entries")
            .cloned()
            .ok_or_else(|| anyhow!("prepared JSON missing 'entries'"))?,
    )?;
    let by_id = PreparedIndex::build(&entries);

    let filter: Option<BTreeSet<String>> = target_ids.map(|s| {
        s.split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect()
    });
    if let Some(ref flt) = filter {
        let known: BTreeSet<&str> = profile.targets.iter().map(|t| t.id.as_str()).collect();
        let missing: Vec<&str> = flt
            .iter()
            .map(String::as_str)
            .filter(|id| !known.contains(id))
            .collect();
        if !missing.is_empty() {
            bail!("unknown target_id(s): {}", missing.join(", "));
        }
    }

    // Targets that share an output file patch it in sequence; nothing reaches disk until all succeed.
    let mut patched_files: Vec<PatchedFile> = Vec::new();
    let mut results = Vec::new();
    for target in &profile.targets {
        if let Some(ref flt) = filter
            && !flt.contains(&target.id)
        {
            let out = resolve_rel_path(project_dir, &target.output_file);
            if let Some(t) = profile.targets.iter().find(|t| {
                flt.contains(&t.id) && same_canonical_path(&resolve_rel_path(project_dir, &t.output_file), &out)
            }) {
                bail!(
                    "targets '{}' and '{}' share output {}: apply both in the same run, or the one left out loses its patches",
                    t.id, target.id, out.display()
                );
            }
            continue;
        }
        if !is_safe_id(&target.id) {
            bail!("unsafe target id '{}'", target.id);
        }
        let src = resolve_rel_path(project_dir, &target.source_file);
        let dst = resolve_rel_path(project_dir, &target.output_file);
        if same_canonical_path(&src, &dst) {
            bail!(
                "target '{}': refusing to overwrite clean source file {}",
                target.id, src.display()
            );
        }
        let earlier = patched_files.iter().position(|p| same_canonical_path(&p.dst, &dst));
        if let Some(i) = earlier {
            let p = &patched_files[i];
            if target.kind == "json_map"
                || p.compression.as_deref() != Some(target.compression.as_str())
                || !same_canonical_path(&p.src, &src)
            {
                bail!(
                    "target '{}' shares output {} with another target but not its source_file, compression or kind",
                    target.id, dst.display()
                );
            }
        }
        if target.kind == "json_map" {
            let src_txt = if src.is_file() {
                fs::read_to_string(&src)?
            } else {
                String::new()
            };
            let layout = target.json_layout.as_deref().unwrap_or("nested");
            let (out_txt, rep) = apply_json_map(&target.id, &src_txt, layout, &entries)?;
            results.push(json!({
                "report": rep,
                "output_file": dst.to_string_lossy(),
                "dry_run": dry_run,
                "blake3": blake3::hash(out_txt.as_bytes()).to_hex().to_string(),
            }));
            patched_files.push(PatchedFile {
                src,
                dst,
                compression: None,
                bytes: out_txt.into_bytes(),
                written: Vec::new(),
            });
            continue;
        }

        let slot_p = target
            .slot_map_path
            .as_deref()
            .ok_or_else(|| anyhow!("binary target '{}' requires slot_map_path", target.id))?;
        let slots: Vec<SlotOverride> = load_slot_list(&resolve_rel_path(project_dir, slot_p))?;
        let raw_src = match earlier {
            Some(i) => patched_files[i].bytes.clone(),
            None => fs::read(&src)
                .with_context(|| format!("target '{}': reading {}", target.id, src.display()))?,
        };
        let work_src = decompress_by_name(&target.compression, &raw_src)
            .with_context(|| format!("target '{}': decompressing ({})", target.id, target.compression))?;
        let mut guarded = target.clone();
        if let Some(i) = earlier {
            guarded.reserved_ranges.extend_from_slice(&patched_files[i].written);
        }
        // Lines the other targets of this file leave untranslated must survive this one too.
        for other in profile.targets.iter().filter(|t| t.id != target.id) {
            if let Some(slot_p) = other.slot_map_path.as_deref()
                && same_canonical_path(&resolve_rel_path(project_dir, &other.output_file), &dst)
            {
                let slots = load_slot_list(&resolve_rel_path(project_dir, slot_p))?;
                guarded.reserved_ranges.extend(untranslated_ranges(other, &slots, &by_id)?);
            }
        }
        let (patched_work, rep) = apply_binary_target(&guarded, &work_src, &slots, &by_id)?;
        let final_bytes = compress_and_verify_roundtrip(&target.compression, &patched_work)
            .with_context(|| format!("target '{}': compressing ({})", target.id, target.compression))?;
        if let Some(mc) = target.max_compressed_size
            && final_bytes.len() > mc
        {
            bail!(
                "target '{}': compressed size {}B exceeds max_compressed_size {}B",
                target.id, final_bytes.len(), mc
            );
        }
        results.push(json!({
            "report": rep,
            "compression": target.compression,
            "compressed_size": final_bytes.len(),
            "output_file": dst.to_string_lossy(),
            "dry_run": dry_run,
            "blake3": blake3::hash(&final_bytes).to_hex().to_string(),
        }));
        match earlier {
            Some(i) => {
                patched_files[i].bytes = final_bytes;
                patched_files[i].written.extend(rep.written_ranges);
            }
            None => patched_files.push(PatchedFile {
                src,
                dst,
                compression: Some(target.compression.clone()),
                bytes: final_bytes,
                written: rep.written_ranges,
            }),
        }
    }
    if !dry_run {
        for p in &patched_files {
            atomic_write(&p.dst, &p.bytes)?;
        }
    }

    let rep_path = insertion_dir(project_dir).join(format!("apply_report_{}.json", lang.as_str()));
    let summary = json!({
        "target_lang": lang.as_str(),
        "dry_run": dry_run,
        "targets_processed": results.len(),
        "results": results,
    });
    if !dry_run {
        atomic_write(&rep_path, (serde_json::to_string_pretty(&summary)? + "\n").as_bytes())?;
    }
    Ok(summary)
}

#[derive(Clone, Debug, Default)]
pub struct DiscPackArgs {
    pub action: String,
    pub project_dir: Option<PathBuf>,
    pub source_image: Option<PathBuf>,
    pub output_image: Option<PathBuf>,
    pub reference_image: Option<PathBuf>,
    pub patch_path: Option<PathBuf>,
    pub modified_image: Option<PathBuf>,
    pub form1: BTreeMap<String, PathBuf>,
    pub raw: BTreeMap<String, PathBuf>,
    pub fixed_lba_files: Vec<String>,
    pub raw_unchanged_files: Vec<String>,
    /// `None` follows the insertion profile.
    pub preserve_sector_count: Option<bool>,
    pub generate_cue: Option<bool>,
    pub expected_sectors: Option<u32>,
    pub max_ecc_sectors: Option<u32>,
    pub xdelta3_bin: Option<PathBuf>,
    pub skip_vision_gate: bool,
    pub agy_vision_bin: Option<PathBuf>,
}

pub fn op_disc_pack(args: DiscPackArgs) -> Result<Value> {
    let disc_prof = args
        .project_dir
        .as_deref()
        .map(insertion_profile_path)
        .filter(|p| p.is_file())
        .map(|p| load_profile_merged(&p))
        .transpose()?
        .and_then(|p| p.disc);

    match args.action.as_str() {
        "inspect" => {
            let src = args
                .source_image
                .as_deref()
                .ok_or_else(|| anyhow!("disc_pack inspect requires source_image"))?;
            Ok(serde_json::to_value(inspect_disc(src)?)?)
        }
        "rebuild" => {
            let src = args
                .source_image
                .as_deref()
                .ok_or_else(|| anyhow!("disc_pack rebuild requires source_image"))?;
            let out = args
                .output_image
                .as_deref()
                .ok_or_else(|| anyhow!("disc_pack rebuild requires output_image"))?;
            let mut fixed = args.fixed_lba_files;
            let profile_flags = disc_prof.as_ref().map(|dp| (dp.preserve_sector_count, dp.generate_cue));
            let (profile_preserve, profile_cue) = profile_flags.unwrap_or_default();
            if let Some(dp) = disc_prof
                && fixed.is_empty()
            {
                fixed = dp.fixed_lba_files;
            }
            let rep = rebuild_iso9660(
                src,
                out,
                &RebuildOptions {
                    form1_replacements: args.form1,
                    raw_replacements: args.raw,
                    fixed_lba_files: fixed,
                    preserve_sector_count: args.preserve_sector_count.unwrap_or(profile_preserve),
                    generate_cue: args.generate_cue.unwrap_or(profile_cue),
                },
            )?;
            Ok(serde_json::to_value(rep)?)
        }
        "verify" => {
            let img = args
                .source_image
                .as_deref()
                .ok_or_else(|| anyhow!("disc_pack verify requires source_image"))?;
            let mut fixed = args.fixed_lba_files;
            let mut raw_u = args.raw_unchanged_files;
            if let Some(dp) = disc_prof {
                if fixed.is_empty() {
                    fixed = dp.fixed_lba_files;
                }
                if raw_u.is_empty() && args.reference_image.is_some() {
                    raw_u = dp.raw_files;
                }
            }
            let rep = verify_disc(
                img,
                &VerifyOptions {
                    reference_image: args.reference_image,
                    fixed_lba_files: fixed,
                    raw_unchanged_files: raw_u,
                    expected_sectors: args.expected_sectors,
                    max_ecc_sectors: args.max_ecc_sectors,
                },
            )?;
            Ok(serde_json::to_value(rep)?)
        }
        "xdelta" => {
            let orig = args
                .source_image
                .as_deref()
                .ok_or_else(|| anyhow!("disc_pack xdelta requires source_image (clean original)"))?;
            let modified = args
                .modified_image
                .as_deref()
                .ok_or_else(|| anyhow!("disc_pack xdelta requires modified_image"))?;
            let patch = args
                .patch_path
                .as_deref()
                .ok_or_else(|| anyhow!("disc_pack xdelta requires patch_path"))?;
            if same_canonical_path(patch, orig) || same_canonical_path(patch, modified) {
                bail!(
                    "refusing to overwrite source or modified image with patch {}",
                    patch.display()
                );
            }
            if !orig.is_file() {
                bail!("source_image not found: {}", orig.display());
            }
            if !modified.is_file() {
                bail!("modified_image not found: {}", modified.display());
            }
            let vision_gate = if args.skip_vision_gate {
                json!({ "checked": false, "skipped": true })
            } else if let Some(ref pdir) = args.project_dir {
                let ledger_path = crate::vision_ops::default_vision_ledger_path(pdir);
                let require_gate = disc_prof.as_ref().is_some_and(|d| d.require_vision_gate);
                if require_gate && !ledger_path.is_file() {
                    bail!(
                        "disc_pack xdelta blocked by [disc].require_vision_gate: vision ledger not found at {}. Run insert_qa_vision (plan + run_scene/run_batch) before generating the final .xdelta (or pass skip_vision_gate=true / --skip-vision-gate only for intermediate test patches).",
                        ledger_path.display()
                    );
                }
                if ledger_path.is_file() {
                    crate::vision_ops::verify_disc_vision_gate(
                        pdir,
                        modified,
                        args.agy_vision_bin.as_deref(),
                        disc_prof.as_ref(),
                    )?
                } else {
                    json!({ "checked": false, "skipped": false, "reason": "no_vision_ledger" })
                }
            } else {
                json!({ "checked": false, "skipped": false, "reason": "no_project_dir" })
            };
            let exe = resolve_xdelta3(args.xdelta3_bin.as_deref(), disc_prof.as_ref())?;
            if let Some(parent) = patch.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            run_quiet(&exe, &["-f", "-e", "-s", &orig.to_string_lossy(), &modified.to_string_lossy(), &patch.to_string_lossy()])?;
            // Mandatory decode round-trip check into a sibling temporary file.
            let tmp_check = patch.with_extension("xdelta_verify.tmp");
            let dec_res = run_quiet(
                &exe,
                &["-f", "-d", "-s", &orig.to_string_lossy(), &patch.to_string_lossy(), &tmp_check.to_string_lossy()],
            );
            let h_mod = blake3_file(modified)?;
            let h_dec = if dec_res.is_ok() {
                blake3_file(&tmp_check).ok()
            } else {
                None
            };
            let _ = fs::remove_file(&tmp_check);
            dec_res?;
            let h_dec = h_dec.ok_or_else(|| anyhow!("xdelta decode output missing"))?;
            if h_dec != h_mod {
                bail!("xdelta round-trip BLAKE3 mismatch: decoded {h_dec} != modified {h_mod}");
            }
            let patch_size = fs::metadata(patch)?.len();
            let h_orig = blake3_file(orig)?;
            Ok(json!({
                "patch_path": patch.to_string_lossy(),
                "patch_bytes": patch_size,
                "roundtrip_ok": true,
                "source_blake3": h_orig,
                "modified_blake3": h_mod,
                "xdelta3_bin": exe.to_string_lossy(),
                "vision_gate": vision_gate,
            }))
        }
        other => bail!("unknown disc_pack action '{other}'; expected inspect|rebuild|verify|xdelta"),
    }
}

fn resolve_xdelta3(
    explicit: Option<&Path>,
    disc_prof: Option<&gt_context::insert::DiscProfile>,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var("XDELTA3_BIN")
        && !env_p.trim().is_empty()
    {
        return Ok(PathBuf::from(env_p.trim()));
    }
    if let Some(p) = disc_prof.and_then(|d| d.xdelta3_bin.as_deref()) {
        return Ok(PathBuf::from(p));
    }
    Ok(PathBuf::from("xdelta3"))
}

fn run_quiet(exe: &Path, args: &[&str]) -> Result<()> {
    use std::time::{Duration, Instant};
    const TIMEOUT: Duration = Duration::from_secs(600);
    let mut child = Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to launch {} (pass xdelta3_bin or set XDELTA3_BIN)", exe.display()))?;
    let stderr_handle = child.stderr.take().map(|mut s| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            buf
        })
    });
    let deadline = Instant::now() + TIMEOUT;
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            bail!("{} timed out after {}s", exe.display(), TIMEOUT.as_secs());
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let err_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    if !status.success() {
        let err = String::from_utf8_lossy(&err_bytes);
        bail!("{} exited with {}: {}", exe.display(), status, err.trim());
    }
    Ok(())
}
