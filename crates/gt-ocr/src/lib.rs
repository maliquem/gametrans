pub mod paddle_onnx;
pub mod prefilter;

use anyhow::Result;
use gt_core::{
    OcrStage, ProjectDb, Scene, SceneCategory, SceneLine, SceneState, SourceLang, TargetLang,
    TextBBox, TextureLayout, TextureRecord, blake3_hex,
};
use gt_llm::{ProvidersConfig, extract_json_payload, http_client, invoke_vision_ocr};
use paddle_onnx::{
    PaddleOcrConfig, PaddleOnnxEngine, PaddleRuntimeStatus, probe_paddle_runtime,
    try_stage1_external_paddle,
};
use prefilter::{crop_region_for_vision, encode_png_bytes, prefilter_text_texture};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

pub use paddle_onnx::{
    ctc_greedy_decode, default_ocr_models_dir, extract_boxes_from_dbnet_map, load_paddle_dict,
    prepare_rec_tensor_nchw,
};
pub use prefilter::{CandidateBox, PrefilterDecision};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OcrRunOptions {
    pub source_lang: SourceLang,
    pub enable_stage2_vision: bool,
    pub min_stage1_confidence: f32,
    pub max_stage2_calls: usize,
    pub ingest_to_scenes: bool,
    /// Read again textures that already have a reading (pays for Stage 2 again).
    pub force: bool,
}

impl Default for OcrRunOptions {
    fn default() -> Self {
        Self {
            source_lang: SourceLang::Ja,
            enable_stage2_vision: true,
            min_stage1_confidence: 0.82,
            max_stage2_calls: 200,
            ingest_to_scenes: true,
            force: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OcrRunReport {
    pub paddle_runtime: PaddleRuntimeStatus,
    pub total_layouts_evaluated: usize,
    pub already_read: usize,
    pub prefilter_skipped_no_text: usize,
    pub stage1_accepted: usize,
    pub stage2_escalated: usize,
    pub stage2_errors: Vec<String>,
    pub confirmed_with_text: usize,
    pub confirmed_no_text: usize,
    pub scenes_ingested: usize,
    pub sim_dir: String,
    pub nao_dir: String,
}

/// Run the full 2-stage CJK OCR pipeline on extracted representative layouts (never duplicating CLUT variants!):
/// - Stage 0 (0 tokens, parallel rayon): edge/stroke pre-filter discards blank/terrain/UV textures (`nao/`).
/// - Stage 1 (0 tokens): local PaddleOCR ONNX / CLI when available; keeps high-confidence reads.
/// - Stage 2 (surgical crops -> `role.vision_ocr` Qwen VL or Gemini Vision): reads ambiguous/kanji/stylized crops.
/// - Copies into `sim/` vs `nao/`, propagates OCR text to all variants in the layout, and optionally ingests
///   confirmed texts into `project.redb` as `SceneCategory::Graphic` scenes so they inherit Bible + Glossary!
pub async fn run_ocr_pipeline(
    db: &ProjectDb,
    providers: &ProvidersConfig,
    ocr_work_dir: &Path,
    opts: &OcrRunOptions,
) -> Result<OcrRunReport> {
    let sim_dir = ocr_work_dir.join("sim");
    let nao_dir = ocr_work_dir.join("nao");
    let crops_dir = ocr_work_dir.join("crops_stage2");
    fs::create_dir_all(&sim_dir)?;
    fs::create_dir_all(&nao_dir)?;
    fs::create_dir_all(&crops_dir)?;

    let paddle_cfg = PaddleOcrConfig {
        min_accept_confidence: opts.min_stage1_confidence,
        ..Default::default()
    };
    let runtime = probe_paddle_runtime(&paddle_cfg);
    let mut onnx_engine = if runtime.ready_for_stage1 {
        PaddleOnnxEngine::load(&paddle_cfg).ok()
    } else {
        None
    };

    let meta = db.get_meta()?;
    let mut layouts = db.list_layouts()?;
    let mut textures = db.list_textures()?;
    let tex_by_id: HashMap<String, usize> = textures
        .iter()
        .enumerate()
        .map(|(i, t)| (t.id.clone(), i))
        .collect();

    let known: Vec<bool> = layouts
        .iter()
        .map(|lyt| {
            !opts.force
                && tex_by_id.get(&lyt.rep_texture_id).is_some_and(|&i| {
                    matches!(
                        textures[i].ocr_stage,
                        OcrStage::Stage1Paddle | OcrStage::Stage2Vision | OcrStage::Manual
                    )
                })
        })
        .collect();

    // Stage 0: parallel 0-token pre-filter across unique representative layouts only!
    let prefilter_results: Vec<(usize, Option<PrefilterDecision>)> = layouts
        .par_iter()
        .enumerate()
        .map(|(idx, lyt)| {
            if known[idx] {
                return (idx, None);
            }
            let p = Path::new(&lyt.arquivo_rep);
            let dec = image::open(p).ok().map(|im| prefilter_text_texture(&im.to_rgba8()));
            (idx, dec)
        })
        .collect();

    let client = http_client()?;
    let mut prefilter_skipped = 0usize;
    let mut stage1_accepted = 0usize;
    let mut stage2_escalated = 0usize;
    let mut stage2_errors = Vec::new();
    let mut confirmed_with_text = 0usize;
    let mut confirmed_no_text = 0usize;
    let mut graphic_scenes: Vec<Scene> = Vec::new();

    for (idx, decision_opt) in prefilter_results {
        let lyt = &mut layouts[idx];
        let rep_path_buf = std::path::PathBuf::from(&lyt.arquivo_rep);
        let rep_path = rep_path_buf.as_path();
        if known[idx] {
            // A reading made without `ingest_to_scenes` can still become a scene, for free.
            let rep = &textures[tex_by_id[&lyt.rep_texture_id]];
            if opts.ingest_to_scenes && rep.ocr_has_text == Some(true) && rep.scene_id.is_none() {
                let sid = build_graphic_scene_id(lyt);
                graphic_scenes.push(make_graphic_scene(&sid, lyt, &rep.ocr_boxes, &meta.target_langs));
                for t in textures.iter_mut().filter(|t| is_layout_member(lyt, t)) {
                    t.scene_id = Some(sid.clone());
                }
            }
            continue;
        }
        let Some(decision) = decision_opt else {
            continue;
        };

        if !decision.likely_has_text {
            prefilter_skipped += 1;
            confirmed_no_text += 1;
            copy_into_bucket(rep_path, &nao_dir, &lyt.key);
            apply_ocr_to_layout_members(
                lyt,
                &mut textures,
                false,
                OcrStage::PrefilterSkipped,
                0.0,
                vec![],
                String::new(),
                None,
            );
            continue;
        }

        // Stage 1: run live local PaddleOCR ONNX inference (0 tokens) if loaded, else optional external CLI.
        let mut accepted_stage1 = false;
        let stage1_boxes = if let Some(ref mut engine) = onnx_engine
            && let Ok(dyn_img) = image::open(rep_path)
        {
            engine
                .run_image(&dyn_img.to_rgba8(), &decision.candidate_boxes)
                .ok()
        } else {
            try_stage1_external_paddle(rep_path, &decision.candidate_boxes)
                .ok()
                .flatten()
        };

        if let Some(s1_boxes) = stage1_boxes {
            let mean_conf = if s1_boxes.is_empty() {
                0.0
            } else {
                s1_boxes.iter().map(|b| b.confidence).sum::<f32>() / s1_boxes.len() as f32
            };
            let full_text = join_boxes_text(&s1_boxes);
            if !full_text.is_empty() && mean_conf >= opts.min_stage1_confidence {
                accepted_stage1 = true;
                stage1_accepted += 1;
                confirmed_with_text += 1;
                copy_into_bucket(rep_path, &sim_dir, &lyt.key);
                let sid = build_graphic_scene_id(lyt);
                if opts.ingest_to_scenes {
                    graphic_scenes.push(make_graphic_scene(
                        &sid,
                        lyt,
                        &s1_boxes,
                        &meta.target_langs,
                    ));
                }
                apply_ocr_to_layout_members(
                    lyt,
                    &mut textures,
                    true,
                    OcrStage::Stage1Paddle,
                    mean_conf,
                    s1_boxes,
                    full_text,
                    opts.ingest_to_scenes.then_some(sid),
                );
            }
        }

        if accepted_stage1 {
            continue;
        }

        // Stage 2: surgical Vision OCR escalation (Qwen VL / Gemini Vision) on padded crop only!
        if !opts.enable_stage2_vision || stage2_escalated >= opts.max_stage2_calls {
            continue;
        }

        let Ok(dyn_img) = image::open(rep_path) else {
            continue;
        };
        let rgba = dyn_img.to_rgba8();
        let union_box = union_candidate_box(&decision.candidate_boxes);
        let crop = crop_region_for_vision(&rgba, union_box.as_ref());
        let crop_path = crops_dir.join(format!("{}_crop.png", lyt.key));
        let _ = crop.save(&crop_path);
        let png_bytes = encode_png_bytes(&crop)?;

        stage2_escalated += 1;
        let sys = build_vision_ocr_system_prompt(opts.source_lang);
        let usr = format!(
            "Inspect this game texture crop (layout '{}', {}x{}px). Extract ALL visible game text verbatim (preserve line breaks, punctuation, kanji/kana/hanzi/hangul, vertical reading order right-to-left if vertical CJK). Return strict JSON only: {{\"has_text\": true|false, \"lines\": [{{\"text\": \"...\", \"vertical\": false, \"confidence\": 0.95}}], \"notes\": \"...\"}}",
            lyt.key,
            crop.width(),
            crop.height()
        );

        match invoke_vision_ocr(&client, &providers.vision_ocr, &png_bytes, &sys, &usr, 1024).await
        {
            Ok(resp) => match parse_vision_ocr_response(&resp.text, union_box.as_ref(), &rgba) {
                Ok((has_text, boxes, mean_conf)) => {
                    let full_text = join_boxes_text(&boxes);
                    if has_text && !full_text.is_empty() {
                        confirmed_with_text += 1;
                        copy_into_bucket(rep_path, &sim_dir, &lyt.key);
                        let sid = build_graphic_scene_id(lyt);
                        if opts.ingest_to_scenes {
                            graphic_scenes.push(make_graphic_scene(
                                &sid,
                                lyt,
                                &boxes,
                                &meta.target_langs,
                            ));
                        }
                        apply_ocr_to_layout_members(
                            lyt,
                            &mut textures,
                            true,
                            OcrStage::Stage2Vision,
                            mean_conf,
                            boxes,
                            full_text,
                            opts.ingest_to_scenes.then_some(sid),
                        );
                        let scene = if opts.ingest_to_scenes { graphic_scenes.last() } else { None };
                        save_paid_reading(db, lyt, &textures, scene)?;
                    } else {
                        confirmed_no_text += 1;
                        copy_into_bucket(rep_path, &nao_dir, &lyt.key);
                        apply_ocr_to_layout_members(
                            lyt,
                            &mut textures,
                            false,
                            OcrStage::Stage2Vision,
                            mean_conf,
                            vec![],
                            String::new(),
                            None,
                        );
                        save_paid_reading(db, lyt, &textures, None)?;
                    }
                }
                Err(e) => {
                    stage2_errors.push(format!("{}: parse error: {e}", lyt.key));
                }
            },
            Err(e) => {
                stage2_errors.push(format!("{}: vision API error: {e}", lyt.key));
            }
        }
    }

    // Persist updated textures, layouts, and ingested graphic scenes into `project.redb`.
    db.upsert_textures(&textures)?;
    db.upsert_layouts(&layouts)?;
    let scenes_ingested = if !graphic_scenes.is_empty() {
        db.upsert_scenes(&graphic_scenes)?
    } else {
        0
    };

    Ok(OcrRunReport {
        paddle_runtime: runtime,
        total_layouts_evaluated: layouts.len(),
        already_read: known.iter().filter(|k| **k).count(),
        prefilter_skipped_no_text: prefilter_skipped,
        stage1_accepted,
        stage2_escalated,
        stage2_errors,
        confirmed_with_text,
        confirmed_no_text,
        scenes_ingested,
        sim_dir: sim_dir.to_string_lossy().into_owned(),
        nao_dir: nao_dir.to_string_lossy().into_owned(),
    })
}

fn build_vision_ocr_system_prompt(source_lang: SourceLang) -> String {
    format!(
        "You are a precision game-texture OCR specialist for {} ({}) + Latin HUD/menu graphics. \
Read every character faithfully without translating, guessing nonexistent words, or dropping punctuation. \
For vertical CJK text, read columns right-to-left, top-to-bottom. \
If the image is purely ornamental, UI border, icon, or terrain with zero text, set has_text=false and lines=[]. \
Always output compact valid JSON only.",
        source_lang.display_name(),
        source_lang.as_str()
    )
}

fn parse_vision_ocr_response(
    raw: &str,
    crop_box: Option<&CandidateBox>,
    full_img: &image::RgbaImage,
) -> Result<(bool, Vec<TextBBox>, f32)> {
    let val = extract_json_payload(raw)?;
    let has_text = val["has_text"].as_bool().unwrap_or(false);
    let (bx, by, bw, bh) = crop_box
        .map(|b| (b.x, b.y, b.w, b.h))
        .unwrap_or((0, 0, full_img.width(), full_img.height()));

    let mut boxes = Vec::new();
    let mut conf_sum = 0.0f32;
    if let Some(arr) = val["lines"].as_array() {
        for item in arr {
            let txt = item["text"].as_str().unwrap_or("").trim().to_string();
            if txt.is_empty() {
                continue;
            }
            let conf = item["confidence"].as_f64().unwrap_or(0.9) as f32;
            let vertical = item["vertical"].as_bool().unwrap_or(false);
            conf_sum += conf;
            boxes.push(TextBBox {
                x: bx,
                y: by,
                w: bw,
                h: bh,
                text: txt,
                confidence: conf,
                vertical,
            });
        }
    } else if let Some(txt) = val["text"].as_str()
        && !txt.trim().is_empty()
    {
        conf_sum = 0.9;
        boxes.push(TextBBox {
            x: bx,
            y: by,
            w: bw,
            h: bh,
            text: txt.trim().to_string(),
            confidence: 0.9,
            vertical: false,
        });
    }

    let mean_conf = if boxes.is_empty() {
        if has_text { 0.0 } else { 1.0 }
    } else {
        conf_sum / boxes.len() as f32
    };
    Ok((has_text && !boxes.is_empty(), boxes, mean_conf))
}

fn union_candidate_box(boxes: &[CandidateBox]) -> Option<CandidateBox> {
    if boxes.is_empty() {
        return None;
    }
    let min_x = boxes.iter().map(|b| b.x).min()?;
    let min_y = boxes.iter().map(|b| b.y).min()?;
    let max_x = boxes.iter().map(|b| b.x + b.w).max()?;
    let max_y = boxes.iter().map(|b| b.y + b.h).max()?;
    let w = max_x.saturating_sub(min_x);
    let h = max_y.saturating_sub(min_y);
    Some(CandidateBox {
        x: min_x,
        y: min_y,
        w,
        h,
        vertical: h > w.saturating_mul(2),
        edge_density: boxes.iter().map(|b| b.edge_density).sum::<f32>() / boxes.len() as f32,
    })
}

fn join_boxes_text(boxes: &[TextBBox]) -> String {
    boxes
        .iter()
        .map(|b| b.text.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn build_graphic_scene_id(lyt: &TextureLayout) -> String {
    format!("gfx_{}", lyt.key)
}

fn make_graphic_scene(
    scene_id: &str,
    lyt: &TextureLayout,
    boxes: &[TextBBox],
    target_langs: &[TargetLang],
) -> Scene {
    let mut lines = Vec::with_capacity(boxes.len());
    let mut hash_src = String::new();
    for (i, b) in boxes.iter().enumerate() {
        hash_src.push_str(&b.text);
        hash_src.push('\n');
        lines.push(SceneLine {
            line_id: format!("B{:02}", i + 1),
            speaker_id: None,
            source: b.text.clone(),
            box_index: i as u32,
            max_px: Some(b.w.max(1).min(lyt.width.max(1))),
            max_lines: None,
            tags: Vec::new(),
            notes: Some(format!(
                "Texture layout '{}' ({}x{}px, box {},{},{},{})",
                lyt.key, lyt.width, lyt.height, b.x, b.y, b.w, b.h
            )),
            locked_by_user: false,
        });
    }
    let mut state_by_lang = BTreeMap::new();
    for &lang in target_langs {
        state_by_lang.insert(lang, SceneState::Pending);
    }
    Scene {
        id: scene_id.to_string(),
        file_path: lyt.arquivo_rep.clone(),
        order_index: 900_000 + lyt.id,
        arc_id: Some("graphics".into()),
        category: SceneCategory::Graphic,
        is_key_scene: lyt.width >= 256 && lyt.height >= 128,
        lines,
        source_blake3: blake3_hex(&hash_src),
        state_by_lang,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_ocr_to_layout_members(
    lyt: &mut TextureLayout,
    textures: &mut [TextureRecord],
    has_text: bool,
    stage: OcrStage,
    confidence: f32,
    boxes: Vec<TextBBox>,
    full_text: String,
    scene_id: Option<String>,
) {
    lyt.source_text = full_text.clone();
    // Propagate OCR reading to all CLUT variants sharing this layout.
    for t in textures.iter_mut().filter(|t| is_layout_member(lyt, t)) {
        t.ocr_has_text = Some(has_text);
        t.ocr_stage = stage;
        t.ocr_confidence = confidence;
        t.ocr_boxes = boxes.clone();
        t.ocr_full_text = full_text.clone();
        t.scene_id = scene_id.clone();
    }
}

fn is_layout_member(lyt: &TextureLayout, t: &TextureRecord) -> bool {
    t.id == lyt.rep_texture_id
        || t.layout_key == lyt.key
        || lyt
            .tile_assembly
            .as_ref()
            .is_some_and(|ts| ts.slices.iter().any(|s| s.texture_id == t.id))
}

/// Saved right after the call, so an interrupted run does not pay for the same reading twice.
/// Textures go last: their `ocr_stage` is what marks the layout as read.
fn save_paid_reading(
    db: &ProjectDb,
    lyt: &TextureLayout,
    textures: &[TextureRecord],
    scene: Option<&Scene>,
) -> Result<()> {
    if let Some(scene) = scene {
        db.upsert_scenes(std::slice::from_ref(scene))?;
    }
    db.upsert_layouts(std::slice::from_ref(lyt))?;
    let members: Vec<_> = textures.iter().filter(|t| is_layout_member(lyt, t)).cloned().collect();
    db.upsert_textures(&members)?;
    Ok(())
}

fn copy_into_bucket(src: &Path, bucket_dir: &Path, key: &str) {
    let dst = bucket_dir.join(format!("{key}.png"));
    let _ = fs::copy(src, dst);
}

#[cfg(test)]
mod tests {
    use super::*;
    use gt_tex::{ClearMode, TypographySpec, render_typography_tier1};
    use image::{Rgba, RgbaImage};

    #[test]
    fn prefilter_discards_blank_and_detects_rendered_text_boxes() {
        // Flat solid terrain image -> discarded at 0 tokens!
        let flat = RgbaImage::from_pixel(128, 128, Rgba([40, 80, 40, 255]));
        let d_flat = prefilter_text_texture(&flat);
        assert!(!d_flat.likely_has_text);

        // Rendered crisp UI text -> detected with tight candidate bbox!
        let base = RgbaImage::from_pixel(160, 48, Rgba([0, 0, 0, 0]));
        let text_img = render_typography_tier1(
            &base,
            &TypographySpec {
                text: "NEW GAME".into(),
                clear_mode: ClearMode::Transparent,
                ..Default::default()
            },
        )
        .unwrap();
        let d_txt = prefilter_text_texture(&text_img);
        assert!(d_txt.likely_has_text, "reason: {}", d_txt.reason);
        assert!(!d_txt.candidate_boxes.is_empty());
    }

    #[test]
    fn ctc_decoder_and_vertical_rotation_work() {
        // Vocab: 0=blank, 1="始", 2="め", 3="る"
        let dict = vec!["始".into(), "め".into(), "る".into()];
        let vocab = 4usize;
        let timesteps = 5usize;
        // Sequence: [1, 1, 0, 2, 3] -> collapses duplicates & blanks -> "始める"
        let seq = [1usize, 1, 0, 2, 3];
        let mut logits = vec![-10.0f32; timesteps * vocab];
        for (t, &idx) in seq.iter().enumerate() {
            logits[t * vocab + idx] = 10.0;
        }
        let (decoded, conf) = ctc_greedy_decode(&logits, timesteps, vocab, &dict);
        assert_eq!(decoded, "始める");
        assert!(conf > 0.99);

        // Vertical box (24x96) should auto-rotate 90 deg CCW so width > height!
        let v_img = RgbaImage::from_pixel(24, 96, Rgba([255, 255, 255, 255]));
        let (tensor, th, tw) = prepare_rec_tensor_nchw(&v_img, true);
        assert_eq!(th, 48);
        assert!(tw > th);
        assert_eq!(tensor.len(), 3 * th * tw);

        // DBNet probability map connected-component extraction (horizontal + vertical CJK boxes)
        let mut probs = vec![0.0f32; 64 * 64];
        for y in 4..10 {
            for x in 6..30 {
                probs[y * 64 + x] = 0.9;
            }
        }
        // Short 6x16 column: vertical by its kernel, though its grown box (26x46) is not 2:1.
        for y in 16..32 {
            for x in 48..54 {
                probs[y * 64 + x] = 0.85;
            }
        }
        let found = extract_boxes_from_dbnet_map(&probs, 64, 64, 128, 128, 0.3);
        assert_eq!(found.len(), 2);
        // 24x6 kernel grows 3.6 map px per side (unclip 1.5), at 2x scale, clamped to the image
        let b = &found[0];
        assert_eq!((b.x, b.y, b.w, b.h), (4, 0, 64, 28));
        assert!(!found[0].vertical);
        assert!(found[1].vertical);
        assert_eq!((found[1].w, found[1].h), (26, 46));
    }

    #[test]
    fn graphic_scene_uses_detected_bbox_width_instead_of_full_texture_width() {
        let mut lyt = serde_json::from_value::<TextureLayout>(serde_json::json!({
            "id": 1,
            "key": "btn_start",
            "description": "Start button",
            "rep_texture_id": "t1",
            "arquivo_rep": "ui/start.png",
            "variantes": [],
            "width": 512,
            "height": 128,
            "has_alpha": true,
            "ps2_alpha": false,
            "font_used": "",
            "tile_assembly": null,
            "source_text": "開始",
            "recreation_tier": "rust_typography",
            "review_status": "pending",
            "round": 1,
            "propagated_variants": []
        }))
        .unwrap();
        lyt.width = 512;
        let boxes = vec![TextBBox {
            x: 40,
            y: 20,
            w: 96,
            h: 28,
            text: "開始".into(),
            confidence: 0.95,
            vertical: false,
        }];
        let sc = make_graphic_scene("gfx_btn_start", &lyt, &boxes, &[TargetLang::En, TargetLang::PtBr]);
        assert_eq!(sc.lines.len(), 1);
        assert_eq!(sc.lines[0].max_px, Some(96));
    }
}
