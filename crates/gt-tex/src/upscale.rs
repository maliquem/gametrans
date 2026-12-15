use crate::postproc::{bleed_alpha_rgb, propagate_clut_variant};
use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use gt_core::{
    AtlasCell, AtlasJob, ChromaMode, LayoutReviewStatus, Nb3CacheEntry, TargetLang, TextureLayout,
    TextureRecord, TextureTypeId, UpscaleEngine, UvQaMetrics,
};
use image::{Rgba, RgbaImage, imageops};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_ATST_CUTOFF: u8 = 20;
pub const ATLAS_CANVAS_SIZE: u32 = 1024;
pub const DEFAULT_WAVE_SIZE: usize = 10;

/// Adaptive zero-conflict chroma-key selection (matching `upscale-nanobanana` rules):
/// - Opaque sprites -> `ChromaMode::Opaque`
/// - Pure white/monochrome sprites with soft continuous alpha -> `ChromaMode::Luma` (pure `#000000`)
/// - Colored transparent sprites -> first of `Green | Magenta | Cyan | Blue` with 0 L1 conflicts (`< 90`)
///   across ALL cells in the batch (or the candidate with minimal conflicts).
pub fn choose_chroma_mode(images: &[&RgbaImage]) -> ChromaMode {
    let mut has_transparency = false;
    let mut all_monochrome_bright = true;
    let mut has_soft_alpha = false;
    let mut opaque_samples = 0usize;

    for img in images {
        for p in img.pixels() {
            if p[3] < 250 {
                has_transparency = true;
            }
            if p[3] >= 20 && p[3] <= 235 {
                has_soft_alpha = true;
            }
            if p[3] > DEFAULT_ATST_CUTOFF {
                opaque_samples += 1;
                let max_c = p[0].max(p[1]).max(p[2]);
                let min_c = p[0].min(p[1]).min(p[2]);
                if max_c.saturating_sub(min_c) > 20 || max_c < 175 {
                    all_monochrome_bright = false;
                }
            }
        }
    }

    if !has_transparency {
        return ChromaMode::Opaque;
    }
    if opaque_samples > 0 && all_monochrome_bright && has_soft_alpha {
        return ChromaMode::Luma;
    }

    let candidates = [
        ChromaMode::Green,
        ChromaMode::Magenta,
        ChromaMode::Cyan,
        ChromaMode::Blue,
    ];
    let mut best_mode = ChromaMode::Green;
    let mut best_conflicts = usize::MAX;

    for cand in candidates {
        let [cr, cg, cb] = cand.rgb();
        let mut conflicts = 0usize;
        for img in images {
            for p in img.pixels() {
                if p[3] > DEFAULT_ATST_CUTOFF {
                    let l1 = (p[0] as i32 - cr as i32).abs()
                        + (p[1] as i32 - cg as i32).abs()
                        + (p[2] as i32 - cb as i32).abs();
                    if l1 < 90 {
                        conflicts += 1;
                    }
                }
            }
        }
        if conflicts == 0 {
            return cand;
        }
        if conflicts < best_conflicts {
            best_conflicts = conflicts;
            best_mode = cand;
        }
    }
    best_mode
}

/// Composite an RGBA sprite onto a solid chroma background (straight alpha blend).
/// For small sprites (`<= 64px`), call `imageops::resize(..., Nearest)` BEFORE compositing
/// so edges never get fuzzy gray anti-aliasing that ruins chroma extraction!
pub fn composite_on_chroma(img: &RgbaImage, mode: ChromaMode) -> RgbaImage {
    let [cr, cg, cb] = mode.rgb();
    let mut out = RgbaImage::new(img.width(), img.height());
    for (x, y, p) in img.enumerate_pixels() {
        if mode == ChromaMode::Opaque || p[3] == 255 {
            out.put_pixel(x, y, Rgba([p[0], p[1], p[2], 255]));
        } else if p[3] <= DEFAULT_ATST_CUTOFF && mode != ChromaMode::Luma {
            out.put_pixel(x, y, Rgba([cr, cg, cb, 255]));
        } else {
            let a = (p[3] as f32) / 255.0;
            let inv = 1.0 - a;
            let r = (p[0] as f32 * a + cr as f32 * inv).round().clamp(0.0, 255.0) as u8;
            let g = (p[1] as f32 * a + cg as f32 * inv).round().clamp(0.0, 255.0) as u8;
            let b = (p[2] as f32 * a + cb as f32 * inv).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    out
}

/// Deterministic 0-token RGBA extraction with chroma despill and strict console ATST cutoff (`alpha < cutoff -> 0`).
/// Exact Rust port of `upscale-nanobanana/references/alpha_e_empacotamento.md`.
pub fn extract_rgba_clean(img: &RgbaImage, mode: ChromaMode, alpha_cutoff: u8) -> RgbaImage {
    let cutoff = alpha_cutoff as f32;
    let mut out = RgbaImage::new(img.width(), img.height());

    for (x, y, p) in img.enumerate_pixels() {
        let r = p[0] as f32;
        let g = p[1] as f32;
        let b = p[2] as f32;

        let rgba = match mode {
            ChromaMode::Opaque => Rgba([p[0], p[1], p[2], 255]),
            ChromaMode::Luma => {
                let luma = r.max(g).max(b);
                let a = if luma < 18.0 {
                    0.0
                } else {
                    ((luma - 14.0) * (255.0 / 241.0)).clamp(0.0, 255.0)
                };
                if a < cutoff {
                    Rgba([0, 0, 0, 0])
                } else {
                    Rgba([255, 255, 255, a.round() as u8])
                }
            }
            ChromaMode::Green => {
                let max_rb = r.max(b);
                let dom = g - max_rb;
                let a = ((95.0 - dom) / 70.0).clamp(0.0, 1.0) * 255.0;
                if a < cutoff {
                    Rgba([0, 0, 0, 0])
                } else {
                    let g_clean = if dom > 8.0 { max_rb } else { g };
                    Rgba([
                        r.round() as u8,
                        g_clean.round().clamp(0.0, 255.0) as u8,
                        b.round() as u8,
                        a.round() as u8,
                    ])
                }
            }
            ChromaMode::Magenta => {
                let min_rb = r.min(b);
                let dom = min_rb - g;
                let a = ((95.0 - dom) / 70.0).clamp(0.0, 1.0) * 255.0;
                if a < cutoff {
                    Rgba([0, 0, 0, 0])
                } else {
                    let (rc, bc) = if dom > 12.0 {
                        (r.min(g + 18.0), b.min(g + 18.0))
                    } else {
                        (r, b)
                    };
                    Rgba([
                        rc.round().clamp(0.0, 255.0) as u8,
                        g.round() as u8,
                        bc.round().clamp(0.0, 255.0) as u8,
                        a.round() as u8,
                    ])
                }
            }
            ChromaMode::Cyan => {
                let min_gb = g.min(b);
                let dom = min_gb - r;
                let a = ((95.0 - dom) / 70.0).clamp(0.0, 1.0) * 255.0;
                if a < cutoff {
                    Rgba([0, 0, 0, 0])
                } else {
                    let (gc, bc) = if dom > 12.0 {
                        (g.min(r + 18.0), b.min(r + 18.0))
                    } else {
                        (g, b)
                    };
                    Rgba([
                        r.round() as u8,
                        gc.round().clamp(0.0, 255.0) as u8,
                        bc.round().clamp(0.0, 255.0) as u8,
                        a.round() as u8,
                    ])
                }
            }
            ChromaMode::Blue => {
                let max_rg = r.max(g);
                let dom = b - max_rg;
                let a = ((95.0 - dom) / 70.0).clamp(0.0, 1.0) * 255.0;
                if a < cutoff {
                    Rgba([0, 0, 0, 0])
                } else {
                    let b_clean = if dom > 8.0 { max_rg } else { b };
                    Rgba([
                        r.round() as u8,
                        g.round() as u8,
                        b_clean.round().clamp(0.0, 255.0) as u8,
                        a.round() as u8,
                    ])
                }
            }
        };
        out.put_pixel(x, y, rgba);
    }
    out
}

/// Hard console Alpha Test (ATST) cutoff: zeroes any residual `1..cutoff` alpha pixels
/// (which otherwise render as solid black boxes on PS1/PS2 hardware and emulators).
pub fn enforce_atst_cutoff(img: &mut RgbaImage, cutoff: u8) {
    for p in img.pixels_mut() {
        if p[3] < cutoff {
            *p = Rgba([0, 0, 0, 0]);
        }
    }
}

/// Count residual semi-transparent ATST noise pixels (`1 <= alpha < cutoff`).
pub fn count_atst_noise(img: &RgbaImage, cutoff: u8) -> usize {
    img.pixels().filter(|p| p[3] > 0 && p[3] < cutoff).count()
}

/// Count surviving visible chroma-key residue pixels on opaque/semi-opaque regions (`alpha >= cutoff`).
pub fn count_chroma_residue(img: &RgbaImage, mode: ChromaMode, cutoff: u8) -> usize {
    if matches!(mode, ChromaMode::Opaque | ChromaMode::Luma) {
        return 0;
    }
    let [cr, cg, cb] = mode.rgb();
    img.pixels()
        .filter(|p| {
            if p[3] < cutoff {
                return false;
            }
            let l1 = (p[0] as i32 - cr as i32).abs()
                + (p[1] as i32 - cg as i32).abs()
                + (p[2] as i32 - cb as i32).abs();
            l1 < 50
        })
        .count()
}

/// Zero-token heuristic classifier assigning `T1..T8` / `Skip3d` and recommended engine
/// according to `upscale-nanobanana` decision matrix.
pub fn classify_layout_auto(
    layout: &TextureLayout,
    rep_tex: Option<&TextureRecord>,
) -> (TextureTypeId, UpscaleEngine, String) {
    let lower_name = format!(
        "{} {}",
        layout.description.to_ascii_lowercase(),
        rep_tex
            .map(|t| t.source_path.to_ascii_lowercase())
            .unwrap_or_default()
    )
    .replace('\\', "/");

    let tokens: Vec<&str> = lower_name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    let has_tok = |kw: &str| tokens.contains(&kw);
    let has_seg = |kw: &str| {
        lower_name
            .split(['/', ' ', '\t', '\n', ':'])
            .any(|seg| seg == kw)
    };

    let is_169 = layout.is_169_outpaint || rep_tex.map(|t| t.is_169_candidate).unwrap_or(false);
    let has_text = !layout.source_text.trim().is_empty()
        || rep_tex.and_then(|t| t.ocr_has_text).unwrap_or(false);
    let ocr_boxes = rep_tex.map(|t| t.ocr_boxes.len()).unwrap_or(0);
    let text_chars = layout.source_text.chars().filter(|c| !c.is_whitespace()).count();
    let text_lines = layout
        .source_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count();

    // T8: Bitmap font sheets (always TrueType by script so accents & glyph grid stay pixel-aligned)
    if ["font", "fnt", "kanji", "glyph"].iter().any(|kw| has_tok(kw))
        || lower_name.contains("font_")
        || lower_name.contains("_font")
    {
        return (
            TextureTypeId::T8BitmapFont,
            UpscaleEngine::TrueType,
            "Bitmap font sheet -> TrueType by script (0 NB3 calls)".into(),
        );
    }

    // Explicit semantic bucket precedence (`ui/` vs `backgrounds/` / `art/` / `portraits`)
    // using clean path segments & delimiter tokens so `"art/"` never hits `"start/"` and `"face"` never hits `"interface"`.
    let folder_ui = has_seg("ui") || has_seg("hud") || has_seg("menus") || has_seg("minimaps");
    let folder_art_bg =
        has_seg("backgrounds") || has_seg("art") || has_seg("portraits") || has_seg("cg");

    let token_ui_hint = [
        "ui", "menu", "menus", "hud", "overlay", "overlays", "frame", "border", "window",
        "dialog", "button", "buttons", "btn", "cursor", "gauge", "meter", "icon", "icons",
        "logo", "title", "badge", "emblem", "minimap", "minimaps", "disc_prompt", "location_title",
    ]
    .iter()
    .any(|kw| has_tok(kw) || has_seg(kw))
        || lower_name.contains("title_logo");
    let token_art_bg_hint = [
        "background", "backgrounds", "field_scene", "field_scenes", "field_extra", "field_extras",
        "field_room", "backdrop", "scenery", "world_map", "world_maps", "worldmap", "map",
        "portrait", "portraits", "mini_portraits", "face", "cutin", "ending", "ending_cg",
        "disc_change", "disc_change_cg", "illustration", "artwork", "cg", "event_cg", "event_cgs",
        "panorama", "sky",
    ]
    .iter()
    .any(|kw| has_tok(kw) || has_seg(kw));

    let (is_ui_hint, is_art_bg_hint) = if folder_ui && !folder_art_bg {
        (true, false)
    } else if folder_art_bg && !folder_ui {
        (false, true)
    } else {
        (token_ui_hint, token_art_bg_hint)
    };
    let is_portrait_hint =
        has_tok("portrait") || has_tok("portraits") || has_tok("face") || has_tok("cutin");

    // Sprites (characters, enemies, NPCs, field sprites, animation sheets) -> separate & skip upscale unless explicitly enabled!
    // Strip `@0x...` carved container offsets before checking explicit tag names so UI at `@0x100120` never collides.
    let base_desc = lower_name.split("@0x").next().unwrap_or(&lower_name);
    let is_sprite_hint = [
        "sprite", "char_", "battle_char", "enemy", "npc_", "chr_", "spr_", "tag_100110",
        "tag_100120", "tag_100121", "tag_100122", "tag_0x100110", "tag_0x100120",
        "/0x100110", "/0x100120",
    ]
    .iter()
    .any(|kw| base_desc.contains(kw));
    let looks_like_palette_sprite_sheet = !has_text
        && !is_169
        && !is_ui_hint
        && !is_art_bg_hint
        && !has_tok("stage")
        && !has_tok("stages")
        && layout.tile_assembly.is_none()
        && layout.has_alpha
        && rep_tex.map(|t| t.bpp <= 8).unwrap_or(false)
        && layout.width <= 256
        && layout.height <= 256
        && layout.variantes.len() >= 4;
    if !has_text && !is_169 && (is_sprite_hint || looks_like_palette_sprite_sheet) {
        return (
            TextureTypeId::Sprite,
            UpscaleEngine::SkipSprite,
            "Character/enemy/object sprite -> skip upscale and place in separate sprites/ folder"
                .into(),
        );
    }

    // 3D repetitive textures & VRAM stage atlases -> Skip NB3, route to Local/Colab upscaler!
    // Explicit 3D hints always win; generic terrain/equipment hints only fire outside UI/2D art buckets.
    let name_no_bg = lower_name.replace("background", "");
    let is_explicit_3d_hint = [
        "3d_", "_3d", "stages_3d", "battle_stage", "battle_stages", "stage_atlas",
        "field_tile_atlas", "field_tile_atlases", "uv_atlas", "terrain_atlas", "skybox", "tile3d",
    ]
    .iter()
    .any(|kw| name_no_bg.contains(kw));
    let is_generic_3d_hint = [
        "wall", "floor", "ground", "terrain", "grass", "rock", "stone", "bark", "dirt", "sand",
        "water", "monster", "weapon", "sword", "armor", "particle", "env_",
    ]
    .iter()
    .any(|kw| name_no_bg.contains(kw));
    if !has_text && !is_169 && (is_explicit_3d_hint || (!is_ui_hint && !is_art_bg_hint && is_generic_3d_hint)) {
        return (
            TextureTypeId::Skip3d,
            UpscaleEngine::Skip3d,
            "Repetitive 3D/environment texture -> skip NB3 (route to local/Colab upscaler)".into(),
        );
    }

    if (has_tok("credit") || has_tok("credits") || has_tok("staff_roll"))
        && !is_sprite_hint
        && !is_art_bg_hint
    {
        return (
            TextureTypeId::T7ProseCalligraphy,
            UpscaleEngine::TrueType,
            "Long prose/calligraphy/credits -> 100% TrueType (0 NB3 calls; prevents char drift)"
                .into(),
        );
    }

    // 16:9 outpainting only for 2D scenes/CGs (never invent 16:9 wings around UI panels or portraits)
    if is_169 && !has_text && !is_ui_hint && !is_portrait_hint {
        return (
            TextureTypeId::T1Wide169,
            UpscaleEngine::Nb3,
            "4:3 opaque scene/CG -> NB3 16:9 outpainting + 4x upscale preserving exact 4:3 center"
                .into(),
        );
    }

    if has_text {
        if text_chars >= 60 || text_lines >= 5 {
            return (
                TextureTypeId::T7ProseCalligraphy,
                UpscaleEngine::TrueType,
                "Long prose/calligraphy/credits -> 100% TrueType (0 NB3 calls; prevents char drift)"
                    .into(),
            );
        }
        if ocr_boxes >= 6 || lower_name.contains("hud") || lower_name.contains("legend") {
            return (
                TextureTypeId::T5DenseHud,
                UpscaleEngine::TrueType,
                "Dense technical HUD -> TrueType + vector icons (protects UV alignment)".into(),
            );
        }
        if lower_name.contains("logo") || lower_name.contains("title") {
            return (
                TextureTypeId::T6LogoWord,
                UpscaleEngine::Nb3,
                "Stylized logo/title -> NB3 pure (or styled TrueType if translating)".into(),
            );
        }
        return (
            TextureTypeId::T4UiButtonsText,
            UpscaleEngine::Nb3Translated,
            "UI buttons/plates with short labels -> Hybrid Editorial NB3 (closed translation map)"
                .into(),
        );
    }

    // Non-text 2D / UI / Icons / Art
    if is_art_bg_hint && !is_ui_hint {
        return (
            TextureTypeId::T1Art,
            UpscaleEngine::Nb3,
            "2D background/art/portrait/CG -> NB3 pure 4x remaster".into(),
        );
    }
    if is_ui_hint && !is_art_bg_hint {
        if layout.has_alpha && layout.width.max(layout.height) <= 48 {
            return (
                TextureTypeId::T3SmallIcon,
                UpscaleEngine::Nb3,
                "Small pixel-art icon/cursor -> NB3 packed grid (Nearest pre-upscale + chroma)"
                    .into(),
            );
        }
        let reason = if layout.has_alpha {
            "UI frame/ornament with transparency -> NB3 + adaptive chroma-key + ATST"
        } else {
            "Opaque UI panel/plate -> NB3 4x remaster"
        };
        return (TextureTypeId::T2UiFrame, UpscaleEngine::Nb3, reason.into());
    }

    if layout.has_alpha {
        if layout.width.max(layout.height) <= 48 {
            return (
                TextureTypeId::T3SmallIcon,
                UpscaleEngine::Nb3,
                "Small pixel-art icon/cursor -> NB3 packed grid (Nearest pre-upscale + chroma)"
                    .into(),
            );
        }
        return (
            TextureTypeId::T2UiFrame,
            UpscaleEngine::Nb3,
            "UI frame/ornament with transparency -> NB3 + adaptive chroma-key + ATST".into(),
        );
    }

    (
        TextureTypeId::T1Art,
        UpscaleEngine::Nb3,
        "2D artwork/portrait/map -> NB3 pure 4x remaster".into(),
    )
}

/// Grid packing tier on the fixed `1024x1024` NB3 canvas (exact table from `upscale-nanobanana`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PackTier {
    Grid4x4,    // <= 32px -> 16 per call (-93.7%)
    Grid3x3,    // 33..=64px -> 9 per call (-88.9%)
    Grid2x2,    // 65..=128px -> 4 per call (-75.0%)
    TwoUpSide,  // 2x1 vertical 1:2 portraits (e.g. 256x512 -> 2 per call, -50%)
    TwoUpStack, // 1x2 horizontal 2:1 banners (e.g. 512x256 -> 2 per call, -50%)
    Single1x1,  // 1 per call (dense 256x256 UI/text, 512x512 art, tiled screens)
    Wide169,    // 1 per call (4:3 -> 16:9 widescreen outpaint)
}

impl PackTier {
    fn select(layout: &TextureLayout, tex_type: TextureTypeId) -> Self {
        if tex_type == TextureTypeId::T1Wide169 {
            return Self::Wide169;
        }
        // Dense text plates, logos, or assembled multi-tile screens always stay 1-per-call for UV precision.
        if layout.tile_assembly.is_some()
            || matches!(
                tex_type,
                TextureTypeId::T4UiButtonsText | TextureTypeId::T6LogoWord
            )
        {
            return Self::Single1x1;
        }
        let w = layout.width;
        let h = layout.height;
        let max_d = w.max(h);
        if max_d <= 32 {
            Self::Grid4x4
        } else if max_d <= 64 {
            Self::Grid3x3
        } else if max_d <= 128 {
            Self::Grid2x2
        } else if w <= 256 && h <= 512 && h * 2 >= w * 3 {
            Self::TwoUpSide
        } else if w <= 512 && h <= 256 && w * 2 >= h * 3 {
            Self::TwoUpStack
        } else {
            Self::Single1x1
        }
    }

    fn grid_dims(self) -> (u32, u32) {
        match self {
            Self::Grid4x4 => (4, 4),
            Self::Grid3x3 => (3, 3),
            Self::Grid2x2 => (2, 2),
            Self::TwoUpSide => (2, 1),
            Self::TwoUpStack => (1, 2),
            Self::Single1x1 | Self::Wide169 => (1, 1),
        }
    }

    fn capacity(self) -> usize {
        let (c, r) = self.grid_dims();
        (c * r) as usize
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpscalePlanOptions {
    pub target_lang: TargetLang,
    pub scale: u32,
    pub wave_size: usize,
    pub pilot_only: bool,
    pub only_rejected: bool,
    pub include_3d: bool,
    #[serde(default)]
    pub include_sprites: bool,
    pub type_overrides: BTreeMap<String, TextureTypeId>,
    pub engine_overrides: BTreeMap<String, UpscaleEngine>,
}

impl Default for UpscalePlanOptions {
    fn default() -> Self {
        Self {
            target_lang: TargetLang::En,
            scale: 4,
            wave_size: DEFAULT_WAVE_SIZE,
            pilot_only: false,
            only_rejected: false,
            include_3d: false,
            include_sprites: false,
            type_overrides: BTreeMap::new(),
            engine_overrides: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanClassificationItem {
    pub layout_key: String,
    pub rep_texture_id: String,
    pub width: u32,
    pub height: u32,
    pub variants_collapsed: usize,
    pub texture_type: TextureTypeId,
    pub type_code: String,
    pub engine: UpscaleEngine,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WaveScriptInfo {
    pub wave_index: u32,
    pub job_count: usize,
    pub atlas_ids: Vec<String>,
    pub workflow_script_path: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpscalePlanReport {
    pub game_slug: String,
    pub target_lang: TargetLang,
    pub pilot_only: bool,
    pub total_textures: usize,
    pub unique_layouts: usize,
    pub nb3_layouts: usize,
    pub truetype_layouts: usize,
    #[serde(default)]
    pub sprites_layouts: usize,
    pub skipped_3d_layouts: usize,
    pub exact_hash_dedup_saved: usize,
    pub clut_variants_saved: usize,
    pub nb3_atlas_jobs_total: usize,
    pub nb3_cached_hits: usize,
    pub nb3_calls_needed: usize,
    pub calls_saved_vs_naive_pct: f32,
    pub plan_json_path: String,
    pub catalog_tsv_path: String,
    pub atlas_map_path: String,
    pub cache_index_path: String,
    pub waves: Vec<WaveScriptInfo>,
    pub classifications: Vec<PlanClassificationItem>,
    pub atlas_jobs: Vec<AtlasJob>,
}

/// Build an economical Nano Banana 3 upscale plan:
/// 1. Exact RGBA + CLUT deduplication
/// 2. T1..T8 / Skip3D classification (with pilot_only & override support)
/// 3. Zero-conflict adaptive chroma-key + 1024x1024 grid packing (`4x4`, `3x3`, `2x2`, `2-up`, `1x1`, `16:9`)
/// 4. Immutable BLAKE3 cache lookup (0 calls for already-generated/cached atlases)
/// 5. Wave splitting (8..12 calls/wave) + ready-to-run `run_workflow` Python scripts (1 wakeup/wave).
#[allow(clippy::too_many_arguments)]
pub fn build_upscale_plan(
    game_name: &str,
    game_slug: &str,
    style_anchors: &[String],
    textures: &[TextureRecord],
    layouts: &mut [TextureLayout],
    existing_cache: &BTreeMap<String, Nb3CacheEntry>,
    upscale_dir: &Path,
    opts: &UpscalePlanOptions,
) -> Result<UpscalePlanReport> {
    let inputs_dir = upscale_dir.join("atlas_inputs");
    let raw_out_dir = upscale_dir.join("raw_nb3");
    let waves_dir = upscale_dir.join("waves");
    fs::create_dir_all(&inputs_dir)?;
    fs::create_dir_all(&raw_out_dir)?;
    fs::create_dir_all(&waves_dir)?;

    let tex_by_id: BTreeMap<&str, &TextureRecord> =
        textures.iter().map(|t| (t.id.as_str(), t)).collect();

    let scale = opts.scale.clamp(2, 4);
    let wave_size = opts.wave_size.clamp(1, 12);

    // 1. Classify every layout and compute exact-hash + CLUT savings
    let mut classifications = Vec::with_capacity(layouts.len());
    let mut catalog_lines = vec![
        "key\trel_path\tcategory\torig_w\torig_h\tbase_hash\tpalette_variants\tis_widescreen\tanchor_x\twide_w\ttype_id\tengine"
            .to_string(),
    ];

    let mut seen_exact_hashes = std::collections::BTreeSet::new();
    let mut exact_dedup_saved = 0usize;
    let mut clut_variants_saved = 0usize;
    let mut truetype_layouts = 0usize;
    let mut sprites_layouts = 0usize;
    let mut skipped_3d_layouts = 0usize;

    let mut candidate_indices: Vec<usize> = Vec::new();
    let mut seen_pilot_types = std::collections::BTreeSet::new();

    for (idx, lyt) in layouts.iter_mut().enumerate() {
        let rep_tex = tex_by_id.get(lyt.rep_texture_id.as_str()).copied();
        let (auto_type, auto_engine, auto_reason) = classify_layout_auto(lyt, rep_tex);

        let has_type_ov = opts.type_overrides.contains_key(&lyt.key);
        let tex_type = opts
            .type_overrides
            .get(&lyt.key)
            .copied()
            .unwrap_or_else(|| {
                if lyt.classification_locked {
                    lyt.texture_type
                } else {
                    auto_type
                }
            });
        let has_engine_ov = opts.engine_overrides.contains_key(&lyt.key)
            || opts.engine_overrides.contains_key(tex_type.as_code());
        let engine = opts
            .engine_overrides
            .get(&lyt.key)
            .or_else(|| opts.engine_overrides.get(tex_type.as_code()))
            .copied()
            .unwrap_or_else(|| {
                if opts.include_3d && tex_type == TextureTypeId::Skip3d {
                    UpscaleEngine::Nb3
                } else if opts.include_sprites && tex_type == TextureTypeId::Sprite {
                    UpscaleEngine::Nb3
                } else if lyt.classification_locked && !has_type_ov {
                    lyt.upscale_engine
                } else if tex_type == auto_type {
                    auto_engine
                } else {
                    tex_type.default_engine()
                }
            });
        if has_type_ov || has_engine_ov {
            lyt.classification_locked = true;
        }

        let is_wide = tex_type == TextureTypeId::T1Wide169;
        let wide_w = if is_wide {
            let w = ((lyt.height as f32) * (16.0 / 9.0)).round() as u32;
            (w + (w % 2)).max(lyt.width + 2)
        } else {
            0
        };
        let anchor_x = if is_wide {
            wide_w.saturating_sub(lyt.width) / 2
        } else {
            0
        };

        lyt.texture_type = tex_type;
        lyt.upscale_engine = engine;
        lyt.is_169_outpaint = is_wide;
        lyt.wide_w = wide_w;
        lyt.anchor_x = anchor_x;

        let variants = lyt.variantes.len().max(1);
        clut_variants_saved += variants.saturating_sub(1);

        let base_hash = rep_tex.map(|t| t.blake3.as_str()).unwrap_or(&lyt.key);
        let rel_path = rep_tex
            .map(|t| t.source_path.as_str())
            .unwrap_or(&lyt.arquivo_rep);
        catalog_lines.push(format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            lyt.key,
            rel_path.replace('\t', " "),
            tex_type.as_code(),
            lyt.width,
            lyt.height,
            base_hash,
            variants,
            is_wide,
            anchor_x,
            wide_w,
            tex_type.as_code(),
            engine.as_str()
        ));

        classifications.push(PlanClassificationItem {
            layout_key: lyt.key.clone(),
            rep_texture_id: lyt.rep_texture_id.clone(),
            width: lyt.width,
            height: lyt.height,
            variants_collapsed: variants,
            texture_type: tex_type,
            type_code: tex_type.as_code().into(),
            engine,
            reason: auto_reason,
        });

        match engine {
            UpscaleEngine::TrueType => {
                truetype_layouts += 1;
                continue;
            }
            UpscaleEngine::SkipSprite => {
                sprites_layouts += 1;
                continue;
            }
            UpscaleEngine::Skip3d => {
                skipped_3d_layouts += 1;
                continue;
            }
            UpscaleEngine::Nb3 | UpscaleEngine::Nb3Translated => {}
        }

        if opts.only_rejected
            && lyt.review_status_for(opts.target_lang) != LayoutReviewStatus::Rejected
        {
            continue;
        }
        // Skip already-approved layouts unless explicitly requested via pilot_only
        if !opts.pilot_only
            && lyt.review_status_for(opts.target_lang) == LayoutReviewStatus::Approved
        {
            continue;
        }

        // Exact RGBA dedup across layouts (guards against duplicates with different names)
        if !seen_exact_hashes.insert(base_hash.to_string()) {
            exact_dedup_saved += 1;
            continue;
        }

        if opts.pilot_only {
            if !seen_pilot_types.insert(tex_type) {
                continue;
            }
        }

        candidate_indices.push(idx);
    }

    // 2. Load candidate representative images and group by (PackTier, compatible ChromaMode, Engine)
    let mut loaded_imgs: BTreeMap<usize, RgbaImage> = BTreeMap::new();
    let mut buckets: BTreeMap<(PackTier, ChromaMode, bool), Vec<usize>> = BTreeMap::new();

    for &idx in &candidate_indices {
        let lyt = &layouts[idx];
        let orig_path = layout_source_path(lyt);
        let img = image::open(orig_path)
            .with_context(|| format!("opening layout representative {orig_path}"))?
            .to_rgba8();
        let chroma = choose_chroma_mode(&[&img]);
        let tier = PackTier::select(lyt, lyt.texture_type);
        let is_translated = lyt.upscale_engine == UpscaleEngine::Nb3Translated;
        loaded_imgs.insert(idx, img);
        buckets
            .entry((tier, chroma, is_translated))
            .or_default()
            .push(idx);
    }

    // 3. Pack each bucket into 1024x1024 (or 16:9) AtlasJobs + compute BLAKE3 cache key
    let mut atlas_jobs: Vec<AtlasJob> = Vec::new();
    let mut atlas_counter = 0u32;

    for ((tier, _initial_chroma, _is_translated), indices) in buckets {
        let cap = tier.capacity();
        for chunk in indices.chunks(cap) {
            atlas_counter += 1;
            let chunk_imgs: Vec<&RgbaImage> = chunk.iter().map(|i| &loaded_imgs[i]).collect();
            // Re-verify zero-conflict chroma across ALL cells packed together in this atlas!
            let chroma = choose_chroma_mode(&chunk_imgs);
            let chroma_rgb = chroma.rgb();
            let (cols, rows) = tier.grid_dims();

            let first_lyt = &layouts[chunk[0]];
            let atlas_id = format!(
                "atlas_{:03}_{}_{}x{}",
                atlas_counter,
                first_lyt.texture_type.as_code().to_ascii_lowercase().replace('-', "_"),
                cols,
                rows
            );

            let (canvas, canvas_w, canvas_h, gutter_px, cells) = if tier == PackTier::Wide169 {
                pack_widescreen_169(first_lyt, &loaded_imgs[&chunk[0]], scale)
            } else {
                pack_grid_1024(chunk, layouts, &loaded_imgs, tier, chroma, scale)
            };

            let input_png = inputs_dir.join(format!("{atlas_id}.png"));
            canvas
                .save(&input_png)
                .with_context(|| format!("saving atlas input {}", input_png.display()))?;
            let input_bytes = fs::read(&input_png)?;

            let prompt = build_upscale_prompt(
                game_name,
                first_lyt.texture_type,
                cols,
                rows,
                chroma,
                opts.target_lang,
                style_anchors,
                chunk,
                layouts,
                &input_png,
            );

            let mut hasher = blake3::Hasher::new();
            hasher.update(&input_bytes);
            hasher.update(b"\nPROMPT:\n");
            hasher.update(prompt.as_bytes());
            hasher.update(format!("\nMODE:{}:SCALE:{}:LANG:{}", chroma.as_str(), scale, opts.target_lang.as_str()).as_bytes());
            let cache_key = hasher.finalize().to_hex().to_string();

            let cached_entry = existing_cache.get(&cache_key).filter(|e| Path::new(&e.raw_output_path).exists());
            let (cached_hit, status, expected_raw_output) = if let Some(entry) = cached_entry {
                (true, "cached".to_string(), entry.raw_output_path.clone())
            } else {
                (
                    false,
                    "pending".to_string(),
                    raw_out_dir
                        .join(format!("{atlas_id}_raw.png"))
                        .to_string_lossy()
                        .into_owned(),
                )
            };

            atlas_jobs.push(AtlasJob {
                atlas_id,
                wave_index: 0, // assigned below for uncached jobs
                target_lang: opts.target_lang,
                texture_type: first_lyt.texture_type,
                engine: first_lyt.upscale_engine,
                scale,
                grid_cols: cols,
                grid_rows: rows,
                canvas_w,
                canvas_h,
                chroma_mode: chroma,
                chroma_rgb,
                gutter_px,
                input_png: input_png.to_string_lossy().into_owned(),
                expected_raw_output,
                prompt,
                cache_key,
                cached_hit,
                status,
                cells,
                updated_at: Utc::now(),
            });
        }
    }

    // 4. Split uncached NB3 jobs into quota-safe waves (8..12 calls/wave) & generate `run_workflow` scripts
    let uncached_indices: Vec<usize> = atlas_jobs
        .iter()
        .enumerate()
        .filter(|(_, j)| !j.cached_hit)
        .map(|(i, _)| i)
        .collect();

    let mut waves = Vec::new();
    for (w_idx, chunk) in uncached_indices.chunks(wave_size).enumerate() {
        let wave_num = (w_idx + 1) as u32;
        let mut atlas_ids = Vec::with_capacity(chunk.len());
        for &ji in chunk {
            atlas_jobs[ji].wave_index = wave_num;
            atlas_ids.push(atlas_jobs[ji].atlas_id.clone());
        }
        let wave_jobs: Vec<&AtlasJob> = chunk.iter().map(|&ji| &atlas_jobs[ji]).collect();
        let script_path = waves_dir.join(format!("wave_{wave_num:02}.py"));
        let script_src = render_run_workflow_wave_script(game_slug, wave_num, &wave_jobs);
        fs::write(&script_path, script_src)?;
        waves.push(WaveScriptInfo {
            wave_index: wave_num,
            job_count: chunk.len(),
            atlas_ids,
            workflow_script_path: script_path.to_string_lossy().into_owned(),
        });
    }

    // 5. Write standard contracts (`catalog.tsv`, `atlas_map.json`, `cache_index.json`, `plan.json`)
    let catalog_tsv_path = upscale_dir.join("catalog.tsv");
    fs::write(&catalog_tsv_path, catalog_lines.join("\n") + "\n")?;

    let atlas_map_path = upscale_dir.join("atlas_map.json");
    fs::write(&atlas_map_path, serde_json::to_string_pretty(&atlas_jobs)?)?;

    let cache_index_path = upscale_dir.join("cache_index.json");
    fs::write(
        &cache_index_path,
        serde_json::to_string_pretty(existing_cache)?,
    )?;

    let nb3_cached_hits = atlas_jobs.iter().filter(|j| j.cached_hit).count();
    let nb3_calls_needed = atlas_jobs.len().saturating_sub(nb3_cached_hits);
    let naive_calls = textures.len().max(1);
    let calls_saved_pct = if textures.is_empty() {
        0.0
    } else {
        ((1.0 - (nb3_calls_needed as f32 / naive_calls as f32)) * 100.0).clamp(0.0, 100.0)
    };

    let plan_json_path = upscale_dir.join("plan.json");
    let report = UpscalePlanReport {
        game_slug: game_slug.to_string(),
        target_lang: opts.target_lang,
        pilot_only: opts.pilot_only,
        total_textures: textures.len(),
        unique_layouts: layouts.len(),
        nb3_layouts: candidate_indices.len(),
        truetype_layouts,
        sprites_layouts,
        skipped_3d_layouts,
        exact_hash_dedup_saved: exact_dedup_saved,
        clut_variants_saved,
        nb3_atlas_jobs_total: atlas_jobs.len(),
        nb3_cached_hits,
        nb3_calls_needed,
        calls_saved_vs_naive_pct: (calls_saved_pct * 10.0).round() / 10.0,
        plan_json_path: plan_json_path.to_string_lossy().into_owned(),
        catalog_tsv_path: catalog_tsv_path.to_string_lossy().into_owned(),
        atlas_map_path: atlas_map_path.to_string_lossy().into_owned(),
        cache_index_path: cache_index_path.to_string_lossy().into_owned(),
        waves,
        classifications,
        atlas_jobs,
    };
    fs::write(&plan_json_path, serde_json::to_string_pretty(&report)?)?;

    Ok(report)
}

fn pack_grid_1024(
    chunk: &[usize],
    layouts: &[TextureLayout],
    loaded_imgs: &BTreeMap<usize, RgbaImage>,
    tier: PackTier,
    chroma: ChromaMode,
    scale: u32,
) -> (RgbaImage, u32, u32, u32, Vec<AtlasCell>) {
    let [cr, cg, cb] = chroma.rgb();
    let mut canvas = RgbaImage::from_pixel(ATLAS_CANVAS_SIZE, ATLAS_CANVAS_SIZE, Rgba([cr, cg, cb, 255]));
    let (cols, rows) = tier.grid_dims();
    let cell_outer_w = ATLAS_CANVAS_SIZE / cols;
    let cell_outer_h = ATLAS_CANVAS_SIZE / rows;
    let gutter: u32 = if cols == 1 && rows == 1 {
        0
    } else if chroma == ChromaMode::Opaque && tier == PackTier::Grid2x2 {
        0
    } else {
        16
    };

    let mut cells = Vec::with_capacity(chunk.len());
    for (slot, &idx) in chunk.iter().enumerate() {
        let lyt = &layouts[idx];
        let src = &loaded_imgs[&idx];
        let col = (slot as u32) % cols;
        let row = (slot as u32) / cols;

        let slot_x = col * cell_outer_w;
        let slot_y = row * cell_outer_h;
        let max_inner_w = cell_outer_w.saturating_sub(gutter * 2).max(16);
        let max_inner_h = cell_outer_h.saturating_sub(gutter * 2).max(16);

        // Preserve exact aspect ratio inside the cell; use NEAREST for tiny sprites (<= 64px)!
        let (draw_w, draw_h, filter) = if lyt.width.max(lyt.height) <= 64 {
            // Pick largest integer multiple fitting inside max_inner_w x max_inner_h (at least 1)
            let mul_w = (max_inner_w / lyt.width.max(1)).max(1);
            let mul_h = (max_inner_h / lyt.height.max(1)).max(1);
            let mul = mul_w.min(mul_h).max(1);
            let dw = (lyt.width * mul).min(max_inner_w);
            let dh = (lyt.height * mul).min(max_inner_h);
            (dw, dh, imageops::FilterType::Nearest)
        } else {
            let sx = max_inner_w as f32 / lyt.width.max(1) as f32;
            let sy = max_inner_h as f32 / lyt.height.max(1) as f32;
            let s = sx.min(sy);
            let dw = ((lyt.width as f32) * s).round().clamp(1.0, max_inner_w as f32) as u32;
            let dh = ((lyt.height as f32) * s).round().clamp(1.0, max_inner_h as f32) as u32;
            (dw, dh, imageops::FilterType::Lanczos3)
        };

        let resized = imageops::resize(src, draw_w, draw_h, filter);
        let comp = composite_on_chroma(&resized, chroma);

        let cx = slot_x + (cell_outer_w.saturating_sub(draw_w)) / 2;
        let cy = slot_y + (cell_outer_h.saturating_sub(draw_h)) / 2;
        imageops::replace(&mut canvas, &comp, cx as i64, cy as i64);

        cells.push(AtlasCell {
            layout_key: lyt.key.clone(),
            rep_texture_id: lyt.rep_texture_id.clone(),
            cell_x: cx,
            cell_y: cy,
            cell_w: draw_w,
            cell_h: draw_h,
            orig_w: lyt.width,
            orig_h: lyt.height,
            target_w: lyt.width * scale,
            target_h: lyt.height * scale,
            is_widescreen: false,
            anchor_x: 0,
            wide_w: 0,
        });
    }

    (canvas, ATLAS_CANVAS_SIZE, ATLAS_CANVAS_SIZE, gutter, cells)
}

/// Build a 16:9 widescreen outpainting input canvas preserving the exact 4:3 center at `anchor_x`
/// and softly mirrored edge bands for seamless Nano Banana 3 side-margin extension.
///
/// Gameplay-space invariant for pre-rendered scenarios (`T1-Wide`):
/// Side-margin outpainting is strictly visual framing and MUST respect the character's original
/// walkable space — exits, entrances, paths, doorways, and dead-ends must never become wider,
/// larger, or look farther away than in the original `4:3` composition (extend only closed walls,
/// cliffside/rocks, foliage, pillars, or ambient scenery into the extra wings).
fn pack_widescreen_169(
    lyt: &TextureLayout,
    src: &RgbaImage,
    scale: u32,
) -> (RgbaImage, u32, u32, u32, Vec<AtlasCell>) {
    let wide_w_1x = if lyt.wide_w > lyt.width {
        lyt.wide_w
    } else {
        let w = ((lyt.height as f32) * (16.0 / 9.0)).round() as u32;
        (w + (w % 2)).max(lyt.width + 2)
    };
    let anchor_x_1x = wide_w_1x.saturating_sub(lyt.width) / 2;

    // Build an input canvas scaled up to ~1368px wide so NB3 receives crisp reference detail.
    let in_scale = (1368.0 / wide_w_1x.max(1) as f32).clamp(1.0, 4.0);
    let cw = ((wide_w_1x as f32) * in_scale).round() as u32;
    let ch = ((lyt.height as f32) * in_scale).round() as u32;
    let center_w = ((lyt.width as f32) * in_scale).round() as u32;
    let ax = cw.saturating_sub(center_w) / 2;

    let center_up = imageops::resize(src, center_w, ch, imageops::FilterType::Lanczos3);
    let mut canvas = RgbaImage::from_pixel(cw, ch, Rgba([128, 128, 128, 255]));

    // Softly mirror left/right borders into the extension zones so NB3 continues palette & horizon naturally.
    for y in 0..ch {
        for x in 0..ax {
            let mirror_x = (ax - 1 - x).min(center_w.saturating_sub(1));
            let p = center_up.get_pixel(mirror_x, y);
            // Gently desaturate/tint toward neutral gray so NB3 knows it is an extension zone
            let r = ((p[0] as u16 + 128) / 2) as u8;
            let g = ((p[1] as u16 + 128) / 2) as u8;
            let b = ((p[2] as u16 + 128) / 2) as u8;
            canvas.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
        for x in (ax + center_w)..cw {
            let dist = x - (ax + center_w);
            let mirror_x = center_w.saturating_sub(1).saturating_sub(dist);
            let p = center_up.get_pixel(mirror_x, y);
            let r = ((p[0] as u16 + 128) / 2) as u8;
            let g = ((p[1] as u16 + 128) / 2) as u8;
            let b = ((p[2] as u16 + 128) / 2) as u8;
            canvas.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    imageops::replace(&mut canvas, &center_up, ax as i64, 0);

    let cell = AtlasCell {
        layout_key: lyt.key.clone(),
        rep_texture_id: lyt.rep_texture_id.clone(),
        cell_x: ax,
        cell_y: 0,
        cell_w: center_w,
        cell_h: ch,
        orig_w: lyt.width,
        orig_h: lyt.height,
        target_w: wide_w_1x * scale,
        target_h: lyt.height * scale,
        is_widescreen: true,
        anchor_x: anchor_x_1x,
        wide_w: wide_w_1x,
    };

    (canvas, cw, ch, 0, vec![cell])
}

/// Build the exact Nano Banana 3 technical prompt following `upscale-nanobanana/references/prompts_e_tipos.md`.
#[allow(clippy::too_many_arguments)]
pub fn build_upscale_prompt(
    game_name: &str,
    tex_type: TextureTypeId,
    cols: u32,
    rows: u32,
    chroma: ChromaMode,
    target_lang: TargetLang,
    style_anchors: &[String],
    chunk: &[usize],
    layouts: &[TextureLayout],
    input_path: &Path,
) -> String {
    let anchors = if style_anchors.is_empty() {
        "faithful to original game art direction".to_string()
    } else {
        style_anchors.join(", ")
    };

    let mut feedbacks = Vec::new();
    for &idx in chunk {
        if let Some(fb) = layouts[idx].previous_feedback_for(target_lang)
            && !fb.trim().is_empty()
        {
            feedbacks.push(format!("- Cell {}: {}", layouts[idx].key, fb.trim()));
        }
    }
    let feedback_block = if feedbacks.is_empty() {
        String::new()
    } else {
        format!(
            "\nMANDATORY ADJUSTMENTS FROM PREVIOUS REVIEW ROUND:\n{}",
            feedbacks.join("\n")
        )
    };

    let in_str = input_path.to_string_lossy();
    let chroma_name = chroma.prompt_label();

    // D. Packed Grid (2-up, 2x2, 3x3, 4x4)
    if cols * rows > 1 {
        return format!(
            "Edit/upscale the reference multi-sprite grid atlas for '{game_name}' at: {in_str}\n\
Task: Faithfully remaster and 4x HD upscale EVERY independent sprite inside this {cols}x{rows} grid (square 1:1).\n\
Strict grid-packing rules:\n\
- CRITICAL: This image is a fixed {cols}x{rows} sprite grid separated by solid {chroma_name} gutters. Each cell contains an independent UV-mapped game texture that will be sliced back by exact pixel coordinates.\n\
- Preserve 100% of the EXACT position, silhouette, scale, and margins of EVERY sprite inside its own cell. NEVER bleed across cell boundaries, NEVER merge neighboring sprites, NEVER move a sprite toward the center.\n\
- Keep ALL gutters and transparent areas SOLID, PURE, FLAT {chroma_name} with zero glow, zero drop shadows, and zero color spill.\n\
- Maintain STRICT color, brightness, and font-style consistency ({anchors}): preserve each sprite's EXACT original RGB hue and luminance (never wash dark charcoal/silver into bright white or drift into gold/blue), and use IDENTICAL font family, stroke weight, outline, and bevel across every item in the same series (if Row/Cell 1 is a STYLE ANCHOR, match its typography and finish verbatim across all remaining cells).{feedback_block}"
        );
    }

    let lyt = &layouts[chunk[0]];
    match tex_type {
        // B. T1-Wide — 16:9 Outpainting preserving exact 4:3 center and playable walkable space
        TextureTypeId::T1Wide169 => format!(
            "Edit/outpaint and upscale the reference game scene for '{game_name}' at: {in_str}\n\
Task: Faithfully 4x HD remaster the central 4:3 artwork AND seamlessly outpaint ONLY the left and right side margins to produce a complete 16:9 widescreen background.\n\
Strict rules:\n\
- CRITICAL: Keep everything inside the original central 4:3 region 100% pixel-aligned in the exact same position, scale, and framing — do NOT shift, zoom, crop, or alter characters, horizon line, or focal elements in the center.\n\
- GAMEPLAY & WALKABLE SPACE (PRE-RENDERED SCENARIOS): Strictly respect the exact walkable area where the character can move in the original scene. Do NOT make exits, entrances, doorways, paths, or dead-ends wider, larger, or look more distant than the original — outpainted left/right wings must NEVER extend walkable floor/paths or invent fake exits, doors, or corridors (continue ONLY closed non-walkable walls, cliffs, foliage, pillars, or solid boundary scenery).\n\
- Extend the left and right margins naturally continuing the exact environment, architecture, lighting, brushwork, color grading ({anchors}), and grain of the original art.\n\
- Zero visible seams at the left/right boundaries, zero black bars, zero invented text or UI.{feedback_block}"
        ),
        // E. T4 — UI Buttons / Menus with pre-closed editorial translation map
        TextureTypeId::T4UiButtonsText => {
            let dst_text = match target_lang {
                TargetLang::En => lyt.translated_en.as_deref(),
                TargetLang::PtBr => lyt.translated_pt_br.as_deref(),
            }
            .unwrap_or(&lyt.source_text);
            let mut mapping_lines = Vec::new();
            let src_parts: Vec<&str> = lyt.source_text.lines().filter(|s| !s.trim().is_empty()).collect();
            let dst_parts: Vec<&str> = dst_text.lines().filter(|s| !s.trim().is_empty()).collect();
            if !src_parts.is_empty() && src_parts.len() == dst_parts.len() {
                for (s, d) in src_parts.iter().zip(dst_parts.iter()) {
                    mapping_lines.push(format!("- Replace \"{}\" with \"{}\"", s.trim(), d.trim()));
                }
            } else {
                mapping_lines.push(format!(
                    "- Replace \"{}\" with \"{}\"",
                    lyt.source_text.replace('\n', " / ").trim(),
                    dst_text.replace('\n', " / ").trim()
                ));
            }
            let bg_rule = if chroma == ChromaMode::Opaque {
                "Full-bleed framing preserving the exact original opaque background texture."
            } else {
                "Keep the background SOLID, PURE, FLAT {chroma_name} everywhere it is transparent in the reference, with clean sharp edges and zero color spill."
            }
            .replace("{chroma_name}", chroma_name);

            format!(
                "Edit/upscale the reference game UI button atlas for '{game_name}' at: {in_str}\n\
Task: Faithfully 4x HD remaster this game UI atlas (square 1:1) into {lang_name} AND replace ONLY the listed source labels with the exact target-language text inside the EXACT same button shapes and UV bounding boxes:\n\
{mappings}\n\
- Keep all existing digits and symbols ultra-crisp, solid, high-contrast, and in their exact pixel positions.\n\
Strict game-texture rules:\n\
- Preserve 100% of the exact button boxes, metallic bevels, ornamental dividers, and UV coordinates — nothing may shift or touch box edges (keep safe inner padding).\n\
- Match the original typography weight, engraved/embossed shading, and EXACT original RGB hue/luminance ({anchors}) across every button in the series (never shift silver to gold or brighten dark metallic bars; text integrates organically with no hollow/washed-out letters).\n\
- {bg_rule}{feedback_block}",
                lang_name = target_lang.display_name(),
                mappings = mapping_lines.join("\n")
            )
        }
        // C. T2 / T3 — UI Frames, Ornaments, Icons (Chroma-key or opaque plate)
        TextureTypeId::T2UiFrame | TextureTypeId::T3SmallIcon => {
            let chroma_line = if chroma == ChromaMode::Opaque {
                "Full-bleed framing preserving the exact original opaque UI background texture."
                    .to_string()
            } else {
                format!(
                    "Keep the background SOLID, PURE, FLAT CHROMA {chroma_name} everywhere it appears in the reference — NO drop shadows, NO glow, NO fog, NO color spill onto the chroma background, with razor-sharp clean edges for alpha extraction."
                )
            };
            format!(
                "Edit/upscale the reference game UI sprite for '{game_name}' at: {in_str}\n\
Task: Faithfully remaster and 4x HD upscale this game UI frame / icon sprite (square 1:1).\n\
Strict game-texture rules:\n\
- Preserve 100% of the EXACT UV position, bounding box, silhouette, symmetry, and proportions of every piece. Zero shifting, zero resizing, zero extra elements.\n\
- {chroma_line}\n\
- Enhance material detail (engraved metal, wood, stone, parchment, bevels; {anchors}) strictly matching the original shading, hue, luminance, and series consistency.{feedback_block}"
            )
        }
        // A. T1 / T6 — Opaque Art, Map, Portrait, 4:3 Scene, or Isolated Logo
        _ => {
            let chroma_extra = if chroma != ChromaMode::Opaque {
                format!(
                    "\n- Keep transparent background areas SOLID, PURE, FLAT CHROMA {chroma_name} with razor-sharp edges and zero glow/shadow/spill."
                )
            } else {
                String::new()
            };
            format!(
                "Edit/upscale the reference game texture for '{game_name}' at: {in_str}\n\
Task: Faithfully remaster and 4x HD upscale this classic game illustration / texture (square 1:1, crisp high-resolution output).\n\
Strict game-texture rules:\n\
- Preserve 100% of the exact pixel-aligned layout, borders, framing, proportions, silhouettes, and any existing labels in their EXACT original coordinates (UV-mapped game texture: zero shifting, zero cropping, zero reframing).\n\
- Enhance crisp hand-inked details, brushwork, materials, and lighting faithfully preserving the original RGB colors, brightness, and art direction ({anchors}); match font family and weight across series items. Do NOT invent new objects or alter spellings.\n\
- Full-bleed framing with zero added borders or watermarks.{chroma_extra}{feedback_block}"
            )
        }
    }
}

/// Generate a ready-to-run Antigravity `run_workflow` Python script executing 1 wave (8..12 NB3 calls)
/// in parallel with `image-generator` — waking the main agent ONLY ONCE per wave!
pub fn render_run_workflow_wave_script(
    game_slug: &str,
    wave_index: u32,
    jobs: &[&AtlasJob],
) -> String {
    let mut items_py = String::new();
    for job in jobs {
        let id_j = serde_json::to_string(&job.atlas_id).unwrap_or_else(|_| "\"\"".into());
        let in_j = serde_json::to_string(&job.input_png).unwrap_or_else(|_| "\"\"".into());
        let prompt_j = serde_json::to_string(&job.prompt).unwrap_or_else(|_| "\"\"".into());
        items_py.push_str(&format!(
            "    {{\"atlas_id\": {id_j}, \"input_png\": {in_j}, \"prompt\": {prompt_j}}},\n"
        ));
    }

    format!(
        r#"# Auto-generated by gametrans (upscale-nanobanana wave orchestrator: 1 wakeup/wave)
# Execute via Antigravity `run_workflow(ScriptPath=...)`, then pass returned `results` to `tex_upscale_ingest`.
import json

GAME_SLUG = {slug}
WAVE_INDEX = {wave_index}
JOBS = [
{items_py}]

SCHEMA = {{
    "type": "object",
    "properties": {{
        "atlas_id": {{"type": "string"}},
        "output_path": {{"type": "string"}},
        "status": {{"type": "string"}}
    }},
    "required": ["atlas_id", "output_path", "status"]
}}

def run_job(job):
    return agent(
        prompt=(
            f"Read the reference image at {{job['input_png']}} and execute this edit/upscale task:\n"
            + job["prompt"]
            + "\nSave the generated image and call finish with ONLY JSON: atlas_id=\""
            + job["atlas_id"]
            + "\", output_path=<saved image absolute path>, status=\"ok\"."
        ),
        schema=SCHEMA,
        role=f"NB3 {{job['atlas_id']}}",
        type_name="image-generator",
    )

phase(f"NB3 Wave {{WAVE_INDEX}} ({{len(JOBS)}} atlas calls)")
results = await parallel(JOBS, run_job)
print(json.dumps({{"game_slug": GAME_SLUG, "wave_index": WAVE_INDEX, "results": results}}))
"#,
        slug = serde_json::to_string(game_slug).unwrap_or_else(|_| "\"game\"".into()),
    )
}

/// Measure deterministic 0-token UV IoU, bounding-box center shift %, ATST noise, chroma residue,
/// and optionally write a visual UV Diff map (`White`=exact, `Red`=NB3 leaked, `Cyan`=missing).
pub fn measure_uv_qa(
    orig_1x: &RgbaImage,
    upscaled: &RgbaImage,
    chroma_mode: ChromaMode,
    uv_diff_out: Option<&Path>,
) -> Result<UvQaMetrics> {
    let w = upscaled.width().max(1);
    let h = upscaled.height().max(1);
    let orig_up = imageops::resize(orig_1x, w, h, imageops::FilterType::Nearest);

    let atst_noise = if chroma_mode == ChromaMode::Opaque {
        0
    } else {
        count_atst_noise(upscaled, DEFAULT_ATST_CUTOFF)
    };
    let chroma_residue = count_chroma_residue(upscaled, chroma_mode, DEFAULT_ATST_CUTOFF);

    let mut inter = 0u64;
    let mut union = 0u64;
    let mut orig_bbox = [w, h, 0u32, 0u32]; // min_x, min_y, max_x, max_y
    let mut nb_bbox = [w, h, 0u32, 0u32];
    let mut orig_any = false;
    let mut nb_any = false;

    let mut diff_img = uv_diff_out.map(|_| RgbaImage::from_pixel(w, h, Rgba([18, 20, 26, 255])));

    for y in 0..h {
        for x in 0..w {
            let mo = orig_up.get_pixel(x, y)[3] > DEFAULT_ATST_CUTOFF;
            let mn = upscaled.get_pixel(x, y)[3] > DEFAULT_ATST_CUTOFF;
            if mo {
                orig_any = true;
                orig_bbox[0] = orig_bbox[0].min(x);
                orig_bbox[1] = orig_bbox[1].min(y);
                orig_bbox[2] = orig_bbox[2].max(x);
                orig_bbox[3] = orig_bbox[3].max(y);
            }
            if mn {
                nb_any = true;
                nb_bbox[0] = nb_bbox[0].min(x);
                nb_bbox[1] = nb_bbox[1].min(y);
                nb_bbox[2] = nb_bbox[2].max(x);
                nb_bbox[3] = nb_bbox[3].max(y);
            }
            if mo && mn {
                inter += 1;
                union += 1;
                if let Some(ref mut d) = diff_img {
                    d.put_pixel(x, y, Rgba([230, 230, 230, 255]));
                }
            } else if mn && !mo {
                union += 1;
                if let Some(ref mut d) = diff_img {
                    d.put_pixel(x, y, Rgba([255, 60, 60, 255])); // NB3 leaked outside UV!
                }
            } else if mo && !mn {
                union += 1;
                if let Some(ref mut d) = diff_img {
                    d.put_pixel(x, y, Rgba([40, 210, 255, 255])); // Missing coverage vs 1x!
                }
            }
        }
    }

    let uv_iou = if union == 0 {
        1.0
    } else {
        (inter as f32) / (union as f32)
    };

    let bbox_shift_pct = if orig_any && nb_any {
        let ocx = (orig_bbox[0] + orig_bbox[2]) as f32 * 0.5;
        let ocy = (orig_bbox[1] + orig_bbox[3]) as f32 * 0.5;
        let ncx = (nb_bbox[0] + nb_bbox[2]) as f32 * 0.5;
        let ncy = (nb_bbox[1] + nb_bbox[3]) as f32 * 0.5;
        let dx_pct = ((ncx - ocx).abs() / w as f32) * 100.0;
        let dy_pct = ((ncy - ocy).abs() / h as f32) * 100.0;
        dx_pct.max(dy_pct)
    } else {
        0.0
    };

    let mut saved_diff = None;
    if let (Some(out_p), Some(dimg)) = (uv_diff_out, diff_img) {
        if let Some(parent) = out_p.parent() {
            fs::create_dir_all(parent)?;
        }
        dimg.save(out_p)?;
        saved_diff = Some(out_p.to_string_lossy().into_owned());
    }

    let status = if uv_iou >= 0.90 && bbox_shift_pct <= 2.0 && atst_noise == 0 {
        "ok".to_string()
    } else if uv_iou >= 0.85 && bbox_shift_pct <= 2.5 && atst_noise == 0 {
        "inspect".to_string()
    } else {
        "alert".to_string()
    };

    Ok(UvQaMetrics {
        uv_iou: (uv_iou * 1000.0).round() / 1000.0,
        bbox_shift_pct: (bbox_shift_pct * 100.0).round() / 100.0,
        atst_noise_pixels: atst_noise,
        chroma_residue_pixels: chroma_residue,
        status,
        uv_diff_path: saved_diff,
        center_mad_169: None,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IngestedCellResult {
    pub layout_key: String,
    pub output_png: String,
    pub width: u32,
    pub height: u32,
    pub propagated_variants: usize,
    pub qa: UvQaMetrics,
}

/// Deterministic 0-token post-processing of a completed NB3 atlas output:
/// 1. Extracts clean RGBA on the full canvas (`extract_rgba_clean` + despill + strict ATST cutoff)
/// 2. Slices every packed cell back to exact `orig_w * scale × orig_h * scale` (or `wide_w * scale × orig_h * scale` for 16:9)
/// 3. Re-applies strict `ATST` cutoff after `Lanczos3` + `bleed_alpha_rgb` anti-halo
/// 4. Computes `UV IoU` + `bbox_shift_pct` + visual `uv_diff.png` (and 4:3 center fidelity for 16:9)
/// 5. Propagates CLUT/palette variants preserving HD luminance!
pub fn unpack_and_qa_atlas(
    job: &AtlasJob,
    raw_output_path: &Path,
    layouts: &mut [TextureLayout],
    out_dir: &Path,
    prop_dir: &Path,
    uv_diff_dir: &Path,
) -> Result<Vec<IngestedCellResult>> {
    let raw_img = image::open(raw_output_path)
        .with_context(|| format!("opening raw NB3 output {}", raw_output_path.display()))?
        .to_rgba8();

    let clean_canvas = extract_rgba_clean(&raw_img, job.chroma_mode, DEFAULT_ATST_CUTOFF);
    let scale_x = clean_canvas.width() as f32 / job.canvas_w.max(1) as f32;
    let scale_y = clean_canvas.height() as f32 / job.canvas_h.max(1) as f32;

    fs::create_dir_all(out_dir)?;
    fs::create_dir_all(prop_dir)?;
    fs::create_dir_all(uv_diff_dir)?;

    let mut results = Vec::with_capacity(job.cells.len());

    for cell in &job.cells {
        let Some(lyt) = layouts.iter_mut().find(|l| l.key == cell.layout_key) else {
            return Err(anyhow!("layout '{}' from atlas '{}' not found", cell.layout_key, job.atlas_id));
        };
        let orig_path = layout_source_path(lyt).to_string();
        let orig_1x = image::open(&orig_path)
            .with_context(|| format!("opening original 1x {orig_path}"))?
            .to_rgba8();

        let (final_img, qa) = if cell.is_widescreen {
            let resized = imageops::resize(
                &clean_canvas,
                cell.target_w,
                cell.target_h,
                imageops::FilterType::Lanczos3,
            );
            // Measure 4:3 center alignment fidelity against orig_1x scaled 4x!
            let orig_center = imageops::resize(
                &orig_1x,
                cell.orig_w * job.scale,
                cell.orig_h * job.scale,
                imageops::FilterType::Lanczos3,
            );
            let ax = (cell.anchor_x * job.scale).min(resized.width().saturating_sub(orig_center.width()));
            let mut abs_sum = 0u64;
            let mut cnt = 0u64;
            for y in 0..orig_center.height().min(resized.height()) {
                for x in 0..orig_center.width().min(resized.width().saturating_sub(ax)) {
                    let a = resized.get_pixel(ax + x, y);
                    let b = orig_center.get_pixel(x, y);
                    abs_sum += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                        + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                        + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
                    cnt += 3;
                }
            }
            let mad = (abs_sum as f32) / cnt.max(1) as f32;
            let status = if mad <= 12.0 {
                "ok".to_string()
            } else if mad <= 18.0 {
                "inspect".to_string()
            } else {
                "alert".to_string()
            };
            (
                resized,
                UvQaMetrics {
                    uv_iou: 1.0,
                    bbox_shift_pct: 0.0,
                    atst_noise_pixels: 0,
                    chroma_residue_pixels: 0,
                    status,
                    uv_diff_path: None,
                    center_mad_169: Some((mad * 100.0).round() / 100.0),
                },
            )
        } else {
            let sx = ((cell.cell_x as f32) * scale_x).round() as u32;
            let sy = ((cell.cell_y as f32) * scale_y).round() as u32;
            let sw = ((cell.cell_w as f32) * scale_x).round().max(1.0) as u32;
            let sh = ((cell.cell_h as f32) * scale_y).round().max(1.0) as u32;
            let sx = sx.min(clean_canvas.width().saturating_sub(1));
            let sy = sy.min(clean_canvas.height().saturating_sub(1));
            let sw = sw.min(clean_canvas.width() - sx).max(1);
            let sh = sh.min(clean_canvas.height() - sy).max(1);

            let cropped = imageops::crop_imm(&clean_canvas, sx, sy, sw, sh).to_image();
            let mut resized = imageops::resize(
                &cropped,
                cell.target_w,
                cell.target_h,
                imageops::FilterType::Lanczos3,
            );
            if job.chroma_mode != ChromaMode::Opaque {
                // Mandatory post-Lanczos ATST re-cut so Lanczos ringing never leaves alpha 1..19!
                enforce_atst_cutoff(&mut resized, DEFAULT_ATST_CUTOFF);
                bleed_alpha_rgb(&mut resized, 4);
            }
            let diff_path = uv_diff_dir.join(format!("{}_uv_diff.png", lyt.key));
            let qa = measure_uv_qa(
                &orig_1x,
                &resized,
                job.chroma_mode,
                if job.chroma_mode != ChromaMode::Opaque {
                    Some(diff_path.as_path())
                } else {
                    None
                },
            )?;
            (resized, qa)
        };

        let round = lyt.round_for(job.target_lang);
        let out_png = out_dir.join(format!("{}_r{}.png", lyt.key, round));
        final_img.save(&out_png)?;

        // Propagate CLUT color variants preserving HD luminance (skip for tiled assemblies!)
        let mut prop_paths = Vec::new();
        if lyt.tile_assembly.is_none() {
            for (v_idx, var_path) in lyt.variantes.iter().enumerate() {
                if var_path == &lyt.arquivo_rep {
                    continue;
                }
                if let Ok(ov) = image::open(var_path) {
                    let ov_rgba = ov.to_rgba8();
                    if ov_rgba.dimensions() != orig_1x.dimensions() {
                        continue;
                    }
                    let mut p_img = propagate_clut_variant(&orig_1x, &ov_rgba, &final_img);
                    if job.chroma_mode != ChromaMode::Opaque {
                        enforce_atst_cutoff(&mut p_img, DEFAULT_ATST_CUTOFF);
                        bleed_alpha_rgb(&mut p_img, 4);
                    }
                    let p = prop_dir.join(format!("{}_var{v_idx}.png", lyt.key));
                    p_img.save(&p)?;
                    prop_paths.push(p.to_string_lossy().into_owned());
                }
            }
        }

        let path_str = out_png.to_string_lossy().into_owned();
        lyt.translated_path = Some(path_str.clone());
        lyt.translated_paths.insert(job.target_lang, path_str.clone());
        if let Some(ref mut ts) = lyt.tile_assembly {
            ts.assembled_trans_path = Some(path_str.clone());
        }
        lyt.font_used = format!("NanoBanana 3 ({})", job.texture_type.as_code());
        lyt.review_status = LayoutReviewStatus::Pending;
        lyt.review_status_by_lang
            .insert(job.target_lang, LayoutReviewStatus::Pending);
        lyt.propagated_variants = prop_paths.clone();
        lyt.propagated_variants_by_lang
            .insert(job.target_lang, prop_paths.clone());
        lyt.uv_qa_by_lang.insert(job.target_lang, qa.clone());

        results.push(IngestedCellResult {
            layout_key: lyt.key.clone(),
            output_png: path_str,
            width: final_img.width(),
            height: final_img.height(),
            propagated_variants: prop_paths.len(),
            qa,
        });
    }

    Ok(results)
}

fn layout_source_path(lyt: &TextureLayout) -> &str {
    lyt.tile_assembly
        .as_ref()
        .map(|ts| ts.assembled_orig_path.as_str())
        .unwrap_or(lyt.arquivo_rep.as_str())
}

/// Score a texture's contrast + chroma saturation to pick the best CLUT representative `P_0` for NB3.
pub fn score_clut_representative(img: &RgbaImage) -> f32 {
    let mut sum_sat = 0.0f64;
    let mut sum_lum = 0.0f64;
    let mut sum_lum_sq = 0.0f64;
    let mut cnt = 0.0f64;
    for p in img.pixels() {
        if p[3] > DEFAULT_ATST_CUTOFF {
            let max_c = p[0].max(p[1]).max(p[2]) as f64;
            let min_c = p[0].min(p[1]).min(p[2]) as f64;
            let lum = 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
            sum_sat += max_c - min_c;
            sum_lum += lum;
            sum_lum_sq += lum * lum;
            cnt += 1.0;
        }
    }
    if cnt <= 1.0 {
        return 0.0;
    }
    let mean_sat = sum_sat / cnt;
    let mean_lum = sum_lum / cnt;
    let var_lum = (sum_lum_sq / cnt - mean_lum * mean_lum).max(0.0);
    (mean_sat * 1.2 + var_lum.sqrt()) as f32
}

/// Helper to build a compact `qa_report.json` summary across all layouts for `target_lang`.
pub fn write_qa_report(
    layouts: &[TextureLayout],
    target_lang: TargetLang,
    out_path: &Path,
) -> Result<PathBuf> {
    let mut ok = 0usize;
    let mut inspect = 0usize;
    let mut alert = 0usize;
    let mut items = Vec::new();
    for l in layouts {
        if let Some(qa) = l.uv_qa_for(target_lang) {
            match qa.status.as_str() {
                "ok" => ok += 1,
                "inspect" => inspect += 1,
                _ => alert += 1,
            }
            items.push(serde_json::json!({
                "layout_key": l.key,
                "type": l.texture_type.as_code(),
                "uv_iou": qa.uv_iou,
                "bbox_shift_pct": qa.bbox_shift_pct,
                "atst_noise_pixels": qa.atst_noise_pixels,
                "chroma_residue_pixels": qa.chroma_residue_pixels,
                "center_mad_169": qa.center_mad_169,
                "status": qa.status,
                "uv_diff_path": qa.uv_diff_path
            }));
        }
    }
    let report = serde_json::json!({
        "target_lang": target_lang.as_str(),
        "total_measured": items.len(),
        "ok": ok,
        "inspect": inspect,
        "alert": alert,
        "items": items
    });
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
    Ok(out_path.to_path_buf())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClassifyReport {
    pub total_layouts: usize,
    pub total_textures: usize,
    pub assembled_layouts: usize,
    pub sprites_separated: usize,
    pub upscale_candidates: usize,
    pub truetype_layouts: usize,
    pub skipped_3d_layouts: usize,
    pub counts_by_type: BTreeMap<String, usize>,
    pub folders: BTreeMap<String, String>,
    pub report_json_path: String,
    pub catalog_tsv_path: String,
}

fn link_or_copy(src: &Path, dst: &Path) -> Result<()> {
    if !src.exists() {
        anyhow::bail!("missing source texture for classification bucket: {}", src.display());
    }
    if dst.exists() {
        fs::remove_file(dst)?;
    }
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst)?;
    }
    Ok(())
}

/// Classify all unique texture layouts (`T1..T8`, `Sprite`, `Skip3D`), persist types/engines onto `layouts`,
/// and populate physically separated category folders (`05_sprites_separados/` strictly isolated from upscale).
pub fn classify_and_separate_textures(
    textures: &[TextureRecord],
    layouts: &mut [TextureLayout],
    type_overrides: &BTreeMap<String, TextureTypeId>,
    engine_overrides: &BTreeMap<String, UpscaleEngine>,
    out_dir: &Path,
) -> Result<ClassifyReport> {
    let tex_by_id: BTreeMap<&str, &TextureRecord> =
        textures.iter().map(|t| (t.id.as_str(), t)).collect();

    let buckets = [
        ("01_upscale_art_backgrounds", out_dir.join("01_upscale_art_backgrounds")),
        ("02_upscale_ui_logos", out_dir.join("02_upscale_ui_logos")),
        ("03_truetype_hud_fonts", out_dir.join("03_truetype_hud_fonts")),
        ("04_3d_local", out_dir.join("04_3d_local")),
        ("05_sprites_separados", out_dir.join("05_sprites_separados")),
    ];
    for (_, dir) in &buckets {
        if dir.exists() {
            fs::remove_dir_all(dir)?;
        }
        fs::create_dir_all(dir)?;
    }

    let mut counts_by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut tsv_lines = vec![
        "key\trep_texture_id\tsource_path\twidth\theight\tvariants\tassembled\ttype_code\tengine\tbucket\treason"
            .to_string(),
    ];
    let mut assembled_layouts = 0usize;
    let mut sprites_separated = 0usize;
    let mut upscale_candidates = 0usize;
    let mut truetype_layouts = 0usize;
    let mut skipped_3d_layouts = 0usize;

    for lyt in layouts.iter_mut() {
        let rep_tex = tex_by_id.get(lyt.rep_texture_id.as_str()).copied();
        let (auto_type, auto_engine, reason) = classify_layout_auto(lyt, rep_tex);
        let has_type_ov = type_overrides.contains_key(&lyt.key);
        let tex_type = type_overrides
            .get(&lyt.key)
            .copied()
            .unwrap_or_else(|| {
                if lyt.classification_locked {
                    lyt.texture_type
                } else {
                    auto_type
                }
            });
        let has_engine_ov = engine_overrides.contains_key(&lyt.key)
            || engine_overrides.contains_key(tex_type.as_code());
        let engine = engine_overrides
            .get(&lyt.key)
            .or_else(|| engine_overrides.get(tex_type.as_code()))
            .copied()
            .unwrap_or_else(|| {
                if lyt.classification_locked && !has_type_ov {
                    lyt.upscale_engine
                } else if tex_type == auto_type {
                    auto_engine
                } else {
                    tex_type.default_engine()
                }
            });

        lyt.texture_type = tex_type;
        lyt.upscale_engine = engine;
        if has_type_ov || has_engine_ov {
            lyt.classification_locked = true;
        }
        *counts_by_type
            .entry(tex_type.as_code().to_string())
            .or_insert(0) += 1;

        if lyt.tile_assembly.is_some() {
            assembled_layouts += 1;
        }

        let bucket_name = match engine {
            UpscaleEngine::SkipSprite => "05_sprites_separados",
            UpscaleEngine::Skip3d => "04_3d_local",
            UpscaleEngine::TrueType => "03_truetype_hud_fonts",
            UpscaleEngine::Nb3 | UpscaleEngine::Nb3Translated => match tex_type {
                TextureTypeId::T1Art | TextureTypeId::T1Wide169 => "01_upscale_art_backgrounds",
                _ => "02_upscale_ui_logos",
            },
        };

        match engine {
            UpscaleEngine::Nb3 | UpscaleEngine::Nb3Translated => upscale_candidates += 1,
            UpscaleEngine::TrueType => truetype_layouts += 1,
            UpscaleEngine::SkipSprite => sprites_separated += 1,
            UpscaleEngine::Skip3d => skipped_3d_layouts += 1,
        }

        let src_path = Path::new(layout_source_path(lyt));
        let dst_dir = out_dir.join(bucket_name);
        let ext = src_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("png");
        let rep_name = format!(
            "{}_{}x{}_{}.{}",
            lyt.key,
            lyt.width,
            lyt.height,
            tex_type.as_code().to_ascii_lowercase().replace('-', "_"),
            ext
        );
        link_or_copy(src_path, &dst_dir.join(rep_name))?;

        let rel_src = rep_tex
            .map(|t| t.source_path.as_str())
            .unwrap_or(&lyt.arquivo_rep);
        tsv_lines.push(format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            lyt.key,
            lyt.rep_texture_id,
            rel_src.replace('\t', " "),
            lyt.width,
            lyt.height,
            lyt.variantes.len().max(1),
            lyt.tile_assembly.is_some(),
            tex_type.as_code(),
            engine.as_str(),
            bucket_name,
            reason.replace('\t', " "),
        ));
    }

    let folders: BTreeMap<String, String> = buckets
        .into_iter()
        .map(|(k, p)| (k.to_string(), p.to_string_lossy().into_owned()))
        .collect();
    let catalog_tsv_path = out_dir.join("classification.tsv");
    fs::write(&catalog_tsv_path, tsv_lines.join("\n") + "\n")?;

    let report_json_path = out_dir.join("classification_report.json");
    let report = ClassifyReport {
        total_layouts: layouts.len(),
        total_textures: textures.len(),
        assembled_layouts,
        sprites_separated,
        upscale_candidates,
        truetype_layouts,
        skipped_3d_layouts,
        counts_by_type,
        folders,
        report_json_path: report_json_path.to_string_lossy().into_owned(),
        catalog_tsv_path: catalog_tsv_path.to_string_lossy().into_owned(),
    };
    fs::write(&report_json_path, serde_json::to_string_pretty(&report)?)?;

    Ok(report)
}
