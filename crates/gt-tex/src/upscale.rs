use crate::color::{
    apply_color_lock, choose_solid_mask_mode, count_mask_residue_wings, detect_active_trim,
    detect_shift_and_crop, extract_dominant_palette_hex, mean_luma_chroma,
    measure_seam_jump_horizontal, measure_seam_jump_vertical, stitch_macro_tiles,
};
use crate::postproc::{bleed_alpha_rgb, propagate_clut_variant};
use anyhow::{Context, Result, anyhow};
use chrono::Utc;
use gt_core::{
    AtlasCell, AtlasJob, ChromaMode, ColorLockMode, LayoutReviewStatus, MacroRegion, Nb3CacheEntry,
    TargetLang, TargetRuntime, TextureLayout, TextureRecord, TextureTypeId, UpscaleEngine,
    UvQaMetrics,
};
use image::{Rgba, RgbaImage, imageops};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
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
    let has_soft = mode != ChromaMode::Opaque
        && mode != ChromaMode::Luma
        && img.pixels().any(|p| p[3] > DEFAULT_ATST_CUTOFF && p[3] < 235);
    let mut out = RgbaImage::new(img.width(), img.height());
    for (x, y, p) in img.enumerate_pixels() {
        if mode == ChromaMode::Opaque || p[3] == 255 || (!has_soft && mode != ChromaMode::Luma && p[3] > DEFAULT_ATST_CUTOFF) {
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

/// Deterministic 0-token RGBA extraction with **edge-only** chroma despill (within 2px of keyed
/// background, so solid interior greens/purples/blues never get desaturated!) and strict ATST cutoff.
pub fn extract_rgba_clean(img: &RgbaImage, mode: ChromaMode, alpha_cutoff: u8) -> RgbaImage {
    let cutoff = alpha_cutoff as f32;
    let w = img.width() as usize;
    let h = img.height() as usize;
    let mut out = RgbaImage::new(img.width(), img.height());

    if matches!(mode, ChromaMode::Opaque | ChromaMode::Luma) {
        for (x, y, p) in img.enumerate_pixels() {
            let rgba = match mode {
                ChromaMode::Opaque => Rgba([p[0], p[1], p[2], 255]),
                ChromaMode::Luma => {
                    let luma = (p[0].max(p[1]).max(p[2])) as f32;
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
                _ => unreachable!(),
            };
            out.put_pixel(x, y, rgba);
        }
        return out;
    }

    let [cr, cg, cb] = mode.rgb();
    let n = w * h;
    let mut doms = vec![0.0f32; n];
    let mut is_bg = vec![false; n];

    // Pass 1: classify only genuinely bright/saturated chroma pixels as background so mild/dark
    // interior greens, purples, teals, and blues never get punched out or desaturated.
    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x as u32, y as u32).0;
            let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
            let (dom, primary) = match mode {
                ChromaMode::Green => (g - r.max(b), p[1]),
                ChromaMode::Magenta => (r.min(b) - g, p[0].min(p[2])),
                ChromaMode::Cyan => (g.min(b) - r, p[1].min(p[2])),
                ChromaMode::Blue => (b - r.max(g), p[2]),
                _ => (0.0, 0),
            };
            let l1 = (p[0] as i32 - cr as i32).abs()
                + (p[1] as i32 - cg as i32).abs()
                + (p[2] as i32 - cb as i32).abs();
            let idx = y * w + x;
            doms[idx] = dom;
            is_bg[idx] = dom >= 105.0 && primary >= 140 && l1 < 190;
        }
    }

    let near_bg = |x: usize, y: usize| -> bool {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(h.saturating_sub(1));
        let x0 = x.saturating_sub(2);
        let x1 = (x + 2).min(w.saturating_sub(1));
        for yy in y0..=y1 {
            let row = yy * w;
            for xx in x0..=x1 {
                if is_bg[row + xx] {
                    return true;
                }
            }
        }
        false
    };

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if is_bg[idx] {
                out.put_pixel(x as u32, y as u32, Rgba([0, 0, 0, 0]));
                continue;
            }
            let p = img.get_pixel(x as u32, y as u32).0;
            if !near_bg(x, y) {
                out.put_pixel(x as u32, y as u32, Rgba([p[0], p[1], p[2], 255]));
                continue;
            }
            let dom = doms[idx];
            let a_f = ((115.0 - dom) / 65.0).clamp(0.0, 1.0) * 255.0;
            if a_f < cutoff {
                out.put_pixel(x as u32, y as u32, Rgba([0, 0, 0, 0]));
                continue;
            }
            let a = a_f.round() as u8;
            let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
            let rgba = match mode {
                ChromaMode::Green => {
                    let gc = if dom > 14.0 { r.max(b) } else { g };
                    Rgba([p[0], gc.round().clamp(0.0, 255.0) as u8, p[2], a])
                }
                ChromaMode::Magenta => {
                    let (rc, bc) = if dom > 14.0 { (r.min(g + 18.0), b.min(g + 18.0)) } else { (r, b) };
                    Rgba([rc.round().clamp(0.0, 255.0) as u8, p[1], bc.round().clamp(0.0, 255.0) as u8, a])
                }
                ChromaMode::Cyan => {
                    let (gc, bc) = if dom > 14.0 { (g.min(r + 18.0), b.min(r + 18.0)) } else { (g, b) };
                    Rgba([p[0], gc.round().clamp(0.0, 255.0) as u8, bc.round().clamp(0.0, 255.0) as u8, a])
                }
                ChromaMode::Blue => {
                    let bc = if dom > 14.0 { r.max(g) } else { b };
                    Rgba([p[0], p[1], bc.round().clamp(0.0, 255.0) as u8, a])
                }
                _ => unreachable!(),
            };
            out.put_pixel(x as u32, y as u32, rgba);
        }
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

/// Grid packing tier on the NB3 canvas (exact table from `upscale-nanobanana` + horizontal banner strips).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PackTier {
    Grid4x4,    // <= 32px -> 16 per call (-93.7%)
    Grid3x3,    // 33..=64px -> 9 per call (-88.9%)
    Grid2x2,    // 65..=128px -> 4 per call (-75.0%)
    Strip2x4,   // 2x4 wide buttons/signs (e.g. 256x64 -> 8 per call, -87.5%)
    Strip1x8,   // 1x8 ultra-wide banners (e.g. 512x64 -> 8 per call, -87.5%)
    TwoUpSide,  // 2x1 vertical 1:2 portraits (e.g. 256x512 -> 2 per call, -50%)
    TwoUpStack, // 1x2 horizontal 2:1 banners (e.g. 512x256 -> 2 per call, -50%)
    Single1x1,  // 1 per call (native aspect ratio; dense 256x256 UI, 512x512 art, tiled/macro scenes)
    Wide169,    // 1 per call (4:3 -> 16:9 widescreen outpaint, Recomp only)
}

impl PackTier {
    fn select(layout: &TextureLayout, tex_type: TextureTypeId, rep_tex: Option<&TextureRecord>) -> Self {
        if tex_type == TextureTypeId::T1Wide169 {
            return Self::Wide169;
        }
        let w = layout.width;
        let h = layout.height;
        let max_d = w.max(h);
        let ocr_boxes = rep_tex.map(|t| t.ocr_boxes.len()).unwrap_or(0);
        // Assembled scenes, dense multi-box text plates, and large logos stay 1-per-call;
        // small/medium T4 buttons & floor signs pack TOGETHER so sibling fonts stay identical!
        if layout.tile_assembly.is_some()
            || (tex_type == TextureTypeId::T4UiButtonsText && (ocr_boxes >= 4 || max_d > 256))
            || (tex_type == TextureTypeId::T6LogoWord && max_d > 128)
        {
            return Self::Single1x1;
        }
        if max_d <= 32 {
            Self::Grid4x4
        } else if max_d <= 64 {
            Self::Grid3x3
        } else if w <= 256 && h <= 128 && w >= h * 2 {
            Self::Strip2x4
        } else if w <= 512 && h <= 96 && w >= h * 4 {
            Self::Strip1x8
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
            Self::Strip2x4 => (2, 4),
            Self::Strip1x8 => (1, 8),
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

fn default_true_flag() -> bool {
    true
}
fn default_chunk_size() -> usize {
    DEFAULT_WAVE_SIZE
}
fn default_max_single_shot() -> u32 {
    512
}
fn default_macro_overlap() -> u32 {
    64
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
    #[serde(default)]
    pub type_overrides: BTreeMap<String, TextureTypeId>,
    #[serde(default)]
    pub engine_overrides: BTreeMap<String, UpscaleEngine>,
    /// Default `Emulator` (16:9 outpainting OFF). Set `Recomp` to enable 16:9 outpainting.
    #[serde(default)]
    pub target_runtime: TargetRuntime,
    #[serde(default)]
    pub color_lock: ColorLockMode,
    #[serde(default)]
    pub series_overrides: BTreeMap<String, String>,
    /// Explicit `series_id -> layout_key or PNG path` used as STYLE ANCHOR (slot 0 or 2nd reference).
    #[serde(default)]
    pub series_anchors: BTreeMap<String, String>,
    #[serde(default = "default_true_flag")]
    pub auto_anchor_approved: bool,
    #[serde(default = "default_chunk_size")]
    pub chunk_size: usize,
    /// Split non-wide layouts larger than this 1x dimension into overlapping macro-tiles (`0` disables).
    #[serde(default = "default_max_single_shot")]
    pub max_single_shot_1x: u32,
    #[serde(default = "default_macro_overlap")]
    pub macro_overlap_1x: u32,
    #[serde(default)]
    pub image_size: Option<String>,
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
            target_runtime: TargetRuntime::Emulator,
            color_lock: ColorLockMode::Auto,
            series_overrides: BTreeMap::new(),
            series_anchors: BTreeMap::new(),
            auto_anchor_approved: true,
            chunk_size: DEFAULT_WAVE_SIZE,
            max_single_shot_1x: 512,
            macro_overlap_1x: 64,
            image_size: None,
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
    pub sdf_font_layouts: usize,
    #[serde(default)]
    pub sprites_layouts: usize,
    pub skipped_3d_layouts: usize,
    pub exact_hash_dedup_saved: usize,
    pub clut_variants_saved: usize,
    pub nb3_atlas_jobs_total: usize,
    #[serde(default)]
    pub macro_tile_jobs: usize,
    pub nb3_cached_hits: usize,
    pub nb3_calls_needed: usize,
    pub calls_saved_vs_naive_pct: f32,
    #[serde(default)]
    pub target_runtime: TargetRuntime,
    #[serde(default)]
    pub color_lock: ColorLockMode,
    #[serde(default)]
    pub series_groups: BTreeMap<String, Vec<String>>,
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
    let wave_size = opts.wave_size.clamp(1, 50);
    let chunk_size = opts.chunk_size.clamp(1, 12);

    // 1. Classify every layout and compute exact-hash + CLUT savings
    let mut classifications = Vec::with_capacity(layouts.len());
    let mut catalog_lines = vec![
        "key\trel_path\tcategory\torig_w\torig_h\tbase_hash\tpalette_variants\tis_widescreen\tanchor_x\twide_w\ttype_id\tengine\tseries_id"
            .to_string(),
    ];

    let mut seen_exact_hashes = std::collections::BTreeSet::new();
    let mut exact_dedup_saved = 0usize;
    let mut clut_variants_saved = 0usize;
    let mut truetype_layouts = 0usize;
    let mut sdf_font_layouts = 0usize;
    let mut sprites_layouts = 0usize;
    let mut skipped_3d_layouts = 0usize;

    let mut candidate_indices: Vec<usize> = Vec::new();
    let mut seen_pilot_types = std::collections::BTreeSet::new();

    for (idx, lyt) in layouts.iter_mut().enumerate() {
        let rep_tex = tex_by_id.get(lyt.rep_texture_id.as_str()).copied();
        let (auto_type, auto_engine, mut auto_reason) = classify_layout_auto(lyt, rep_tex);

        let has_type_ov = opts.type_overrides.contains_key(&lyt.key);
        let mut tex_type = opts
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
        // Gate 16:9 outpainting strictly to Recomp unless the user explicitly overrides this layout.
        if tex_type == TextureTypeId::T1Wide169
            && !opts.target_runtime.allows_outpaint_169()
            && !has_type_ov
        {
            tex_type = TextureTypeId::T1Art;
            auto_reason = format!(
                "{auto_reason} (16:9 outpaint disabled for target_runtime={}; pass target_runtime=recomp)",
                opts.target_runtime.as_str()
            );
        }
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
        if let Some(sid) = opts.series_overrides.get(&lyt.key)
            && !sid.trim().is_empty()
        {
            lyt.series_id = Some(sid.trim().to_string());
        }

        let is_wide = tex_type == TextureTypeId::T1Wide169;
        let wide_w = if is_wide {
            let w = if lyt.display_aspect.as_deref() == Some("4:3") {
                ((lyt.width as f32) * (4.0 / 3.0)).round() as u32
            } else {
                ((lyt.height as f32) * (16.0 / 9.0)).round() as u32
            };
            (w + (w % 2)).max(lyt.width + 2)
        } else {
            0
        };
        let anchor_x = if is_wide {
            wide_w.saturating_sub(lyt.width) / 2
        } else {
            0
        };

        // Preserve existing classification & 16:9 geometry on layouts skipped from planning unless
        // the caller explicitly passed a type/engine override.
        let review_st = lyt.review_status_for(opts.target_lang);
        let skip_planning = (opts.only_rejected && review_st != LayoutReviewStatus::Rejected)
            || (!opts.pilot_only && review_st == LayoutReviewStatus::Approved);
        if !(skip_planning && !has_type_ov && !has_engine_ov) {
            lyt.texture_type = tex_type;
            lyt.upscale_engine = engine;
            lyt.is_169_outpaint = is_wide;
            lyt.wide_w = wide_w;
            lyt.anchor_x = anchor_x;
        }
        let (rep_type, rep_engine, rep_wide, rep_wide_w, rep_anchor_x) = (
            lyt.texture_type,
            lyt.upscale_engine,
            lyt.is_169_outpaint,
            lyt.wide_w,
            lyt.anchor_x,
        );

        let variants = lyt.variantes.len().max(1);
        clut_variants_saved += variants.saturating_sub(1);

        let base_hash = rep_tex.map(|t| t.blake3.as_str()).unwrap_or(&lyt.key);
        let rel_path = rep_tex
            .map(|t| t.source_path.as_str())
            .unwrap_or(&lyt.arquivo_rep);
        catalog_lines.push(format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            lyt.key,
            rel_path.replace('\t', " "),
            rep_type.as_code(),
            lyt.width,
            lyt.height,
            base_hash,
            variants,
            rep_wide,
            rep_anchor_x,
            rep_wide_w,
            rep_type.as_code(),
            rep_engine.as_str(),
            lyt.series_id.as_deref().unwrap_or("")
        ));

        classifications.push(PlanClassificationItem {
            layout_key: lyt.key.clone(),
            rep_texture_id: lyt.rep_texture_id.clone(),
            width: lyt.width,
            height: lyt.height,
            variants_collapsed: variants,
            texture_type: rep_type,
            type_code: rep_type.as_code().into(),
            engine: rep_engine,
            reason: auto_reason,
        });

        match rep_engine {
            UpscaleEngine::TrueType => {
                truetype_layouts += 1;
                continue;
            }
            UpscaleEngine::SdfFont => {
                sdf_font_layouts += 1;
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
            UpscaleEngine::Nb3 | UpscaleEngine::Nb3Translated | UpscaleEngine::Nb3CleanPlate => {}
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

    // 1b. Auto-infer `series_id` for UI/icon/typography layouts sharing folder + digit-masked stem + dims + type
    //     (never auto-groups `T1Art`/`T1Wide169` so unrelated scenes don't inherit each other's style).
    let mut stem_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut inferred_stems: Vec<Option<String>> = vec![None; layouts.len()];
    for (idx, lyt) in layouts.iter().enumerate() {
        if lyt.series_id.is_some()
            || !matches!(
                lyt.texture_type,
                TextureTypeId::T2UiFrame
                    | TextureTypeId::T3SmallIcon
                    | TextureTypeId::T4UiButtonsText
                    | TextureTypeId::T6LogoWord
            )
        {
            continue;
        }
        let rep_tex = tex_by_id.get(lyt.rep_texture_id.as_str()).copied();
        if let Some(stem) = infer_series_stem(lyt, rep_tex) {
            *stem_counts.entry(stem.clone()).or_insert(0) += 1;
            inferred_stems[idx] = Some(stem);
        }
    }
    for (idx, lyt) in layouts.iter_mut().enumerate() {
        if lyt.series_id.is_none()
            && let Some(ref stem) = inferred_stems[idx]
            && stem_counts.get(stem).copied().unwrap_or(0) >= 2
        {
            lyt.series_id = Some(stem.clone());
        }
    }

    let mut series_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for lyt in layouts.iter() {
        if let Some(ref sid) = lyt.series_id {
            series_groups.entry(sid.clone()).or_default().push(lyt.key.clone());
        }
    }

    // Resolve STYLE ANCHOR paths per `series_id` (explicit `series_anchors` first, then approved sibling).
    let mut resolved_anchors: BTreeMap<String, String> = BTreeMap::new();
    for (sid, val) in &opts.series_anchors {
        if let Some(anchor_lyt) = layouts.iter().find(|l| &l.key == val)
            && let Some(tp) = anchor_lyt.translated_path_for(opts.target_lang)
            && Path::new(tp).exists()
        {
            resolved_anchors.insert(sid.clone(), tp.to_string());
        } else if Path::new(val).exists() {
            resolved_anchors.insert(sid.clone(), val.clone());
        }
    }
    if opts.auto_anchor_approved {
        for lyt in layouts.iter() {
            if let Some(ref sid) = lyt.series_id
                && !resolved_anchors.contains_key(sid)
                && lyt.review_status_for(opts.target_lang) == LayoutReviewStatus::Approved
                && let Some(tp) = lyt.translated_path_for(opts.target_lang)
                && Path::new(tp).exists()
            {
                resolved_anchors.insert(sid.clone(), tp.to_string());
            }
        }
    }
    let mut anchor_imgs: BTreeMap<String, RgbaImage> = BTreeMap::new();
    for (sid, path) in &resolved_anchors {
        if let Ok(im) = image::open(path) {
            anchor_imgs.insert(sid.clone(), im.to_rgba8());
        }
    }

    // 2. Load candidate images and bucket by `(PackTier, ChromaMode, engine_tag, series_id)`.
    let mut loaded_imgs: BTreeMap<usize, RgbaImage> = BTreeMap::new();
    let mut luma_map: BTreeMap<usize, f32> = BTreeMap::new();
    let mut buckets: BTreeMap<(PackTier, ChromaMode, u8, String), Vec<usize>> = BTreeMap::new();

    for &idx in &candidate_indices {
        let lyt = &layouts[idx];
        let rep_tex = tex_by_id.get(lyt.rep_texture_id.as_str()).copied();
        let orig_path = layout_source_path(lyt);
        let img = image::open(orig_path)
            .with_context(|| format!("opening layout representative {orig_path}"))?
            .to_rgba8();
        let chroma = choose_chroma_mode(&[&img]);
        let tier = PackTier::select(lyt, lyt.texture_type, rep_tex);
        let eng_tag = match lyt.upscale_engine {
            UpscaleEngine::Nb3Translated => 1u8,
            UpscaleEngine::Nb3CleanPlate => 2u8,
            _ => 0u8,
        };
        let (ml, _) = mean_luma_chroma(&img, DEFAULT_ATST_CUTOFF);
        luma_map.insert(idx, ml);
        loaded_imgs.insert(idx, img);
        let sid_key = lyt.series_id.clone().unwrap_or_default();
        buckets
            .entry((tier, chroma, eng_tag, sid_key))
            .or_default()
            .push(idx);
    }

    // 3. Pack each bucket into AtlasJobs (with series STYLE ANCHOR, native aspect, macro-tiling & palette hex lock).
    let mut atlas_jobs: Vec<AtlasJob> = Vec::new();
    let mut atlas_counter = 0u32;
    let mut macro_tile_jobs = 0usize;

    for ((tier, _initial_chroma, _eng_tag, sid_key), mut indices) in buckets {
        // Keep dark charcoal and bright golden sprites apart when not bound to a named series.
        if sid_key.is_empty() && tier.capacity() > 1 {
            indices.sort_by(|a, b| {
                luma_map[a]
                    .partial_cmp(&luma_map[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        let series_opt = (!sid_key.is_empty()).then_some(sid_key.as_str());
        let anchor_path = series_opt.and_then(|s| resolved_anchors.get(s)).cloned();
        let anchor_img = series_opt.and_then(|s| anchor_imgs.get(s));

        let cap = tier.capacity();
        let use_grid_anchor = cap > 1 && anchor_img.is_some();
        let step_cap = if use_grid_anchor { cap - 1 } else { cap };

        for chunk in indices.chunks(step_cap) {
            let chunk_imgs: Vec<&RgbaImage> = chunk.iter().map(|i| &loaded_imgs[i]).collect();
            let chroma = if tier == PackTier::Wide169 {
                // 16:9 outpaints are composited onto a solid mask in `pack_widescreen_169` and have
                // vertical `active_trim` padding restored on ingest; never chroma-key the generated art!
                ChromaMode::Opaque
            } else {
                choose_chroma_mode(&chunk_imgs)
            };
            let chroma_rgb = chroma.rgb();
            let first_lyt = &layouts[chunk[0]];

            // Mega-scene macro-tiling for large non-wide Single1x1 layouts so NB3 never shrinks them to 1x!
            if tier == PackTier::Single1x1
                && opts.max_single_shot_1x > 0
                && (chunk_imgs[0].width() > opts.max_single_shot_1x
                    || chunk_imgs[0].height() > opts.max_single_shot_1x)
            {
                let regions = compute_macro_regions(
                    chunk_imgs[0].width(),
                    chunk_imgs[0].height(),
                    opts.max_single_shot_1x,
                    opts.macro_overlap_1x,
                );
                let total_r = regions.len();
                for reg in regions {
                    atlas_counter += 1;
                    macro_tile_jobs += 1;
                    let sub_img = imageops::crop_imm(chunk_imgs[0], reg.x, reg.y, reg.w, reg.h).to_image();
                    let atlas_id = format!(
                        "atlas_{:03}_{}_mt{}of{}",
                        atlas_counter,
                        first_lyt.texture_type.as_code().to_ascii_lowercase().replace('-', "_"),
                        reg.index + 1,
                        total_r
                    );
                    let (canvas, canvas_w, canvas_h, mask_mode, ar_label, cell) =
                        pack_single_native(first_lyt, &sub_img, chroma, scale, Some(reg.clone()));
                    let input_png = inputs_dir.join(format!("{atlas_id}.png"));
                    canvas.save(&input_png)?;
                    let (pal_hex, mean_l) = extract_dominant_palette_hex(&[&sub_img], 6, DEFAULT_ATST_CUTOFF);
                    let prompt = build_upscale_prompt_rich(
                        game_name,
                        first_lyt.texture_type,
                        first_lyt.upscale_engine,
                        1,
                        1,
                        chroma,
                        mask_mode,
                        Some(&ar_label),
                        &pal_hex,
                        mean_l,
                        false,
                        anchor_path.as_deref(),
                        Some(&reg),
                        opts.target_lang,
                        style_anchors,
                        chunk,
                        layouts,
                        &input_png,
                    );
                    let cache_key = compute_atlas_cache_key(
                        &input_png,
                        &prompt,
                        chroma,
                        scale,
                        opts.target_lang,
                        Some(&ar_label),
                        opts.image_size.as_deref(),
                        anchor_path.as_deref(),
                    )?;
                    let (cached_hit, status, expected_raw_output) =
                        resolve_cache_slot(existing_cache, &cache_key, &raw_out_dir, &atlas_id);
                    atlas_jobs.push(AtlasJob {
                        atlas_id,
                        wave_index: 0,
                        target_lang: opts.target_lang,
                        texture_type: first_lyt.texture_type,
                        engine: first_lyt.upscale_engine,
                        scale,
                        grid_cols: 1,
                        grid_rows: 1,
                        canvas_w,
                        canvas_h,
                        chroma_mode: chroma,
                        chroma_rgb,
                        gutter_px: 0,
                        input_png: input_png.to_string_lossy().into_owned(),
                        expected_raw_output,
                        prompt,
                        cache_key,
                        cached_hit,
                        status,
                        cells: vec![cell],
                        updated_at: Utc::now(),
                        anchor_png: anchor_path.clone(),
                        series_id: series_opt.map(str::to_string),
                        aspect_ratio: Some(ar_label),
                        image_size: opts.image_size.clone(),
                        mask_mode,
                        color_lock: opts.color_lock,
                    });
                }
                continue;
            }

            atlas_counter += 1;
            let (cols, rows) = tier.grid_dims();
            let atlas_id = format!(
                "atlas_{:03}_{}_{}x{}",
                atlas_counter,
                first_lyt.texture_type.as_code().to_ascii_lowercase().replace('-', "_"),
                cols,
                rows
            );

            let (canvas, canvas_w, canvas_h, gutter_px, mask_mode, ar_label, cells) =
                if tier == PackTier::Wide169 {
                    let (cv, cw, ch, mm, cell) =
                        pack_widescreen_169(first_lyt, chunk_imgs[0], scale);
                    let ar = if first_lyt.display_aspect.as_deref() == Some("4:3") {
                        "16:9".to_string()
                    } else {
                        closest_supported_aspect(cw, ch).0.to_string()
                    };
                    (cv, cw, ch, 0, Some(mm), ar, vec![cell])
                } else if tier == PackTier::Single1x1 {
                    let (cv, cw, ch, mm, ar, cell) =
                        pack_single_native(first_lyt, chunk_imgs[0], chroma, scale, None);
                    (cv, cw, ch, 0, mm, ar, vec![cell])
                } else {
                    let (cv, cw, ch, g, mm, cs) = pack_grid_1024(
                        chunk,
                        layouts,
                        &loaded_imgs,
                        tier,
                        chroma,
                        scale,
                        anchor_img.filter(|_| use_grid_anchor),
                    );
                    (cv, cw, ch, g, mm, "1:1".to_string(), cs)
                };

            let input_png = inputs_dir.join(format!("{atlas_id}.png"));
            canvas
                .save(&input_png)
                .with_context(|| format!("saving atlas input {}", input_png.display()))?;

            let (pal_hex, mean_l) = extract_dominant_palette_hex(&chunk_imgs, 6, DEFAULT_ATST_CUTOFF);
            let single_anchor = (cap == 1).then_some(anchor_path.as_deref()).flatten();
            let prompt = build_upscale_prompt_rich(
                game_name,
                first_lyt.texture_type,
                first_lyt.upscale_engine,
                cols,
                rows,
                chroma,
                mask_mode,
                Some(&ar_label),
                &pal_hex,
                mean_l,
                use_grid_anchor,
                single_anchor,
                None,
                opts.target_lang,
                style_anchors,
                chunk,
                layouts,
                &input_png,
            );
            let cache_key = compute_atlas_cache_key(
                &input_png,
                &prompt,
                chroma,
                scale,
                opts.target_lang,
                Some(&ar_label),
                opts.image_size.as_deref(),
                single_anchor,
            )?;
            let (cached_hit, status, expected_raw_output) =
                resolve_cache_slot(existing_cache, &cache_key, &raw_out_dir, &atlas_id);

            atlas_jobs.push(AtlasJob {
                atlas_id,
                wave_index: 0,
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
                anchor_png: single_anchor.map(str::to_string),
                series_id: series_opt.map(str::to_string),
                aspect_ratio: Some(ar_label),
                image_size: opts.image_size.clone(),
                mask_mode,
                color_lock: opts.color_lock,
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
        let progress_path = waves_dir.join(format!("wave_{wave_num:02}_progress.json"));
        let script_src = render_run_workflow_wave_script_chunked(
            game_slug,
            wave_num,
            &wave_jobs,
            chunk_size,
            Some(&progress_path),
        );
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
        sdf_font_layouts,
        sprites_layouts,
        skipped_3d_layouts,
        exact_hash_dedup_saved: exact_dedup_saved,
        clut_variants_saved,
        nb3_atlas_jobs_total: atlas_jobs.len(),
        macro_tile_jobs,
        nb3_cached_hits,
        nb3_calls_needed,
        calls_saved_vs_naive_pct: (calls_saved_pct * 10.0).round() / 10.0,
        target_runtime: opts.target_runtime,
        color_lock: opts.color_lock,
        series_groups,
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

fn infer_series_stem(lyt: &TextureLayout, rep_tex: Option<&TextureRecord>) -> Option<String> {
    let raw = rep_tex.map(|t| t.source_path.as_str()).unwrap_or(&lyt.description);
    let clean = raw.split('@').next().unwrap_or(raw).replace('\\', "/");
    let p = Path::new(&clean);
    let dir = p
        .parent()
        .map(|d| d.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let stem = p
        .file_stem()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())?;
    let mut norm = String::with_capacity(stem.len());
    let mut prev_digit = false;
    let mut had_digit = false;
    for ch in stem.chars() {
        if ch.is_ascii_digit() {
            had_digit = true;
            if !prev_digit {
                norm.push('#');
                prev_digit = true;
            }
        } else {
            prev_digit = false;
            norm.push(ch);
        }
    }
    if !had_digit && dir.is_empty() {
        return None;
    }
    Some(format!(
        "{}/{}@{}x{}@{}",
        dir.trim_matches('/'),
        norm.trim_matches('_'),
        lyt.width,
        lyt.height,
        lyt.texture_type.as_code().to_ascii_lowercase()
    ))
}

#[allow(clippy::too_many_arguments)]
fn compute_atlas_cache_key(
    input_png: &Path,
    prompt: &str,
    chroma: ChromaMode,
    scale: u32,
    lang: TargetLang,
    aspect_ratio: Option<&str>,
    image_size: Option<&str>,
    anchor_png: Option<&str>,
) -> Result<String> {
    let input_bytes = fs::read(input_png)?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(&input_bytes);
    hasher.update(b"\nPROMPT:\n");
    hasher.update(prompt.as_bytes());
    hasher.update(
        format!(
            "\nMODE:{}:SCALE:{}:LANG:{}:AR:{}:SZ:{}",
            chroma.as_str(),
            scale,
            lang.as_str(),
            aspect_ratio.unwrap_or(""),
            image_size.unwrap_or("")
        )
        .as_bytes(),
    );
    if let Some(ap) = anchor_png
        && let Ok(ab) = fs::read(ap)
    {
        hasher.update(b"\nANCHOR:\n");
        hasher.update(&ab);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

fn resolve_cache_slot(
    existing_cache: &BTreeMap<String, Nb3CacheEntry>,
    cache_key: &str,
    raw_out_dir: &Path,
    atlas_id: &str,
) -> (bool, String, String) {
    if let Some(entry) = existing_cache
        .get(cache_key)
        .filter(|e| Path::new(&e.raw_output_path).exists())
    {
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
    }
}

fn split_axis_macro(len: u32, max_tile: u32, overlap: u32) -> Vec<(u32, u32, u32, u32)> {
    if len <= max_tile {
        return vec![(0, len, 0, 0)];
    }
    let ov = overlap.min(max_tile / 3).max(8);
    let step = max_tile.saturating_sub(ov).max(32);
    let count = 1 + len.saturating_sub(max_tile).div_ceil(step);
    let max_start = len - max_tile;
    let mut starts = Vec::with_capacity(count as usize);
    for i in 0..count {
        let s = if count <= 1 {
            0
        } else {
            ((i as u64 * max_start as u64) / (count - 1) as u64) as u32
        };
        starts.push(s);
    }
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..starts.len() {
        let x = starts[i];
        let ov_l = if i > 0 { (starts[i - 1] + max_tile).saturating_sub(x) } else { 0 };
        let ov_r = if i + 1 < starts.len() { (x + max_tile).saturating_sub(starts[i + 1]) } else { 0 };
        out.push((x, max_tile.min(len - x), ov_l, ov_r));
    }
    out
}

fn compute_macro_regions(w: u32, h: u32, max_tile: u32, overlap: u32) -> Vec<MacroRegion> {
    let xs = split_axis_macro(w, max_tile, overlap);
    let ys = split_axis_macro(h, max_tile, overlap);
    let total = (xs.len() * ys.len()) as u16;
    let mut regions = Vec::with_capacity(total as usize);
    let mut idx = 0u16;
    for &(y, rh, ov_t, ov_b) in &ys {
        for &(x, rw, ov_l, ov_r) in &xs {
            regions.push(MacroRegion {
                x,
                y,
                w: rw,
                h: rh,
                ov_l,
                ov_r,
                ov_t,
                ov_b,
                index: idx,
                total,
            });
            idx += 1;
        }
    }
    regions
}

fn closest_supported_aspect(w: u32, h: u32) -> (&'static str, f32) {
    const RATIOS: [(&str, f32); 10] = [
        ("1:1", 1.0),
        ("5:4", 1.25),
        ("4:5", 0.8),
        ("4:3", 4.0 / 3.0),
        ("3:4", 0.75),
        ("3:2", 1.5),
        ("2:3", 2.0 / 3.0),
        ("16:9", 16.0 / 9.0),
        ("9:16", 9.0 / 16.0),
        ("21:9", 21.0 / 9.0),
    ];
    let src = w.max(1) as f32 / h.max(1) as f32;
    *RATIOS
        .iter()
        .min_by(|a, b| {
            (a.1.ln() - src.ln())
                .abs()
                .partial_cmp(&(b.1.ln() - src.ln()).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(&("1:1", 1.0))
}

fn choose_pre_filter(w: u32, h: u32, chroma: ChromaMode) -> imageops::FilterType {
    let m = w.max(h);
    if m <= 64 {
        imageops::FilterType::Nearest
    } else if chroma != ChromaMode::Opaque && m <= 128 {
        imageops::FilterType::Triangle
    } else {
        imageops::FilterType::Lanczos3
    }
}

/// Pack a single 1x1 texture (or macro-tile) into its closest native NB3 aspect ratio instead of
/// letterboxing non-square art inside black bars of a `1024x1024` square.
fn pack_single_native(
    lyt: &TextureLayout,
    src: &RgbaImage,
    chroma: ChromaMode,
    scale: u32,
    macro_region: Option<MacroRegion>,
) -> (RgbaImage, u32, u32, Option<ChromaMode>, String, AtlasCell) {
    let sw = src.width().max(1);
    let sh = src.height().max(1);
    let (ar_str, ar_val) = closest_supported_aspect(sw, sh);
    let (cw, ch) = if ar_val >= 1.0 {
        let w = ATLAS_CANVAS_SIZE;
        let h = ((w as f32) / ar_val).round().max(64.0) as u32;
        (w, h + (h % 2))
    } else {
        let h = ATLAS_CANVAS_SIZE;
        let w = ((h as f32) * ar_val).round().max(64.0) as u32;
        (w + (w % 2), h)
    };

    let src_ar = sw as f32 / sh as f32;
    let full_bleed = ((src_ar / ar_val) - 1.0).abs() <= 0.04;
    let (draw_w, draw_h, cx, cy, bg_rgb, mask_mode) = if full_bleed {
        (cw, ch, 0, 0, chroma.rgb(), None)
    } else {
        let s = (cw as f32 / sw as f32).min(ch as f32 / sh as f32);
        let dw = ((sw as f32) * s).round().clamp(1.0, cw as f32) as u32;
        let dh = ((sh as f32) * s).round().clamp(1.0, ch as f32) as u32;
        let (rgb, mm) = if chroma == ChromaMode::Opaque {
            let m = choose_solid_mask_mode(&[src]);
            (m.rgb(), Some(m))
        } else {
            (chroma.rgb(), None)
        };
        (dw, dh, (cw - dw) / 2, (ch - dh) / 2, rgb, mm)
    };

    let mut canvas = RgbaImage::from_pixel(cw, ch, Rgba([bg_rgb[0], bg_rgb[1], bg_rgb[2], 255]));
    let resized = imageops::resize(src, draw_w, draw_h, choose_pre_filter(sw, sh, chroma));
    let comp = composite_on_chroma(&resized, chroma);
    imageops::replace(&mut canvas, &comp, cx as i64, cy as i64);

    let (tw, th) = if let Some(ref mr) = macro_region {
        (mr.w * scale, mr.h * scale)
    } else {
        (lyt.width * scale, lyt.height * scale)
    };
    let cell = AtlasCell {
        layout_key: lyt.key.clone(),
        rep_texture_id: lyt.rep_texture_id.clone(),
        cell_x: cx,
        cell_y: cy,
        cell_w: draw_w,
        cell_h: draw_h,
        orig_w: lyt.width,
        orig_h: lyt.height,
        target_w: tw,
        target_h: th,
        is_widescreen: false,
        anchor_x: 0,
        wide_w: 0,
        is_anchor: false,
        macro_region,
        active_trim: None,
    };
    (canvas, cw, ch, mask_mode, ar_str.to_string(), cell)
}

#[allow(clippy::too_many_arguments)]
fn pack_grid_1024(
    chunk: &[usize],
    layouts: &[TextureLayout],
    loaded_imgs: &BTreeMap<usize, RgbaImage>,
    tier: PackTier,
    chroma: ChromaMode,
    scale: u32,
    anchor_img: Option<&RgbaImage>,
) -> (RgbaImage, u32, u32, u32, Option<ChromaMode>, Vec<AtlasCell>) {
    let (cols, rows) = tier.grid_dims();
    let chunk_refs: Vec<&RgbaImage> = chunk.iter().map(|i| &loaded_imgs[i]).collect();
    let (bg_rgb, gutter_mask) = if cols * rows > 1 && chroma == ChromaMode::Opaque {
        let m = choose_solid_mask_mode(&chunk_refs);
        (m.rgb(), Some(m))
    } else {
        (chroma.rgb(), None)
    };
    let mut canvas =
        RgbaImage::from_pixel(ATLAS_CANVAS_SIZE, ATLAS_CANVAS_SIZE, Rgba([bg_rgb[0], bg_rgb[1], bg_rgb[2], 255]));
    let cell_outer_w = ATLAS_CANVAS_SIZE / cols;
    let cell_outer_h = ATLAS_CANVAS_SIZE / rows;
    let gutter: u32 = if cols == 1 && rows == 1 {
        0
    } else {
        16.min(cell_outer_w / 6).min(cell_outer_h / 6).max(8)
    };

    let place_in_slot = |canvas: &mut RgbaImage, slot: usize, src: &RgbaImage| -> (u32, u32, u32, u32) {
        let col = (slot as u32) % cols;
        let row = (slot as u32) / cols;
        let slot_x = col * cell_outer_w;
        let slot_y = row * cell_outer_h;
        let max_inner_w = cell_outer_w.saturating_sub(gutter * 2).max(16);
        let max_inner_h = cell_outer_h.saturating_sub(gutter * 2).max(16);
        let sw = src.width().max(1);
        let sh = src.height().max(1);
        let (draw_w, draw_h, filter) = if sw.max(sh) <= 64 {
            let mul = (max_inner_w / sw).min(max_inner_h / sh).max(1);
            ((sw * mul).min(max_inner_w), (sh * mul).min(max_inner_h), imageops::FilterType::Nearest)
        } else {
            let s = (max_inner_w as f32 / sw as f32).min(max_inner_h as f32 / sh as f32);
            (
                ((sw as f32) * s).round().clamp(1.0, max_inner_w as f32) as u32,
                ((sh as f32) * s).round().clamp(1.0, max_inner_h as f32) as u32,
                choose_pre_filter(sw, sh, chroma),
            )
        };
        let resized = imageops::resize(src, draw_w, draw_h, filter);
        let comp = composite_on_chroma(&resized, chroma);
        let cx = slot_x + (cell_outer_w.saturating_sub(draw_w)) / 2;
        let cy = slot_y + (cell_outer_h.saturating_sub(draw_h)) / 2;
        imageops::replace(canvas, &comp, cx as i64, cy as i64);
        (cx, cy, draw_w, draw_h)
    };

    let mut cells = Vec::with_capacity(chunk.len() + usize::from(anchor_img.is_some()));
    let mut slot_offset = 0usize;
    if let Some(aimg) = anchor_img {
        let (cx, cy, dw, dh) = place_in_slot(&mut canvas, 0, aimg);
        cells.push(AtlasCell {
            layout_key: "__style_anchor__".into(),
            rep_texture_id: "__style_anchor__".into(),
            cell_x: cx,
            cell_y: cy,
            cell_w: dw,
            cell_h: dh,
            orig_w: aimg.width(),
            orig_h: aimg.height(),
            target_w: aimg.width(),
            target_h: aimg.height(),
            is_widescreen: false,
            anchor_x: 0,
            wide_w: 0,
            is_anchor: true,
            macro_region: None,
            active_trim: None,
        });
        slot_offset = 1;
    }

    for (i, &idx) in chunk.iter().enumerate() {
        let lyt = &layouts[idx];
        let src = &loaded_imgs[&idx];
        let (cx, cy, dw, dh) = place_in_slot(&mut canvas, i + slot_offset, src);
        cells.push(AtlasCell {
            layout_key: lyt.key.clone(),
            rep_texture_id: lyt.rep_texture_id.clone(),
            cell_x: cx,
            cell_y: cy,
            cell_w: dw,
            cell_h: dh,
            orig_w: lyt.width,
            orig_h: lyt.height,
            target_w: lyt.width * scale,
            target_h: lyt.height * scale,
            is_widescreen: false,
            anchor_x: 0,
            wide_w: 0,
            is_anchor: false,
            macro_region: None,
            active_trim: None,
        });
    }

    (canvas, ATLAS_CANVAS_SIZE, ATLAS_CANVAS_SIZE, gutter, gutter_mask, cells)
}

/// Build a 16:9 widescreen outpainting input canvas preserving the exact 4:3 center at `anchor_x`
/// with a **solid zero-conflict bright mask** in the left/right extension strips (matching
/// `prompts_e_tipos.md`), trimming inactive `alpha==0` padding (e.g. PS2 `y=448..511`) and
/// supporting anamorphic `display_aspect == "4:3"` textures (e.g. PS2 `512×512`).
fn pack_widescreen_169(
    lyt: &TextureLayout,
    src: &RgbaImage,
    scale: u32,
) -> (RgbaImage, u32, u32, ChromaMode, AtlasCell) {
    // Restrict 16:9 trim to vertical-only bands (`x=0, w=src.width()`) so horizontal `anchor_x`
    // stays 100% aligned with `lyt.anchor_x` even if a texture has asymmetric side transparency.
    let active_trim = detect_active_trim(src, DEFAULT_ATST_CUTOFF).and_then(|[_, ty, _, th]| {
        if ty == 0 && th == src.height() {
            None
        } else {
            Some([0, ty, src.width(), th])
        }
    });
    let owned_active;
    let active = if let Some([tx, ty, tw, th]) = active_trim {
        owned_active = imageops::crop_imm(src, tx, ty, tw, th).to_image();
        &owned_active
    } else {
        src
    };

    let is_anamorphic_43 = lyt.display_aspect.as_deref() == Some("4:3");
    let wide_w_1x = if lyt.wide_w > lyt.width {
        lyt.wide_w
    } else {
        let w = if is_anamorphic_43 {
            ((lyt.width as f32) * (4.0 / 3.0)).round() as u32
        } else {
            ((lyt.height as f32) * (16.0 / 9.0)).round() as u32
        };
        (w + (w % 2)).max(lyt.width + 2)
    };
    let anchor_x_1x = wide_w_1x.saturating_sub(lyt.width) / 2;

    let (cw, ch, center_w) = if is_anamorphic_43 {
        let ch = 768u32;
        let center_w = 1024u32;
        let cw = 1368u32;
        (cw, ch, center_w)
    } else {
        let in_scale = (1368.0 / wide_w_1x.max(1) as f32).clamp(1.0, 4.0);
        let cw = ((wide_w_1x as f32) * in_scale).round() as u32;
        let ch = ((active.height() as f32) * in_scale).round() as u32;
        let center_w = ((active.width() as f32) * in_scale).round() as u32;
        (cw + (cw % 2), ch + (ch % 2), center_w)
    };
    let ax = cw.saturating_sub(center_w) / 2;

    let mask_mode = choose_solid_mask_mode(&[active]);
    let [mr, mg, mb] = mask_mode.rgb();
    let mut canvas = RgbaImage::from_pixel(cw, ch, Rgba([mr, mg, mb, 255]));
    let center_up = imageops::resize(active, center_w, ch, imageops::FilterType::Lanczos3);
    let center_comp = composite_on_chroma(&center_up, mask_mode);
    imageops::replace(&mut canvas, &center_comp, ax as i64, 0);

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
        is_anchor: false,
        macro_region: None,
        active_trim,
    };

    (canvas, cw, ch, mask_mode, cell)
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
    let eng = chunk
        .first()
        .map(|&i| layouts[i].upscale_engine)
        .unwrap_or(UpscaleEngine::Nb3);
    build_upscale_prompt_rich(
        game_name,
        tex_type,
        eng,
        cols,
        rows,
        chroma,
        None,
        None,
        &[],
        0.5,
        false,
        None,
        None,
        target_lang,
        style_anchors,
        chunk,
        layouts,
        input_path,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_upscale_prompt_rich(
    game_name: &str,
    tex_type: TextureTypeId,
    engine: UpscaleEngine,
    cols: u32,
    rows: u32,
    chroma: ChromaMode,
    mask_mode: Option<ChromaMode>,
    aspect_ratio: Option<&str>,
    palette_hex: &[String],
    mean_lightness: f32,
    has_grid_anchor: bool,
    single_anchor_png: Option<&str>,
    macro_region: Option<&MacroRegion>,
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

    let palette_block = if palette_hex.is_empty() {
        String::new()
    } else {
        let pct = (mean_lightness * 100.0).round().clamp(0.0, 100.0) as u32;
        format!(
            "\n- PALETTE LOCK (dominant original hexes): {} (mean brightness ~{pct}%). Match these exact dark/mid/light values — do NOT auto-expose, warm/yellow, wash charcoal into white, or boost saturation.",
            palette_hex.join(", ")
        )
    };

    let in_str = input_path.to_string_lossy();
    let chroma_name = chroma.prompt_label();
    let gutter_name = if chroma == ChromaMode::Opaque {
        mask_mode.unwrap_or(ChromaMode::Magenta).prompt_label()
    } else {
        chroma_name
    };
    let ar_text = aspect_ratio.unwrap_or("1:1");

    // D. Packed Grid (2-up, 2x2, 2x4, 1x8, 3x3, 4x4) — now with real STYLE ANCHOR + per-cell text mapping!
    if cols * rows > 1 {
        let anchor_block = if has_grid_anchor {
            "\n- CRITICAL STYLE ANCHOR: Cell (col=1, row=1) is an ALREADY-APPROVED REFERENCE ANCHOR. Keep Cell (1,1) visually unchanged and copy its EXACT typeface, letter weight, outline, bevel, gradient, drop shadow, color temperature, and material finish VERBATIM to every remaining cell."
        } else {
            ""
        };
        let slot_offset = usize::from(has_grid_anchor);
        let mut cell_text_lines = Vec::new();
        for (i, &idx) in chunk.iter().enumerate() {
            let lyt = &layouts[idx];
            let slot = (i + slot_offset) as u32;
            let c = (slot % cols) + 1;
            let r = (slot / cols) + 1;
            if engine == UpscaleEngine::Nb3CleanPlate {
                cell_text_lines.push(format!(
                    "- Cell (col={c}, row={r}) [{}]: REMOVE all existing text cleanly; reconstruct seamless empty plate background.",
                    lyt.key
                ));
            } else if !lyt.source_text.trim().is_empty() {
                let dst = match target_lang {
                    TargetLang::En => lyt.translated_en.as_deref(),
                    TargetLang::PtBr => lyt.translated_pt_br.as_deref(),
                }
                .unwrap_or(&lyt.source_text)
                .trim();
                let src = lyt.source_text.trim().replace('\n', " / ");
                let dst_clean = dst.replace('\n', " / ");
                if src == dst_clean || engine != UpscaleEngine::Nb3Translated {
                    cell_text_lines.push(format!(
                        "- Cell (col={c}, row={r}) [{}]: Keep \"{src}\" crisp and spelled identically in exact position.",
                        lyt.key
                    ));
                } else {
                    cell_text_lines.push(format!(
                        "- Cell (col={c}, row={r}) [{}]: Replace \"{src}\" with \"{dst_clean}\" inside the exact same UV box.",
                        lyt.key
                    ));
                }
            }
        }
        let text_block = if cell_text_lines.is_empty() {
            String::new()
        } else {
            format!(
                "\nPER-CELL TEXT INSTRUCTIONS (identical font family, size, outline & bevel across all cells):\n{}",
                cell_text_lines.join("\n")
            )
        };
        let bg_rule = if chroma == ChromaMode::Opaque {
            format!(
                "Keep ALL gutters between cells SOLID, PURE, FLAT {gutter_name} with sharp rectangular cell borders (zero bleed into gutters); keep each cell's interior 100% opaque."
            )
        } else {
            format!(
                "Keep ALL gutters and transparent areas SOLID, PURE, FLAT {gutter_name} with zero glow, zero drop shadows, and zero color spill."
            )
        };
        return format!(
            "Edit/upscale the reference multi-sprite grid atlas for '{game_name}' at: {in_str}\n\
Output aspect ratio: {ar_text}.\n\
Task: Faithfully remaster and 4x HD upscale EVERY independent sprite inside this {cols}x{rows} grid.\n\
Strict grid-packing rules:\n\
- CRITICAL: This image is a fixed {cols}x{rows} sprite grid separated by solid {gutter_name} gutters. Each cell contains an independent UV-mapped game texture that will be sliced back by exact pixel coordinates.\n\
- Preserve 100% of the EXACT position, silhouette, scale, and margins of EVERY sprite inside its own cell. NEVER bleed across cell boundaries, NEVER merge neighboring sprites, NEVER move a sprite toward the center.\n\
- {bg_rule}{anchor_block}\n\
- Maintain STRICT color, brightness, and font-style consistency ({anchors}): preserve each sprite's EXACT original RGB hue and luminance and use IDENTICAL font family, stroke weight, outline, and bevel across every item in the same series.{palette_block}{text_block}{feedback_block}"
        );
    }

    let lyt = &layouts[chunk[0]];
    let single_anchor_block = if let Some(ap) = single_anchor_png {
        format!(
            "\n- SECOND REFERENCE IMAGE (STYLE ANCHOR) at: {ap} — copy its EXACT typeface, stroke weight, outline, bevel, gradient, shadow, and material finish verbatim while preserving the exact layout of the primary reference image."
        )
    } else {
        String::new()
    };
    let macro_block = if let Some(mr) = macro_region {
        let ov = mr.ov_l.max(mr.ov_r).max(mr.ov_t).max(mr.ov_b);
        format!(
            "\n- MACRO-TILE {}/{}: This image is ONE overlapping patch of a larger assembled background scene ({ov}px 1x overlap on shared edges). Keep exposure, color temperature, brushstroke scale, and contrast 100% uniform right up to all 4 edges — do NOT add vignette, border darkening, or edge framing!",
            mr.index + 1,
            mr.total
        )
    } else {
        String::new()
    };
    let letterbox_block = if tex_type != TextureTypeId::T1Wide169
        && let Some(mm) = mask_mode
    {
        format!(
            "\n- LOCKED PADDING BARS: The solid flat {} strips around the texture are empty aspect-ratio padding. Leave them 100% SOLID, FLAT, and UNTOUCHED — do NOT stretch the artwork into them, do NOT crop, and do NOT draw inside them.",
            mm.prompt_label()
        )
    } else {
        String::new()
    };

    if engine == UpscaleEngine::Nb3CleanPlate {
        let bg_rule = if chroma == ChromaMode::Opaque {
            "Preserve the exact original opaque background frame and margins.".to_string()
        } else {
            format!(
                "Keep transparent background areas SOLID, PURE, FLAT {chroma_name} with razor-sharp edges and zero glow/shadow/spill."
            )
        };
        return format!(
            "Edit/upscale and clean text from the reference game UI plate for '{game_name}' at: {in_str}\n\
Output aspect ratio: {ar_text}.\n\
Task: Faithfully 4x HD remaster this UI plate/button/frame AND cleanly REMOVE 100% of all existing text, letters, digits, and glyphs — seamlessly reconstructing the underlying metal, wood, stone, parchment, gradient, and ornamental filigree so a deterministic TrueType font can be rendered on top afterward.\n\
Strict game-texture rules:\n\
- Preserve 100% of the exact outer box, bevels, borders, symmetry, and UV coordinates (zero shifting, zero resizing).\n\
- Leave ZERO ghost letters, outlines, or drop shadows from the removed text.\n\
- {bg_rule}{single_anchor_block}{palette_block}{letterbox_block}{feedback_block}"
        );
    }

    match tex_type {
        // B. T1-Wide — 16:9 Outpainting (Recomp only) with solid zero-conflict mask + walkable-space invariant
        TextureTypeId::T1Wide169 => {
            let mm = mask_mode.unwrap_or(ChromaMode::Magenta);
            let mlabel = mm.prompt_label();
            format!(
                "Edit/outpaint and upscale the reference game scene for '{game_name}' at: {in_str}\n\
Output aspect ratio: 16:9 widescreen (high resolution, full-bleed, crisp detail).\n\
Task: Faithfully 4x HD remaster the central 4:3 artwork AND seamlessly outpaint ONLY the left and right solid bright {mlabel} vertical side bars so the artwork fills the entire 16:9 widescreen frame edge-to-edge.\n\
Strict rules:\n\
- CRITICAL OUTPAINT MASK: The solid bright {mlabel} strips on the far left and far right are EMPTY extension zones. Completely replace 100% of those {mlabel} strips by naturally extending the environment outward to the left and right borders. Leave ZERO {mlabel} pixels anywhere, ZERO black pillarboxes, and ZERO borders.\n\
- CRITICAL SEAM PREVENTION: Do NOT place vertical wooden posts, pillars, wall dividers, dark frames, or abrupt light-to-dark vertical cutoffs along the old left and right 4:3 boundary lines; smoothly and continuously blend lighting, architecture, sky, horizon, and foreground surfaces straight across those transitions.\n\
- CRITICAL: Keep everything inside the original central 4:3 region 100% pixel-aligned in the exact same position, scale, and framing — do NOT shift, zoom, crop, or alter characters, horizon line, or focal elements in the center.\n\
- GAMEPLAY & WALKABLE SPACE (PRE-RENDERED SCENARIOS): Strictly respect the exact walkable area where the character can move in the original scene. Do NOT make exits, entrances, doorways, paths, or dead-ends wider, larger, or look more distant than the original — outpainted left/right wings must NEVER extend walkable floor/paths or invent fake exits, doors, or corridors (continue ONLY closed non-walkable walls, cliffs, foliage, pillars, or solid boundary scenery).\n\
- Extend the left and right margins naturally continuing the exact environment, architecture, lighting, brushwork, color grading ({anchors}), and grain of the original art.\n\
- Zero visible seams at the left/right boundaries, zero black bars, zero invented text or UI.{palette_block}{feedback_block}"
            )
        }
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
                    if s.trim() == d.trim() {
                        mapping_lines.push(format!("- Keep \"{}\" exact and crisp", s.trim()));
                    } else {
                        mapping_lines.push(format!("- Replace \"{}\" with \"{}\"", s.trim(), d.trim()));
                    }
                }
            } else {
                mapping_lines.push(format!(
                    "- Replace \"{}\" with \"{}\"",
                    lyt.source_text.replace('\n', " / ").trim(),
                    dst_text.replace('\n', " / ").trim()
                ));
            }
            let bg_rule = if chroma == ChromaMode::Opaque {
                "Full-bleed framing preserving the exact original opaque background texture.".to_string()
            } else {
                format!(
                    "Keep the background SOLID, PURE, FLAT {chroma_name} everywhere it is transparent in the reference, with clean sharp edges and zero color spill."
                )
            };

            format!(
                "Edit/upscale the reference game UI button atlas for '{game_name}' at: {in_str}\n\
Output aspect ratio: {ar_text}.\n\
Task: Faithfully 4x HD remaster this game UI atlas into {lang_name} AND replace ONLY the listed source labels with the exact target-language text inside the EXACT same button shapes and UV bounding boxes:\n\
{mappings}\n\
- Keep all existing digits and symbols ultra-crisp, solid, high-contrast, and in their exact pixel positions.\n\
Strict game-texture rules:\n\
- Preserve 100% of the exact button boxes, metallic bevels, ornamental dividers, and UV coordinates — nothing may shift or touch box edges (keep safe inner padding).\n\
- Match the original typography weight, engraved/embossed shading, and EXACT original RGB hue/luminance ({anchors}) across every button in the series (never shift silver to gold or brighten dark metallic bars; text integrates organically with no hollow/washed-out letters).{single_anchor_block}\n\
- {bg_rule}{palette_block}{letterbox_block}{feedback_block}",
                lang_name = target_lang.display_name(),
                mappings = mapping_lines.join("\n")
            )
        }
        // C. T2 / T3 — UI Frames, Ornaments, Icons (Chroma-key or opaque plate)
        TextureTypeId::T2UiFrame | TextureTypeId::T3SmallIcon => {
            let chroma_line = if chroma == ChromaMode::Opaque {
                "Full-bleed framing preserving the exact original opaque UI background texture.".to_string()
            } else {
                format!(
                    "Keep the background SOLID, PURE, FLAT CHROMA {chroma_name} everywhere it appears in the reference — NO drop shadows, NO glow, NO fog, NO color spill onto the chroma background, with razor-sharp clean edges for alpha extraction."
                )
            };
            format!(
                "Edit/upscale the reference game UI sprite for '{game_name}' at: {in_str}\n\
Output aspect ratio: {ar_text}.\n\
Task: Faithfully remaster and 4x HD upscale this game UI frame / icon sprite.\n\
Strict game-texture rules:\n\
- Preserve 100% of the EXACT UV position, bounding box, silhouette, symmetry, and proportions of every piece. Zero shifting, zero resizing, zero extra elements.\n\
- {chroma_line}\n\
- Enhance material detail (engraved metal, wood, stone, parchment, bevels; {anchors}) strictly matching the original shading, hue, luminance, and series consistency.{single_anchor_block}{palette_block}{letterbox_block}{macro_block}{feedback_block}"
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
            let framing_line = if letterbox_block.is_empty() {
                "Full-bleed framing with zero added borders or watermarks."
            } else {
                "Keep the texture centered inside its locked solid padding bars with zero distortion or watermarks."
            };
            format!(
                "Edit/upscale the reference game texture for '{game_name}' at: {in_str}\n\
Output aspect ratio: {ar_text} (crisp high-resolution output).\n\
Task: Faithfully remaster and 4x HD upscale this classic game illustration / texture.\n\
Strict game-texture rules:\n\
- Preserve 100% of the exact pixel-aligned layout, borders, framing, proportions, silhouettes, and any existing labels in their EXACT original coordinates (UV-mapped game texture: zero shifting, zero cropping, zero reframing).\n\
- Enhance crisp hand-inked details, brushwork, materials, and lighting faithfully preserving the original RGB colors, brightness, and art direction ({anchors}); match font family and weight across series items. Do NOT invent new objects or alter spellings.\n\
- {framing_line}{chroma_extra}{single_anchor_block}{palette_block}{letterbox_block}{macro_block}{feedback_block}"
            )
        }
    }
}

/// Generate a ready-to-run Antigravity `run_workflow` Python script (default chunk_size=10).
pub fn render_run_workflow_wave_script(
    game_slug: &str,
    wave_index: u32,
    jobs: &[&AtlasJob],
) -> String {
    render_run_workflow_wave_script_chunked(game_slug, wave_index, jobs, DEFAULT_WAVE_SIZE, None)
}

/// Fault-tolerant, checkpointed Antigravity `run_workflow` wave script:
/// - Wraps each job in `try/except` so 1 failed NB3 call NEVER cancels sibling jobs in `parallel()`.
/// - Processes large waves (up to 50 jobs) in internal chunks of `chunk_size` (1..=12), saving
///   `progress_path` JSON after each chunk and skipping already-saved `ok` files on retry.
/// - Passes secondary `anchor_png` style reference when present.
pub fn render_run_workflow_wave_script_chunked(
    game_slug: &str,
    wave_index: u32,
    jobs: &[&AtlasJob],
    chunk_size: usize,
    progress_path: Option<&Path>,
) -> String {
    let cs = chunk_size.clamp(1, 12);
    let mut items_py = String::new();
    for job in jobs {
        let id_j = serde_json::to_string(&job.atlas_id).unwrap_or_else(|_| "\"\"".into());
        let in_j = serde_json::to_string(&job.input_png).unwrap_or_else(|_| "\"\"".into());
        let anchor_j = serde_json::to_string(&job.anchor_png).unwrap_or_else(|_| "null".into());
        let prompt_j = serde_json::to_string(&job.prompt).unwrap_or_else(|_| "\"\"".into());
        items_py.push_str(&format!(
            "    {{\"atlas_id\": {id_j}, \"input_png\": {in_j}, \"anchor_png\": {anchor_j}, \"prompt\": {prompt_j}}},\n"
        ));
    }
    let prog_j = progress_path
        .map(|p| serde_json::to_string(&p.to_string_lossy().into_owned()).unwrap_or_else(|_| "null".into()))
        .unwrap_or_else(|| "null".into());

    format!(
        r#"# Auto-generated by gametrans (upscale-nanobanana wave orchestrator: 1 wakeup/wave, chunked + checkpointed)
# Execute via Antigravity `run_workflow(ScriptPath=...)`, then pass `results` (status=="ok") to `tex_upscale_ingest`.
import json, os

GAME_SLUG = {slug}
WAVE_INDEX = {wave_index}
CHUNK_SIZE = {cs}
PROGRESS_PATH = json.loads({prog_lit})
JOBS = json.loads({jobs_lit})

SCHEMA = {{
    "type": "object",
    "properties": {{
        "atlas_id": {{"type": "string"}},
        "output_path": {{"type": "string"}},
        "status": {{"type": "string"}}
    }},
    "required": ["atlas_id", "output_path", "status"]
}}

saved = {{}}
if PROGRESS_PATH and os.path.exists(PROGRESS_PATH):
    try:
        for row in json.load(open(PROGRESS_PATH, "r", encoding="utf-8")):
            if row.get("status") == "ok" and row.get("output_path") and os.path.exists(row["output_path"]):
                saved[row["atlas_id"]] = row
    except Exception:
        saved = {{}}

async def run_job(job):
    aid = job["atlas_id"]
    if aid in saved:
        return saved[aid]
    ref_line = f"Read the reference image at {{job['input_png']}}"
    if job.get("anchor_png"):
        ref_line += f" AND the approved style-anchor reference at {{job['anchor_png']}}"
    try:
        return await agent(
            prompt=(
                ref_line + " and execute this edit/upscale task:\n"
                + job["prompt"]
                + "\nSave the generated image and call finish with ONLY JSON: atlas_id=\""
                + aid
                + "\", output_path=<saved image absolute path>, status=\"ok\"."
            ),
            schema=SCHEMA,
            role=f"NB3 {{aid}}",
            type_name="image-generator",
        )
    except Exception as exc:
        log(f"WARN {{aid}} failed: {{exc}}")
        return {{"atlas_id": aid, "output_path": "", "status": "error", "error": str(exc)}}

phase(f"NB3 Wave {{WAVE_INDEX}} ({{len(JOBS)}} atlas calls, chunks of {{CHUNK_SIZE}})")
completed_now = 0
for start in range(0, len(JOBS), CHUNK_SIZE):
    batch = [j for j in JOBS[start:start + CHUNK_SIZE] if j["atlas_id"] not in saved]
    if not batch:
        continue
    chunk_res = await parallel(batch, run_job)
    for row in chunk_res:
        if row.get("status") == "ok" and row.get("output_path"):
            saved[row["atlas_id"]] = row
            completed_now += 1
        elif row.get("atlas_id") not in saved:
            saved[row["atlas_id"]] = row
    if PROGRESS_PATH:
        os.makedirs(os.path.dirname(PROGRESS_PATH) or ".", exist_ok=True)
        with open(PROGRESS_PATH, "w", encoding="utf-8") as fh:
            json.dump(list(saved.values()), fh, indent=2)

results = [saved.get(j["atlas_id"], {{"atlas_id": j["atlas_id"], "output_path": "", "status": "missing"}}) for j in JOBS]
ok_results = [r for r in results if r.get("status") == "ok" and r.get("output_path")]
print(json.dumps({{
    "game_slug": GAME_SLUG,
    "wave_index": WAVE_INDEX,
    "completed_now": completed_now,
    "total_saved": len(ok_results),
    "total_jobs": len(JOBS),
    "errors": [r for r in results if r.get("status") != "ok"],
    "results": ok_results,
    "progress_path": PROGRESS_PATH,
}}))
"#,
        slug = serde_json::to_string(game_slug).unwrap_or_else(|_| "\"game\"".into()),
        prog_lit = serde_json::to_string(&prog_j).unwrap_or_else(|_| "\"null\"".into()),
        jobs_lit = serde_json::to_string(&format!("[\n{}]", items_py.trim_end().trim_end_matches(',')))
            .unwrap_or_else(|_| "\"[]\"".into()),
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
        ..Default::default()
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

pub fn unpack_and_qa_atlas(
    job: &AtlasJob,
    raw_output_path: &Path,
    layouts: &mut [TextureLayout],
    out_dir: &Path,
    prop_dir: &Path,
    uv_diff_dir: &Path,
) -> Result<Vec<IngestedCellResult>> {
    unpack_and_qa_atlas_with_opts(
        job,
        raw_output_path,
        layouts,
        out_dir,
        prop_dir,
        uv_diff_dir,
        &out_dir.join("macro_parts"),
        None,
    )
}

fn classify_combined_qa_status(qa: &UvQaMetrics, relaxed_text: bool) -> String {
    let de = qa.color_delta_e.unwrap_or(0.0);
    let lb = qa.luma_bias.unwrap_or(0.0).abs();
    let sj = qa.seam_jump.unwrap_or(1.0);
    let mad = qa.center_mad_169.unwrap_or(0.0);
    let (de_insp, de_alert) = if relaxed_text { (14.0, 22.0) } else { (10.0, 16.0) };
    if qa.uv_iou < 0.85
        || qa.bbox_shift_pct > 2.5
        || qa.atst_noise_pixels > 0
        || qa.mask_residue_px > 0
        || mad > 18.0
        || de > de_alert
        || lb > 14.0
        || sj > 3.2
    {
        "alert".to_string()
    } else if qa.uv_iou < 0.90
        || qa.bbox_shift_pct > 2.0
        || qa.chroma_residue_pixels > 0
        || mad > 12.0
        || de > de_insp
        || lb > 9.0
        || sj > 2.4
    {
        "inspect".to_string()
    } else {
        "ok".to_string()
    }
}

/// Summary returned by direct whole-layout upscaled PNG ingestion.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DirectLayoutIngestReport {
    pub cells: Vec<IngestedCellResult>,
    pub skipped_approved: Vec<String>,
}

/// Apply OKLab color lock, ATST/bleed hygiene (when transparent), and UV/color QA metrics.
#[allow(clippy::too_many_arguments)]
fn apply_color_lock_and_qa(
    lyt: &TextureLayout,
    orig_1x: &RgbaImage,
    upscaled: &RgbaImage,
    scale: u32,
    chroma_mode: ChromaMode,
    lock_mode: ColorLockMode,
    is_translated: bool,
    aligned_dx: i32,
    aligned_dy: i32,
    seam_jump: Option<f32>,
    uv_diff_dir: &Path,
) -> Result<(RgbaImage, UvQaMetrics)> {
    let (mut locked, cqa) = apply_color_lock(
        orig_1x,
        upscaled,
        lock_mode,
        is_translated,
        scale,
        false,
        0,
        0,
        DEFAULT_ATST_CUTOFF,
    );
    let has_alpha = lyt.has_alpha || chroma_mode != ChromaMode::Opaque;
    if has_alpha {
        enforce_atst_cutoff(&mut locked, DEFAULT_ATST_CUTOFF);
        bleed_alpha_rgb(&mut locked, 4);
    }
    let diff_path = uv_diff_dir.join(format!("{}_uv_diff.png", lyt.key));
    let mut qa = measure_uv_qa(
        orig_1x,
        &locked,
        chroma_mode,
        if chroma_mode != ChromaMode::Opaque {
            Some(diff_path.as_path())
        } else {
            None
        },
    )?;
    qa.color_delta_e = Some(cqa.delta_e);
    qa.color_delta_e_raw = Some(cqa.delta_e_raw);
    qa.luma_bias = Some(cqa.luma_bias);
    qa.chroma_ratio = Some(cqa.chroma_ratio);
    qa.seam_jump = seam_jump;
    qa.aligned_dx = aligned_dx;
    qa.aligned_dy = aligned_dy;
    qa.color_locked = cqa.applied;
    qa.status = classify_combined_qa_status(&qa, is_translated);
    Ok((locked, qa))
}

/// Save finalized texture, propagate CLUT variants preserving HD luminance, and update `TextureLayout`.
#[allow(clippy::too_many_arguments)]
fn save_and_record_upscaled_layout(
    lyt: &mut TextureLayout,
    orig_1x: &RgbaImage,
    final_img: &RgbaImage,
    qa: UvQaMetrics,
    target_lang: TargetLang,
    chroma_mode: ChromaMode,
    font_label: &str,
    out_dir: &Path,
    prop_dir: &Path,
) -> Result<IngestedCellResult> {
    let round = lyt.round_for(target_lang);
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
                let mut p_img = propagate_clut_variant(orig_1x, &ov_rgba, final_img);
                if lyt.has_alpha || chroma_mode != ChromaMode::Opaque {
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
    lyt.translated_paths.insert(target_lang, path_str.clone());
    if let Some(ref mut ts) = lyt.tile_assembly {
        ts.assembled_trans_path = Some(path_str.clone());
    }
    lyt.font_used = font_label.to_string();
    lyt.review_status = LayoutReviewStatus::Pending;
    lyt.review_status_by_lang
        .insert(target_lang, LayoutReviewStatus::Pending);
    lyt.propagated_variants = prop_paths.clone();
    lyt.propagated_variants_by_lang
        .insert(target_lang, prop_paths.clone());
    lyt.uv_qa_by_lang.insert(target_lang, qa.clone());

    Ok(IngestedCellResult {
        layout_key: lyt.key.clone(),
        output_png: path_str,
        width: final_img.width(),
        height: final_img.height(),
        propagated_variants: prop_paths.len(),
        qa,
    })
}

/// Deterministic 0-token ingestion of whole-layout upscaled PNGs (e.g. from local GPU or Colab),
/// bypassing atlas chroma packing while running identical color-lock, ATST, UV QA, and CLUT propagation.
#[allow(clippy::too_many_arguments)]
pub fn ingest_direct_layouts(
    layouts: &mut [TextureLayout],
    items: &[(String, PathBuf)],
    target_lang: TargetLang,
    scale: u32,
    force_reingest: bool,
    color_lock_override: Option<ColorLockMode>,
    model_label: &str,
    out_dir: &Path,
    prop_dir: &Path,
    uv_diff_dir: &Path,
) -> Result<DirectLayoutIngestReport> {
    if !(1..=8).contains(&scale) {
        return Err(anyhow!("invalid scale {scale}: expected 1..=8"));
    }
    fs::create_dir_all(out_dir)?;
    fs::create_dir_all(prop_dir)?;
    fs::create_dir_all(uv_diff_dir)?;

    let lock_mode = color_lock_override.unwrap_or(ColorLockMode::Auto);
    let deduped: BTreeMap<&str, &PathBuf> = items
        .iter()
        .map(|(k, p)| (k.as_str(), p))
        .collect();
    let key_to_idx: HashMap<&str, usize> = layouts
        .iter()
        .enumerate()
        .map(|(i, l)| (l.key.as_str(), i))
        .collect();

    let mut skipped_approved = Vec::new();
    let mut work: Vec<(usize, TextureLayout, PathBuf)> = Vec::new();
    for (k, p) in deduped {
        let Some(&idx) = key_to_idx.get(k) else {
            return Err(anyhow!("layout '{k}' not found in project.redb"));
        };
        if !force_reingest && layouts[idx].review_status_for(target_lang) == LayoutReviewStatus::Approved {
            skipped_approved.push(k.to_string());
            continue;
        }
        work.push((idx, layouts[idx].clone(), p.clone()));
    }

    let processed: Vec<(usize, TextureLayout, IngestedCellResult)> = work
        .into_par_iter()
        .map(|(idx, mut lyt, src_path)| {
            let orig_path = layout_source_path(&lyt).to_string();
            let orig_1x = image::open(&orig_path)
                .with_context(|| format!("opening original 1x {orig_path}"))?
                .to_rgba8();
            let raw_up = image::open(&src_path)
                .with_context(|| format!("opening upscaled layout {}", src_path.display()))?
                .to_rgba8();
            let ow = orig_1x.width();
            let oh = orig_1x.height();
            let aspect_up = raw_up.width() as f32 / raw_up.height().max(1) as f32;
            let aspect_orig = ow as f32 / oh.max(1) as f32;
            let ratio = aspect_up / aspect_orig.max(1e-6);
            let wide_ratio = lyt.wide_w as f32 / ow.max(1) as f32;
            let is_wide_169 = lyt.is_169_outpaint
                && lyt.wide_w > ow
                && (ratio - wide_ratio).abs() < (ratio - 1.0).abs();

            let (tw, th) = if is_wide_169 {
                (
                    lyt.wide_w
                        .checked_mul(scale)
                        .ok_or_else(|| anyhow!("width overflow scaling layout '{}'", lyt.key))?
                        .max(1),
                    oh.checked_mul(scale)
                        .ok_or_else(|| anyhow!("height overflow scaling layout '{}'", lyt.key))?
                        .max(1),
                )
            } else {
                // Prevent native-aspect Colab/local upscales from being stretched to 16:9 on Recomp export.
                lyt.is_169_outpaint = false;
                lyt.wide_w = 0;
                lyt.anchor_x = 0;
                if lyt.texture_type == TextureTypeId::T1Wide169 {
                    lyt.texture_type = TextureTypeId::T1Art;
                }
                (
                    ow.checked_mul(scale)
                        .ok_or_else(|| anyhow!("width overflow scaling layout '{}'", lyt.key))?
                        .max(1),
                    oh.checked_mul(scale)
                        .ok_or_else(|| anyhow!("height overflow scaling layout '{}'", lyt.key))?
                        .max(1),
                )
            };
            let upscaled = if raw_up.width() != tw || raw_up.height() != th {
                imageops::resize(&raw_up, tw, th, imageops::FilterType::Lanczos3)
            } else {
                raw_up
            };
            let has_trans = lyt.has_alpha || orig_1x.pixels().any(|p| p[3] < 250);
            let chroma_mode = if has_trans {
                ChromaMode::Luma
            } else {
                ChromaMode::Opaque
            };
            let (final_img, qa) = if is_wide_169 {
                let cw_px = ow * scale;
                let ax_px = (lyt.anchor_x * scale).min(tw.saturating_sub(cw_px));
                let (mut locked, cqa) = apply_color_lock(
                    &orig_1x,
                    &upscaled,
                    lock_mode,
                    false,
                    scale,
                    true,
                    ax_px,
                    cw_px,
                    DEFAULT_ATST_CUTOFF,
                );
                if has_trans {
                    enforce_atst_cutoff(&mut locked, DEFAULT_ATST_CUTOFF);
                    bleed_alpha_rgb(&mut locked, 4);
                }
                let seam_jump = measure_seam_jump_vertical(&locked, ax_px)
                    .max(measure_seam_jump_vertical(&locked, ax_px + cw_px));
                let mut qa = UvQaMetrics {
                    uv_iou: 1.0,
                    bbox_shift_pct: 0.0,
                    atst_noise_pixels: 0,
                    chroma_residue_pixels: 0,
                    status: String::new(),
                    uv_diff_path: None,
                    center_mad_169: None,
                    color_delta_e: Some(cqa.delta_e),
                    color_delta_e_raw: Some(cqa.delta_e_raw),
                    luma_bias: Some(cqa.luma_bias),
                    chroma_ratio: Some(cqa.chroma_ratio),
                    mask_residue_px: 0,
                    seam_jump: Some(seam_jump),
                    aligned_dx: 0,
                    aligned_dy: 0,
                    color_locked: cqa.applied,
                };
                qa.status = classify_combined_qa_status(&qa, false);
                (locked, qa)
            } else {
                apply_color_lock_and_qa(
                    &lyt,
                    &orig_1x,
                    &upscaled,
                    scale,
                    chroma_mode,
                    lock_mode,
                    false,
                    0,
                    0,
                    None,
                    uv_diff_dir,
                )?
            };
            let font_label = format!("{model_label} ({})", lyt.texture_type.as_code());
            let cell_res = save_and_record_upscaled_layout(
                &mut lyt,
                &orig_1x,
                &final_img,
                qa,
                target_lang,
                chroma_mode,
                &font_label,
                out_dir,
                prop_dir,
            )?;
            Ok((idx, lyt, cell_res))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut cells = Vec::with_capacity(processed.len());
    for (idx, updated_lyt, cell_res) in processed {
        layouts[idx] = updated_lyt;
        cells.push(cell_res);
    }

    Ok(DirectLayoutIngestReport {
        cells,
        skipped_approved,
    })
}

/// Deterministic 0-token post-processing of a completed NB3 atlas output:
/// 1. Edge-only chroma despill + strict ATST cutoff (`extract_rgba_clean`)
/// 2. Optional SAD shift alignment within gutter (`detect_shift_and_crop`)
/// 3. Slicing & exact resize (plus overlapping macro-tile cosine-feather stitching when all parts arrive)
/// 4. OKLab `apply_color_lock` (preserving high-frequency HD detail; 0-quota tunable via `color_lock_override`)
/// 5. Combined QA (`UV IoU`, `shift`, `ΔE`, `ΔL`, `mask_residue_px`, `seam_jump`, `center_mad_169`)
/// 6. CLUT variant propagation AFTER color-lock so all variants inherit corrected colors!
#[allow(clippy::too_many_arguments)]
pub fn unpack_and_qa_atlas_with_opts(
    job: &AtlasJob,
    raw_output_path: &Path,
    layouts: &mut [TextureLayout],
    out_dir: &Path,
    prop_dir: &Path,
    uv_diff_dir: &Path,
    macro_dir: &Path,
    color_lock_override: Option<ColorLockMode>,
) -> Result<Vec<IngestedCellResult>> {
    let raw_img = image::open(raw_output_path)
        .with_context(|| format!("opening raw NB3 output {}", raw_output_path.display()))?
        .to_rgba8();

    let is_widescreen_job = job.cells.iter().any(|c| c.is_widescreen);
    let clean_canvas = if is_widescreen_job {
        raw_img
    } else {
        extract_rgba_clean(&raw_img, job.chroma_mode, DEFAULT_ATST_CUTOFF)
    };
    let scale_x = clean_canvas.width() as f32 / job.canvas_w.max(1) as f32;
    let scale_y = clean_canvas.height() as f32 / job.canvas_h.max(1) as f32;
    let lock_mode = color_lock_override.unwrap_or(job.color_lock);
    let is_translated = matches!(
        job.engine,
        UpscaleEngine::Nb3Translated | UpscaleEngine::Nb3CleanPlate
    );

    fs::create_dir_all(out_dir)?;
    fs::create_dir_all(prop_dir)?;
    fs::create_dir_all(uv_diff_dir)?;

    let mut results = Vec::with_capacity(job.cells.len());

    for cell in &job.cells {
        if cell.is_anchor {
            continue;
        }
        let Some(lyt) = layouts.iter_mut().find(|l| l.key == cell.layout_key) else {
            return Err(anyhow!("layout '{}' from atlas '{}' not found", cell.layout_key, job.atlas_id));
        };
        let orig_path = layout_source_path(lyt).to_string();
        let orig_1x = image::open(&orig_path)
            .with_context(|| format!("opening original 1x {orig_path}"))?
            .to_rgba8();

        let (final_img, qa) = if cell.is_widescreen {
            let active_h = cell.active_trim.map(|t| t[3]).unwrap_or(cell.orig_h);
            let active_ty = cell.active_trim.map(|t| t[1]).unwrap_or(0);
            let orig_active = if let Some([tx, ty, tw, th]) = cell.active_trim {
                imageops::crop_imm(&orig_1x, tx, ty, tw, th).to_image()
            } else {
                orig_1x.clone()
            };
            let resized_active = imageops::resize(
                &clean_canvas,
                cell.target_w,
                (active_h * job.scale).max(1),
                imageops::FilterType::Lanczos3,
            );
            let cw_px = cell.orig_w * job.scale;
            let ax = (cell.anchor_x * job.scale).min(resized_active.width().saturating_sub(cw_px));
            let mask_residue_px = job
                .mask_mode
                .map(|m| count_mask_residue_wings(&resized_active, m, ax, cw_px))
                .unwrap_or(0);
            let (locked_active, cqa) = apply_color_lock(
                &orig_active,
                &resized_active,
                lock_mode,
                false,
                job.scale,
                true,
                ax,
                cw_px,
                DEFAULT_ATST_CUTOFF,
            );
            let seam_jump = measure_seam_jump_vertical(&locked_active, ax)
                .max(measure_seam_jump_vertical(&locked_active, ax + cw_px));
            let orig_center = imageops::resize(
                &orig_active,
                cw_px,
                locked_active.height(),
                imageops::FilterType::Lanczos3,
            );
            let mut abs_sum = 0u64;
            let mut cnt = 0u64;
            for y in 0..orig_center.height().min(locked_active.height()) {
                for x in 0..orig_center.width().min(locked_active.width().saturating_sub(ax)) {
                    let a = locked_active.get_pixel(ax + x, y);
                    let b = orig_center.get_pixel(x, y);
                    abs_sum += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                        + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                        + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
                    cnt += 3;
                }
            }
            let mad = (abs_sum as f32) / cnt.max(1) as f32;
            let full_wide = if active_h != cell.orig_h || active_ty != 0 {
                let mut padded =
                    RgbaImage::from_pixel(cell.target_w, cell.target_h, Rgba([0, 0, 0, 0]));
                imageops::replace(&mut padded, &locked_active, 0, (active_ty * job.scale) as i64);
                padded
            } else {
                locked_active
            };
            let mut qa = UvQaMetrics {
                uv_iou: 1.0,
                bbox_shift_pct: 0.0,
                atst_noise_pixels: 0,
                chroma_residue_pixels: 0,
                status: String::new(),
                uv_diff_path: None,
                center_mad_169: Some((mad * 100.0).round() / 100.0),
                color_delta_e: Some(cqa.delta_e),
                color_delta_e_raw: Some(cqa.delta_e_raw),
                luma_bias: Some(cqa.luma_bias),
                chroma_ratio: Some(cqa.chroma_ratio),
                mask_residue_px,
                seam_jump: Some(seam_jump),
                aligned_dx: 0,
                aligned_dy: 0,
                color_locked: cqa.applied,
            };
            qa.status = classify_combined_qa_status(&qa, false);
            (full_wide, qa)
        } else {
            let sx = ((cell.cell_x as f32) * scale_x).round() as u32;
            let sy = ((cell.cell_y as f32) * scale_y).round() as u32;
            let sw = ((cell.cell_w as f32) * scale_x).round().max(1.0) as u32;
            let sh = ((cell.cell_h as f32) * scale_y).round().max(1.0) as u32;
            let sx = sx.min(clean_canvas.width().saturating_sub(1));
            let sy = sy.min(clean_canvas.height().saturating_sub(1));
            let sw = sw.min(clean_canvas.width() - sx).max(1);
            let sh = sh.min(clean_canvas.height() - sy).max(1);

            let orig_patch = if let Some(ref mr) = cell.macro_region {
                imageops::crop_imm(&orig_1x, mr.x, mr.y, mr.w, mr.h).to_image()
            } else {
                orig_1x.clone()
            };
            let max_shift = if job.gutter_px > 0 {
                ((job.gutter_px as f32 * scale_x.min(scale_y)) * 0.5).round().clamp(0.0, 10.0) as i32
            } else {
                0
            };
            let (cropped, dx, dy) = detect_shift_and_crop(
                &orig_patch,
                &clean_canvas,
                sx,
                sy,
                sw,
                sh,
                max_shift,
                job.chroma_mode != ChromaMode::Opaque,
            );
            let mut resized = imageops::resize(
                &cropped,
                cell.target_w,
                cell.target_h,
                imageops::FilterType::Lanczos3,
            );
            if job.chroma_mode != ChromaMode::Opaque {
                enforce_atst_cutoff(&mut resized, DEFAULT_ATST_CUTOFF);
                bleed_alpha_rgb(&mut resized, 4);
            }

            // Macro-tile assembly: store part, wait until all `total` parts arrive, stitch + unified color-lock!
            if let Some(ref mr) = cell.macro_region {
                fs::create_dir_all(macro_dir)?;
                let safe_k: String = lyt
                    .key
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                    .collect();
                let tag = format!("{safe_k}_s{}_t{}", job.scale, mr.total);
                let part_png = macro_dir.join(format!("{tag}_mt{:03}.png", mr.index));
                let part_json = macro_dir.join(format!("{tag}_mt{:03}.json", mr.index));
                resized.save(&part_png)?;
                fs::write(&part_json, serde_json::to_string(mr)?)?;

                let mut parts = Vec::new();
                for i in 0..mr.total {
                    let pp = macro_dir.join(format!("{tag}_mt{i:03}.png"));
                    let pj = macro_dir.join(format!("{tag}_mt{i:03}.json"));
                    if pp.exists()
                        && pj.exists()
                        && let (Ok(im), Ok(raw_j)) = (image::open(&pp), fs::read_to_string(&pj))
                        && let Ok(r) = serde_json::from_str::<MacroRegion>(&raw_j)
                        && r.total == mr.total
                        && r.w == mr.w
                        && r.h == mr.h
                        && im.width() == r.w * job.scale
                        && im.height() == r.h * job.scale
                    {
                        parts.push((r, im.to_rgba8()));
                    }
                }
                if parts.len() < mr.total as usize {
                    results.push(IngestedCellResult {
                        layout_key: lyt.key.clone(),
                        output_png: part_png.to_string_lossy().into_owned(),
                        width: resized.width(),
                        height: resized.height(),
                        propagated_variants: 0,
                        qa: UvQaMetrics {
                            uv_iou: 1.0,
                            status: format!("pending_macro_{}/{}", parts.len(), mr.total),
                            ..Default::default()
                        },
                    });
                    continue;
                }
                let stitched = stitch_macro_tiles(cell.orig_w, cell.orig_h, job.scale, &parts);
                let mut max_seam = 1.0f32;
                for (r, _) in &parts {
                    if r.ov_l > 0 {
                        max_seam = max_seam.max(measure_seam_jump_vertical(
                            &stitched,
                            (r.x + r.ov_l / 2) * job.scale,
                        ));
                    }
                    if r.ov_t > 0 {
                        max_seam = max_seam.max(measure_seam_jump_horizontal(
                            &stitched,
                            (r.y + r.ov_t / 2) * job.scale,
                        ));
                    }
                }
                apply_color_lock_and_qa(
                    lyt,
                    &orig_1x,
                    &stitched,
                    job.scale,
                    job.chroma_mode,
                    lock_mode,
                    is_translated,
                    0,
                    0,
                    Some(max_seam),
                    uv_diff_dir,
                )?
            } else {
                apply_color_lock_and_qa(
                    lyt,
                    &orig_1x,
                    &resized,
                    job.scale,
                    job.chroma_mode,
                    lock_mode,
                    is_translated,
                    dx,
                    dy,
                    None,
                    uv_diff_dir,
                )?
            }
        };

        let font_label = format!("NanoBanana 3 ({})", job.texture_type.as_code());
        let cell_res = save_and_record_upscaled_layout(
            lyt,
            &orig_1x,
            &final_img,
            qa,
            job.target_lang,
            job.chroma_mode,
            &font_label,
            out_dir,
            prop_dir,
        )?;
        results.push(cell_res);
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
                "color_delta_e": qa.color_delta_e,
                "color_delta_e_raw": qa.color_delta_e_raw,
                "luma_bias": qa.luma_bias,
                "chroma_ratio": qa.chroma_ratio,
                "mask_residue_px": qa.mask_residue_px,
                "seam_jump": qa.seam_jump,
                "aligned_dx": qa.aligned_dx,
                "aligned_dy": qa.aligned_dy,
                "color_locked": qa.color_locked,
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
            UpscaleEngine::TrueType | UpscaleEngine::SdfFont => "03_truetype_hud_fonts",
            UpscaleEngine::Nb3 | UpscaleEngine::Nb3Translated | UpscaleEngine::Nb3CleanPlate => match tex_type {
                TextureTypeId::T1Art | TextureTypeId::T1Wide169 => "01_upscale_art_backgrounds",
                _ => "02_upscale_ui_logos",
            },
        };

        match engine {
            UpscaleEngine::Nb3 | UpscaleEngine::Nb3Translated | UpscaleEngine::Nb3CleanPlate => upscale_candidates += 1,
            UpscaleEngine::TrueType | UpscaleEngine::SdfFont => truetype_layouts += 1,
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
