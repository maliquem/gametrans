use crate::postproc::bleed_alpha_rgb;
use anyhow::{Context, Result};
use cosmic_text::{
    Attrs, Buffer, Color as CtColor, Family, FontSystem, Metrics, Shaping, SwashCache, Weight,
};
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, Transform};

/// Region clearance strategy before rendering translated typography onto a clean UI texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearMode {
    /// Erase original text box to fully transparent `(0,0,0,0)` (best for RGBA HUD/menus/overlays).
    #[default]
    Transparent,
    /// Fill region with median color sampled from the 2px perimeter around the box (best for solid buttons).
    SampleBorder,
    /// Composite over existing pixels without clearing.
    KeepBackground,
}

/// Declarative typography specification for Tier 1 (0-token deterministic pure-Rust renderer).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TypographySpec {
    pub text: String,
    /// Target bounding box `(x, y, w, h)` in pixels. If `None`, uses full image minus 6% padding.
    #[serde(default)]
    pub bbox: Option<[u32; 4]>,
    #[serde(default)]
    pub font_path: Option<String>,
    #[serde(default = "default_font_family")]
    pub font_family: String,
    #[serde(default = "default_max_font_px")]
    pub max_font_px: f32,
    #[serde(default = "default_min_font_px")]
    pub min_font_px: f32,
    #[serde(default = "default_bold")]
    pub bold: bool,
    /// Top fill color `[r, g, b, a]` (supports vertical gradient to `color_bottom`).
    #[serde(default = "default_white")]
    pub color_top: [u8; 4],
    #[serde(default)]
    pub color_bottom: Option<[u8; 4]>,
    #[serde(default = "default_outline_px")]
    pub outline_px: u32,
    #[serde(default = "default_black")]
    pub outline_color: [u8; 4],
    #[serde(default)]
    pub shadow_dx: i32,
    #[serde(default)]
    pub shadow_dy: i32,
    #[serde(default = "default_shadow")]
    pub shadow_color: [u8; 4],
    #[serde(default)]
    pub clear_mode: ClearMode,
    #[serde(default = "default_true")]
    pub center_h: bool,
    #[serde(default = "default_true")]
    pub center_v: bool,
}

fn default_font_family() -> String {
    "Segoe UI".into()
}
fn default_max_font_px() -> f32 {
    36.0
}
fn default_min_font_px() -> f32 {
    8.0
}
fn default_bold() -> bool {
    true
}
fn default_white() -> [u8; 4] {
    [245, 240, 224, 255]
}
fn default_outline_px() -> u32 {
    2
}
fn default_black() -> [u8; 4] {
    [16, 14, 18, 255]
}
fn default_shadow() -> [u8; 4] {
    [0, 0, 0, 170]
}
fn default_true() -> bool {
    true
}

impl Default for TypographySpec {
    fn default() -> Self {
        Self {
            text: String::new(),
            bbox: None,
            font_path: None,
            font_family: default_font_family(),
            max_font_px: default_max_font_px(),
            min_font_px: default_min_font_px(),
            bold: true,
            color_top: default_white(),
            color_bottom: Some([216, 173, 88, 255]),
            outline_px: 2,
            outline_color: default_black(),
            shadow_dx: 1,
            shadow_dy: 2,
            shadow_color: default_shadow(),
            clear_mode: ClearMode::Transparent,
            center_h: true,
            center_v: true,
        }
    }
}

/// Tier 1 (0-token) pure-Rust typography renderer using `cosmic-text` + `tiny-skia`.
/// Auto-fits text inside `bbox`, applies gradient + outer outline + drop shadow, preserves RGBA, and runs `bleed_alpha_rgb`.
pub fn render_typography_tier1(base: &RgbaImage, spec: &TypographySpec) -> Result<RgbaImage> {
    let w = base.width();
    let h = base.height();
    let mut canvas = base.clone();

    let (bx, by, bw, bh) = match spec.bbox {
        Some([x, y, bw, bh]) => (
            x.min(w.saturating_sub(1)),
            y.min(h.saturating_sub(1)),
            bw.min(w.saturating_sub(x)).max(1),
            bh.min(h.saturating_sub(y)).max(1),
        ),
        None => {
            let pad_x = (w as f32 * 0.06).round() as u32;
            let pad_y = (h as f32 * 0.08).round() as u32;
            (
                pad_x,
                pad_y,
                w.saturating_sub(pad_x * 2).max(1),
                h.saturating_sub(pad_y * 2).max(1),
            )
        }
    };

    // 1. Clear target text region if requested
    match spec.clear_mode {
        ClearMode::Transparent => {
            for y in by..(by + bh).min(h) {
                for x in bx..(bx + bw).min(w) {
                    canvas.put_pixel(x, y, Rgba([0, 0, 0, 0]));
                }
            }
        }
        ClearMode::SampleBorder => {
            let fill = sample_border_color(&canvas, bx, by, bw, bh);
            // Use tiny-skia solid rect fill for smooth clean clearing.
            if let Some(mut pix) = Pixmap::new(bw, bh) {
                let mut pb = PathBuilder::new();
                if let Some(rect) = tiny_skia::Rect::from_xywh(0.0, 0.0, bw as f32, bh as f32) {
                    pb.push_rect(rect);
                }
                if let Some(path) = pb.finish() {
                    let mut paint = Paint::default();
                    paint.set_color(Color::from_rgba8(fill[0], fill[1], fill[2], fill[3]));
                    pix.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
                    for ly in 0..bh {
                        for lx in 0..bw {
                            let px = pix.pixel(lx, ly).unwrap();
                            canvas.put_pixel(
                                bx + lx,
                                by + ly,
                                Rgba([px.red(), px.green(), px.blue(), px.alpha()]),
                            );
                        }
                    }
                }
            }
        }
        ClearMode::KeepBackground => {}
    }

    // 2. Load system + optional custom font into cosmic-text
    let mut font_system = FontSystem::new();
    let mut custom_family: Option<String> = None;
    if let Some(ref fp) = spec.font_path
        && Path::new(fp).exists()
    {
        let bytes = std::fs::read(fp).with_context(|| format!("loading font {fp}"))?;
        let ids = font_system.db_mut().load_font_source(cosmic_text::fontdb::Source::Binary(
            std::sync::Arc::new(bytes),
        ));
        if let Some(first_id) = ids.first()
            && let Some(face) = font_system.db().face(*first_id)
            && let Some((fam, _)) = face.families.first()
        {
            custom_family = Some(fam.clone());
        }
    }

    let family_name = custom_family.as_deref().unwrap_or(&spec.font_family);
    let attrs = Attrs::new()
        .family(Family::Name(family_name))
        .weight(if spec.bold { Weight::BOLD } else { Weight::NORMAL });

    // 3. Auto-fit font size down until text fits comfortably inside `(bw, bh)`
    let margin_px = (spec.outline_px as f32 * 2.0) + 4.0;
    let avail_w = (bw as f32 - margin_px).max(8.0);
    let avail_h = (bh as f32 - margin_px).max(8.0);

    let mut chosen_px = spec.max_font_px.min(avail_h * 0.92).max(spec.min_font_px);
    let mut best_buf: Option<(Buffer, f32, f32)> = None;

    while chosen_px >= spec.min_font_px {
        let line_h = (chosen_px * 1.18).max(chosen_px + 2.0);
        let mut buf = Buffer::new(&mut font_system, Metrics::new(chosen_px, line_h));
        buf.set_size(&mut font_system, Some(avail_w), Some(avail_h * 2.0));
        buf.set_text(&mut font_system, &spec.text, attrs, Shaping::Advanced);
        buf.shape_until_scroll(&mut font_system, false);

        let (tw, th) = measure_buffer(&buf);
        let fits = tw <= avail_w + 1.0 && th <= avail_h + 1.0;
        best_buf = Some((buf, tw, th));
        if fits || chosen_px <= spec.min_font_px + 0.5 {
            break;
        }
        chosen_px = (chosen_px - 1.5).max(spec.min_font_px);
    }

    let Some((buf, tw, th)) = best_buf else {
        bleed_alpha_rgb(&mut canvas, 4);
        return Ok(canvas);
    };

    // 4. Rasterize glyph alpha mask into an offscreen buffer (same size as bbox)
    let mut mask = vec![0u8; (bw * bh) as usize];
    let mut swash_cache = SwashCache::new();
    let off_x = if spec.center_h {
        ((bw as f32 - tw) * 0.5).max(spec.outline_px as f32) as i32
    } else {
        spec.outline_px as i32 + 2
    };
    let off_y = if spec.center_v {
        ((bh as f32 - th) * 0.5).max(spec.outline_px as f32) as i32
    } else {
        spec.outline_px as i32 + 2
    };

    buf.draw(&mut font_system, &mut swash_cache, CtColor::rgb(255, 255, 255), |gx, gy, _gw, _gh, col| {
        let px = gx + off_x;
        let py = gy + off_y;
        if px >= 0 && px < bw as i32 && py >= 0 && py < bh as i32 {
            let idx = (py as u32 * bw + px as u32) as usize;
            let a = col.a();
            if a > mask[idx] {
                mask[idx] = a;
            }
        }
    });

    // 5. Composite Drop Shadow -> Outline Stroke -> Gradient Foreground onto canvas
    if spec.shadow_dx != 0 || spec.shadow_dy != 0 {
        for ly in 0..bh as i32 {
            for lx in 0..bw as i32 {
                let a = mask[(ly as u32 * bw + lx as u32) as usize];
                if a == 0 {
                    continue;
                }
                let tx = bx as i32 + lx + spec.shadow_dx;
                let ty = by as i32 + ly + spec.shadow_dy;
                if tx >= 0 && tx < w as i32 && ty >= 0 && ty < h as i32 {
                    let sa = ((a as u16 * spec.shadow_color[3] as u16) / 255) as u8;
                    blend_over(
                        &mut canvas,
                        tx as u32,
                        ty as u32,
                        [spec.shadow_color[0], spec.shadow_color[1], spec.shadow_color[2], sa],
                    );
                }
            }
        }
    }

    if spec.outline_px > 0 {
        let r = spec.outline_px as i32;
        let r2 = r * r;
        let mut outline_mask = vec![0u8; (bw * bh) as usize];
        for ly in 0..bh as i32 {
            for lx in 0..bw as i32 {
                let a = mask[(ly as u32 * bw + lx as u32) as usize];
                if a == 0 {
                    continue;
                }
                for dy in -r..=r {
                    for dx in -r..=r {
                        if dx * dx + dy * dy <= r2 {
                            let nx = lx + dx;
                            let ny = ly + dy;
                            if nx >= 0 && nx < bw as i32 && ny >= 0 && ny < bh as i32 {
                                let idx = (ny as u32 * bw + nx as u32) as usize;
                                if a > outline_mask[idx] {
                                    outline_mask[idx] = a;
                                }
                            }
                        }
                    }
                }
            }
        }
        for ly in 0..bh {
            for lx in 0..bw {
                let a = outline_mask[(ly * bw + lx) as usize];
                if a > 0 {
                    let oa = ((a as u16 * spec.outline_color[3] as u16) / 255) as u8;
                    blend_over(
                        &mut canvas,
                        bx + lx,
                        by + ly,
                        [
                            spec.outline_color[0],
                            spec.outline_color[1],
                            spec.outline_color[2],
                            oa,
                        ],
                    );
                }
            }
        }
    }

    let bot = spec.color_bottom.unwrap_or(spec.color_top);
    let grad_h = th.max(1.0);
    for ly in 0..bh {
        let t = (((ly as f32) - (off_y as f32)) / grad_h).clamp(0.0, 1.0);
        let fr = lerp_u8(spec.color_top[0], bot[0], t);
        let fg = lerp_u8(spec.color_top[1], bot[1], t);
        let fb = lerp_u8(spec.color_top[2], bot[2], t);
        let fa_base = lerp_u8(spec.color_top[3], bot[3], t);
        for lx in 0..bw {
            let a = mask[(ly * bw + lx) as usize];
            if a > 0 {
                let fa = ((a as u16 * fa_base as u16) / 255) as u8;
                blend_over(&mut canvas, bx + lx, by + ly, [fr, fg, fb, fa]);
            }
        }
    }

    if matches!(spec.clear_mode, ClearMode::Transparent) || base.pixels().any(|p| p[3] < 250) {
        crate::upscale::enforce_atst_cutoff(&mut canvas, crate::upscale::DEFAULT_ATST_CUTOFF);
    }
    bleed_alpha_rgb(&mut canvas, 6);
    Ok(canvas)
}

fn measure_buffer(buf: &Buffer) -> (f32, f32) {
    let mut max_w = 0.0f32;
    let mut max_y = 0.0f32;
    let lh = buf.metrics().line_height;
    for run in buf.layout_runs() {
        max_w = max_w.max(run.line_w);
        max_y = max_y.max(run.line_top + lh);
    }
    (max_w, max_y)
}

fn sample_border_color(img: &RgbaImage, bx: u32, by: u32, bw: u32, bh: u32) -> [u8; 4] {
    let w = img.width();
    let h = img.height();
    let mut sum = [0u64; 4];
    let mut cnt = 0u64;
    let mut sample = |x: u32, y: u32| {
        if x < w && y < h {
            let p = img.get_pixel(x, y);
            sum[0] += p[0] as u64;
            sum[1] += p[1] as u64;
            sum[2] += p[2] as u64;
            sum[3] += p[3] as u64;
            cnt += 1;
        }
    };
    for x in bx..(bx + bw).min(w) {
        sample(x, by.saturating_sub(1));
        sample(x, (by + bh).min(h.saturating_sub(1)));
    }
    for y in by..(by + bh).min(h) {
        sample(bx.saturating_sub(1), y);
        sample((bx + bw).min(w.saturating_sub(1)), y);
    }
    if cnt == 0 {
        [0, 0, 0, 0]
    } else {
        [
            (sum[0] / cnt) as u8,
            (sum[1] / cnt) as u8,
            (sum[2] / cnt) as u8,
            (sum[3] / cnt) as u8,
        ]
    }
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    ((a as f32) + (b as f32 - a as f32) * t).round().clamp(0.0, 255.0) as u8
}

/// Porter-Duff straight-alpha source-over blending onto RGBA8 canvas.
#[inline]
fn blend_over(canvas: &mut RgbaImage, x: u32, y: u32, src: [u8; 4]) {
    if src[3] == 0 {
        return;
    }
    let dst = canvas.get_pixel(x, y).0;
    let sa = src[3] as f32 / 255.0;
    let da = dst[3] as f32 / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 0.0001 {
        canvas.put_pixel(x, y, Rgba([0, 0, 0, 0]));
        return;
    }
    let mix = |sc: u8, dc: u8| -> u8 {
        (((sc as f32 * sa) + (dc as f32 * da * (1.0 - sa))) / out_a)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    canvas.put_pixel(
        x,
        y,
        Rgba([
            mix(src[0], dst[0]),
            mix(src[1], dst[1]),
            mix(src[2], dst[2]),
            (out_a * 255.0).round().clamp(0.0, 255.0) as u8,
        ]),
    );
}
