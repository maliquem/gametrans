use crate::postproc::bleed_alpha_rgb;
use anyhow::{Context, Result};
use cosmic_text::{
    Attrs, Buffer, Color as CtColor, Family, FontSystem, Metrics, Shaping, SwashCache, Weight,
};
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
    #[serde(default)]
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
    /// Lock an exact font size across every item in a series; shrinks on overflow only if allowed.
    #[serde(default)]
    pub fixed_font_px: Option<f32>,
    #[serde(default = "default_true")]
    pub allow_shrink_on_overflow: bool,
    #[serde(default)]
    pub preset_name: Option<String>,
}

/// Shared per-game / per-series typography presets (`font_presets.toml` or `.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FontPresetsConfig {
    #[serde(default)]
    pub presets: BTreeMap<String, TypographySpec>,
}

pub fn load_font_preset(path: &Path, name: &str) -> Result<TypographySpec> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading font presets {}", path.display()))?;
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    let cfg: FontPresetsConfig = if is_json {
        serde_json::from_str(&raw)?
    } else {
        toml::from_str(&raw)?
    };
    let mut spec = cfg
        .presets
        .get(name)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("font preset '{name}' not found in {}", path.display()))?;
    spec.preset_name = Some(name.to_string());
    Ok(spec)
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
            fixed_font_px: None,
            allow_shrink_on_overflow: true,
            preset_name: None,
        }
    }
}

/// Tier 1 (0-token) pure-Rust typography renderer using `cosmic-text` + `tiny-skia`.
/// Auto-fits text inside `bbox`, applies gradient + outer outline + drop shadow, preserves RGBA, and runs `bleed_alpha_rgb`.
pub fn render_typography_tier1(base: &RgbaImage, spec: &TypographySpec) -> Result<RgbaImage> {
    let mut font_system = FontSystem::new();
    let mut loaded_font: Option<(String, String)> = None;
    render_typography_with_fs(&mut font_system, &mut loaded_font, base, spec)
}

fn render_typography_with_fs(
    font_system: &mut FontSystem,
    loaded_font: &mut Option<(String, String)>,
    base: &RgbaImage,
    spec: &TypographySpec,
) -> Result<RgbaImage> {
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

    // 2. Load optional custom font once into the shared cosmic-text FontSystem
    let mut custom_family: Option<String> = None;
    if let Some(ref fp) = spec.font_path
        && Path::new(fp).exists()
    {
        if let Some((cached_p, cached_fam)) = loaded_font.as_ref()
            && cached_p == fp
        {
            custom_family = Some(cached_fam.clone());
        } else {
            let bytes = std::fs::read(fp).with_context(|| format!("loading font {fp}"))?;
            let ids = font_system.db_mut().load_font_source(cosmic_text::fontdb::Source::Binary(
                std::sync::Arc::new(bytes),
            ));
            if let Some(first_id) = ids.first()
                && let Some(face) = font_system.db().face(*first_id)
                && let Some((fam, _)) = face.families.first()
            {
                *loaded_font = Some((fp.clone(), fam.clone()));
                custom_family = Some(fam.clone());
            }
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

    let mut chosen_px = spec
        .fixed_font_px
        .unwrap_or_else(|| spec.max_font_px.min(avail_h * 0.92).max(spec.min_font_px));
    let mut best_buf: Option<(Buffer, f32, f32)> = None;
    let can_shrink = spec.fixed_font_px.is_none() || spec.allow_shrink_on_overflow;

    while chosen_px >= spec.min_font_px || !can_shrink {
        let line_h = (chosen_px * 1.18).max(chosen_px + 2.0);
        let mut buf = Buffer::new(font_system, Metrics::new(chosen_px, line_h));
        buf.set_size(font_system, Some(avail_w), Some(avail_h * 2.0));
        buf.set_text(font_system, &spec.text, attrs, Shaping::Advanced);
        buf.shape_until_scroll(font_system, false);

        let (tw, th) = measure_buffer(&buf);
        let fits = tw <= avail_w + 1.0 && th <= avail_h + 1.0;
        best_buf = Some((buf, tw, th));
        if fits || !can_shrink || chosen_px <= spec.min_font_px + 0.5 {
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

    buf.draw(font_system, &mut swash_cache, CtColor::rgb(255, 255, 255), |gx, gy, _gw, _gh, col| {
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

/// Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, O(n)).
fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let mut s;
        loop {
            let r = v[k];
            let denom = 2.0 * (q as f32 - r as f32);
            s = ((f[q] + (q * q) as f32) - (f[r] + (r * r) as f32)) / denom;
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f32::INFINITY;
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let dx = q as f32 - v[k] as f32;
        d[q] = dx * dx + f[v[k]];
    }
}

fn edt_2d(binary: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1e12;
    let mut grid = vec![0.0f32; w * h];
    let max_d = w.max(h);
    let mut f = vec![0.0f32; max_d];
    let mut d = vec![0.0f32; max_d];
    let mut v = vec![0usize; max_d];
    let mut z = vec![0.0f32; max_d + 1];

    for x in 0..w {
        for y in 0..h {
            f[y] = if binary[y * w + x] { 0.0 } else { INF };
        }
        edt_1d(&f[..h], &mut d[..h], &mut v[..h], &mut z[..=h]);
        for y in 0..h {
            grid[y * w + x] = d[y];
        }
    }
    for y in 0..h {
        let row = y * w;
        f[..w].copy_from_slice(&grid[row..row + w]);
        edt_1d(&f[..w], &mut d[..w], &mut v[..w], &mut z[..=w]);
        grid[row..row + w].copy_from_slice(&d[..w]);
    }
    grid
}

/// Crisp vector-like 2x..4x SDF upscaler for pixel-art bitmap fonts (`T8`, 0 NB3 calls).
/// Replaces blurry Lanczos on `16×16` glyphs with an exact Euclidean signed-distance smoothstep,
/// preserving original glyph colors, strict ATST cutoff, and anti-halo alpha bleed.
pub fn upscale_bitmap_font_sdf(img_1x: &RgbaImage, scale: u32) -> RgbaImage {
    let sc = scale.clamp(2, 8);
    let w = img_1x.width() as usize;
    let h = img_1x.height() as usize;
    if w == 0 || h == 0 {
        return img_1x.clone();
    }
    let has_alpha = img_1x.pixels().any(|p| p[3] < 250);
    let mut inside = vec![false; w * h];
    let mut outside = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = img_1x.get_pixel(x as u32, y as u32).0;
            let fg = if has_alpha {
                p[3] >= 96
            } else {
                ((77 * p[0] as u32 + 150 * p[1] as u32 + 29 * p[2] as u32) >> 8) >= 96
            };
            inside[y * w + x] = fg;
            outside[y * w + x] = !fg;
        }
    }
    let d_to_inside = edt_2d(&inside, w, h);
    let d_to_outside = edt_2d(&outside, w, h);
    let mut sdf = vec![0.0f32; w * h];
    for i in 0..(w * h) {
        sdf[i] = d_to_inside[i].sqrt() - d_to_outside[i].sqrt();
    }

    let mut rgb_src = img_1x.clone();
    if has_alpha {
        bleed_alpha_rgb(&mut rgb_src, 3);
    }

    let ow = w * sc as usize;
    let oh = h * sc as usize;
    let mut out = RgbaImage::from_pixel(ow as u32, oh as u32, Rgba([0, 0, 0, 0]));
    let edge = 0.28f32;

    let sample_sdf = |fx: f32, fy: f32| -> f32 {
        let x = fx.clamp(0.0, (w - 1) as f32);
        let y = fy.clamp(0.0, (h - 1) as f32);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = x - x0 as f32;
        let ty = y - y0 as f32;
        let a = sdf[y0 * w + x0] * (1.0 - tx) + sdf[y0 * w + x1] * tx;
        let b = sdf[y1 * w + x0] * (1.0 - tx) + sdf[y1 * w + x1] * tx;
        a * (1.0 - ty) + b * ty
    };

    for oy in 0..oh {
        let fy = (oy as f32 + 0.5) / sc as f32 - 0.5;
        let sy = fy.round().clamp(0.0, (h - 1) as f32) as u32;
        for ox in 0..ow {
            let fx = (ox as f32 + 0.5) / sc as f32 - 0.5;
            let sx = fx.round().clamp(0.0, (w - 1) as f32) as u32;
            let dist = sample_sdf(fx, fy);
            let t = ((edge - dist) / (2.0 * edge)).clamp(0.0, 1.0);
            let cov = t * t * (3.0 - 2.0 * t);
            let a = (cov * 255.0).round().clamp(0.0, 255.0) as u8;
            let sp = rgb_src.get_pixel(sx, sy).0;
            if has_alpha {
                out.put_pixel(ox as u32, oy as u32, Rgba([sp[0], sp[1], sp[2], a]));
            } else {
                let k = a as f32 / 255.0;
                out.put_pixel(
                    ox as u32,
                    oy as u32,
                    Rgba([
                        (sp[0] as f32 * k).round() as u8,
                        (sp[1] as f32 * k).round() as u8,
                        (sp[2] as f32 * k).round() as u8,
                        255,
                    ]),
                );
            }
        }
    }
    if has_alpha {
        crate::upscale::enforce_atst_cutoff(&mut out, crate::upscale::DEFAULT_ATST_CUTOFF);
        bleed_alpha_rgb(&mut out, 4);
    }
    out
}

/// Render a uniform pixel-aligned TrueType `T8` bitmap font atlas (supports EN + PT-BR accents)
/// reusing a single shared `TypographySpec` so every glyph keeps identical style and weight.
pub fn render_truetype_font_grid(
    charset: &str,
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    spec: &TypographySpec,
) -> Result<RgbaImage> {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let cell_w = cell_w.max(4);
    let cell_h = cell_h.max(4);
    let mut atlas = RgbaImage::from_pixel(cols * cell_w, rows * cell_h, Rgba([0, 0, 0, 0]));
    let total_slots = (cols * rows) as usize;
    let empty_cell = RgbaImage::from_pixel(cell_w, cell_h, Rgba([0, 0, 0, 0]));
    let mut font_system = FontSystem::new();
    let mut loaded_font: Option<(String, String)> = None;

    for (idx, ch) in charset.chars().take(total_slots).enumerate() {
        if ch.is_whitespace() {
            continue;
        }
        let mut cell_spec = spec.clone();
        cell_spec.text = ch.to_string();
        cell_spec.bbox = Some([0, 0, cell_w, cell_h]);
        cell_spec.clear_mode = ClearMode::Transparent;
        if cell_spec.fixed_font_px.is_none() {
            cell_spec.fixed_font_px = Some((cell_h as f32 * 0.72).max(cell_spec.min_font_px));
        }
        let glyph = render_typography_with_fs(&mut font_system, &mut loaded_font, &empty_cell, &cell_spec)?;
        let gx = ((idx as u32) % cols) * cell_w;
        let gy = ((idx as u32) / cols) * cell_h;
        image::imageops::replace(&mut atlas, &glyph, gx as i64, gy as i64);
    }
    crate::upscale::enforce_atst_cutoff(&mut atlas, crate::upscale::DEFAULT_ATST_CUTOFF);
    bleed_alpha_rgb(&mut atlas, 4);
    Ok(atlas)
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
