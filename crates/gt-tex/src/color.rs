use gt_core::{ChromaMode, ColorLockMode, MacroRegion};
use image::{Rgba, RgbaImage, imageops};
use std::collections::BTreeMap;

/// Color-fidelity summary measured in perceptually uniform OKLab (`delta_e` scaled ×100).
#[derive(Clone, Copy, Debug, Default)]
pub struct ColorQa {
    pub delta_e: f32,
    pub delta_e_raw: f32,
    pub luma_bias: f32,
    pub chroma_ratio: f32,
    pub applied: bool,
}

#[inline]
fn srgb_to_linear(c: u8) -> f32 {
    let x = c as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
pub fn srgb_to_oklab(r: u8, g: u8, b: u8) -> [f32; 3] {
    let lr = srgb_to_linear(r);
    let lg = srgb_to_linear(g);
    let lb = srgb_to_linear(b);
    let l = (0.412_221_46 * lr + 0.536_332_55 * lg + 0.051_445_995 * lb).max(0.0).cbrt();
    let m = (0.211_903_5 * lr + 0.680_699_5 * lg + 0.107_396_96 * lb).max(0.0).cbrt();
    let s = (0.088_302_46 * lr + 0.281_718_85 * lg + 0.629_978_7 * lb).max(0.0).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

#[inline]
pub fn oklab_to_srgb(l_in: f32, a: f32, b: f32) -> [u8; 3] {
    let lc = l_in.clamp(0.0, 1.0);
    let l_ = lc + 0.396_337_78 * a + 0.215_803_76 * b;
    let m_ = lc - 0.105_561_346 * a - 0.063_854_17 * b;
    let s_ = lc - 0.089_484_18 * a - 1.291_485_5 * b;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    let r = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
    let g = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s;
    let bl = -0.004_196_086 * l - 0.703_418_6 * m + 1.707_614_7 * s;
    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(bl)]
}

/// Mean OKLab `(lightness 0..1, chroma)` over opaque pixels (used to cluster similar-brightness sprites).
pub fn mean_luma_chroma(img: &RgbaImage, alpha_cutoff: u8) -> (f32, f32) {
    let mut sum_l = 0.0f64;
    let mut sum_c = 0.0f64;
    let mut cnt = 0.0f64;
    for p in img.pixels() {
        if p[3] >= alpha_cutoff {
            let lab = srgb_to_oklab(p[0], p[1], p[2]);
            sum_l += lab[0] as f64;
            sum_c += lab[1].hypot(lab[2]) as f64;
            cnt += 1.0;
        }
    }
    if cnt <= 0.0 {
        (0.5, 0.0)
    } else {
        ((sum_l / cnt) as f32, (sum_c / cnt) as f32)
    }
}

/// Extract up to `max_colors` perceptually distinct dominant hex colors (ordered dark -> light)
/// plus mean OKLab lightness (`0..1`) across opaque pixels.
pub fn extract_dominant_palette_hex(
    imgs: &[&RgbaImage],
    max_colors: usize,
    alpha_cutoff: u8,
) -> (Vec<String>, f32) {
    let mut bins: BTreeMap<u16, (u64, u64, u64, u64)> = BTreeMap::new();
    let mut sum_l = 0.0f64;
    let mut total = 0u64;

    for img in imgs {
        let step = ((img.width() * img.height()) / 16_384).max(1) as usize;
        for p in img.pixels().step_by(step) {
            if p[3] < alpha_cutoff {
                continue;
            }
            let key = (((p[0] >> 4) as u16) << 8) | (((p[1] >> 4) as u16) << 4) | ((p[2] >> 4) as u16);
            let e = bins.entry(key).or_insert((0, 0, 0, 0));
            e.0 += p[0] as u64;
            e.1 += p[1] as u64;
            e.2 += p[2] as u64;
            e.3 += 1;
            sum_l += srgb_to_oklab(p[0], p[1], p[2])[0] as f64;
            total += 1;
        }
    }
    if total == 0 {
        return (Vec::new(), 0.5);
    }

    let mut ranked: Vec<(u64, [u8; 3], [f32; 3])> = bins
        .into_values()
        .map(|(r, g, b, c)| {
            let rgb = [(r / c) as u8, (g / c) as u8, (b / c) as u8];
            (c, rgb, srgb_to_oklab(rgb[0], rgb[1], rgb[2]))
        })
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0));

    let mut chosen: Vec<([u8; 3], [f32; 3])> = Vec::new();
    for (_, rgb, lab) in &ranked {
        if chosen.len() >= max_colors {
            break;
        }
        let far = chosen.iter().all(|(_, clab)| {
            let dl = lab[0] - clab[0];
            let da = lab[1] - clab[1];
            let db = lab[2] - clab[2];
            (dl * dl + da * da + db * db).sqrt() >= 0.075
        });
        if far {
            chosen.push((*rgb, *lab));
        }
    }
    chosen.sort_by(|a, b| a.1[0].partial_cmp(&b.1[0]).unwrap_or(std::cmp::Ordering::Equal));
    let hexes = chosen
        .into_iter()
        .map(|([r, g, b], _)| format!("#{r:02X}{g:02X}{b:02X}"))
        .collect();
    (hexes, (sum_l / total as f64) as f32)
}

/// Choose a zero-conflict solid bright mask color for opaque backgrounds (e.g. 16:9 outpaint strips
/// or opaque multi-cell grid gutters), preferring Magenta then Green, Cyan, Blue.
pub fn choose_solid_mask_mode(imgs: &[&RgbaImage]) -> ChromaMode {
    let candidates = [
        ChromaMode::Magenta,
        ChromaMode::Green,
        ChromaMode::Cyan,
        ChromaMode::Blue,
    ];
    let mut best = ChromaMode::Magenta;
    let mut best_conflicts = usize::MAX;
    for cand in candidates {
        let [cr, cg, cb] = cand.rgb();
        let mut conflicts = 0usize;
        for img in imgs {
            let step = ((img.width() * img.height()) / 32_768).max(1) as usize;
            for p in img.pixels().step_by(step) {
                if p[3] <= 20 {
                    continue;
                }
                let l1 = (p[0] as i32 - cr as i32).abs()
                    + (p[1] as i32 - cg as i32).abs()
                    + (p[2] as i32 - cb as i32).abs();
                if l1 < 85 {
                    conflicts += 1;
                }
            }
        }
        if conflicts == 0 {
            return cand;
        }
        if conflicts < best_conflicts {
            best_conflicts = conflicts;
            best = cand;
        }
    }
    best
}

/// Snap a sliced cell back onto `orig_1x` within `±max_shift` pixels using downsampled SAD.
/// Only moves off `(0, 0)` when the candidate improves SAD by at least 3%.
#[allow(clippy::too_many_arguments)]
pub fn detect_shift_and_crop(
    orig_1x: &RgbaImage,
    canvas: &RgbaImage,
    cx: u32,
    cy: u32,
    cw: u32,
    ch: u32,
    max_shift: i32,
    use_alpha: bool,
) -> (RgbaImage, i32, i32) {
    let clamp_crop = |dx: i32, dy: i32| -> RgbaImage {
        let x0 = (cx as i32 + dx).clamp(0, canvas.width().saturating_sub(1) as i32) as u32;
        let y0 = (cy as i32 + dy).clamp(0, canvas.height().saturating_sub(1) as i32) as u32;
        let w = cw.min(canvas.width().saturating_sub(x0)).max(1);
        let h = ch.min(canvas.height().saturating_sub(y0)).max(1);
        imageops::crop_imm(canvas, x0, y0, w, h).to_image()
    };

    if max_shift <= 0 || cw < 8 || ch < 8 || cw >= canvas.width() && ch >= canvas.height() {
        return (clamp_crop(0, 0), 0, 0);
    }

    let ds_scale = (cw.max(ch) as f32 / 96.0).max(1.0);
    let sw = ((cw as f32 / ds_scale).round() as u32).max(8);
    let sh = ((ch as f32 / ds_scale).round() as u32).max(8);
    let orig_ds = imageops::resize(orig_1x, sw, sh, imageops::FilterType::Triangle);
    let step = (ds_scale.floor() as i32).max(1);

    let score = |dx: i32, dy: i32| -> u64 {
        let nx = cx as i32 + dx;
        let ny = cy as i32 + dy;
        if nx < 0 || ny < 0 || (nx as u32 + cw) > canvas.width() || (ny as u32 + ch) > canvas.height() {
            return u64::MAX;
        }
        let mut acc = 0u64;
        for y in 0..sh {
            let py = (ny as u32) + ((y * ch) / sh);
            for x in 0..sw {
                let px = (nx as u32) + ((x * cw) / sw);
                let o = orig_ds.get_pixel(x, y).0;
                let c = canvas.get_pixel(px, py).0;
                if use_alpha {
                    let da = (o[3] as i32 - c[3] as i32).unsigned_abs() as u64;
                    acc += da * 2;
                    if o[3] > 24 && c[3] > 24 {
                        let lo = (77 * o[0] as i32 + 150 * o[1] as i32 + 29 * o[2] as i32) >> 8;
                        let lc = (77 * c[0] as i32 + 150 * c[1] as i32 + 29 * c[2] as i32) >> 8;
                        acc += (lo - lc).unsigned_abs() as u64;
                    }
                } else {
                    acc += (o[0] as i32 - c[0] as i32).unsigned_abs() as u64
                        + (o[1] as i32 - c[1] as i32).unsigned_abs() as u64
                        + (o[2] as i32 - c[2] as i32).unsigned_abs() as u64;
                }
            }
        }
        acc
    };

    let base_score = score(0, 0);
    if base_score == 0 || base_score == u64::MAX {
        return (clamp_crop(0, 0), 0, 0);
    }

    let mut best = (base_score, 0i32, 0i32);
    let mut dy = -max_shift;
    while dy <= max_shift {
        let mut dx = -max_shift;
        while dx <= max_shift {
            if dx != 0 || dy != 0 {
                let s = score(dx, dy);
                if s < best.0 {
                    best = (s, dx, dy);
                }
            }
            dx += step;
        }
        dy += step;
    }

    // Fine ±step refinement when coarse search moved.
    if step > 1 {
        let (bx, by) = (best.1, best.2);
        for ry in (by - step + 1).max(-max_shift)..=(by + step - 1).min(max_shift) {
            for rx in (bx - step + 1).max(-max_shift)..=(bx + step - 1).min(max_shift) {
                let s = score(rx, ry);
                if s < best.0 {
                    best = (s, rx, ry);
                }
            }
        }
    }

    if (best.1 != 0 || best.2 != 0) && best.0 * 100 <= base_score * 97 {
        (clamp_crop(best.1, best.2), best.1, best.2)
    } else {
        (clamp_crop(0, 0), 0, 0)
    }
}

fn normalized_box_blur_oklab(
    src: &[[f32; 3]],
    w_in: &[f32],
    w: usize,
    h: usize,
    radius: usize,
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let n = w * h;
    if radius == 0 || n == 0 {
        return (src.to_vec(), w_in.to_vec());
    }
    let mut tmp = vec![[0.0f32; 3]; n];
    let mut tmp_w = vec![0.0f32; n];
    let mut pref = vec![[0.0f64; 4]; w.max(h) + 1];

    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        pref[0] = [0.0; 4];
        for x in 0..w {
            let wt = w_in[row + x] as f64;
            let p = src[row + x];
            pref[x + 1] = [
                pref[x][0] + p[0] as f64 * wt,
                pref[x][1] + p[1] as f64 * wt,
                pref[x][2] + p[2] as f64 * wt,
                pref[x][3] + wt,
            ];
        }
        for x in 0..w {
            let l = x.saturating_sub(radius);
            let r = (x + radius + 1).min(w);
            let sw = pref[r][3] - pref[l][3];
            let cnt = (r - l) as f64;
            if sw > 1e-6 {
                tmp[row + x] = [
                    ((pref[r][0] - pref[l][0]) / sw) as f32,
                    ((pref[r][1] - pref[l][1]) / sw) as f32,
                    ((pref[r][2] - pref[l][2]) / sw) as f32,
                ];
                tmp_w[row + x] = (sw / cnt) as f32;
            }
        }
    }

    // Vertical pass
    let mut out = vec![[0.0f32; 3]; n];
    let mut out_w = vec![0.0f32; n];
    for x in 0..w {
        pref[0] = [0.0; 4];
        for y in 0..h {
            let idx = y * w + x;
            let wt = tmp_w[idx] as f64;
            let p = tmp[idx];
            pref[y + 1] = [
                pref[y][0] + p[0] as f64 * wt,
                pref[y][1] + p[1] as f64 * wt,
                pref[y][2] + p[2] as f64 * wt,
                pref[y][3] + wt,
            ];
        }
        for y in 0..h {
            let t = y.saturating_sub(radius);
            let b = (y + radius + 1).min(h);
            let sw = pref[b][3] - pref[t][3];
            let cnt = (b - t) as f64;
            let idx = y * w + x;
            if sw > 1e-6 {
                out[idx] = [
                    ((pref[b][0] - pref[t][0]) / sw) as f32,
                    ((pref[b][1] - pref[t][1]) / sw) as f32,
                    ((pref[b][2] - pref[t][2]) / sw) as f32,
                ];
                out_w[idx] = (sw / cnt) as f32;
            }
        }
    }
    (out, out_w)
}

fn measure_color_stats(
    orig_1x: &RgbaImage,
    hd_center: &RgbaImage,
    alpha_cutoff: u8,
) -> (f32, f32, f32) {
    let sw = hd_center.width().clamp(1, 256);
    let sh = hd_center.height().clamp(1, 256);
    let o_ds = imageops::resize(orig_1x, sw, sh, imageops::FilterType::Triangle);
    let h_ds = imageops::resize(hd_center, sw, sh, imageops::FilterType::Triangle);
    let mut sum_de = 0.0f64;
    let mut sum_dl = 0.0f64;
    let mut sum_co = 0.0f64;
    let mut sum_ch = 0.0f64;
    let mut cnt = 0.0f64;
    for (op, hp) in o_ds.pixels().zip(h_ds.pixels()) {
        if op[3] >= alpha_cutoff && hp[3] >= alpha_cutoff {
            let lo = srgb_to_oklab(op[0], op[1], op[2]);
            let lh = srgb_to_oklab(hp[0], hp[1], hp[2]);
            let dl = (lh[0] - lo[0]) as f64;
            let da = (lh[1] - lo[1]) as f64;
            let db = (lh[2] - lo[2]) as f64;
            sum_de += (dl * dl + da * da + db * db).sqrt();
            sum_dl += dl;
            sum_co += (lo[1] as f64).hypot(lo[2] as f64);
            sum_ch += (lh[1] as f64).hypot(lh[2] as f64);
            cnt += 1.0;
        }
    }
    if cnt <= 0.0 {
        return (0.0, 0.0, 1.0);
    }
    let de = ((sum_de / cnt) * 100.0) as f32;
    let lb = ((sum_dl / cnt) * 100.0) as f32;
    let cr = if sum_co / cnt < 0.008 {
        1.0
    } else {
        (sum_ch / sum_co.max(1e-6)) as f32
    };
    (
        (de * 100.0).round() / 100.0,
        (lb * 100.0).round() / 100.0,
        (cr * 100.0).round() / 100.0,
    )
}

/// Deterministic OKLab color lock preserving NB3 high-frequency HD detail while eliminating color/exposure drift:
/// - `Off`: measure only.
/// - `Global`: Reinhard mean+damped-std OKLab transfer (safe for translated UI text — zero glyph ghosting).
/// - `Wavelet`: Global + 2-pass masked low-frequency OKLab restoration + neutral-gray guard.
/// - `Strict`: Stronger `Wavelet` + soft 1st..99th percentile OKLab gamut clamp from `orig_1x`.
/// For 16:9 widescreen, fits stats on the 4:3 center and smoothly decays the boundary delta across the wings.
#[allow(clippy::too_many_arguments)]
pub fn apply_color_lock(
    orig_1x: &RgbaImage,
    hd: &RgbaImage,
    mode: ColorLockMode,
    is_translated: bool,
    scale: u32,
    is_widescreen: bool,
    anchor_x_px: u32,
    center_w_px: u32,
    alpha_cutoff: u8,
) -> (RgbaImage, ColorQa) {
    let hd_w = hd.width();
    let hd_h = hd.height();
    if hd_w == 0 || hd_h == 0 || orig_1x.width() == 0 || orig_1x.height() == 0 {
        return (hd.clone(), ColorQa::default());
    }

    let ax = if is_widescreen {
        anchor_x_px.min(hd_w.saturating_sub(1))
    } else {
        0
    };
    let cw = if is_widescreen {
        center_w_px.min(hd_w.saturating_sub(ax)).max(1)
    } else {
        hd_w
    };
    let hd_center_raw = if is_widescreen {
        imageops::crop_imm(hd, ax, 0, cw, hd_h).to_image()
    } else {
        hd.clone()
    };
    let (de_raw, lb_raw, cr_raw) = measure_color_stats(orig_1x, &hd_center_raw, alpha_cutoff);

    let effective = match mode {
        ColorLockMode::Auto => {
            if is_translated {
                ColorLockMode::Global
            } else {
                ColorLockMode::Wavelet
            }
        }
        other => other,
    };
    if effective == ColorLockMode::Off {
        return (
            hd.clone(),
            ColorQa {
                delta_e: de_raw,
                delta_e_raw: de_raw,
                luma_bias: lb_raw,
                chroma_ratio: cr_raw,
                applied: false,
            },
        );
    }

    let orig_up = imageops::resize(orig_1x, cw, hd_h, imageops::FilterType::Triangle);
    let mut sum_o = [0.0f64; 3];
    let mut sum_o2 = [0.0f64; 3];
    let mut sum_h = [0.0f64; 3];
    let mut sum_h2 = [0.0f64; 3];
    let mut cnt = 0.0f64;

    let mut o_vals: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let collect_gamut = effective == ColorLockMode::Strict;
    if collect_gamut {
        for p in orig_1x.pixels() {
            if p[3] >= alpha_cutoff {
                let lab = srgb_to_oklab(p[0], p[1], p[2]);
                o_vals[0].push(lab[0]);
                o_vals[1].push(lab[1]);
                o_vals[2].push(lab[2]);
            }
        }
    }

    for y in 0..hd_h {
        for x in 0..cw {
            let op = orig_up.get_pixel(x, y).0;
            let hp = hd.get_pixel(ax + x, y).0;
            if op[3] >= alpha_cutoff && hp[3] >= alpha_cutoff {
                let lo = srgb_to_oklab(op[0], op[1], op[2]);
                let lh = srgb_to_oklab(hp[0], hp[1], hp[2]);
                for k in 0..3 {
                    sum_o[k] += lo[k] as f64;
                    sum_o2[k] += (lo[k] as f64) * (lo[k] as f64);
                    sum_h[k] += lh[k] as f64;
                    sum_h2[k] += (lh[k] as f64) * (lh[k] as f64);
                }
                cnt += 1.0;
            }
        }
    }
    if cnt < 4.0 {
        return (
            hd.clone(),
            ColorQa {
                delta_e: de_raw,
                delta_e_raw: de_raw,
                luma_bias: lb_raw,
                chroma_ratio: cr_raw,
                applied: false,
            },
        );
    }

    let mut mean_o = [0.0f32; 3];
    let mut mean_h = [0.0f32; 3];
    let mut gain = [1.0f32; 3];
    for k in 0..3 {
        let mo = sum_o[k] / cnt;
        let mh = sum_h[k] / cnt;
        let so = (sum_o2[k] / cnt - mo * mo).max(0.0).sqrt();
        let sh = (sum_h2[k] / cnt - mh * mh).max(0.0).sqrt();
        mean_o[k] = mo as f32;
        mean_h[k] = mh as f32;
        gain[k] = if sh < 0.006 {
            1.0
        } else {
            (so / sh).clamp(0.55, 1.8) as f32
        };
    }

    let (gl, gab) = match effective {
        ColorLockMode::Global => (0.88f32, 0.92f32),
        ColorLockMode::Wavelet => (0.75, 0.85),
        ColorLockMode::Strict => (0.90, 1.0),
        _ => (0.0, 0.0),
    };

    let n_full = (hd_w * hd_h) as usize;
    let mut lab_full = vec![[0.0f32; 3]; n_full];
    for y in 0..hd_h {
        for x in 0..hd_w {
            let p = hd.get_pixel(x, y).0;
            let idx = (y * hd_w + x) as usize;
            if p[3] < alpha_cutoff {
                continue;
            }
            let h = srgb_to_oklab(p[0], p[1], p[2]);
            let t0 = (h[0] - mean_h[0]) * gain[0] + mean_o[0];
            let t1 = (h[1] - mean_h[1]) * gain[1] + mean_o[1];
            let t2 = (h[2] - mean_h[2]) * gain[2] + mean_o[2];
            lab_full[idx] = [
                h[0] + (t0 - h[0]) * gl,
                h[1] + (t1 - h[1]) * gab,
                h[2] + (t2 - h[2]) * gab,
            ];
        }
    }

    // Frequency-separated masked low-frequency OKLab restoration for Wavelet / Strict.
    if matches!(effective, ColorLockMode::Wavelet | ColorLockMode::Strict) {
        let cwu = cw as usize;
        let hu = hd_h as usize;
        let nc = cwu * hu;
        let mut o_lab = vec![[0.0f32; 3]; nc];
        let mut o_wt = vec![0.0f32; nc];
        let mut h_lab = vec![[0.0f32; 3]; nc];
        let mut h_wt = vec![0.0f32; nc];
        for y in 0..hd_h {
            for x in 0..cw {
                let ci = (y as usize) * cwu + (x as usize);
                let op = orig_up.get_pixel(x, y).0;
                if op[3] >= alpha_cutoff {
                    o_lab[ci] = srgb_to_oklab(op[0], op[1], op[2]);
                    o_wt[ci] = 1.0;
                }
                let fi = (y * hd_w + ax + x) as usize;
                if hd.get_pixel(ax + x, y).0[3] >= alpha_cutoff {
                    h_lab[ci] = lab_full[fi];
                    h_wt[ci] = 1.0;
                }
            }
        }
        let rad = (scale as usize * 2).clamp(3, 14);
        let (o1, ow1) = normalized_box_blur_oklab(&o_lab, &o_wt, cwu, hu, rad);
        let (o_lo, o_low) = normalized_box_blur_oklab(&o1, &ow1, cwu, hu, rad);
        let (h1, hw1) = normalized_box_blur_oklab(&h_lab, &h_wt, cwu, hu, rad);
        let (h_lo, h_low) = normalized_box_blur_oklab(&h1, &hw1, cwu, hu, rad);

        let (sl, sab) = if effective == ColorLockMode::Strict {
            (0.92f32, 1.0f32)
        } else {
            (0.78f32, 0.92f32)
        };
        let mut left_d = vec![[0.0f32; 3]; hu];
        let mut right_d = vec![[0.0f32; 3]; hu];

        for y in 0..hd_h {
            for x in 0..cw {
                let ci = (y as usize) * cwu + (x as usize);
                if o_low[ci] < 0.12 || h_low[ci] < 0.12 {
                    continue;
                }
                let fi = (y * hd_w + ax + x) as usize;
                if hd.get_pixel(ax + x, y).0[3] < alpha_cutoff {
                    continue;
                }
                let mut dl = (o_lo[ci][0] - h_lo[ci][0]) * sl;
                let mut da = (o_lo[ci][1] - h_lo[ci][1]) * sab;
                let mut db = (o_lo[ci][2] - h_lo[ci][2]) * sab;
                dl = dl.clamp(-0.35, 0.35);
                da = da.clamp(-0.22, 0.22);
                db = db.clamp(-0.22, 0.22);
                let mut cur = [lab_full[fi][0] + dl, lab_full[fi][1] + da, lab_full[fi][2] + db];
                // Keep truly neutral grays/silvers from picking up invented chroma tint.
                let orig_c = o_lo[ci][1].hypot(o_lo[ci][2]);
                if orig_c < 0.014 {
                    cur[1] *= 0.30;
                    cur[2] *= 0.30;
                }
                if x == 0 {
                    left_d[y as usize] = [cur[0] - lab_full[fi][0], cur[1] - lab_full[fi][1], cur[2] - lab_full[fi][2]];
                }
                if x + 1 == cw {
                    right_d[y as usize] = [cur[0] - lab_full[fi][0], cur[1] - lab_full[fi][1], cur[2] - lab_full[fi][2]];
                }
                lab_full[fi] = cur;
            }
        }

        // Seamless exponential extrapolation of center boundary delta into 16:9 outpaint wings.
        if is_widescreen {
            let decay = 48.0f32;
            let smooth_col = |col: &[[f32; 3]]| -> Vec<[f32; 3]> {
                let mut s = vec![[0.0f32; 3]; col.len()];
                let r = 8usize;
                for y in 0..col.len() {
                    let y0 = y.saturating_sub(r);
                    let y1 = (y + r + 1).min(col.len());
                    let inv = 1.0 / (y1 - y0) as f32;
                    for yy in y0..y1 {
                        s[y][0] += col[yy][0] * inv;
                        s[y][1] += col[yy][1] * inv;
                        s[y][2] += col[yy][2] * inv;
                    }
                }
                s
            };
            let ld = smooth_col(&left_d);
            let rd = smooth_col(&right_d);
            for y in 0..hd_h {
                let d_l = ld[y as usize];
                for x in 0..ax {
                    let dist = (ax - x) as f32;
                    let k = (-dist / decay).exp();
                    let fi = (y * hd_w + x) as usize;
                    lab_full[fi][0] += d_l[0] * k;
                    lab_full[fi][1] += d_l[1] * k;
                    lab_full[fi][2] += d_l[2] * k;
                }
                let d_r = rd[y as usize];
                for x in (ax + cw)..hd_w {
                    let dist = (x - (ax + cw) + 1) as f32;
                    let k = (-dist / decay).exp();
                    let fi = (y * hd_w + x) as usize;
                    lab_full[fi][0] += d_r[0] * k;
                    lab_full[fi][1] += d_r[1] * k;
                    lab_full[fi][2] += d_r[2] * k;
                }
            }
        }
    }

    let gamut = if collect_gamut && o_vals[0].len() >= 16 {
        let mut bounds = [(0.0f32, 1.0f32); 3];
        for k in 0..3 {
            o_vals[k].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = o_vals[k].len();
            let lo = o_vals[k][(n / 100).min(n - 1)];
            let hi = o_vals[k][((n * 99) / 100).min(n - 1)];
            let pad = if k == 0 { 0.045 } else { 0.03 };
            bounds[k] = (lo - pad, hi + pad);
        }
        Some(bounds)
    } else {
        None
    };

    let mut out = hd.clone();
    for y in 0..hd_h {
        for x in 0..hd_w {
            let p = out.get_pixel_mut(x, y);
            if p[3] < alpha_cutoff {
                continue;
            }
            let mut lab = lab_full[(y * hd_w + x) as usize];
            if let Some(b) = gamut {
                lab[0] = lab[0].clamp(b[0].0, b[0].1);
                lab[1] = lab[1].clamp(b[1].0, b[1].1);
                lab[2] = lab[2].clamp(b[2].0, b[2].1);
            }
            let [r, g, b] = oklab_to_srgb(lab[0], lab[1], lab[2]);
            p[0] = r;
            p[1] = g;
            p[2] = b;
        }
    }

    let hd_center_new = if is_widescreen {
        imageops::crop_imm(&out, ax, 0, cw, hd_h).to_image()
    } else {
        out.clone()
    };
    let (de, lb, cr) = measure_color_stats(orig_1x, &hd_center_new, alpha_cutoff);
    (
        out,
        ColorQa {
            delta_e: de,
            delta_e_raw: de_raw,
            luma_bias: lb,
            chroma_ratio: cr,
            applied: true,
        },
    )
}

/// Count leftover solid outpaint mask pixels in the left and right wings of a 16:9 image.
pub fn count_mask_residue_wings(img: &RgbaImage, mode: ChromaMode, ax: u32, center_w: u32) -> usize {
    if matches!(mode, ChromaMode::Opaque | ChromaMode::Luma) {
        return 0;
    }
    let [cr, cg, cb] = mode.rgb();
    let w = img.width();
    let h = img.height();
    let right_x = (ax + center_w).min(w);
    let mut hits = 0usize;
    let is_mask = |p: [u8; 4]| -> bool {
        if p[3] <= 20 {
            return false;
        }
        let l1 = (p[0] as i32 - cr as i32).abs()
            + (p[1] as i32 - cg as i32).abs()
            + (p[2] as i32 - cb as i32).abs();
        l1 < 65
    };
    for y in 0..h {
        for x in 0..ax.min(w) {
            if is_mask(img.get_pixel(x, y).0) {
                hits += 1;
            }
        }
        for x in right_x..w {
            if is_mask(img.get_pixel(x, y).0) {
                hits += 1;
            }
        }
    }
    hits
}

/// Measure vertical seam jump ratio at column `seam_x` (mean RGB diff `seam_x-1 <-> seam_x`
/// divided by adjacent interior baseline diff). Values `> 2.5` indicate a visible seam line.
pub fn measure_seam_jump_vertical(img: &RgbaImage, seam_x: u32) -> f32 {
    let w = img.width();
    let h = img.height();
    if seam_x < 3 || seam_x + 3 >= w || h < 4 {
        return 1.0;
    }
    let col_diff = |x0: u32, x1: u32| -> f64 {
        let mut s = 0u64;
        for y in 0..h {
            let a = img.get_pixel(x0, y).0;
            let b = img.get_pixel(x1, y).0;
            s += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
        }
        s as f64 / (h as f64 * 3.0)
    };
    let seam = col_diff(seam_x - 1, seam_x);
    let base = ((col_diff(seam_x - 3, seam_x - 2) + col_diff(seam_x + 1, seam_x + 2)) * 0.5).max(2.0);
    (((seam / base) as f32) * 100.0).round() / 100.0
}

pub fn measure_seam_jump_horizontal(img: &RgbaImage, seam_y: u32) -> f32 {
    let w = img.width();
    let h = img.height();
    if seam_y < 3 || seam_y + 3 >= h || w < 4 {
        return 1.0;
    }
    let row_diff = |y0: u32, y1: u32| -> f64 {
        let mut s = 0u64;
        for x in 0..w {
            let a = img.get_pixel(x, y0).0;
            let b = img.get_pixel(x, y1).0;
            s += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
        }
        s as f64 / (w as f64 * 3.0)
    };
    let seam = row_diff(seam_y - 1, seam_y);
    let base = ((row_diff(seam_y - 3, seam_y - 2) + row_diff(seam_y + 1, seam_y + 2)) * 0.5).max(2.0);
    (((seam / base) as f32) * 100.0).round() / 100.0
}

/// Stitch overlapping macro-tiles back into a single seamless `(orig_w * scale) × (orig_h * scale)`
/// canvas using raised-cosine feather ramps across every non-zero overlap edge.
pub fn stitch_macro_tiles(
    orig_w: u32,
    orig_h: u32,
    scale: u32,
    tiles: &[(MacroRegion, RgbaImage)],
) -> RgbaImage {
    let out_w = (orig_w * scale).max(1);
    let out_h = (orig_h * scale).max(1);
    let n = (out_w * out_h) as usize;
    let mut acc = vec![[0.0f64; 5]; n]; // r, g, b, a, weight

    let ramp = |d: u32, ov: u32| -> f64 {
        if ov == 0 || d >= ov {
            1.0
        } else {
            let t = (d as f64 + 0.5) / ov as f64;
            0.5 - 0.5 * (std::f64::consts::PI * t).cos()
        }
    };

    for (reg, img) in tiles {
        let tw = (reg.w * scale).max(1);
        let th = (reg.h * scale).max(1);
        let owned;
        let src = if img.width() == tw && img.height() == th {
            img
        } else {
            owned = imageops::resize(img, tw, th, imageops::FilterType::Lanczos3);
            &owned
        };
        let ox = reg.x * scale;
        let oy = reg.y * scale;
        let ov_l = reg.ov_l * scale;
        let ov_r = reg.ov_r * scale;
        let ov_t = reg.ov_t * scale;
        let ov_b = reg.ov_b * scale;

        for y in 0..th {
            let gy = oy + y;
            if gy >= out_h {
                break;
            }
            let wy = ramp(y, ov_t).min(ramp(th.saturating_sub(1 + y), ov_b)).max(1e-4);
            for x in 0..tw {
                let gx = ox + x;
                if gx >= out_w {
                    break;
                }
                let wx = ramp(x, ov_l).min(ramp(tw.saturating_sub(1 + x), ov_r)).max(1e-4);
                let w = wx * wy;
                let p = src.get_pixel(x, y).0;
                let idx = (gy * out_w + gx) as usize;
                acc[idx][0] += p[0] as f64 * w;
                acc[idx][1] += p[1] as f64 * w;
                acc[idx][2] += p[2] as f64 * w;
                acc[idx][3] += p[3] as f64 * w;
                acc[idx][4] += w;
            }
        }
    }

    let mut out = RgbaImage::from_pixel(out_w, out_h, Rgba([0, 0, 0, 0]));
    for y in 0..out_h {
        for x in 0..out_w {
            let a = acc[(y * out_w + x) as usize];
            if a[4] > 0.0 {
                out.put_pixel(
                    x,
                    y,
                    Rgba([
                        (a[0] / a[4]).round().clamp(0.0, 255.0) as u8,
                        (a[1] / a[4]).round().clamp(0.0, 255.0) as u8,
                        (a[2] / a[4]).round().clamp(0.0, 255.0) as u8,
                        (a[3] / a[4]).round().clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
    }
    out
}

/// Detect bounding box `[x, y, w, h]` of active non-transparent pixels (`alpha >= cutoff`).
/// Returns `None` if image has no transparency margin at all or is completely empty.
pub fn detect_active_trim(img: &RgbaImage, alpha_cutoff: u8) -> Option<[u32; 4]> {
    let w = img.width();
    let h = img.height();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if img.get_pixel(x, y).0[3] >= alpha_cutoff {
                any = true;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if !any {
        return None;
    }
    let tw = x1 - x0 + 1;
    let th = y1 - y0 + 1;
    if x0 == 0 && y0 == 0 && tw == w && th == h {
        None
    } else {
        Some([x0, y0, tw, th])
    }
}
