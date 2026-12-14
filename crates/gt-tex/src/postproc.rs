use crate::formats::{encode_tim, encode_tm2, u8_to_ps2_alpha};
use crate::manifest::reslice_tiles;
use anyhow::{Context, Result};
use gt_core::{LayoutReviewStatus, TargetLang, TextureFormat, TextureLayout, TextureRecord};
use image::{Rgba, RgbaImage, imageops};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Anti-halo alpha-bleed dilation (0 tokens): spreads RGB of opaque pixels outward into `alpha == 0`
/// pixels so GPU/emulator bilinear filtering NEVER draws dark/white halos on transparent borders.
pub fn bleed_alpha_rgb(img: &mut RgbaImage, passes: u32) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    if w <= 1 || h <= 1 {
        return;
    }

    // Track which pixels already carry valid color information (start with alpha > 0).
    let mut valid: Vec<bool> = img.pixels().map(|p| p[3] > 0).collect();

    for _ in 0..passes.max(1) {
        let prev_img = img.clone();
        let prev_valid = valid.clone();
        let mut changed = false;

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                if prev_valid[idx] {
                    continue;
                }
                let mut r_sum = 0u32;
                let mut g_sum = 0u32;
                let mut b_sum = 0u32;
                let mut cnt = 0u32;

                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x + dx;
                        let ny = y + dy;
                        if nx >= 0 && nx < w && ny >= 0 && ny < h {
                            let nidx = (ny * w + nx) as usize;
                            if prev_valid[nidx] {
                                let p = prev_img.get_pixel(nx as u32, ny as u32);
                                r_sum += p[0] as u32;
                                g_sum += p[1] as u32;
                                b_sum += p[2] as u32;
                                cnt += 1;
                            }
                        }
                    }
                }

                if cnt > 0 {
                    let cur = img.get_pixel_mut(x as u32, y as u32);
                    cur[0] = (r_sum / cnt) as u8;
                    cur[1] = (g_sum / cnt) as u8;
                    cur[2] = (b_sum / cnt) as u8;
                    // Keep alpha == 0! Only bleed hidden RGB.
                    valid[idx] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Recover true RGBA transparency when an AI image-edit model (Nano Banana / AI Studio) returned
/// an opaque image (black/checkerboard/solid background) over a transparent original texture.
pub fn recover_rgba_from_reference(edited: &RgbaImage, original: &RgbaImage) -> RgbaImage {
    let target_w = edited.width();
    let target_h = edited.height();
    let ref_scaled = if original.width() != target_w || original.height() != target_h {
        imageops::resize(original, target_w, target_h, imageops::FilterType::Lanczos3)
    } else {
        original.clone()
    };

    // If the original has no transparency at all, keep edited RGBA as-is.
    if !ref_scaled.pixels().any(|p| p[3] < 250) {
        return edited.clone();
    }

    // If edited already preserves meaningful transparency (> 5% transparent pixels), enforce ATST & anti-halo bleed.
    let edited_trans = edited.pixels().filter(|p| p[3] < 16).count();
    let total_px = (target_w * target_h).max(1) as usize;
    if edited_trans * 20 >= total_px {
        let mut out = edited.clone();
        crate::upscale::enforce_atst_cutoff(&mut out, crate::upscale::DEFAULT_ATST_CUTOFF);
        bleed_alpha_rgb(&mut out, 6);
        return out;
    }

    // Estimate the solid background color emitted by the image model using pixels where original alpha == 0.
    let mut bg_r = 0u64;
    let mut bg_g = 0u64;
    let mut bg_b = 0u64;
    let mut bg_cnt = 0u64;
    for (ep, op) in edited.pixels().zip(ref_scaled.pixels()) {
        if op[3] < 8 {
            bg_r += ep[0] as u64;
            bg_g += ep[1] as u64;
            bg_b += ep[2] as u64;
            bg_cnt += 1;
        }
    }
    let bg = if bg_cnt > 0 {
        [
            (bg_r / bg_cnt) as i32,
            (bg_g / bg_cnt) as i32,
            (bg_b / bg_cnt) as i32,
        ]
    } else {
        [0, 0, 0]
    };

    let mut out = RgbaImage::new(target_w, target_h);
    for y in 0..target_h {
        for x in 0..target_w {
            let ep = edited.get_pixel(x, y);
            let op = ref_scaled.get_pixel(x, y);
            let dist = ((ep[0] as i32 - bg[0]).pow(2)
                + (ep[1] as i32 - bg[1]).pow(2)
                + (ep[2] as i32 - bg[2]).pow(2)) as f32;
            let dist = dist.sqrt();

            // Preserve any original opaque region OR new translated strokes that strongly differ from bg.
            let alpha = if op[3] >= 32 {
                op[3]
            } else if dist < 18.0 {
                0
            } else if dist < 42.0 {
                (((dist - 18.0) / 24.0) * 255.0).round().clamp(0.0, 255.0) as u8
            } else {
                255
            };
            out.put_pixel(x, y, Rgba([ep[0], ep[1], ep[2], alpha]));
        }
    }

    crate::upscale::enforce_atst_cutoff(&mut out, crate::upscale::DEFAULT_ATST_CUTOFF);
    bleed_alpha_rgb(&mut out, 6);
    out
}

/// Propagate a translated/upscaled representative layout (`HD_0`) onto a CLUT/color variant (`P_k`):
/// - Case A (uniform global recolor / dim / hover / translated glyphs): affine per-channel RGB gain.
/// - Case B (multi-region CLUT palette swap, e.g., blue vs red gem/trim): preserves `HD_0` high-frequency
///   luminance (`Y_HD0`) and alpha while transferring local YCbCr chromatic delta from `1x(P_0) -> 1x(P_k)`.
pub fn propagate_clut_variant(
    orig_rep: &RgbaImage,
    orig_variant: &RgbaImage,
    translated_rep: &RgbaImage,
) -> RgbaImage {
    let mut sum_rep = [0.0f64; 3];
    let mut sum_var = [0.0f64; 3];
    let mut sum_dcb = 0.0f64;
    let mut sum_dcr = 0.0f64;
    let mut sum_dcb_sq = 0.0f64;
    let mut sum_dcr_sq = 0.0f64;
    let mut sum_alpha_rep = 0.0f64;
    let mut sum_alpha_var = 0.0f64;
    let mut count = 0.0f64;

    let w = orig_rep.width().min(orig_variant.width());
    let h = orig_rep.height().min(orig_variant.height());
    for y in 0..h {
        for x in 0..w {
            let r = orig_rep.get_pixel(x, y);
            let v = orig_variant.get_pixel(x, y);
            if r[3] > 20 && v[3] > 20 {
                sum_rep[0] += r[0] as f64;
                sum_rep[1] += r[1] as f64;
                sum_rep[2] += r[2] as f64;
                sum_var[0] += v[0] as f64;
                sum_var[1] += v[1] as f64;
                sum_var[2] += v[2] as f64;
                sum_alpha_rep += r[3] as f64;
                sum_alpha_var += v[3] as f64;

                let (_, cb_r, cr_r) = rgb_to_ycbcr(r[0], r[1], r[2]);
                let (_, cb_v, cr_v) = rgb_to_ycbcr(v[0], v[1], v[2]);
                let dcb = (cb_v - cb_r) as f64;
                let dcr = (cr_v - cr_r) as f64;
                sum_dcb += dcb;
                sum_dcr += dcr;
                sum_dcb_sq += dcb * dcb;
                sum_dcr_sq += dcr * dcr;
                count += 1.0;
            }
        }
    }

    if count <= 0.0 {
        let mut out = translated_rep.clone();
        bleed_alpha_rgb(&mut out, 4);
        return out;
    }

    let mean_dcb = sum_dcb / count;
    let mean_dcr = sum_dcr / count;
    let var_chroma = ((sum_dcb_sq / count - mean_dcb * mean_dcb).max(0.0)
        + (sum_dcr_sq / count - mean_dcr * mean_dcr).max(0.0))
    .sqrt();
    let alpha_scale = ((sum_alpha_var + 1.0) / (sum_alpha_rep + 1.0)).clamp(0.1, 1.0);

    let mut out = translated_rep.clone();
    let hd_w = out.width().max(1);
    let hd_h = out.height().max(1);

    // Case B: Distinct multi-region palette swap -> local YCbCr chromatic delta preserving HD luminance!
    if var_chroma > 18.0 && w > 0 && h > 0 {
        for (x, y, p) in out.enumerate_pixels_mut() {
            if p[3] == 0 {
                continue;
            }
            let ox = ((x as u64 * w as u64) / hd_w as u64).min((w - 1) as u64) as u32;
            let oy = ((y as u64 * h as u64) / hd_h as u64).min((h - 1) as u64) as u32;
            let rp = orig_rep.get_pixel(ox, oy);
            let vp = orig_variant.get_pixel(ox, oy);

            let (y_hd, cb_hd, cr_hd) = rgb_to_ycbcr(p[0], p[1], p[2]);
            let (lum_ratio, dcb, dcr) = if rp[3] > 20 && vp[3] > 20 {
                let (yr, cbr, crr) = rgb_to_ycbcr(rp[0], rp[1], rp[2]);
                let (yv, cbv, crv) = rgb_to_ycbcr(vp[0], vp[1], vp[2]);
                let lr = ((yv + 12.0) / (yr + 12.0)).clamp(0.25, 2.5);
                (lr, cbv - cbr, crv - crr)
            } else {
                (1.0, mean_dcb as f32, mean_dcr as f32)
            };
            let (nr, ng, nb) = ycbcr_to_rgb(
                (y_hd * lum_ratio).clamp(0.0, 255.0),
                (cb_hd + dcb).clamp(0.0, 255.0),
                (cr_hd + dcr).clamp(0.0, 255.0),
            );
            p[0] = nr;
            p[1] = ng;
            p[2] = nb;
            if alpha_scale < 0.98 {
                p[3] = ((p[3] as f64) * alpha_scale).round().clamp(0.0, 255.0) as u8;
            }
        }
    } else {
        // Case A: Uniform global recolor / tint / hover / disabled state
        let gain = [
            ((sum_var[0] + 1.0) / (sum_rep[0] + 1.0)).clamp(0.2, 3.0),
            ((sum_var[1] + 1.0) / (sum_rep[1] + 1.0)).clamp(0.2, 3.0),
            ((sum_var[2] + 1.0) / (sum_rep[2] + 1.0)).clamp(0.2, 3.0),
        ];
        for p in out.pixels_mut() {
            if p[3] > 0 {
                p[0] = ((p[0] as f64) * gain[0]).round().clamp(0.0, 255.0) as u8;
                p[1] = ((p[1] as f64) * gain[1]).round().clamp(0.0, 255.0) as u8;
                p[2] = ((p[2] as f64) * gain[2]).round().clamp(0.0, 255.0) as u8;
                if alpha_scale < 0.98 {
                    p[3] = ((p[3] as f64) * alpha_scale).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    bleed_alpha_rgb(&mut out, 4);
    out
}

#[inline]
fn rgb_to_ycbcr(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = r as f32;
    let gf = g as f32;
    let bf = b as f32;
    let y = 0.299 * rf + 0.587 * gf + 0.114 * bf;
    let cb = 128.0 - 0.168736 * rf - 0.331264 * gf + 0.5 * bf;
    let cr = 128.0 + 0.5 * rf - 0.418688 * gf - 0.081312 * bf;
    (y, cb, cr)
}

#[inline]
fn ycbcr_to_rgb(y: f32, cb: f32, cr: f32) -> (u8, u8, u8) {
    let r = (y + 1.402 * (cr - 128.0)).round().clamp(0.0, 255.0) as u8;
    let g = (y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0))
        .round()
        .clamp(0.0, 255.0) as u8;
    let b = (y + 1.772 * (cb - 128.0)).round().clamp(0.0, 255.0) as u8;
    (r, g, b)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RgbaValidation {
    pub valid: bool,
    pub width: u32,
    pub height: u32,
    pub transparent_pixels: usize,
    pub atst_noise_pixels: usize,
    pub ps2_alpha_max: u8,
    pub dark_halo_risk_pixels: usize,
    pub issues: Vec<String>,
}

/// Deterministic 0-token validation of RGBA transparency, ATST alpha noise (`1..19`), dark-halo risk,
/// and PS2 `0..128` alpha range.
pub fn validate_rgba_hygiene(
    img: &RgbaImage,
    expect_alpha: bool,
    is_ps2: bool,
) -> RgbaValidation {
    let mut trans = 0usize;
    let mut atst_noise = 0usize;
    let mut ps2_max = 0u8;
    let mut halo_risk = 0usize;
    let w = img.width();
    let h = img.height();

    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            let ps2_a = u8_to_ps2_alpha(p[3]);
            if ps2_a > ps2_max {
                ps2_max = ps2_a;
            }
            if p[3] > 0 && p[3] < crate::upscale::DEFAULT_ATST_CUTOFF {
                atst_noise += 1;
            }
            if p[3] == 0 {
                trans += 1;
                // Check if this transparent pixel sits directly adjacent to bright opaque text with black RGB (halo!)
                if p[0] == 0 && p[1] == 0 && p[2] == 0 {
                    let bright_neighbor = (x > 0 && is_bright_opaque(img.get_pixel(x - 1, y)))
                        || (x + 1 < w && is_bright_opaque(img.get_pixel(x + 1, y)))
                        || (y > 0 && is_bright_opaque(img.get_pixel(x, y - 1)))
                        || (y + 1 < h && is_bright_opaque(img.get_pixel(x, y + 1)));
                    if bright_neighbor {
                        halo_risk += 1;
                    }
                }
            }
        }
    }

    let mut issues = Vec::new();
    if expect_alpha && trans == 0 {
        issues.push("original texture had transparency, but output has 0 transparent pixels (solid background leak)".into());
    }
    if expect_alpha && atst_noise > 0 {
        issues.push(format!(
            "{atst_noise} pixels have ATST alpha noise 1..19 (renders as black box on console hardware; apply enforce_atst_cutoff)"
        ));
    }
    if halo_risk > 8 {
        issues.push(format!(
            "{halo_risk} border transparent pixels have black RGB beside bright strokes (run bleed_alpha_rgb)"
        ));
    }
    if is_ps2 && ps2_max > 128 {
        issues.push(format!("PS2 alpha exceeded 128 ({ps2_max})"));
    }

    RgbaValidation {
        valid: issues.is_empty(),
        width: w,
        height: h,
        transparent_pixels: trans,
        atst_noise_pixels: atst_noise,
        ps2_alpha_max: ps2_max,
        dark_halo_risk_pixels: halo_risk,
        issues,
    }
}

#[inline]
fn is_bright_opaque(p: &Rgba<u8>) -> bool {
    p[3] >= 128 && ((p[0] as u16 + p[1] as u16 + p[2] as u16) / 3) >= 80
}

// ---- Dual-Track Exporter (/inserir-iso Trilha A 1x Native + Trilha B 4x HD Recomp/Emulator) ----

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DualTrackExportReport {
    pub trilha_a_dir: String,
    pub trilha_b_dir: String,
    pub layouts_exported: usize,
    pub track_a_files: Vec<String>,
    pub track_b_files: Vec<String>,
    pub skipped_unapproved: usize,
}

/// Export approved texture layouts for `target_lang` simultaneously to:
/// - **Trilha A (1x native ISO/CUE):** crisp downscale, tile re-slicing, CLUT/PS2-alpha native `.tim`/`.tm2` + 1x RGBA PNG.
/// - **Trilha B (4x HD Recomp/Emulator):** lossless 4x RGBA PNGs + propagated CLUT variants (ready for `replacements/`).
pub fn export_dual_track(
    layouts: &[TextureLayout],
    textures: &[TextureRecord],
    target_lang: TargetLang,
    out_root: &Path,
    require_approved: bool,
) -> Result<DualTrackExportReport> {
    let lang_root = out_root.join(target_lang.as_str());
    let track_a = lang_root.join("trilha_a_1x_iso");
    let track_b = lang_root.join("trilha_b_4x_hd");
    fs::create_dir_all(&track_a)?;
    fs::create_dir_all(&track_b)?;

    let tex_by_png: BTreeMap<&str, &TextureRecord> = textures
        .iter()
        .map(|t| (t.extracted_png.as_str(), t))
        .collect();
    let tex_by_id: BTreeMap<&str, &TextureRecord> =
        textures.iter().map(|t| (t.id.as_str(), t)).collect();

    let mut a_files = Vec::new();
    let mut b_files = Vec::new();
    let mut exported = 0usize;
    let mut skipped = 0usize;

    for lyt in layouts {
        if require_approved && lyt.review_status_for(target_lang) != LayoutReviewStatus::Approved {
            skipped += 1;
            continue;
        }
        let Some(trans_path) = lyt.translated_path_for(target_lang) else {
            continue;
        };
        if !Path::new(trans_path).exists() {
            continue;
        }
        let mut trans_img = image::open(trans_path)
            .with_context(|| format!("opening translated layout {}", trans_path))?
            .to_rgba8();
        bleed_alpha_rgb(&mut trans_img, 6);

        // If layout was assembled from multi-part/VRAM tiles, re-slice primary AND any extra CLUT assemblies!
        if let Some(ref ts) = lyt.tile_assembly {
            let orig_rep = image::open(&ts.assembled_orig_path)
                .map(|im| im.to_rgba8())
                .ok();
            let mut all_specs = Vec::with_capacity(1 + lyt.extra_tile_assemblies.len());
            all_specs.push(ts);
            for extra in &lyt.extra_tile_assemblies {
                all_specs.push(extra);
            }

            let is_subrect_mode = |s: &gt_core::TileAssemblySpec| -> bool {
                s.slices
                    .iter()
                    .any(|sl| sl.src_w > 0 || sl.src_h > 0 || sl.flip_x || sl.flip_y)
            };

            for (spec_idx, spec) in all_specs.into_iter().enumerate() {
                let spec_trans_img = if spec_idx == 0 {
                    trans_img.clone()
                } else if let (Some(rep_orig), Ok(var_orig)) =
                    (&orig_rep, image::open(&spec.assembled_orig_path))
                {
                    propagate_clut_variant(rep_orig, &var_orig.to_rgba8(), &trans_img)
                } else {
                    trans_img.clone()
                };

                let slices_1x = reslice_tiles(&spec_trans_img, spec, 1)?;
                let slices_4x = reslice_tiles(&spec_trans_img, spec, 4)?;
                let subrects = is_subrect_mode(spec);

                for (tid, img1x) in slices_1x {
                    let p_png = track_a.join(format!("{tid}.png"));
                    let final_1x = if subrects && p_png.exists() {
                        merge_subrects_onto_existing(&p_png, &img1x, &spec.slices, &tid, 1)?
                    } else {
                        img1x
                    };
                    final_1x.save(&p_png)?;
                    if !a_files.iter().any(|x| x == &p_png.to_string_lossy()) {
                        a_files.push(p_png.to_string_lossy().into_owned());
                    }
                    if let Some(trec) = tex_by_id.get(tid.as_str()) {
                        write_console_native(&final_1x, trec, &track_a, &mut a_files)?;
                    }
                }
                for (tid, img4x) in slices_4x {
                    let p_hd = track_b.join(format!("{tid}_4x.png"));
                    let final_4x = if subrects && p_hd.exists() {
                        merge_subrects_onto_existing(&p_hd, &img4x, &spec.slices, &tid, 4)?
                    } else {
                        img4x
                    };
                    final_4x.save(&p_hd)?;
                    if !b_files.iter().any(|x| x == &p_hd.to_string_lossy()) {
                        b_files.push(p_hd.to_string_lossy().into_owned());
                    }
                }
            }
            exported += 1;
            continue;
        }

        // Non-tiled layout: propagate to all CLUT variants and emit both 1x and 4x.
        let orig_rep = image::open(&lyt.arquivo_rep)?.to_rgba8();
        for var_path in &lyt.variantes {
            let var_img = if var_path == &lyt.arquivo_rep {
                trans_img.clone()
            } else if let Ok(ov) = image::open(var_path) {
                propagate_clut_variant(&orig_rep, &ov.to_rgba8(), &trans_img)
            } else {
                trans_img.clone()
            };

            let trec = tex_by_png.get(var_path.as_str()).copied();
            let base_id = trec
                .map(|t| t.id.clone())
                .unwrap_or_else(|| format!("{}_var", lyt.key));

            // Trilha A: exact 1x native size + native console TIM/TM2 encoding if applicable.
            // For 16:9 widescreen outpaints, crop the exact 4:3 central region before downscaling to 1x!
            let src_for_1x = if lyt.is_169_outpaint && lyt.wide_w > lyt.width && var_img.width() > lyt.width * 4 {
                let scale_w = var_img.width() as f32 / lyt.wide_w.max(1) as f32;
                let crop_x = ((lyt.anchor_x as f32) * scale_w).round() as u32;
                let crop_w = (((lyt.width as f32) * scale_w).round() as u32)
                    .min(var_img.width().saturating_sub(crop_x));
                imageops::crop_imm(&var_img, crop_x, 0, crop_w.max(1), var_img.height()).to_image()
            } else {
                var_img.clone()
            };
            let img_1x = if src_for_1x.width() != lyt.width || src_for_1x.height() != lyt.height {
                let mut resized =
                    imageops::resize(&src_for_1x, lyt.width, lyt.height, imageops::FilterType::Lanczos3);
                if lyt.has_alpha {
                    crate::upscale::enforce_atst_cutoff(&mut resized, crate::upscale::DEFAULT_ATST_CUTOFF);
                }
                bleed_alpha_rgb(&mut resized, 4);
                resized
            } else {
                src_for_1x
            };
            let a_png = track_a.join(format!("{base_id}.png"));
            img_1x.save(&a_png)?;
            a_files.push(a_png.to_string_lossy().into_owned());
            if let Some(tr) = trec {
                write_console_native(&img_1x, tr, &track_a, &mut a_files)?;
            }

            // Trilha B: 4x HD RGBA (preserving full 16:9 width for outpainted widescreen scenes!)
            let target_4w = if lyt.is_169_outpaint && lyt.wide_w > lyt.width {
                lyt.wide_w * 4
            } else {
                lyt.width * 4
            };
            let target_4h = lyt.height * 4;
            let img_4x = if var_img.width() == target_4w && var_img.height() == target_4h {
                var_img
            } else {
                let mut up =
                    imageops::resize(&var_img, target_4w, target_4h, imageops::FilterType::Lanczos3);
                if lyt.has_alpha {
                    crate::upscale::enforce_atst_cutoff(&mut up, crate::upscale::DEFAULT_ATST_CUTOFF);
                }
                bleed_alpha_rgb(&mut up, 4);
                up
            };
            let b_png = track_b.join(format!("{base_id}_4x.png"));
            img_4x.save(&b_png)?;
            b_files.push(b_png.to_string_lossy().into_owned());
        }
        exported += 1;
    }

    Ok(DualTrackExportReport {
        trilha_a_dir: track_a.to_string_lossy().into_owned(),
        trilha_b_dir: track_b.to_string_lossy().into_owned(),
        layouts_exported: exported,
        track_a_files: a_files,
        track_b_files: b_files,
        skipped_unapproved: skipped,
    })
}

fn merge_subrects_onto_existing(
    existing_path: &Path,
    new_sheet: &RgbaImage,
    slices: &[gt_core::TileSlice],
    tid: &str,
    scale: u32,
) -> Result<RgbaImage> {
    let mut base = image::open(existing_path)?.to_rgba8();
    if base.dimensions() != new_sheet.dimensions() {
        return Ok(new_sheet.clone());
    }
    for sl in slices {
        if sl.texture_id == tid && sl.src_w > 0 && sl.src_h > 0 {
            let crop = imageops::crop_imm(
                new_sheet,
                sl.src_x * scale,
                sl.src_y * scale,
                sl.src_w * scale,
                sl.src_h * scale,
            )
            .to_image();
            imageops::replace(
                &mut base,
                &crop,
                (sl.src_x * scale) as i64,
                (sl.src_y * scale) as i64,
            );
        }
    }
    Ok(base)
}

fn write_console_native(
    img_1x: &RgbaImage,
    trec: &TextureRecord,
    track_a: &Path,
    a_files: &mut Vec<String>,
) -> Result<()> {
    match trec.format {
        TextureFormat::Tim => {
            let bpp = if trec.bpp == 4 || trec.bpp == 8 {
                trec.bpp
            } else {
                16
            };
            let bytes = encode_tim(img_1x, bpp)
                .with_context(|| format!("encoding Trilha A 1x TIM ({}bpp) for {}", bpp, trec.id))?;
            let p = track_a.join(format!("{}.tim", trec.id));
            fs::write(&p, bytes)?;
            a_files.push(p.to_string_lossy().into_owned());
        }
        TextureFormat::Tm2 => {
            let bpp = match trec.bpp {
                4 => 4,
                8 => 8,
                _ => 32,
            };
            let bytes = encode_tm2(img_1x, bpp)
                .with_context(|| format!("encoding Trilha A 1x TM2 ({}bpp) for {}", bpp, trec.id))?;
            let p = track_a.join(format!("{}.tm2", trec.id));
            fs::write(&p, bytes)?;
            a_files.push(p.to_string_lossy().into_owned());
        }
        _ => {}
    }
    Ok(())
}

// ---- Post-Colab HD & 16:9 Outpainting 0-Token Auditor ----

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColabAuditItem {
    pub filename: String,
    pub width: u32,
    pub height: u32,
    pub is_rgba8: bool,
    pub center_mean_abs_diff: Option<f32>,
    pub issues: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColabAuditReport {
    pub passed: bool,
    pub total_checked: usize,
    pub missing_from_pack: Vec<String>,
    pub failing_items: Vec<ColabAuditItem>,
    pub summary: String,
}

/// 0-token audit of `<jogo>_hd_pronto.zip` (or directory) returned from Colab SDXL + FLUX NF4:
/// verifies 100% RGBA8, expected coverage, and intact 4:3 center fidelity for 16:9 outpaints!
pub fn audit_colab_hd_pack(
    colab_pack: &Path,
    expected_textures: &[TextureRecord],
) -> Result<ColabAuditReport> {
    let mut loaded: BTreeMap<String, (image::ColorType, RgbaImage)> = BTreeMap::new();

    if colab_pack.is_file() {
        let f = File::open(colab_pack)?;
        let mut archive = zip::ZipArchive::new(f)?;
        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            if entry.is_dir() || !entry.name().to_ascii_lowercase().ends_with(".png") {
                continue;
            }
            let mut buf = Vec::new();
            entry.read_to_end(&mut buf)?;
            let dyn_img = image::load_from_memory(&buf)?;
            let ct = dyn_img.color();
            let fname = Path::new(entry.name())
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| entry.name().to_string());
            loaded.insert(fname, (ct, dyn_img.to_rgba8()));
        }
    } else if colab_pack.is_dir() {
        for entry in walkdir::WalkDir::new(colab_pack)
            .into_iter()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file())
        {
            if entry
                .path()
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("png"))
                .unwrap_or(false)
            {
                let dyn_img = image::open(entry.path())?;
                let ct = dyn_img.color();
                let fname = entry.file_name().to_string_lossy().into_owned();
                loaded.insert(fname, (ct, dyn_img.to_rgba8()));
            }
        }
    }

    let mut missing = Vec::new();
    let mut failing = Vec::new();

    for trec in expected_textures {
        let key_exact = format!("{}.png", trec.id);
        let key_4x = format!("{}_4x.png", trec.id);
        let found = loaded
            .get(&key_exact)
            .map(|v| (key_exact.as_str(), v))
            .or_else(|| loaded.get(&key_4x).map(|v| (key_4x.as_str(), v)));

        let Some((fname, (ct, hd_img))) = found else {
            missing.push(trec.id.clone());
            continue;
        };

        let mut issues = Vec::new();
        let is_rgba8 = matches!(ct, image::ColorType::Rgba8);
        if !is_rgba8 {
            issues.push(format!("not RGBA8 (got {ct:?})"));
        }

        // Verify transparency & anti-halo hygiene whenever original texture had alpha.
        if trec.has_alpha {
            let hyg = validate_rgba_hygiene(hd_img, true, trec.ps2_alpha);
            if !hyg.valid {
                issues.extend(hyg.issues);
            }
        }

        // Strict dimension & 4:3->16:9 center alignment audit (never silently skip invalid sizes!).
        let mut center_diff = None;
        if trec.is_169_candidate {
            if hd_img.height() != trec.height * 4 {
                issues.push(format!(
                    "16:9 outpaint height mismatch: got {}px, expected 4x ({}px)",
                    hd_img.height(),
                    trec.height * 4
                ));
            } else if hd_img.width() <= trec.width * 4 {
                issues.push(format!(
                    "16:9 candidate missing horizontal widescreen expansion: got {}px, expected > 4x ({}px)",
                    hd_img.width(),
                    trec.width * 4
                ));
            } else if let Ok(orig) = image::open(&trec.extracted_png) {
                let orig_4x = imageops::resize(
                    &orig.to_rgba8(),
                    trec.width * 4,
                    trec.height * 4,
                    imageops::FilterType::Lanczos3,
                );
                let x_off = (hd_img.width() - orig_4x.width()) / 2;
                let mut abs_sum = 0u64;
                let mut px_cnt = 0u64;
                for y in 0..orig_4x.height() {
                    for x in 0..orig_4x.width() {
                        let a = hd_img.get_pixel(x_off + x, y);
                        let b = orig_4x.get_pixel(x, y);
                        abs_sum += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                            + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                            + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
                        px_cnt += 3;
                    }
                }
                let mad = (abs_sum as f32) / (px_cnt.max(1) as f32);
                center_diff = Some(mad);
                if mad > 12.0 {
                    issues.push(format!(
                        "16:9 outpaint center drifted from 4x original (MAD={mad:.2} > 12.0)"
                    ));
                }
            }
        } else if hd_img.width() != trec.width * 4 || hd_img.height() != trec.height * 4 {
            issues.push(format!(
                "HD texture dimensions {}x{} do not match expected 4x ({}x{})",
                hd_img.width(),
                hd_img.height(),
                trec.width * 4,
                trec.height * 4
            ));
        }

        if !issues.is_empty() {
            failing.push(ColabAuditItem {
                filename: fname.to_string(),
                width: hd_img.width(),
                height: hd_img.height(),
                is_rgba8,
                center_mean_abs_diff: center_diff,
                issues,
            });
        }
    }

    let passed = missing.is_empty() && failing.is_empty();
    let summary = format!(
        "Checked {} expected textures: {} missing, {} failing hygiene/center checks.",
        expected_textures.len(),
        missing.len(),
        failing.len()
    );

    Ok(ColabAuditReport {
        passed,
        total_checked: expected_textures.len(),
        missing_from_pack: missing,
        failing_items: failing,
        summary,
    })
}

/// Build a lightweight Colab upload zip (only manifest + source PNGs, NEVER heavy AI model weights).
pub fn export_colab_upload_zip(
    manifest_path: &Path,
    outpaint_path: &Path,
    textures: &[TextureRecord],
    out_zip: &Path,
) -> Result<(PathBuf, usize)> {
    if let Some(parent) = out_zip.parent() {
        fs::create_dir_all(parent)?;
    }
    let f = File::create(out_zip)?;
    let mut zw = zip::ZipWriter::new(f);
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);

    let mut count = 0usize;
    if manifest_path.exists() {
        zw.start_file("manifest_texturas.json", opts)?;
        zw.write_all(&fs::read(manifest_path)?)?;
        count += 1;
    }
    if outpaint_path.exists() {
        zw.start_file("manifest_outpaint_169.json", opts)?;
        zw.write_all(&fs::read(outpaint_path)?)?;
        count += 1;
    }
    for t in textures {
        let p = Path::new(&t.extracted_png);
        if p.exists() {
            zw.start_file(format!("textures/{}.png", t.id), opts)?;
            let mut src = File::open(p)?;
            std::io::copy(&mut src, &mut zw)?;
            count += 1;
        }
    }
    zw.finish()?;
    Ok((out_zip.to_path_buf(), count))
}
