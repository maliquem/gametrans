use image::{Rgba, RgbaImage, imageops};
use serde::{Deserialize, Serialize};

/// Candidate text bounding box found by 0-token pure-Rust connected-component edge analysis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateBox {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub vertical: bool,
    pub edge_density: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefilterDecision {
    pub likely_has_text: bool,
    pub edge_density: f32,
    pub foreground_ratio: f32,
    pub candidate_boxes: Vec<CandidateBox>,
    pub reason: String,
}

/// Stage 0 (0-token pure-Rust pre-filter): quickly discards blank, flat, single-color, or smooth
/// terrain/UV textures and extracts tight padded candidate text boxes for Stage 1 / Stage 2 OCR.
pub fn prefilter_text_texture(img: &RgbaImage) -> PrefilterDecision {
    let w = img.width();
    let h = img.height();
    if w < 12 || h < 8 {
        return PrefilterDecision {
            likely_has_text: false,
            edge_density: 0.0,
            foreground_ratio: 0.0,
            candidate_boxes: vec![],
            reason: "image too small for legible text".into(),
        };
    }

    let total = (w * h) as usize;
    let mut lum = vec![0u8; total];
    let mut opaque = vec![false; total];
    let mut opaque_cnt = 0usize;

    for y in 0..h {
        for x in 0..w {
            let p = img.get_pixel(x, y);
            let idx = (y * w + x) as usize;
            if p[3] >= 24 {
                opaque[idx] = true;
                opaque_cnt += 1;
                lum[idx] = ((77u32 * p[0] as u32 + 150u32 * p[1] as u32 + 29u32 * p[2] as u32) >> 8) as u8;
            }
        }
    }

    let fg_ratio = opaque_cnt as f32 / total.max(1) as f32;
    if opaque_cnt < 16 {
        return PrefilterDecision {
            likely_has_text: false,
            edge_density: 0.0,
            foreground_ratio: fg_ratio,
            candidate_boxes: vec![],
            reason: "nearly empty / fully transparent image".into(),
        };
    }

    // Compute strong edge mask (high luminance gradient OR sharp alpha edge).
    let mut edge_mask = vec![false; total];
    let mut edge_cnt = 0usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = (y * w + x) as usize;
            let gx = (lum[idx + 1] as i32 - lum[idx - 1] as i32).abs();
            let gy = (lum[idx + w as usize] as i32 - lum[idx - w as usize] as i32).abs();
            let alpha_edge = opaque[idx]
                && (!opaque[idx - 1]
                    || !opaque[idx + 1]
                    || !opaque[idx - w as usize]
                    || !opaque[idx + w as usize]);
            if gx + gy >= 48 || alpha_edge {
                edge_mask[idx] = true;
                edge_cnt += 1;
            }
        }
    }

    let edge_density = edge_cnt as f32 / total.max(1) as f32;
    if edge_cnt < 12 || edge_density < 0.0025 {
        return PrefilterDecision {
            likely_has_text: false,
            edge_density,
            foreground_ratio: fg_ratio,
            candidate_boxes: vec![],
            reason: format!("low edge density ({edge_density:.4}) — flat/smooth texture"),
        };
    }

    // Downsample edge mask to a coarse 4px block grid to cluster glyphs into words/lines quickly.
    let cell = 4u32;
    let gw = w.div_ceil(cell);
    let gh = h.div_ceil(cell);
    let mut grid = vec![false; (gw * gh) as usize];
    for y in 0..h {
        for x in 0..w {
            if edge_mask[(y * w + x) as usize] {
                let gx = x / cell;
                let gy = y / cell;
                grid[(gy * gw + gx) as usize] = true;
            }
        }
    }

    // 1-cell horizontal dilation so adjacent letters merge into clean word/line boxes.
    let mut dilated = grid.clone();
    for gy in 0..gh {
        for gx in 0..gw {
            if grid[(gy * gw + gx) as usize] {
                if gx + 1 < gw {
                    dilated[(gy * gw + gx + 1) as usize] = true;
                }
                if gx > 0 {
                    dilated[(gy * gw + gx - 1) as usize] = true;
                }
            }
        }
    }

    // Connected components on the coarse grid.
    let mut visited = vec![false; (gw * gh) as usize];
    let mut boxes = Vec::new();
    let mut stack = Vec::new();

    for sy in 0..gh {
        for sx in 0..gw {
            let sidx = (sy * gw + sx) as usize;
            if !dilated[sidx] || visited[sidx] {
                continue;
            }
            visited[sidx] = true;
            stack.push((sx, sy));
            let (mut min_x, mut min_y, mut max_x, mut max_y) = (sx, sy, sx, sy);
            let mut cells = 0usize;

            while let Some((cx, cy)) = stack.pop() {
                cells += 1;
                min_x = min_x.min(cx);
                min_y = min_y.min(cy);
                max_x = max_x.max(cx);
                max_y = max_y.max(cy);

                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as i32 + dx;
                        let ny = cy as i32 + dy;
                        if nx >= 0 && nx < gw as i32 && ny >= 0 && ny < gh as i32 {
                            let nidx = (ny as u32 * gw + nx as u32) as usize;
                            if dilated[nidx] && !visited[nidx] {
                                visited[nidx] = true;
                                stack.push((nx as u32, ny as u32));
                            }
                        }
                    }
                }
            }

            if cells < 2 {
                continue;
            }
            let pad = 6u32;
            let px0 = (min_x * cell).saturating_sub(pad);
            let py0 = (min_y * cell).saturating_sub(pad);
            let px1 = ((max_x + 1) * cell + pad).min(w);
            let py1 = ((max_y + 1) * cell + pad).min(h);
            let bw = px1.saturating_sub(px0);
            let bh = py1.saturating_sub(py0);
            if bw >= 8 && bh >= 8 {
                let area = ((max_x - min_x + 1) * (max_y - min_y + 1)).max(1) as f32;
                let fill = cells as f32 / area;
                let vertical = bh > bw * 2 && bh >= 28;
                boxes.push(CandidateBox {
                    x: px0,
                    y: py0,
                    w: bw,
                    h: bh,
                    vertical,
                    edge_density: fill,
                });
            }
        }
    }

    // Sort top-to-bottom, left-to-right; cap to top 16 regions.
    boxes.sort_by_key(|b| (b.y / 16, b.x));
    boxes.truncate(16);

    let likely = !boxes.is_empty();
    PrefilterDecision {
        likely_has_text: likely,
        edge_density,
        foreground_ratio: fg_ratio,
        candidate_boxes: boxes,
        reason: if likely {
            format!("candidate text regions detected (edge_density={edge_density:.3})")
        } else {
            "no structured stroke clusters found".into()
        },
    }
}

/// Extract a tight PNG crop for a candidate region (with dark checkerboard-neutral backing if transparent
/// so Vision LLMs never misread white text on alpha=0!).
pub fn crop_region_for_vision(img: &RgbaImage, bbox: Option<&CandidateBox>) -> RgbaImage {
    let sub = match bbox {
        Some(b) => imageops::crop_imm(img, b.x, b.y, b.w, b.h).to_image(),
        None => img.clone(),
    };

    // If text is mostly bright on transparent background, composite over dark slate so VLM sees it clearly;
    // if dark text on transparent background, composite over light gray.
    let mut sum_lum = 0u64;
    let mut cnt = 0u64;
    let mut has_trans = false;
    for p in sub.pixels() {
        if p[3] < 24 {
            has_trans = true;
        } else {
            sum_lum += (77u64 * p[0] as u64 + 150u64 * p[1] as u64 + 29u64 * p[2] as u64) >> 8;
            cnt += 1;
        }
    }
    if !has_trans || cnt == 0 {
        return sub;
    }

    let avg = (sum_lum / cnt) as u8;
    let bg = if avg >= 110 {
        [18u8, 22, 30]
    } else {
        [232u8, 234, 238]
    };

    let mut out = RgbaImage::new(sub.width(), sub.height());
    for y in 0..sub.height() {
        for x in 0..sub.width() {
            let p = sub.get_pixel(x, y);
            let a = p[3] as f32 / 255.0;
            let r = (p[0] as f32 * a + bg[0] as f32 * (1.0 - a)).round() as u8;
            let g = (p[1] as f32 * a + bg[1] as f32 * (1.0 - a)).round() as u8;
            let b = (p[2] as f32 * a + bg[2] as f32 * (1.0 - a)).round() as u8;
            out.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    out
}

/// Encode an RgbaImage to PNG bytes in memory (for Vision API base64 transfer).
pub fn encode_png_bytes(img: &RgbaImage) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut buf);
    image::DynamicImage::ImageRgba8(img.clone()).write_to(&mut cursor, image::ImageFormat::Png)?;
    Ok(buf)
}
