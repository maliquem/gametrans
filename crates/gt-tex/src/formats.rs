use anyhow::{Result, anyhow, bail};
use gt_core::TextureFormat;
use image::{Rgba, RgbaImage};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Decoded native texture image plus console metadata (CLUT, BPP, PS2 alpha scale).
#[derive(Clone, Debug)]
pub struct DecodedTexture {
    pub image: RgbaImage,
    pub format: TextureFormat,
    pub bpp: u8,
    pub clut_index: u16,
    pub vram_x: Option<u16>,
    pub vram_y: Option<u16>,
    pub has_alpha: bool,
    pub ps2_alpha: bool,
    pub byte_len: usize,
    /// Original `.TIM`/`.TM2` bytes, shared by every palette and picture of the file.
    pub native: Option<Arc<[u8]>>,
}

#[inline]
fn r_u16(data: &[u8], off: usize) -> Option<u16> {
    let b = data.get(off..off + 2)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
fn r_u32(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Convert PS2 GS alpha (`0..=128`, where `128` = fully opaque) to standard 8-bit alpha (`0..=255`).
#[inline]
pub fn ps2_alpha_to_u8(a: u8) -> u8 {
    let clamped = a.min(128) as u16;
    ((clamped * 255 + 64) / 128).min(255) as u8
}

/// Convert standard 8-bit alpha (`0..=255`) to PS2 GS alpha (`0..=128`).
#[inline]
pub fn u8_to_ps2_alpha(a: u8) -> u8 {
    ((a as u16 * 128 + 127) / 255).min(128) as u8
}

/// Decode PS1 15-bit ABGR1555 pixel (bit 15 = STP semi-transparency flag).
#[inline]
pub fn ps1_5551_to_rgba(v: u16) -> [u8; 4] {
    let r5 = (v & 0x1F) as u8;
    let g5 = ((v >> 5) & 0x1F) as u8;
    let b5 = ((v >> 10) & 0x1F) as u8;
    let stp = (v >> 15) != 0;
    let r = (r5 << 3) | (r5 >> 2);
    let g = (g5 << 3) | (g5 >> 2);
    let b = (b5 << 3) | (b5 >> 2);
    let a = if r5 == 0 && g5 == 0 && b5 == 0 {
        if stp { 255 } else { 0 }
    } else if stp {
        192
    } else {
        255
    };
    [r, g, b, a]
}

/// Encode RGBA pixel back to PS1 15-bit ABGR1555.
#[inline]
pub fn rgba_to_ps1_5551(px: [u8; 4]) -> u16 {
    if px[3] < 16 {
        return 0x0000;
    }
    let r5 = (px[0] >> 3) as u16;
    let g5 = (px[1] >> 3) as u16;
    let b5 = (px[2] >> 3) as u16;
    let mut stp: u16 = if px[3] < 235 { 1 } else { 0 };
    if r5 == 0 && g5 == 0 && b5 == 0 {
        stp = 1; // opaque black must set STP=1 so PS1 doesn't treat it as transparent
    }
    r5 | (g5 << 5) | (b5 << 10) | (stp << 15)
}

/// Decode PS2 16-bit A1B5G5R5 pixel.
#[inline]
pub(crate) fn ps2_5551_to_rgba(v: u16) -> [u8; 4] {
    let r5 = (v & 0x1F) as u8;
    let g5 = ((v >> 5) & 0x1F) as u8;
    let b5 = ((v >> 10) & 0x1F) as u8;
    let a = if (v >> 15) != 0 { 255 } else { 0 };
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
        a,
    ]
}

/// Check if an RGBA image actually uses non-opaque transparency.
pub fn image_has_alpha(img: &RgbaImage) -> bool {
    img.pixels().any(|p| p[3] < 255)
}

fn parse_tim_cluts_at(data: &[u8], off: usize) -> Result<(usize, Vec<Vec<[u8; 4]>>)> {
    let bnum = r_u32(data, off).ok_or_else(|| anyhow!("truncated TIM CLUT header"))? as usize;
    if bnum < 12 || off + bnum > data.len() {
        bail!("invalid TIM CLUT block size {bnum}");
    }
    let cw = r_u16(data, off + 8).unwrap_or(0) as usize;
    let ch = r_u16(data, off + 10).unwrap_or(0) as usize;
    if cw == 0 || ch == 0 || cw > 1024 || ch > 256 || 12 + cw * ch * 2 > bnum {
        bail!("invalid TIM CLUT dims {cw}x{ch}");
    }
    let mut cluts = Vec::with_capacity(ch);
    let mut p = off + 12;
    for _ in 0..ch {
        let mut pal = Vec::with_capacity(cw);
        for _ in 0..cw {
            pal.push(ps1_5551_to_rgba(r_u16(data, p).unwrap_or(0)));
            p += 2;
        }
        cluts.push(pal);
    }
    Ok((bnum, cluts))
}

/// Extract `(bpp, CLUT rows)` from a `.TIM` buffer if it carries an embedded CLUT block.
pub fn extract_tim_cluts(data: &[u8]) -> Option<(u8, Vec<Vec<[u8; 4]>>)> {
    if data.len() < 20 || r_u32(data, 0) != Some(0x0000_0010) {
        return None;
    }
    let flags = r_u32(data, 4)?;
    if (flags & !0x0F) != 0 || (flags & 0x08) == 0 {
        return None;
    }
    let bpp = match flags & 0x03 {
        0 => 4u8,
        1 => 8u8,
        2 => 16u8,
        3 => 24u8,
        _ => return None,
    };
    let (_, cluts) = parse_tim_cluts_at(data, 8).ok()?;
    Some((bpp, cluts))
}

/// Decode a PS1 `.TIM` buffer (4bpp, 8bpp, 16bpp, 24bpp), returning one DecodedTexture per CLUT row.
pub fn decode_tim(data: &[u8]) -> Result<Vec<DecodedTexture>> {
    decode_tim_with_cluts(data, None)
}

/// Decode a PS1 `.TIM` buffer, using optional external sibling CLUT rows when the TIM omits its own CLUT block.
pub fn decode_tim_with_cluts(
    data: &[u8],
    fallback_cluts: Option<&[Vec<[u8; 4]>]>,
) -> Result<Vec<DecodedTexture>> {
    if data.len() < 20 {
        bail!("TIM too short");
    }
    let magic = r_u32(data, 0).ok_or_else(|| anyhow!("missing TIM magic"))?;
    if magic != 0x0000_0010 {
        bail!("invalid TIM magic: 0x{magic:08x}");
    }
    let flags = r_u32(data, 4).ok_or_else(|| anyhow!("missing TIM flags"))?;
    // Unused bits above bit 3 must be zero (crucial to avoid carver false positives).
    if (flags & !0x0F) != 0 {
        bail!("invalid TIM flags: 0x{flags:08x}");
    }
    let bpp_mode = flags & 0x03;
    let has_clut = (flags & 0x08) != 0;
    let mut off = 8usize;

    let mut cluts: Vec<Vec<[u8; 4]>> = Vec::new();
    if has_clut {
        let (bnum, parsed) = parse_tim_cluts_at(data, off)?;
        cluts = parsed;
        off += bnum;
    }

    let img_bnum = r_u32(data, off).ok_or_else(|| anyhow!("truncated TIM image header"))? as usize;
    if img_bnum < 12 || off + img_bnum > data.len() {
        bail!("invalid TIM image block size {img_bnum}");
    }
    let img_x = r_u16(data, off + 4).unwrap_or(0);
    let img_y = r_u16(data, off + 6).unwrap_or(0);
    let raw_w = r_u16(data, off + 8).unwrap_or(0) as u32;
    let h = r_u16(data, off + 10).unwrap_or(0) as u32;
    if raw_w == 0 || h == 0 || raw_w > 4096 || h > 4096 {
        bail!("invalid TIM image dims raw_w={raw_w} h={h}");
    }
    let expected_bytes = (raw_w as usize) * (h as usize) * 2;
    if 12 + expected_bytes > img_bnum {
        bail!("TIM pixel payload smaller than dimensions");
    }
    let px_data = &data[off + 12..off + 12 + expected_bytes];
    let total_len = off + img_bnum;
    let native: Option<Arc<[u8]>> = Some(Arc::from(&data[..total_len]));

    let (width, bpp) = match bpp_mode {
        0 => (raw_w * 4, 4u8),
        1 => (raw_w * 2, 8u8),
        2 => (raw_w, 16u8),
        3 => ((raw_w * 2) / 3, 24u8),
        _ => unreachable!(),
    };
    if width == 0 || width > 4096 {
        bail!("decoded TIM width out of bounds: {width}");
    }

    let mut out = Vec::new();
    match bpp_mode {
        0 | 1 => {
            let palette_list: Vec<Vec<[u8; 4]>> = if !cluts.is_empty() {
                cluts
            } else if let Some(ext) = fallback_cluts.filter(|c| !c.is_empty()) {
                ext.to_vec()
            } else {
                // Generate grayscale fallback palette if CLUT omitted.
                let n = if bpp_mode == 0 { 16 } else { 256 };
                vec![
                    (0..n)
                        .map(|i| {
                            let v = ((i * 255) / (n - 1).max(1)) as u8;
                            [v, v, v, if i == 0 { 0 } else { 255 }]
                        })
                        .collect(),
                ]
            };

            for (ci, pal) in palette_list.iter().enumerate() {
                let mut img = RgbaImage::new(width, h);
                for y in 0..h {
                    let row_start = (y as usize) * (raw_w as usize) * 2;
                    for x in 0..width {
                        let idx = if bpp_mode == 0 {
                            let byte = px_data[row_start + (x as usize) / 2];
                            if x % 2 == 0 {
                                (byte & 0x0F) as usize
                            } else {
                                (byte >> 4) as usize
                            }
                        } else {
                            px_data[row_start + x as usize] as usize
                        };
                        let c = pal.get(idx).copied().unwrap_or([0, 0, 0, 0]);
                        img.put_pixel(x, y, Rgba(c));
                    }
                }
                let has_alpha = image_has_alpha(&img);
                out.push(DecodedTexture {
                    image: img,
                    format: TextureFormat::Tim,
                    bpp,
                    clut_index: ci as u16,
                    vram_x: Some(img_x),
                    vram_y: Some(img_y),
                    has_alpha,
                    ps2_alpha: false,
                    byte_len: total_len,
                    native: native.clone(),
                });
            }
        }
        2 => {
            let mut img = RgbaImage::new(width, h);
            let mut p = 0usize;
            for y in 0..h {
                for x in 0..width {
                    let raw = r_u16(px_data, p).unwrap_or(0);
                    p += 2;
                    img.put_pixel(x, y, Rgba(ps1_5551_to_rgba(raw)));
                }
            }
            let has_alpha = image_has_alpha(&img);
            out.push(DecodedTexture {
                image: img,
                format: TextureFormat::Tim,
                bpp: 16,
                clut_index: 0,
                vram_x: Some(img_x),
                vram_y: Some(img_y),
                has_alpha,
                ps2_alpha: false,
                byte_len: total_len,
                native: native.clone(),
            });
        }
        3 => {
            let mut img = RgbaImage::new(width, h);
            for y in 0..h {
                let row_start = (y as usize) * (raw_w as usize) * 2;
                for x in 0..width {
                    let p = row_start + (x as usize) * 3;
                    if p + 2 < px_data.len() {
                        img.put_pixel(
                            x,
                            y,
                            Rgba([px_data[p], px_data[p + 1], px_data[p + 2], 255]),
                        );
                    }
                }
            }
            out.push(DecodedTexture {
                image: img,
                format: TextureFormat::Tim,
                bpp: 24,
                clut_index: 0,
                vram_x: Some(img_x),
                vram_y: Some(img_y),
                has_alpha: false,
                ps2_alpha: false,
                byte_len: total_len,
                native: native.clone(),
            });
        }
        _ => unreachable!(),
    }

    Ok(out)
}

/// Quantize RGBA image to a palette (preserving index 0 transparent) for 4bpp (16) or 8bpp (256) console textures.
pub fn quantize_indexed(img: &RgbaImage, max_colors: usize) -> (Vec<[u8; 4]>, Vec<u8>) {
    let max_c = max_colors.clamp(2, 256);
    // Coarse 5-bit RGB / 4-bit alpha buckets storing exact channel sums for unbiased palette means.
    let mut buckets: BTreeMap<(u8, u8, u8, u8), (u64, u64, u64, u64, usize)> = BTreeMap::new();
    let has_trans = img.pixels().any(|p| p[3] < 16);

    for p in img.pixels() {
        if p[3] < 16 {
            continue;
        }
        let key = (p[0] & 0xF8, p[1] & 0xF8, p[2] & 0xF8, p[3] & 0xF0);
        let e = buckets.entry(key).or_insert((0, 0, 0, 0, 0));
        e.0 += p[0] as u64;
        e.1 += p[1] as u64;
        e.2 += p[2] as u64;
        e.3 += p[3] as u64;
        e.4 += 1;
    }

    let mut ranked: Vec<(u64, u64, u64, u64, usize)> = buckets.into_values().collect();
    ranked.sort_by(|a, b| b.4.cmp(&a.4));

    let mut palette: Vec<[u8; 4]> = Vec::with_capacity(max_c);
    if has_trans {
        palette.push([0, 0, 0, 0]);
    }
    for (sr, sg, sb, sa, cnt) in ranked {
        if palette.len() >= max_c {
            break;
        }
        let c = cnt.max(1) as u64;
        palette.push([
            ((sr + c / 2) / c).min(255) as u8,
            ((sg + c / 2) / c).min(255) as u8,
            ((sb + c / 2) / c).min(255) as u8,
            ((sa + c / 2) / c).min(255) as u8,
        ]);
    }
    while palette.len() < max_c {
        palette.push([0, 0, 0, if palette.is_empty() { 0 } else { 255 }]);
    }

    let mut indices = Vec::with_capacity((img.width() * img.height()) as usize);
    for p in img.pixels() {
        if p[3] < 16 && has_trans {
            indices.push(0);
            continue;
        }
        let start = usize::from(has_trans);
        let mut best_i = start.min(palette.len() - 1);
        let mut best_d = i32::MAX;
        for (i, c) in palette.iter().enumerate().skip(start) {
            let dr = p[0] as i32 - c[0] as i32;
            let dg = p[1] as i32 - c[1] as i32;
            let db = p[2] as i32 - c[2] as i32;
            let da = p[3] as i32 - c[3] as i32;
            let d = dr * dr + dg * dg + db * db + da * da;
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        indices.push(best_i as u8);
    }

    (palette, indices)
}

/// Encode an RGBA image to PS1 `.TIM` (4bpp, 8bpp, or 16bpp) for Trilha A 1x export.
pub fn encode_tim(img: &RgbaImage, bpp: u8) -> Result<Vec<u8>> {
    let w = img.width();
    let h = img.height();
    let mut out = Vec::new();
    out.extend_from_slice(&0x0000_0010u32.to_le_bytes());

    match bpp {
        4 => {
            if w % 4 != 0 {
                bail!("4bpp TIM width must be multiple of 4 (got {w})");
            }
            let (pal, idx) = quantize_indexed(img, 16);
            out.extend_from_slice(&0x0000_0008u32.to_le_bytes()); // 4bpp + CLUT
            let clut_bnum = 12u32 + 16 * 2;
            out.extend_from_slice(&clut_bnum.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // clut x
            out.extend_from_slice(&480u16.to_le_bytes()); // clut y
            out.extend_from_slice(&16u16.to_le_bytes()); // clut w
            out.extend_from_slice(&1u16.to_le_bytes()); // clut h
            for c in &pal {
                out.extend_from_slice(&rgba_to_ps1_5551(*c).to_le_bytes());
            }

            let raw_w = (w / 4) as u16;
            let img_bnum = 12u32 + (w * h) / 2;
            out.extend_from_slice(&img_bnum.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&raw_w.to_le_bytes());
            out.extend_from_slice(&(h as u16).to_le_bytes());
            for pair in idx.chunks_exact(2) {
                out.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
            }
        }
        8 => {
            if w % 2 != 0 {
                bail!("8bpp TIM width must be multiple of 2 (got {w})");
            }
            let (pal, idx) = quantize_indexed(img, 256);
            out.extend_from_slice(&0x0000_0009u32.to_le_bytes()); // 8bpp + CLUT
            let clut_bnum = 12u32 + 256 * 2;
            out.extend_from_slice(&clut_bnum.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&480u16.to_le_bytes());
            out.extend_from_slice(&256u16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            for c in &pal {
                out.extend_from_slice(&rgba_to_ps1_5551(*c).to_le_bytes());
            }

            let raw_w = (w / 2) as u16;
            let img_bnum = 12u32 + w * h;
            out.extend_from_slice(&img_bnum.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&raw_w.to_le_bytes());
            out.extend_from_slice(&(h as u16).to_le_bytes());
            out.extend_from_slice(&idx);
        }
        16 => {
            out.extend_from_slice(&0x0000_0002u32.to_le_bytes()); // 16bpp, no CLUT
            let img_bnum = 12u32 + w * h * 2;
            out.extend_from_slice(&img_bnum.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(w as u16).to_le_bytes());
            out.extend_from_slice(&(h as u16).to_le_bytes());
            for p in img.pixels() {
                out.extend_from_slice(&rgba_to_ps1_5551(p.0).to_le_bytes());
            }
        }
        other => bail!("unsupported TIM encode bpp {other} (use 4, 8, or 16)"),
    }
    Ok(out)
}

/// PS2 GS CSM1 256-entry CLUT swizzle/deswizzle (involution: swaps blocks 1 and 2 per 32 entries).
pub fn ps2_csm1_toggle(clut: &mut [[u8; 4]]) {
    let chunks = clut.len() / 32;
    for chunk in 0..chunks {
        let base = chunk * 32;
        for i in 0..8 {
            clut.swap(base + 8 + i, base + 16 + i);
        }
    }
}

/// PS2 GS 8bpp pixel unswizzle (standard PCSX2/TIM2 PSMT8 block unswizzle when texture is GS-swizzled).
pub fn ps2_unswizzle_8bpp(src: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut dst = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let block_loc = (y & !0x0F) * width + (x & !0x0F) * 2;
            let swap_sel = (((y + 2) >> 2) & 0x01) * 4;
            let pos_y = (((y & !3) >> 1) + (y & 1)) & 0x07;
            let col_loc = pos_y * width * 2 + ((x + swap_sel) & 0x07) * 4;
            let byte_num = ((y >> 1) & 1) + ((x >> 2) & 2);
            let idx = block_loc + col_loc + byte_num;
            if idx < src.len() {
                dst[y * width + x] = src[idx];
            }
        }
    }
    dst
}

/// Decode a PS2 `.TM2` / `.TIM2` buffer (all pictures & CLUT variants, CSM1 deswizzle, exact PS2 0..128 alpha).
pub fn decode_tm2(data: &[u8]) -> Result<Vec<DecodedTexture>> {
    if data.len() < 64 || &data[0..4] != b"TIM2" {
        bail!("invalid TIM2 header");
    }
    let format_align = data[5];
    let pic_count = r_u16(data, 6).unwrap_or(0) as usize;
    if pic_count == 0 || pic_count > 1024 {
        bail!("invalid TIM2 picture count {pic_count}");
    }
    let mut off = if format_align == 1 { 128usize } else { 16usize };
    let mut out = Vec::new();

    for _pic_idx in 0..pic_count {
        if off + 48 > data.len() {
            break;
        }
        let total_size = r_u32(data, off).unwrap_or(0) as usize;
        let clut_size = r_u32(data, off + 4).unwrap_or(0) as usize;
        let image_size = r_u32(data, off + 8).unwrap_or(0) as usize;
        let header_size = r_u16(data, off + 12).unwrap_or(48) as usize;
        let clut_colors = r_u16(data, off + 14).unwrap_or(0) as usize;
        let clut_type = data[off + 18];
        let image_type = data[off + 19];
        let width = r_u16(data, off + 20).unwrap_or(0) as u32;
        let height = r_u16(data, off + 22).unwrap_or(0) as u32;

        if total_size < header_size
            || off + total_size > data.len()
            || width == 0
            || height == 0
            || width > 4096
            || height > 4096
        {
            bail!("invalid TIM2 picture metadata at offset {off}");
        }

        let img_start = off + header_size;
        let img_end = (img_start + image_size).min(off + total_size);
        let clut_start = img_end;
        let clut_end = (clut_start + clut_size).min(off + total_size);
        let px = &data[img_start..img_end];
        let clut_raw = &data[clut_start..clut_end];

        // Parse CLUT colors if indexed (image_type 4 = IDTEX4, 5 = IDTEX8).
        let base_clut_fmt = clut_type & 0x3F;
        let is_linear_clut = (clut_type & 0x80) != 0;
        let mut clut_entries: Vec<[u8; 4]> = Vec::new();
        if clut_size > 0 && clut_colors > 0 {
            match base_clut_fmt {
                1 => {
                    for chunk in clut_raw.chunks_exact(2).take(clut_colors) {
                        clut_entries.push(ps2_5551_to_rgba(u16::from_le_bytes([chunk[0], chunk[1]])));
                    }
                }
                2 => {
                    for chunk in clut_raw.chunks_exact(3).take(clut_colors) {
                        clut_entries.push([chunk[0], chunk[1], chunk[2], 255]);
                    }
                }
                3 => {
                    for chunk in clut_raw.chunks_exact(4).take(clut_colors) {
                        clut_entries.push([
                            chunk[0],
                            chunk[1],
                            chunk[2],
                            ps2_alpha_to_u8(chunk[3]),
                        ]);
                    }
                }
                _ => {}
            }
            // PS2 GS CSM1 CLUT deswizzle for 8bpp (and multi-CLUT blocks > 16 colors) when not linear!
            if !is_linear_clut && image_type == 5 && clut_entries.len() >= 32 {
                ps2_csm1_toggle(&mut clut_entries);
            }
        }

        let (bpp, mut imgs): (u8, Vec<(u16, RgbaImage)>) = match image_type {
            1 => {
                // 16-bit RGB5551
                let mut img = RgbaImage::new(width, height);
                for y in 0..height {
                    for x in 0..width {
                        let p = ((y * width + x) as usize) * 2;
                        let raw = r_u16(px, p).unwrap_or(0);
                        img.put_pixel(x, y, Rgba(ps2_5551_to_rgba(raw)));
                    }
                }
                (16, vec![(0, img)])
            }
            2 => {
                // 24-bit RGB
                let mut img = RgbaImage::new(width, height);
                for y in 0..height {
                    for x in 0..width {
                        let p = ((y * width + x) as usize) * 3;
                        if p + 2 < px.len() {
                            img.put_pixel(x, y, Rgba([px[p], px[p + 1], px[p + 2], 255]));
                        }
                    }
                }
                (24, vec![(0, img)])
            }
            3 => {
                // 32-bit RGBA with PS2 0..128 alpha!
                let mut img = RgbaImage::new(width, height);
                for y in 0..height {
                    for x in 0..width {
                        let p = ((y * width + x) as usize) * 4;
                        if p + 3 < px.len() {
                            img.put_pixel(
                                x,
                                y,
                                Rgba([px[p], px[p + 1], px[p + 2], ps2_alpha_to_u8(px[p + 3])]),
                            );
                        }
                    }
                }
                (32, vec![(0, img)])
            }
            4 => {
                // 4bpp IDTEX4 (supports multiple 16-color CLUT sets!)
                let sets = (clut_entries.len() / 16).max(1);
                let mut variants = Vec::with_capacity(sets);
                for ci in 0..sets {
                    let pal = if clut_entries.len() >= (ci + 1) * 16 {
                        &clut_entries[ci * 16..(ci + 1) * 16]
                    } else {
                        &[]
                    };
                    let mut img = RgbaImage::new(width, height);
                    for y in 0..height {
                        for x in 0..width {
                            let idx_pos = (y * width + x) as usize;
                            let byte = px.get(idx_pos / 2).copied().unwrap_or(0);
                            let nib = if idx_pos % 2 == 0 {
                                (byte & 0x0F) as usize
                            } else {
                                (byte >> 4) as usize
                            };
                            let c = pal.get(nib).copied().unwrap_or([nib as u8 * 17, nib as u8 * 17, nib as u8 * 17, 255]);
                            img.put_pixel(x, y, Rgba(c));
                        }
                    }
                    variants.push((ci as u16, img));
                }
                (4, variants)
            }
            5 => {
                // 8bpp IDTEX8 (supports multiple 256-color CLUT sets!)
                let sets = (clut_entries.len() / 256).max(1);
                let mut variants = Vec::with_capacity(sets);
                for ci in 0..sets {
                    let pal = if clut_entries.len() >= (ci + 1) * 256 {
                        &clut_entries[ci * 256..(ci + 1) * 256]
                    } else {
                        &[]
                    };
                    let mut img = RgbaImage::new(width, height);
                    for y in 0..height {
                        for x in 0..width {
                            let idx = px.get((y * width + x) as usize).copied().unwrap_or(0) as usize;
                            let c = pal.get(idx).copied().unwrap_or([idx as u8, idx as u8, idx as u8, 255]);
                            img.put_pixel(x, y, Rgba(c));
                        }
                    }
                    variants.push((ci as u16, img));
                }
                (8, variants)
            }
            other => bail!("unsupported TIM2 image_type {other}"),
        };

        for (ci, img) in imgs.drain(..) {
            let has_alpha = image_has_alpha(&img);
            out.push(DecodedTexture {
                image: img,
                format: TextureFormat::Tm2,
                bpp,
                clut_index: ci,
                vram_x: None,
                vram_y: None,
                has_alpha,
                ps2_alpha: true,
                byte_len: off + total_size,
                native: None,
            });
        }

        off += total_size;
    }

    if out.is_empty() {
        bail!("TIM2 contained no decodable pictures");
    }
    let native: Arc<[u8]> = Arc::from(&data[..off]);
    for d in &mut out {
        d.native = Some(native.clone());
    }
    Ok(out)
}

/// Encode an RGBA image into PS2 `.TM2` (4bpp IDTEX4, 8bpp CSM1 indexed, or 32bpp RGBA with PS2 `0..128` alpha).
pub fn encode_tm2(img: &RgbaImage, bpp: u8) -> Result<Vec<u8>> {
    let w = img.width();
    let h = img.height();
    let mut out = Vec::new();
    // 16-byte TIM2 file header (format=0 -> 16-byte aligned, 1 picture)
    out.extend_from_slice(b"TIM2");
    out.push(4); // version
    out.push(0); // alignment 16
    out.extend_from_slice(&1u16.to_le_bytes()); // 1 picture
    out.extend_from_slice(&[0u8; 8]); // reserved

    let header_size: u16 = 48;
    match bpp {
        4 => {
            if w % 2 != 0 {
                bail!("4bpp TIM2 width must be even (got {w})");
            }
            let (mut pal, idx) = quantize_indexed(img, 16);
            for c in &mut pal {
                c[3] = u8_to_ps2_alpha(c[3]);
            }
            let clut_bytes: Vec<u8> = pal.iter().flat_map(|c| *c).collect();
            let mut packed = Vec::with_capacity(idx.len() / 2);
            for pair in idx.chunks_exact(2) {
                packed.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
            }
            let image_size = packed.len() as u32;
            let clut_size = clut_bytes.len() as u32;
            let total_size = header_size as u32 + image_size + clut_size;

            out.extend_from_slice(&total_size.to_le_bytes());
            out.extend_from_slice(&clut_size.to_le_bytes());
            out.extend_from_slice(&image_size.to_le_bytes());
            out.extend_from_slice(&header_size.to_le_bytes());
            out.extend_from_slice(&16u16.to_le_bytes()); // 16 CLUT colors
            out.push(0); // pict format
            out.push(1); // mipmaps
            out.push(0x83); // clut_type: linear RGBA32
            out.push(4); // image_type: IDTEX4 (4bpp)
            out.extend_from_slice(&(w as u16).to_le_bytes());
            out.extend_from_slice(&(h as u16).to_le_bytes());
            out.extend_from_slice(&[0u8; 24]); // GS regs
            out.extend_from_slice(&packed);
            out.extend_from_slice(&clut_bytes);
        }
        8 => {
            let (mut pal, idx) = quantize_indexed(img, 256);
            // Apply PS2 CSM1 swizzle + convert alpha to 0..128!
            for c in &mut pal {
                c[3] = u8_to_ps2_alpha(c[3]);
            }
            ps2_csm1_toggle(&mut pal);
            let clut_bytes: Vec<u8> = pal.iter().flat_map(|c| *c).collect();
            let image_size = idx.len() as u32;
            let clut_size = clut_bytes.len() as u32;
            let total_size = header_size as u32 + image_size + clut_size;

            out.extend_from_slice(&total_size.to_le_bytes());
            out.extend_from_slice(&clut_size.to_le_bytes());
            out.extend_from_slice(&image_size.to_le_bytes());
            out.extend_from_slice(&header_size.to_le_bytes());
            out.extend_from_slice(&256u16.to_le_bytes()); // clut colors
            out.push(0); // pict format
            out.push(1); // mipmaps
            out.push(3); // clut_type: RGBA32 CSM1
            out.push(5); // image_type: IDTEX8
            out.extend_from_slice(&(w as u16).to_le_bytes());
            out.extend_from_slice(&(h as u16).to_le_bytes());
            out.extend_from_slice(&[0u8; 24]); // GS regs
            out.extend_from_slice(&idx);
            out.extend_from_slice(&clut_bytes);
        }
        32 => {
            let mut px = Vec::with_capacity((w * h * 4) as usize);
            for p in img.pixels() {
                px.push(p[0]);
                px.push(p[1]);
                px.push(p[2]);
                px.push(u8_to_ps2_alpha(p[3]));
            }
            let image_size = px.len() as u32;
            let total_size = header_size as u32 + image_size;
            out.extend_from_slice(&total_size.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&image_size.to_le_bytes());
            out.extend_from_slice(&header_size.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.push(0);
            out.push(1);
            out.push(0); // no clut
            out.push(3); // RGBA32
            out.extend_from_slice(&(w as u16).to_le_bytes());
            out.extend_from_slice(&(h as u16).to_le_bytes());
            out.extend_from_slice(&[0u8; 24]);
            out.extend_from_slice(&px);
        }
        other => bail!("unsupported TIM2 encode bpp {other} (use 4, 8, or 32)"),
    }
    Ok(out)
}

/// Fallback uncompressed DDS decoder (BGRA8 / RGBA8) when `image` crate DDS decoder only supports DXT1/3/5.
fn decode_uncompressed_dds(data: &[u8]) -> Result<RgbaImage> {
    if data.len() < 128 || &data[0..4] != b"DDS " {
        bail!("invalid DDS header");
    }
    let height = r_u32(data, 12).unwrap_or(0);
    let width = r_u32(data, 16).unwrap_or(0);
    let pf_flags = r_u32(data, 80).unwrap_or(0);
    let bit_count = r_u32(data, 88).unwrap_or(0);
    let r_mask = r_u32(data, 92).unwrap_or(0);
    if width == 0 || height == 0 || width > 8192 || height > 8192 {
        bail!("invalid DDS dims {width}x{height}");
    }
    if (pf_flags & 0x40) == 0 || (bit_count != 32 && bit_count != 24) {
        bail!("DDS format not uncompressed 24/32-bit RGB(A)");
    }
    let bpp = (bit_count / 8) as usize;
    let need = 128 + (width as usize) * (height as usize) * bpp;
    if data.len() < need {
        bail!("truncated DDS pixel payload");
    }
    let is_bgra = r_mask == 0x00FF_0000;
    let mut img = RgbaImage::new(width, height);
    let px = &data[128..need];
    for y in 0..height {
        for x in 0..width {
            let p = ((y * width + x) as usize) * bpp;
            let (r, g, b, a) = if bpp == 4 {
                if is_bgra {
                    (px[p + 2], px[p + 1], px[p], px[p + 3])
                } else {
                    (px[p], px[p + 1], px[p + 2], px[p + 3])
                }
            } else if is_bgra {
                (px[p + 2], px[p + 1], px[p], 255)
            } else {
                (px[p], px[p + 1], px[p + 2], 255)
            };
            img.put_pixel(x, y, Rgba([r, g, b, a]));
        }
    }
    Ok(img)
}

/// Auto-detect and decode any supported texture format (`TIM`, `TM2`, `PNG`, `TGA`, `DDS`, `BMP`, `WEBP`, `JPEG`).
pub fn decode_any_texture(bytes: &[u8], ext_hint: &str) -> Result<Vec<DecodedTexture>> {
    let ext = ext_hint.trim_start_matches('.').to_ascii_lowercase();
    if bytes.starts_with(b"TIM2") || ext == "tm2" || ext == "tim2" {
        return decode_tm2(bytes);
    }
    let looks_tim = ext == "tim"
        || (bytes.len() >= 20
            && r_u32(bytes, 0) == Some(0x10)
            && (r_u32(bytes, 4).unwrap_or(0xFF) & !0x0F) == 0);
    if looks_tim && let Ok(tims) = decode_tim(bytes) {
        return Ok(tims);
    }
    if bytes.starts_with(b"DDS ") || ext == "dds" {
        let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Dds)
            .map(|d| d.to_rgba8())
            .or_else(|_| decode_uncompressed_dds(bytes))?;
        let has_alpha = image_has_alpha(&img);
        return Ok(vec![DecodedTexture {
            image: img,
            format: TextureFormat::Dds,
            bpp: 32,
            clut_index: 0,
            vram_x: None,
            vram_y: None,
            has_alpha,
            ps2_alpha: false,
            byte_len: bytes.len(),
            native: None,
        }]);
    }

    let fmt = match ext.as_str() {
        "png" => Some((image::ImageFormat::Png, TextureFormat::Png)),
        "tga" => Some((image::ImageFormat::Tga, TextureFormat::Tga)),
        "bmp" => Some((image::ImageFormat::Bmp, TextureFormat::Bmp)),
        "webp" => Some((image::ImageFormat::WebP, TextureFormat::Webp)),
        "jpg" | "jpeg" => Some((image::ImageFormat::Jpeg, TextureFormat::Jpeg)),
        _ => None,
    };

    let (img, tex_fmt) = if let Some((ifmt, tfmt)) = fmt {
        let d = image::load_from_memory_with_format(bytes, ifmt)?;
        (d.to_rgba8(), tfmt)
    } else {
        let guessed = image::guess_format(bytes)?;
        let tfmt = match guessed {
            image::ImageFormat::Png => TextureFormat::Png,
            image::ImageFormat::Tga => TextureFormat::Tga,
            image::ImageFormat::Bmp => TextureFormat::Bmp,
            image::ImageFormat::WebP => TextureFormat::Webp,
            image::ImageFormat::Jpeg => TextureFormat::Jpeg,
            image::ImageFormat::Dds => TextureFormat::Dds,
            _ => TextureFormat::Unknown,
        };
        (image::load_from_memory(bytes)?.to_rgba8(), tfmt)
    };

    let has_alpha = image_has_alpha(&img);
    Ok(vec![DecodedTexture {
        image: img,
        format: tex_fmt,
        bpp: 32,
        clut_index: 0,
        vram_x: None,
        vram_y: None,
        has_alpha,
        ps2_alpha: false,
        byte_len: bytes.len(),
        native: None,
    }])
}
