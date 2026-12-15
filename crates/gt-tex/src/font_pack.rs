use crate::render::{TypographySpec, render_truetype_font_grid};
use anyhow::{Result, bail};
use image::RgbaImage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FontPackSpec {
    pub charset: String,
    pub cols: u32,
    pub rows: u32,
    pub cell_w: u32,
    pub cell_h: u32,
    #[serde(default = "default_bpp")]
    pub bpp: u8,
    #[serde(default = "default_true")]
    pub msb_first: bool,
    /// Alpha threshold (`1..=255`) for 1bpp packing and tight advance-width measurement.
    #[serde(default = "default_threshold")]
    pub alpha_threshold: u8,
    #[serde(default = "default_pad")]
    pub advance_pad_px: u32,
    #[serde(default)]
    pub space_px: u32,
}

fn default_bpp() -> u8 {
    4
}
fn default_true() -> bool {
    true
}
fn default_threshold() -> u8 {
    96
}
fn default_pad() -> u32 {
    1
}

#[derive(Clone, Debug)]
pub struct FontPackResult {
    pub atlas: RgbaImage,
    pub raw_tiles: Vec<u8>,
    pub glyph_widths: BTreeMap<char, u32>,
    pub space_px: u32,
    pub default_glyph_px: u32,
    pub glyphs_packed: usize,
}

/// Render a uniform TrueType font grid, measure tight horizontal VWF advance widths per glyph,
/// and pack each cell row-major into raw 1bpp/2bpp/4bpp/8bpp console bitmap tiles.
pub fn build_font_atlas_and_pack(
    pack: &FontPackSpec,
    typo: &TypographySpec,
) -> Result<FontPackResult> {
    if !matches!(pack.bpp, 1 | 2 | 4 | 8) {
        bail!("font bpp must be 1, 2, 4, or 8 (got {})", pack.bpp);
    }
    let cols = pack.cols.max(1);
    let rows = pack.rows.max(1);
    let cw = pack.cell_w.max(4);
    let ch = pack.cell_h.max(4);
    let atlas = render_truetype_font_grid(&pack.charset, cols, rows, cw, ch, typo)?;
    let total_slots = (cols * rows) as usize;
    let thresh = pack.alpha_threshold.max(1);

    let mut widths = BTreeMap::new();
    let mut sum_w = 0u64;
    let mut cnt_w = 0u64;
    let mut glyphs_packed = 0usize;
    for (idx, c) in pack.charset.chars().take(total_slots).enumerate() {
        if c.is_whitespace() {
            continue;
        }
        let gx = (idx as u32 % cols) * cw;
        let gy = (idx as u32 / cols) * ch;
        let mut min_x = cw;
        let mut max_x = 0u32;
        for y in 0..ch {
            for x in 0..cw {
                if atlas.get_pixel(gx + x, gy + y)[3] >= thresh {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                }
            }
        }
        let adv = if min_x <= max_x {
            ((max_x - min_x) + 1 + pack.advance_pad_px).min(cw)
        } else {
            (cw / 2).max(2)
        };
        widths.entry(c).or_insert(adv);
        sum_w += adv as u64;
        cnt_w += 1;
        glyphs_packed += 1;
    }

    let default_glyph_px = if cnt_w > 0 {
        ((sum_w as f64 / cnt_w as f64).round() as u32).clamp(2, cw)
    } else {
        (cw / 2).max(4)
    };
    let space_px = if pack.space_px > 0 {
        pack.space_px
    } else {
        (default_glyph_px / 2).max(2)
    };
    widths.entry(' ').or_insert(space_px);

    let raw_tiles = pack_grid_tiles(&atlas, cols, rows, cw, ch, pack.bpp, pack.msb_first, thresh);
    Ok(FontPackResult {
        atlas,
        raw_tiles,
        glyph_widths: widths,
        space_px,
        default_glyph_px,
        glyphs_packed,
    })
}

/// Pack a `cols x rows` grid of `cell_w x cell_h` RGBA cells sequentially into linear 1/2/4/8bpp bytes.
pub fn pack_grid_tiles(
    atlas: &RgbaImage,
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    bpp: u8,
    msb_first: bool,
    alpha_threshold: u8,
) -> Vec<u8> {
    let ppb = (8 / bpp as u32) as usize;
    let row_bytes = (cell_w as usize).div_ceil(ppb);
    let mut out = Vec::with_capacity((cols * rows * cell_h) as usize * row_bytes);
    let thresh = alpha_threshold.max(1);
    for idx in 0..(cols * rows) {
        let gx = (idx % cols) * cell_w;
        let gy = (idx / cols) * cell_h;
        for y in 0..cell_h {
            let mut cur = 0u8;
            let mut bit_in_byte = 0u8;
            for x in 0..cell_w {
                let a = atlas.get_pixel(gx + x, gy + y)[3];
                let q: u8 = match bpp {
                    1 => u8::from(a >= thresh),
                    2 => a >> 6,
                    4 => a >> 4,
                    _ => a,
                };
                if msb_first {
                    let shift = 8 - bpp - bit_in_byte;
                    cur |= q << shift;
                } else {
                    cur |= q << bit_in_byte;
                }
                bit_in_byte += bpp;
                if bit_in_byte == 8 {
                    out.push(cur);
                    cur = 0;
                    bit_in_byte = 0;
                }
            }
            if bit_in_byte > 0 {
                out.push(cur);
            }
        }
    }
    out
}
