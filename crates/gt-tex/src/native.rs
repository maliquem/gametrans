//! Writes a translated image back into the original `.TIM`/`.TM2` bytes. Header, VRAM position,
//! palettes, GS registers and file size stay as the game shipped them; only pixels change.
//!
//! shortcut: new pixels use the palette colours the original image shows, so a translation that needs
//! new colours is approximated; write a new CLUT when a game is known not to share it.

use crate::formats::{ps1_5551_to_rgba, ps2_5551_to_rgba, ps2_alpha_to_u8, rgba_to_ps1_5551, u8_to_ps2_alpha};
use anyhow::{Result, anyhow, bail};
use gt_core::TextureFormat;
use image::{Rgba, RgbaImage};
use std::collections::BTreeMap;

/// Squared RGBA distance above which a pixel visibly misses its colour (24 levels per RGB channel).
const VISIBLE_MISS: i32 = 3 * 24 * 24;

/// Where one picture's pixels live, measured in nibbles so 4bpp needs no special case.
struct PixelBlock {
    start: usize,
    row: usize,
    bits: usize,
    width: u32,
    height: u32,
}

impl PixelBlock {
    fn at(&self, x: u32, y: u32) -> usize {
        self.start + y as usize * self.row + x as usize * self.bits / 4
    }

    fn read(&self, data: &[u8], x: u32, y: u32) -> Option<u32> {
        let nib = self.at(x, y);
        if self.bits == 4 {
            return data.get(nib / 2).map(|b| u32::from(if nib % 2 == 0 { b & 0x0F } else { b >> 4 }));
        }
        let bytes = data.get(nib / 2..nib / 2 + self.bits / 8)?;
        Some(bytes.iter().rev().fold(0, |v, b| (v << 8) | u32::from(*b)))
    }

    /// `read` has already proved every position of the block is inside the file.
    fn write(&self, data: &mut [u8], x: u32, y: u32, value: u32) {
        let nib = self.at(x, y);
        if self.bits == 4 {
            let b = &mut data[nib / 2];
            *b = if nib % 2 == 0 { (*b & 0xF0) | value as u8 } else { (*b & 0x0F) | ((value as u8) << 4) };
        } else {
            let n = self.bits / 8;
            data[nib / 2..nib / 2 + n].copy_from_slice(&value.to_le_bytes()[..n]);
        }
    }
}

fn u16_at(d: &[u8], o: usize) -> Result<usize> {
    let b = d.get(o..o + 2).ok_or_else(|| anyhow!("truncated texture header"))?;
    Ok(u16::from_le_bytes([b[0], b[1]]) as usize)
}

fn u32_at(d: &[u8], o: usize) -> Result<usize> {
    Ok(u16_at(d, o)? | (u16_at(d, o + 2)? << 16))
}

fn tim_block(d: &[u8]) -> Result<PixelBlock> {
    let flags = u32_at(d, 4)?;
    let image = if flags & 0x08 != 0 { 8 + u32_at(d, 8)? } else { 8 };
    let raw_w = u16_at(d, image + 8)?;
    let bits = [4, 8, 16, 24][flags & 0x03];
    Ok(PixelBlock {
        start: (image + 12) * 2,
        row: raw_w * 4,
        bits,
        width: (raw_w * 16 / bits) as u32,
        height: u16_at(d, image + 10)? as u32,
    })
}

fn tm2_blocks(d: &[u8]) -> Result<Vec<PixelBlock>> {
    let mut off = if d.get(5) == Some(&1) { 128 } else { 16 };
    let mut blocks = Vec::new();
    for _ in 0..u16_at(d, 6)? {
        let Ok(total) = u32_at(d, off) else { break };
        let width = u16_at(d, off + 20)?;
        let bits = match d.get(off + 19) {
            Some(1) => 16,
            Some(2) => 24,
            Some(3) => 32,
            Some(4) => 4,
            Some(5) => 8,
            other => bail!("unsupported TIM2 image_type {other:?}"),
        };
        blocks.push(PixelBlock {
            start: (off + u16_at(d, off + 12)?) * 2,
            row: width * bits / 4,
            bits,
            width: width as u32,
            height: u16_at(d, off + 22)? as u32,
        });
        off += total;
    }
    Ok(blocks)
}

fn decode_direct(raw: u32, bits: usize, ps2: bool) -> [u8; 4] {
    let [r, g, b, a] = raw.to_le_bytes();
    match (bits, ps2) {
        (16, true) => ps2_5551_to_rgba(raw as u16),
        (16, false) => ps1_5551_to_rgba(raw as u16),
        (24, _) => [r, g, b, 255],
        _ => [r, g, b, ps2_alpha_to_u8(a)],
    }
}

fn encode_direct(px: [u8; 4], bits: usize, ps2: bool) -> u32 {
    let [r, g, b, a] = px;
    match (bits, ps2) {
        (16, true) => {
            let c5 = |v: u8| u32::from(v >> 3);
            c5(r) | (c5(g) << 5) | (c5(b) << 10) | (u32::from(a >= 128) << 15)
        }
        (16, false) => u32::from(rgba_to_ps1_5551(px)),
        (24, _) => u32::from_le_bytes([r, g, b, 0]),
        _ => u32::from_le_bytes([r, g, b, u8_to_ps2_alpha(a)]),
    }
}

/// Colours by raw value as `orig` shows them, or `None` when `orig` was not decoded from this block.
fn colours_of(block: &PixelBlock, native: &[u8], orig: &RgbaImage, ps2: bool) -> Option<BTreeMap<u32, [u8; 4]>> {
    if (block.width, block.height) != orig.dimensions() {
        return None;
    }
    let mut seen = BTreeMap::new();
    for (x, y, px) in orig.enumerate_pixels() {
        let raw = block.read(native, x, y)?;
        let same = if block.bits <= 8 {
            *seen.entry(raw).or_insert(px.0) == px.0
        } else {
            decode_direct(raw, block.bits, ps2) == px.0
        };
        if !same {
            return None;
        }
    }
    Some(seen)
}

fn distance(a: [u8; 4], b: [u8; 4]) -> i32 {
    a.iter().zip(b).map(|(x, y)| (i32::from(*x) - i32::from(y)).pow(2)).sum()
}

/// Put `new` in place of `orig` inside `current`, a copy of `native` that may already carry other
/// pictures of the same file. Returns how many pixels the original palette could not show properly.
pub fn replace_pixels(
    native: &[u8],
    current: &mut [u8],
    format: TextureFormat,
    orig: &RgbaImage,
    new: &RgbaImage,
) -> Result<usize> {
    if new.dimensions() != orig.dimensions() {
        bail!("translated image is {:?}, the game expects {:?}", new.dimensions(), orig.dimensions());
    }
    let ps2 = format == TextureFormat::Tm2;
    let blocks = if ps2 { tm2_blocks(native)? } else { vec![tim_block(native)?] };
    let (block, palette) = blocks
        .iter()
        .find_map(|b| colours_of(b, native, orig, ps2).map(|p| (b, p)))
        .ok_or_else(|| anyhow!("extracted image does not match the saved original"))?;

    let mut missed = 0usize;
    for (x, y, &Rgba(px)) in new.enumerate_pixels() {
        let old = orig.get_pixel(x, y).0;
        let raw = block.read(native, x, y).ok_or_else(|| anyhow!("truncated texture pixels"))?;
        let value = if px == old || (px[3] < 16 && old[3] < 16) {
            raw
        } else if block.bits > 8 {
            encode_direct(px, block.bits, ps2)
        } else {
            let see_through = px[3] < 16;
            // Starting from the index already there keeps it when the palette repeats a colour.
            let mut best = (distance(px, old), raw);
            for (&idx, &c) in &palette {
                let d = if see_through && c[3] < 16 { 0 } else { distance(px, c) };
                if d < best.0 {
                    best = (d, idx);
                }
            }
            missed += usize::from(best.0 > VISIBLE_MISS);
            best.1
        };
        block.write(current, x, y, value);
    }
    Ok(missed)
}
