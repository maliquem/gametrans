use crate::formats::{
    DecodedTexture, decode_any_texture, decode_tim_with_cluts, decode_tm2, extract_tim_cluts,
};
use anyhow::{Context, Result, anyhow, bail};
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Sector geometry for PS1 `.bin/.cue` or PS2 `.iso` images.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectorGeometry {
    pub sector_size: usize,
    pub data_offset: usize,
    pub data_size: usize,
}

impl SectorGeometry {
    pub const ISO_2048: Self = Self {
        sector_size: 2048,
        data_offset: 0,
        data_size: 2048,
    };
    pub const MODE1_2352: Self = Self {
        sector_size: 2352,
        data_offset: 16,
        data_size: 2048,
    };
    pub const MODE2_2352: Self = Self {
        sector_size: 2352,
        data_offset: 24,
        data_size: 2048,
    };
}

/// Entry inside an ISO9660/UDF or BIN+CUE disc image.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscFileEntry {
    pub path: String,
    pub lba: u32,
    pub size: u32,
}

/// Pure-Rust disc image reader supporting PS2 `.iso` (ISO9660/UDF bridge) and PS1 `.bin/.cue` (Mode 2/2352).
pub struct DiscImageReader {
    file: File,
    pub geometry: SectorGeometry,
    pub total_sectors: u64,
}

impl DiscImageReader {
    /// Open an `.iso`, `.bin`, or `.cue` file automatically detecting sector geometry.
    pub fn open(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let (bin_path, cue_geom) = if ext == "cue" {
            parse_cue_sheet(path)?
        } else {
            (path.to_path_buf(), None)
        };

        let mut file = File::open(&bin_path)
            .with_context(|| format!("opening disc image {}", bin_path.display()))?;
        let file_len = file.metadata()?.len();

        let geometry = if let Some(g) = cue_geom {
            g
        } else {
            detect_sector_geometry(&mut file, file_len)?
        };
        let total_sectors = file_len / (geometry.sector_size as u64);

        Ok(Self {
            file,
            geometry,
            total_sectors,
        })
    }

    /// Read one logical 2048-byte sector at LBA.
    pub fn read_sector(&mut self, lba: u32) -> Result<[u8; 2048]> {
        let byte_off = (lba as u64) * (self.geometry.sector_size as u64) + (self.geometry.data_offset as u64);
        self.file.seek(SeekFrom::Start(byte_off))?;
        let mut buf = [0u8; 2048];
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Read `size` bytes starting at `lba` across contiguous logical sectors.
    pub fn read_extent(&mut self, lba: u32, size: u32) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(size as usize);
        let mut remaining = size as usize;
        let mut cur_lba = lba;
        while remaining > 0 {
            let sec = self.read_sector(cur_lba)?;
            let take = remaining.min(2048);
            out.extend_from_slice(&sec[..take]);
            remaining -= take;
            cur_lba += 1;
        }
        Ok(out)
    }

    /// Parse ISO9660 Primary Volume Descriptor (sector 16) AND/OR ECMA-167 UDF (AVDP sector 256)
    /// and list all files with LBA & size.
    pub fn list_files(&mut self) -> Result<Vec<DiscFileEntry>> {
        if let Ok(pvd) = self.read_sector(16)
            && pvd[0] == 1
            && &pvd[1..6] == b"CD001"
        {
            let root_lba = u32::from_le_bytes([pvd[158], pvd[159], pvd[160], pvd[161]]);
            let root_size = u32::from_le_bytes([pvd[166], pvd[167], pvd[168], pvd[169]]);
            let mut out = Vec::new();
            self.walk_iso_dir(root_lba, root_size, "", &mut out, 0)?;
            if !out.is_empty() {
                return Ok(out);
            }
        }
        // Fallback / pure-UDF PS2 DVD path (ECMA-167 Anchor Volume Descriptor Pointer at sector 256).
        self.list_udf_files()
    }

    /// Pure-Rust ECMA-167 / UDF 1.02 reader (handles PS2 DVDs without ISO9660 bridge).
    fn list_udf_files(&mut self) -> Result<Vec<DiscFileEntry>> {
        let avdp = self
            .read_sector(256)
            .context("reading UDF Anchor Volume Descriptor Pointer at sector 256")?;
        let tag_id = u16::from_le_bytes([avdp[0], avdp[1]]);
        if tag_id != 2 {
            bail!("neither ISO9660 PVD (sector 16) nor UDF AVDP tag 2 (sector 256) found");
        }
        let vds_len = u32::from_le_bytes([avdp[16], avdp[17], avdp[18], avdp[19]]);
        let vds_loc = u32::from_le_bytes([avdp[20], avdp[21], avdp[22], avdp[23]]);
        let vds_sectors = vds_len.div_ceil(2048).min(64);

        let mut partition_start: Option<u32> = None;
        let mut fsd_rel_lba: Option<u32> = None;

        for s in 0..vds_sectors {
            let Ok(sec) = self.read_sector(vds_loc + s) else {
                break;
            };
            let tid = u16::from_le_bytes([sec[0], sec[1]]);
            match tid {
                5 => {
                    // Partition Descriptor: partitionStartingLocation at byte 188
                    partition_start =
                        Some(u32::from_le_bytes([sec[188], sec[189], sec[190], sec[191]]));
                }
                6 => {
                    // Logical Volume Descriptor: logicalVolumeContentsUse (long_ad) at byte 248:
                    // bytes 248..252 = extent_len, bytes 252..256 = extent_loc (logical block in partition)
                    fsd_rel_lba = Some(u32::from_le_bytes([sec[252], sec[253], sec[254], sec[255]]));
                }
                8 => break, // Terminating Descriptor
                _ => {}
            }
        }

        let part_lba = partition_start.ok_or_else(|| anyhow!("UDF Partition Descriptor missing"))?;
        let fsd_lba = part_lba + fsd_rel_lba.unwrap_or(0);
        let fsd = self.read_sector(fsd_lba)?;
        if u16::from_le_bytes([fsd[0], fsd[1]]) != 256 {
            bail!("UDF File Set Descriptor (tag 256) not found at sector {fsd_lba}");
        }
        // Root Directory ICB (long_ad) at byte 400: 400..404 len, 404..408 logical_block
        let root_icb_rel = u32::from_le_bytes([fsd[404], fsd[405], fsd[406], fsd[407]]);
        let mut out = Vec::new();
        self.walk_udf_dir(part_lba, root_icb_rel, "", &mut out, 0)?;
        Ok(out)
    }

    fn walk_udf_dir(
        &mut self,
        part_lba: u32,
        icb_rel_lba: u32,
        prefix: &str,
        out: &mut Vec<DiscFileEntry>,
        depth: usize,
    ) -> Result<()> {
        if depth > 16 {
            return Ok(());
        }
        let fe = self.read_sector(part_lba + icb_rel_lba)?;
        let (extent_lba, extent_len, file_type) = parse_udf_file_entry(&fe, part_lba)?;
        if file_type != 4 || extent_len == 0 || extent_len > 4 * 1024 * 1024 {
            return Ok(());
        }
        let dir_bytes = self.read_extent(extent_lba, extent_len)?;
        let mut pos = 0usize;
        while pos + 38 <= dir_bytes.len() {
            let tid = u16::from_le_bytes([dir_bytes[pos], dir_bytes[pos + 1]]);
            if tid != 257 {
                break;
            }
            let characteristics = dir_bytes[pos + 18];
            let l_fi = dir_bytes[pos + 19] as usize;
            // ICB long_ad starts at pos + 20: loc at pos + 24..28
            let child_icb_rel = u32::from_le_bytes([
                dir_bytes[pos + 24],
                dir_bytes[pos + 25],
                dir_bytes[pos + 26],
                dir_bytes[pos + 27],
            ]);
            let l_iu = u16::from_le_bytes([dir_bytes[pos + 36], dir_bytes[pos + 37]]) as usize;
            let name_off = pos + 38 + l_iu;
            let entry_end = (name_off + l_fi).div_ceil(4) * 4;
            if name_off + l_fi > dir_bytes.len() {
                break;
            }
            let is_parent = (characteristics & 0x08) != 0;
            let is_deleted = (characteristics & 0x04) != 0;
            let is_dir = (characteristics & 0x02) != 0;

            if !is_parent && !is_deleted && l_fi > 0 {
                let raw_name = &dir_bytes[name_off..name_off + l_fi];
                let name = decode_udf_dstring(raw_name);
                if !name.is_empty() {
                    let full = if prefix.is_empty() {
                        name
                    } else {
                        format!("{prefix}/{name}")
                    };
                    if is_dir {
                        self.walk_udf_dir(part_lba, child_icb_rel, &full, out, depth + 1)?;
                    } else if let Ok(child_fe) = self.read_sector(part_lba + child_icb_rel)
                        && let Ok((flba, fsize, _)) = parse_udf_file_entry(&child_fe, part_lba)
                    {
                        out.push(DiscFileEntry {
                            path: full,
                            lba: flba,
                            size: fsize,
                        });
                    }
                }
            }
            pos = entry_end.max(pos + 40);
        }
        Ok(())
    }

    fn walk_iso_dir(
        &mut self,
        lba: u32,
        size: u32,
        prefix: &str,
        out: &mut Vec<DiscFileEntry>,
        depth: usize,
    ) -> Result<()> {
        if depth > 16 || size == 0 || size > 4 * 1024 * 1024 {
            return Ok(());
        }
        let dir_bytes = self.read_extent(lba, size)?;
        let mut pos = 0usize;
        while pos < dir_bytes.len() {
            let rec_len = dir_bytes[pos] as usize;
            if rec_len == 0 {
                // Jump to next 2048-byte sector boundary.
                pos = ((pos / 2048) + 1) * 2048;
                continue;
            }
            if pos + rec_len > dir_bytes.len() || rec_len < 34 {
                break;
            }
            let rec = &dir_bytes[pos..pos + rec_len];
            let child_lba = u32::from_le_bytes([rec[2], rec[3], rec[4], rec[5]]);
            let child_size = u32::from_le_bytes([rec[10], rec[11], rec[12], rec[13]]);
            let flags = rec[25];
            let name_len = rec[32] as usize;
            if 33 + name_len <= rec.len() {
                let raw_name = &rec[33..33 + name_len];
                // Skip '.' (0x00) and '..' (0x01) entries.
                if !(name_len == 1 && (raw_name[0] == 0x00 || raw_name[0] == 0x01)) {
                    let clean_name = String::from_utf8_lossy(raw_name)
                        .split(';')
                        .next()
                        .unwrap_or("")
                        .trim_end_matches('.')
                        .to_string();
                    let full_path = if prefix.is_empty() {
                        clean_name
                    } else {
                        format!("{prefix}/{clean_name}")
                    };
                    if (flags & 0x02) != 0 {
                        self.walk_iso_dir(child_lba, child_size, &full_path, out, depth + 1)?;
                    } else {
                        out.push(DiscFileEntry {
                            path: full_path,
                            lba: child_lba,
                            size: child_size,
                        });
                    }
                }
            }
            pos += rec_len;
        }
        Ok(())
    }
}

pub(crate) fn parse_cue_sheet(cue_path: &Path) -> Result<(std::path::PathBuf, Option<SectorGeometry>)> {
    let raw = fs::read_to_string(cue_path)?;
    let mut bin_name: Option<String> = None;
    let mut geom: Option<SectorGeometry> = None;

    for line in raw.lines() {
        let t = line.trim();
        let up = t.to_ascii_uppercase();
        if up.starts_with("FILE ") {
            if bin_name.is_some() {
                break; // the data track is in the first file; the others are audio
            }
            if let Some(q1) = t.find('"')
                && let Some(q2) = t[q1 + 1..].find('"')
            {
                bin_name = Some(t[q1 + 1..q1 + 1 + q2].to_string());
            } else if let Some(tok) = t.split_whitespace().nth(1) {
                bin_name = Some(tok.to_string());
            }
        } else if geom.is_some() {
            continue; // later tracks do not describe the data track
        } else if up.contains("MODE2/2352") {
            geom = Some(SectorGeometry::MODE2_2352);
        } else if up.contains("MODE1/2352") {
            geom = Some(SectorGeometry::MODE1_2352);
        } else if up.contains("MODE1/2048") {
            geom = Some(SectorGeometry::ISO_2048);
        }
    }

    let bin = bin_name.ok_or_else(|| anyhow!("CUE sheet has no FILE directive"))?;
    let bin_path = cue_path.parent().unwrap_or(Path::new(".")).join(bin);
    Ok((bin_path, geom))
}

fn detect_sector_geometry(file: &mut File, file_len: u64) -> Result<SectorGeometry> {
    for geom in [
        SectorGeometry::ISO_2048,
        SectorGeometry::MODE2_2352,
        SectorGeometry::MODE1_2352,
    ] {
        let pvd_off = 16u64 * (geom.sector_size as u64) + (geom.data_offset as u64);
        if pvd_off + 6 <= file_len {
            file.seek(SeekFrom::Start(pvd_off))?;
            let mut sig = [0u8; 6];
            if file.read_exact(&mut sig).is_ok() && sig[0] == 1 && &sig[1..6] == b"CD001" {
                return Ok(geom);
            }
        }
    }
    if file_len.is_multiple_of(2352) {
        Ok(SectorGeometry::MODE2_2352)
    } else {
        Ok(SectorGeometry::ISO_2048)
    }
}

// ---- Declarative `game.toml` Container Profile & Pure-Rust Codecs (LZSS / RLE / Zlib) ----

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContainerProfile {
    pub game_slug: String,
    #[serde(default)]
    pub entries: Vec<ContainerSliceSpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContainerSliceSpec {
    pub name: String,
    pub container_file: String,
    pub offset: u64,
    pub size: u64,
    #[serde(default = "default_none")]
    pub compression: String,
    #[serde(default)]
    pub format_hint: String,
}

fn default_none() -> String {
    "none".into()
}

/// Standard PS1/PS2 LZSS decompression (4096-byte ring buffer, 12-bit offset + 4-bit length+3, flag byte LSB-first).
pub fn lzss_decompress(input: &[u8], max_out: usize) -> Result<Vec<u8>> {
    const N: usize = 4096;
    const F: usize = 18;
    let mut ring = [0u8; N];
    let mut r = N - F;
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < input.len() && out.len() < max_out {
        let flags = input[i];
        i += 1;
        for bit in 0..8 {
            if i >= input.len() || out.len() >= max_out {
                break;
            }
            if (flags & (1 << bit)) != 0 {
                let b = input[i];
                i += 1;
                out.push(b);
                ring[r] = b;
                r = (r + 1) & (N - 1);
            } else {
                if i + 1 >= input.len() {
                    break;
                }
                let lo = input[i] as usize;
                let hi = input[i + 1] as usize;
                i += 2;
                let pos = lo | ((hi & 0xF0) << 4);
                let len = (hi & 0x0F) + 3;
                for k in 0..len {
                    if out.len() >= max_out {
                        break;
                    }
                    let b = ring[(pos + k) & (N - 1)];
                    out.push(b);
                    ring[r] = b;
                    r = (r + 1) & (N - 1);
                }
            }
        }
    }
    Ok(out)
}

/// Matching LZSS compressor (used for `/inserir-iso` round-trip validation & safe re-insertion).
pub fn lzss_compress(input: &[u8]) -> Vec<u8> {
    const N: usize = 4096;
    const F: usize = 18;
    let mut ring = [0u8; N];
    let mut r = N - F;
    let mut out = Vec::with_capacity(input.len());
    let mut pos = 0usize;

    while pos < input.len() {
        let flag_idx = out.len();
        out.push(0u8);
        let mut flags = 0u8;

        for bit in 0..8 {
            if pos >= input.len() {
                break;
            }
            // Search ring buffer for best match of length 3..=F.
            let mut best_len = 0usize;
            let mut best_off = 0usize;
            let max_len = F.min(input.len() - pos);
            if max_len >= 3 {
                let lookback = pos.min(N - F);
                for dist in 1..=lookback {
                    let cand_start = (r + N - dist) & (N - 1);
                    let mut mlen = 0usize;
                    while mlen < max_len && ring[(cand_start + mlen) & (N - 1)] == input[pos + mlen]
                    {
                        mlen += 1;
                        // Avoid matching past current write head if overlapping would diverge in simple matcher
                        if dist <= mlen {
                            break;
                        }
                    }
                    if mlen > best_len && mlen >= 3 {
                        best_len = mlen;
                        best_off = cand_start;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
            }

            if best_len >= 3 {
                let lo = (best_off & 0xFF) as u8;
                let hi = (((best_off >> 4) & 0xF0) | ((best_len - 3) & 0x0F)) as u8;
                out.push(lo);
                out.push(hi);
                for k in 0..best_len {
                    ring[r] = input[pos + k];
                    r = (r + 1) & (N - 1);
                }
                pos += best_len;
            } else {
                flags |= 1 << bit;
                let b = input[pos];
                out.push(b);
                ring[r] = b;
                r = (r + 1) & (N - 1);
                pos += 1;
            }
        }
        out[flag_idx] = flags;
    }
    out
}

/// PackBits RLE decompression (common in PS1/PS2/PC game archives).
pub fn rle_decompress(input: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < input.len() {
        let hdr = input[i] as i8;
        i += 1;
        if hdr >= 0 {
            let count = (hdr as usize) + 1;
            if i + count > input.len() {
                bail!("truncated RLE literal run");
            }
            out.extend_from_slice(&input[i..i + count]);
            i += count;
        } else if hdr != -128 {
            let count = (1i16 - hdr as i16) as usize;
            if i >= input.len() {
                bail!("truncated RLE repeat run");
            }
            let val = input[i];
            i += 1;
            out.resize(out.len() + count, val);
        }
    }
    Ok(out)
}

/// PackBits RLE compression (with mandatory round-trip helper).
pub fn rle_compress(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < input.len() {
        let mut run = 1usize;
        while i + run < input.len() && run < 128 && input[i + run] == input[i] {
            run += 1;
        }
        if run >= 3 {
            out.push(((1isize - run as isize) as i8) as u8);
            out.push(input[i]);
            i += run;
        } else {
            let start = i;
            let mut lit = 0usize;
            while i < input.len() && lit < 128 {
                if i + 2 < input.len() && input[i] == input[i + 1] && input[i] == input[i + 2] {
                    break;
                }
                i += 1;
                lit += 1;
            }
            out.push((lit - 1) as u8);
            out.extend_from_slice(&input[start..start + lit]);
        }
    }
    out
}

/// Decompress buffer according to profile codec (`none`, `zlib`, `lzss`, `rle`).
pub fn decompress_by_name(codec: &str, data: &[u8]) -> Result<Vec<u8>> {
    match codec.trim().to_ascii_lowercase().as_str() {
        "" | "none" => Ok(data.to_vec()),
        "zlib" | "deflate" => {
            let mut dec = ZlibDecoder::new(data);
            let mut out = Vec::new();
            dec.read_to_end(&mut out)?;
            Ok(out)
        }
        "lzss" => lzss_decompress(data, 64 * 1024 * 1024),
        "rle" | "packbits" => rle_decompress(data),
        other => bail!("unsupported compression codec '{other}'"),
    }
}

/// Compress and immediately verify lossless round-trip (`compress -> decompress == original`).
pub fn compress_and_verify_roundtrip(codec: &str, original: &[u8]) -> Result<Vec<u8>> {
    let compressed = match codec.trim().to_ascii_lowercase().as_str() {
        "" | "none" => return Ok(original.to_vec()),
        "zlib" | "deflate" => {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(original)?;
            enc.finish()?
        }
        "lzss" => lzss_compress(original),
        "rle" | "packbits" => rle_compress(original),
        other => bail!("unsupported compression codec '{other}'"),
    };
    let restored = decompress_by_name(codec, &compressed)?;
    if restored != original {
        bail!(
            "compression round-trip mismatch for codec '{codec}' (orig {} bytes, restored {} bytes)",
            original.len(),
            restored.len()
        );
    }
    Ok(compressed)
}

// ---- Generic Signature Carver (`TIM2`, `TIM`, `PNG`, `DDS`) ----

#[derive(Clone, Debug)]
pub struct CarvedTexture {
    pub offset: u64,
    pub byte_len: usize,
    pub decoded: DecodedTexture,
}

/// Scan an arbitrary binary buffer for embedded `TIM2`, `TIM`, `PNG`, or `DDS` textures.
/// Also shares previously seen CLUT palettes (same bpp) inside the container with CLUT-less sibling TIMs.
pub fn carve_textures_from_bytes(data: &[u8]) -> Vec<CarvedTexture> {
    let mut results = Vec::new();
    let mut off = 0usize;
    let png_sig: &[u8] = b"\x89PNG\r\n\x1a\n";
    let mut container_cluts: std::collections::BTreeMap<u8, Vec<Vec<[u8; 4]>>> =
        std::collections::BTreeMap::new();

    while off + 16 <= data.len() {
        let b0 = data[off];
        if !matches!(b0, b'T' | 0x89 | b'D' | 0x10) {
            off += 1;
            continue;
        }
        let slice = &data[off..];
        if b0 == b'T'
            && slice.starts_with(b"TIM2")
            && let Ok(list) = decode_tm2(slice)
        {
            let advance = list.iter().map(|d| d.byte_len).max().unwrap_or(64).max(16);
            for d in list {
                results.push(CarvedTexture {
                    offset: off as u64,
                    byte_len: advance,
                    decoded: d,
                });
            }
            off += advance;
            continue;
        }
        if b0 == 0x89
            && slice.starts_with(png_sig)
            && let Some(end_rel) = find_png_iend_end(slice)
            && let Ok(list) = decode_any_texture(&slice[..end_rel], "png")
        {
            for d in list {
                results.push(CarvedTexture {
                    offset: off as u64,
                    byte_len: end_rel,
                    decoded: d,
                });
            }
            off += end_rel;
            continue;
        }
        if b0 == b'D'
            && slice.starts_with(b"DDS ")
            && slice.len() >= 128
            && slice[4..8] == [124, 0, 0, 0]
            && let Ok(list) = decode_any_texture(slice, "dds")
        {
            let advance = list.first().map(|d| d.byte_len).unwrap_or(128).max(128);
            for d in list {
                results.push(CarvedTexture {
                    offset: off as u64,
                    byte_len: advance,
                    decoded: d,
                });
            }
            off += 128;
            continue;
        }
        // Strict PS1 TIM check (4-byte aligned offsets; byte-by-byte loop guarantees alignment is never lost after odd-sized PNGs!).
        if b0 == 0x10
            && off % 4 == 0
            && slice.len() >= 20
            && slice[0..4] == [0x10, 0x00, 0x00, 0x00]
            && slice[5..8] == [0x00, 0x00, 0x00]
            && (slice[4] & !0x0F) == 0
        {
            if let Some((bpp, cluts)) = extract_tim_cluts(slice)
                && !cluts.is_empty()
            {
                container_cluts.entry(bpp).or_insert(cluts);
            }
            let bpp_hint = match slice[4] & 0x03 {
                0 => 4u8,
                1 => 8u8,
                2 => 16u8,
                _ => 24u8,
            };
            let fb = container_cluts.get(&bpp_hint).map(Vec::as_slice);
            if let Ok(list) = decode_tim_with_cluts(slice, fb) {
                let advance = list.first().map(|d| d.byte_len).unwrap_or(20).max(20);
                for d in list {
                    results.push(CarvedTexture {
                        offset: off as u64,
                        byte_len: advance,
                        decoded: d,
                    });
                }
                off += advance;
                continue;
            }
        }
        off += 1;
    }

    results
}

fn parse_udf_file_entry(fe: &[u8; 2048], part_lba: u32) -> Result<(u32, u32, u8)> {
    let tid = u16::from_le_bytes([fe[0], fe[1]]);
    if tid != 261 && tid != 266 {
        bail!("expected UDF File Entry (261/266), got tag {tid}");
    }
    let file_type = fe[27]; // icbTag.fileType (4 = directory, 5 = regular file)
    let flags = u16::from_le_bytes([fe[34], fe[35]]) & 0x07;
    let info_len = u64::from_le_bytes([
        fe[56], fe[57], fe[58], fe[59], fe[60], fe[61], fe[62], fe[63],
    ]) as u32;
    let (l_ea_off, l_ad_off, base_ea_off) = if tid == 266 {
        (208usize, 212usize, 216usize)
    } else {
        (168usize, 172usize, 176usize)
    };
    let l_ea = u32::from_le_bytes([fe[l_ea_off], fe[l_ea_off + 1], fe[l_ea_off + 2], fe[l_ea_off + 3]]) as usize;
    let l_ad = u32::from_le_bytes([fe[l_ad_off], fe[l_ad_off + 1], fe[l_ad_off + 2], fe[l_ad_off + 3]]) as usize;
    let ad_off = base_ea_off + l_ea;
    if ad_off + 8 > fe.len() || l_ad < 8 {
        bail!("UDF File Entry missing allocation descriptor");
    }
    let ext_loc = match flags {
        0 => {
            // short_ad: 0..4 len, 4..8 pos
            u32::from_le_bytes([fe[ad_off + 4], fe[ad_off + 5], fe[ad_off + 6], fe[ad_off + 7]])
        }
        1 => {
            // long_ad: 0..4 len, 4..8 logical_block
            u32::from_le_bytes([fe[ad_off + 4], fe[ad_off + 5], fe[ad_off + 6], fe[ad_off + 7]])
        }
        other => bail!("unsupported UDF allocation descriptor type {other}"),
    };
    Ok((part_lba + ext_loc, info_len, file_type))
}

fn decode_udf_dstring(raw: &[u8]) -> String {
    if raw.is_empty() {
        return String::new();
    }
    match raw[0] {
        8 => String::from_utf8_lossy(&raw[1..]).trim_end_matches('\0').to_string(),
        16 => {
            let u16s: Vec<u16> = raw[1..]
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16_lossy(&u16s).trim_end_matches('\0').to_string()
        }
        _ => String::from_utf8_lossy(raw).trim_end_matches('\0').to_string(),
    }
}

fn find_png_iend_end(data: &[u8]) -> Option<usize> {
    if data.len() < 33 || !data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return None;
    }
    let mut pos = 8usize;
    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ctype = &data[pos + 4..pos + 8];
        let next = pos.checked_add(12)?.checked_add(len)?;
        if next > data.len() {
            return None;
        }
        if ctype == b"IEND" {
            return Some(next);
        }
        pos = next;
    }
    None
}
