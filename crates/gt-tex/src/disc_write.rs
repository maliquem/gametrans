//! Streaming ISO9660 (`ISO_2048`) and PS1 `MODE2/2352` raw-aware disc inspector, rebuilder,
//! and ECMA-130 EDC/ECC verifier.
//!
//! shortcut: pure ECMA-167 UDF rebuild is unsupported (ISO9660 / ISO9660-bridge only); add a UDF
//! descriptor writer when targeting a pure-UDF PS2 DVD without a PVD at sector 16.

use crate::media::{DiscImageReader, SectorGeometry, parse_cue_sheet};
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const SECTOR_2352: usize = 2352;
pub const FORM1_DATA: usize = 2048;
const PVD_LBA: u32 = 16;
const CD_SYNC: [u8; 12] = [0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00];
const SM_EOR: u8 = 0x01;
const SM_DATA: u8 = 0x08;
const SM_FORM2: u8 = 0x20;
const SM_EOF: u8 = 0x80;

// ---- ECMA-130 EDC / Reed-Solomon P-Q ECC / MSF BCD ----

fn edc_table() -> &'static [u32; 256] {
    static TBL: OnceLock<[u32; 256]> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let mut e = i as u32;
            for _ in 0..8 {
                e = (e >> 1) ^ if e & 1 != 0 { 0xD801_8001 } else { 0 };
            }
            *slot = e;
        }
        t
    })
}

struct EccLuts {
    f: [u8; 256],
    b: [u8; 256],
}

fn ecc_luts() -> &'static EccLuts {
    static LUTS: OnceLock<EccLuts> = OnceLock::new();
    LUTS.get_or_init(|| {
        let mut f = [0u8; 256];
        let mut b = [0u8; 256];
        for i in 0..256usize {
            let j = (i << 1) ^ if i & 0x80 != 0 { 0x11D } else { 0 };
            f[i] = j as u8;
            b[(i ^ j) & 0xFF] = i as u8;
        }
        EccLuts { f, b }
    })
}

/// Compute ECMA-130 reflected CRC-32 EDC.
pub fn compute_edc(data: &[u8]) -> u32 {
    let t = edc_table();
    let mut crc = 0u32;
    for &b in data {
        crc = (crc >> 8) ^ t[((crc ^ b as u32) & 0xFF) as usize];
    }
    crc
}

fn compute_ecc_block(
    src: &[u8],
    major_count: usize,
    minor_count: usize,
    major_mult: usize,
    minor_inc: usize,
    out: &mut [u8],
) {
    let luts = ecc_luts();
    let size = major_count * minor_count;
    for major in 0..major_count {
        let mut idx = (major >> 1) * major_mult + (major & 1);
        let mut a = 0u8;
        let mut b = 0u8;
        for _ in 0..minor_count {
            let v = src[idx];
            idx += minor_inc;
            if idx >= size {
                idx -= size;
            }
            a ^= v;
            b ^= v;
            a = luts.f[a as usize];
        }
        a = luts.b[(luts.f[a as usize] ^ b) as usize];
        out[major] = a;
        out[major_count + major] = a ^ b;
    }
}

/// Compute 276-byte Mode 2 Form 1 P+Q ECC parity (header bytes `0x0C..0x10` treated as zero).
pub fn compute_mode2_form1_ecc(sector: &[u8; SECTOR_2352]) -> [u8; 276] {
    let mut work = [0u8; 2236];
    work[4..2064].copy_from_slice(&sector[0x10..0x81C]);
    let mut p = [0u8; 172];
    compute_ecc_block(&work[..2064], 86, 24, 2, 86, &mut p);
    work[2064..2236].copy_from_slice(&p);
    let mut q = [0u8; 104];
    compute_ecc_block(&work, 52, 43, 86, 88, &mut q);
    let mut pq = [0u8; 276];
    pq[..172].copy_from_slice(&p);
    pq[172..276].copy_from_slice(&q);
    pq
}

#[inline]
fn to_bcd(v: u32) -> u8 {
    (((v / 10) << 4) | (v % 10)) as u8
}

/// Convert 0-based LBA to BCD MSF header (including standard 2-second / 150-sector CD pregap).
pub fn lba_to_msf_bcd(lba: u32) -> [u8; 3] {
    let abs = lba + 150;
    let m = (abs / 4500) % 100;
    let s = (abs / 75) % 60;
    let f = abs % 75;
    [to_bcd(m), to_bcd(s), to_bcd(f)]
}

/// Build a complete valid Mode 2 Form 1 raw sector (2352 bytes) with sync, MSF, EDC, and P/Q ECC.
pub fn build_mode2_form1_sector(lba: u32, subheader4: [u8; 4], user_data: &[u8]) -> [u8; SECTOR_2352] {
    let mut sec = [0u8; SECTOR_2352];
    sec[0..12].copy_from_slice(&CD_SYNC);
    sec[12..15].copy_from_slice(&lba_to_msf_bcd(lba));
    sec[15] = 0x02;
    sec[16..20].copy_from_slice(&subheader4);
    sec[20..24].copy_from_slice(&subheader4);
    let take = user_data.len().min(FORM1_DATA);
    sec[24..24 + take].copy_from_slice(&user_data[..take]);
    let edc = compute_edc(&sec[0x10..0x818]);
    sec[0x818..0x81C].copy_from_slice(&edc.to_le_bytes());
    let pq = compute_mode2_form1_ecc(&sec);
    sec[0x81C..0x930].copy_from_slice(&pq);
    sec
}

/// Stamp destination MSF header on a raw Mode 2 sector without touching its payload/EDC/ECC.
pub fn stamp_mode2_msf(sec: &mut [u8; SECTOR_2352], lba: u32) {
    sec[0..12].copy_from_slice(&CD_SYNC);
    sec[12..15].copy_from_slice(&lba_to_msf_bcd(lba));
    sec[15] = 0x02;
}

/// Verify sync, MSF, mode byte, subheader duplication, EDC, and Form 1 P/Q ECC on one raw sector.
/// Returns `Ok(is_form2)` or an error naming the first failing field.
pub fn verify_mode2_sector(sec: &[u8; SECTOR_2352], expected_lba: u32) -> Result<bool> {
    if sec[0..12] != CD_SYNC {
        bail!("LBA {expected_lba}: invalid sync pattern");
    }
    let exp_msf = lba_to_msf_bcd(expected_lba);
    if sec[12..15] != exp_msf {
        bail!(
            "LBA {expected_lba}: MSF {:02X}:{:02X}:{:02X} != expected {:02X}:{:02X}:{:02X}",
            sec[12], sec[13], sec[14], exp_msf[0], exp_msf[1], exp_msf[2]
        );
    }
    if sec[15] != 0x02 {
        bail!("LBA {expected_lba}: mode byte 0x{:02X} != 0x02", sec[15]);
    }
    if sec[16..20] != sec[20..24] {
        bail!("LBA {expected_lba}: subheader copy mismatch");
    }
    let is_form2 = (sec[0x12] & SM_FORM2) != 0;
    if is_form2 {
        let stored = u32::from_le_bytes(sec[0x92C..0x930].try_into().unwrap());
        if stored != 0 {
            let calc = compute_edc(&sec[0x10..0x92C]);
            if stored != calc {
                bail!("LBA {expected_lba}: Form 2 EDC 0x{stored:08X} != 0x{calc:08X}");
            }
        }
    } else {
        let stored = u32::from_le_bytes(sec[0x818..0x81C].try_into().unwrap());
        let calc = compute_edc(&sec[0x10..0x818]);
        if stored != calc {
            bail!("LBA {expected_lba}: Form 1 EDC 0x{stored:08X} != 0x{calc:08X}");
        }
        let pq = compute_mode2_form1_ecc(sec);
        if sec[0x81C..0x930] != pq {
            bail!("LBA {expected_lba}: Form 1 P/Q ECC mismatch");
        }
    }
    Ok(is_form2)
}

/// Write a standard single-track `.cue` sheet referencing `bin_filename`.
pub fn write_cue_file(cue_path: &Path, bin_filename: &str, geom: SectorGeometry) -> Result<()> {
    let mode = match (geom.sector_size, geom.data_offset) {
        (2352, 24) => "MODE2/2352",
        (2352, 16) => "MODE1/2352",
        _ => "MODE1/2048",
    };
    let body = format!(
        "FILE \"{bin_filename}\" BINARY\r\n  TRACK 01 {mode}\r\n    INDEX 01 00:00:00\r\n"
    );
    fs::write(cue_path, body).with_context(|| format!("writing CUE {}", cue_path.display()))
}

// ---- ISO9660 Internal Parsing ----

#[derive(Clone, Debug)]
struct IsoNode {
    path: String,
    lba: u32,
    size: u32,
    sectors: u32,
    rec_lba: u32,
    rec_off: usize,
}

struct IsoLayout {
    bin_path: PathBuf,
    geom: SectorGeometry,
    total_sectors: u32,
    vol_sectors: u32,
    root: IsoNode,
    dirs: Vec<IsoNode>,
    files: Vec<IsoNode>,
}

fn open_bin_path(path: &Path) -> Result<(PathBuf, SectorGeometry, u32)> {
    let reader = DiscImageReader::open(path)?;
    let geom = reader.geometry;
    let total = u32::try_from(reader.total_sectors)
        .map_err(|_| anyhow!("disc image exceeds u32 LBA limit"))?;
    let is_cue = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("cue"));
    let bin_path = if is_cue {
        parse_cue_sheet(path)?.0
    } else {
        path.to_path_buf()
    };
    Ok((bin_path, geom, total))
}

fn parse_iso9660_layout(path: &Path) -> Result<IsoLayout> {
    let (bin_path, geom, total_sectors) = open_bin_path(path)?;
    if geom != SectorGeometry::ISO_2048 && geom != SectorGeometry::MODE2_2352 {
        bail!(
            "disc_write supports ISO_2048 and MODE2_2352 only (got {}B/{} off)",
            geom.sector_size, geom.data_offset
        );
    }
    let mut reader = DiscImageReader::open(&bin_path)?;
    let pvd = reader
        .read_sector(PVD_LBA)
        .context("reading ISO9660 PVD at sector 16")?;
    if pvd[0] != 1 || &pvd[1..6] != b"CD001" {
        bail!("no ISO9660 PVD at sector 16 (pure-UDF discs are not supported for rebuild yet)");
    }
    let vol_sectors = u32::from_le_bytes(pvd[80..84].try_into().unwrap());
    let root_lba = u32::from_le_bytes(pvd[158..162].try_into().unwrap());
    let root_size = u32::from_le_bytes(pvd[166..170].try_into().unwrap());
    let root = IsoNode {
        path: "/".into(),
        lba: root_lba,
        size: root_size,
        sectors: root_size.div_ceil(FORM1_DATA as u32).max(1),
        rec_lba: PVD_LBA,
        rec_off: 156,
    };
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    walk_iso_nodes(&mut reader, &root, "", &mut dirs, &mut files, 0)?;
    Ok(IsoLayout {
        bin_path,
        geom,
        total_sectors,
        vol_sectors,
        root,
        dirs,
        files,
    })
}

fn walk_iso_nodes(
    reader: &mut DiscImageReader,
    dir: &IsoNode,
    prefix: &str,
    dirs: &mut Vec<IsoNode>,
    files: &mut Vec<IsoNode>,
    depth: usize,
) -> Result<()> {
    if depth > 16 || dir.size == 0 || dir.size > 4 * 1024 * 1024 {
        return Ok(());
    }
    let bytes = reader.read_extent(dir.lba, dir.size)?;
    let mut pos = 0usize;
    while pos < bytes.len() {
        let rec_len = bytes[pos] as usize;
        if rec_len == 0 {
            pos = ((pos / FORM1_DATA) + 1) * FORM1_DATA;
            continue;
        }
        if pos + rec_len > bytes.len() || rec_len < 34 {
            break;
        }
        let rec = &bytes[pos..pos + rec_len];
        let lba = u32::from_le_bytes(rec[2..6].try_into().unwrap());
        let size = u32::from_le_bytes(rec[10..14].try_into().unwrap());
        let flags = rec[25];
        let nlen = rec[32] as usize;
        if 33 + nlen <= rec.len() {
            let raw = &rec[33..33 + nlen];
            if !(nlen == 1 && (raw[0] == 0x00 || raw[0] == 0x01)) {
                let name = String::from_utf8_lossy(raw)
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim_end_matches('.')
                    .to_string();
                let full = if prefix.is_empty() {
                    name
                } else {
                    format!("{prefix}/{name}")
                };
                let is_dir = (flags & 0x02) != 0;
                let sectors = size.div_ceil(FORM1_DATA as u32);
                let node = IsoNode {
                    path: full.clone(),
                    lba,
                    size,
                    sectors,
                    rec_lba: dir.lba + (pos / FORM1_DATA) as u32,
                    rec_off: pos % FORM1_DATA,
                };
                if is_dir {
                    dirs.push(node.clone());
                    walk_iso_nodes(reader, &node, &full, dirs, files, depth + 1)?;
                } else {
                    files.push(node);
                }
            }
        }
        pos += rec_len;
    }
    Ok(())
}

fn norm_iso_key(s: &str) -> String {
    s.replace('\\', "/")
        .trim_start_matches('/')
        .split(';')
        .next()
        .unwrap_or("")
        .to_ascii_uppercase()
}

fn wildcard_match(pat: &str, text: &str) -> bool {
    let parts: Vec<&str> = pat.split('*').collect();
    if parts.len() == 1 {
        return pat == text;
    }
    let mut rest = text;
    if !parts[0].is_empty() {
        let Some(r) = rest.strip_prefix(parts[0]) else {
            return false;
        };
        rest = r;
    }
    for mid in &parts[1..parts.len() - 1] {
        if mid.is_empty() {
            continue;
        }
        let Some(i) = rest.find(mid) else {
            return false;
        };
        rest = &rest[i + mid.len()..];
    }
    let last = parts[parts.len() - 1];
    last.is_empty() || rest.ends_with(last)
}

fn matches_key(file_path: &str, key: &str) -> bool {
    let fp = norm_iso_key(file_path);
    let k = norm_iso_key(key);
    if wildcard_match(&k, &fp) {
        return true;
    }
    let base = fp.rsplit('/').next().unwrap_or(&fp);
    wildcard_match(&k, base)
}

fn read_raw_sector(file: &mut File, lba: u32, sec_size: usize, buf: &mut [u8]) -> Result<()> {
    file.seek(SeekFrom::Start(lba as u64 * sec_size as u64))?;
    file.read_exact(buf)?;
    Ok(())
}

/// CD audio sectors carry samples where data sectors carry the sync pattern.
fn has_audio_sectors(bin: &Path, from: u32, to: u32) -> Result<bool> {
    let mut f = File::open(bin)?;
    let mut sync = [0u8; 12];
    for lba in from..to {
        f.seek(SeekFrom::Start(lba as u64 * SECTOR_2352 as u64))?;
        f.read_exact(&mut sync)?;
        if sync != CD_SYNC && sync != [0; 12] {
            return Ok(true);
        }
    }
    Ok(false)
}

fn write_both32(dst: &mut [u8], v: u32) {
    dst[0..4].copy_from_slice(&v.to_le_bytes());
    dst[4..8].copy_from_slice(&v.to_be_bytes());
}

fn paths_same_file(a: &Path, b: &Path) -> bool {
    if let (Ok(ca), Ok(cb)) = (fs::canonicalize(a), fs::canonicalize(b)) {
        return ca == cb;
    }
    let norm = |p: &Path| {
        let abs = if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir().unwrap_or_default().join(p)
        };
        let parent = abs
            .parent()
            .and_then(|d| fs::canonicalize(d).ok())
            .unwrap_or_else(|| abs.parent().unwrap_or(Path::new(".")).to_path_buf());
        (parent, abs.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
    };
    norm(a) == norm(b)
}

// ---- Public Inspect / Rebuild / Verify APIs ----

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscInspectEntry {
    pub path: String,
    pub lba: u32,
    pub size: u32,
    pub sectors: u32,
    pub has_form2_start: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscInspectReport {
    pub image_path: String,
    pub geometry: String,
    pub sector_size: usize,
    pub total_sectors: u32,
    pub file_bytes: u64,
    pub dir_count: usize,
    pub file_count: usize,
    pub files: Vec<DiscInspectEntry>,
}

pub fn inspect_disc(path: &Path) -> Result<DiscInspectReport> {
    let (bin_path, geom, total_sectors) = open_bin_path(path)?;
    let file_bytes = fs::metadata(&bin_path)?.len();
    let geom_name = match (geom.sector_size, geom.data_offset) {
        (2352, 24) => "MODE2/2352",
        (2352, 16) => "MODE1/2352",
        _ => "ISO_2048",
    };
    let mut reader = DiscImageReader::open(&bin_path)?;
    let list = reader.list_files()?;
    let mut raw_f = if geom == SectorGeometry::MODE2_2352 {
        Some(File::open(&bin_path)?)
    } else {
        None
    };
    let mut files = Vec::with_capacity(list.len());
    for e in list {
        let sectors = if e.lba == 0 && e.size == 0 {
            0
        } else {
            e.size.div_ceil(FORM1_DATA as u32).max(1)
        };
        let mut has_form2 = false;
        if let Some(ref mut rf) = raw_f
            && e.lba > 0
            && e.lba < total_sectors
        {
            let mut hdr = [0u8; 24];
            if rf.seek(SeekFrom::Start(e.lba as u64 * SECTOR_2352 as u64)).is_ok()
                && rf.read_exact(&mut hdr).is_ok()
            {
                has_form2 = (hdr[0x12] & SM_FORM2) != 0;
            }
        }
        files.push(DiscInspectEntry {
            path: e.path,
            lba: e.lba,
            size: e.size,
            sectors,
            has_form2_start: has_form2,
        });
    }
    let dir_count = parse_iso9660_layout(&bin_path).map(|l| l.dirs.len()).unwrap_or(0);
    Ok(DiscInspectReport {
        image_path: bin_path.to_string_lossy().into_owned(),
        geometry: geom_name.into(),
        sector_size: geom.sector_size,
        total_sectors,
        file_bytes,
        dir_count,
        file_count: files.len(),
        files,
    })
}

#[derive(Clone, Debug, Default)]
pub struct RebuildOptions {
    /// Logical (Form 1 / 2048-byte user data) file replacements: ISO path or basename -> local path.
    pub form1_replacements: BTreeMap<String, PathBuf>,
    /// Raw 2352-byte sector replacements (PS1 Form 2 XA/STR/IKI): ISO path or basename -> local path.
    pub raw_replacements: BTreeMap<String, PathBuf>,
    /// Files whose LBA MUST remain identical to the clean source image.
    pub fixed_lba_files: Vec<String>,
    /// Fail if rebuilt sector count differs from the clean source image.
    pub preserve_sector_count: bool,
    /// Generate a companion `.cue` sheet next to `output_path` for `MODE2/2352`.
    pub generate_cue: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RebuildReport {
    pub output_image: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_cue: Option<String>,
    pub geometry: String,
    pub orig_sectors: u32,
    pub new_sectors: u32,
    pub files_replaced_form1: usize,
    pub files_replaced_raw: usize,
    pub files_relocated: usize,
    pub dirs_relocated: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReplMode {
    Orig,
    Form1,
    Raw,
}

struct PlannedFile<'a> {
    node: &'a IsoNode,
    mode: ReplMode,
    src_path: Option<PathBuf>,
    iso_size: u32,
    sectors: u32,
    new_lba: u32,
}

/// Rebuild an ISO9660 (`ISO_2048`) or PS1 `MODE2/2352` image preserving raw Form 2 sectors
/// bit-for-bit, shifting interleaved files/subdirectories cleanly, and updating EDC/ECC/MSF.
/// Music in separate files is only visible in the CUE sheet that comes with the data track.
fn has_multi_track_cue(source_image: &Path, bin_path: &Path) -> Result<bool> {
    let folder = match bin_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let mut cues = vec![source_image.to_path_buf()];
    for entry in fs::read_dir(folder)? {
        cues.push(entry?.path());
    }
    cues.retain(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("cue")));
    Ok(cues.iter().any(|cue| {
        parse_cue_sheet(cue).is_ok_and(|(bin, _)| paths_same_file(&bin, bin_path))
            && fs::read_to_string(cue).is_ok_and(|raw| {
                raw.lines().filter(|l| l.trim().to_ascii_uppercase().starts_with("TRACK ")).count() > 1
            })
    }))
}

pub fn rebuild_iso9660(
    source_image: &Path,
    output_image: &Path,
    opts: &RebuildOptions,
) -> Result<RebuildReport> {
    let layout = parse_iso9660_layout(source_image)?;
    if opts.generate_cue && has_multi_track_cue(source_image, &layout.bin_path)? {
        bail!(
            "this disc has more than one track (music) and generate_cue writes a single-track CUE, which would lose it. Use generate_cue=false and a copy of the original CUE pointing to the new data track"
        );
    }
    if paths_same_file(&layout.bin_path, output_image) {
        bail!(
            "refusing to overwrite clean source disc image {}",
            layout.bin_path.display()
        );
    }
    let is_m2 = layout.geom == SectorGeometry::MODE2_2352;
    if !is_m2 && !opts.raw_replacements.is_empty() {
        bail!("raw_replacements require a MODE2/2352 source image");
    }

    let mut f1_rem: BTreeMap<String, PathBuf> = opts
        .form1_replacements
        .iter()
        .map(|(k, v)| (norm_iso_key(k), v.clone()))
        .collect();
    let mut raw_rem: BTreeMap<String, PathBuf> = opts
        .raw_replacements
        .iter()
        .map(|(k, v)| (norm_iso_key(k), v.clone()))
        .collect();

    let mut planned: Vec<PlannedFile<'_>> = Vec::new();
    let mut cnt_f1 = 0usize;
    let mut cnt_raw = 0usize;
    for node in layout.files.iter().filter(|f| f.lba != 0) {
        let rk = raw_rem.keys().find(|k| matches_key(&node.path, k)).cloned();
        let fk = f1_rem.keys().find(|k| matches_key(&node.path, k)).cloned();
        if let Some(k) = rk {
            let p = raw_rem.remove(&k).unwrap();
            let len = fs::metadata(&p)
                .with_context(|| format!("stat raw replacement {}", p.display()))?
                .len();
            if len % SECTOR_2352 as u64 != 0 {
                bail!("raw replacement {} length {len} not multiple of 2352", p.display());
            }
            let n_sec = u32::try_from(len / SECTOR_2352 as u64)?;
            cnt_raw += 1;
            planned.push(PlannedFile {
                node,
                mode: ReplMode::Raw,
                src_path: Some(p),
                iso_size: n_sec.saturating_mul(FORM1_DATA as u32),
                sectors: n_sec,
                new_lba: node.lba,
            });
        } else if let Some(k) = fk {
            let p = f1_rem.remove(&k).unwrap();
            let len = fs::metadata(&p)
                .with_context(|| format!("stat Form 1 replacement {}", p.display()))?
                .len();
            let sz = u32::try_from(len).map_err(|_| anyhow!("replacement {} exceeds 4 GiB", p.display()))?;
            let n_sec = sz.div_ceil(FORM1_DATA as u32).max(1);
            cnt_f1 += 1;
            planned.push(PlannedFile {
                node,
                mode: ReplMode::Form1,
                src_path: Some(p),
                iso_size: sz,
                sectors: n_sec,
                new_lba: node.lba,
            });
        } else {
            planned.push(PlannedFile {
                node,
                mode: ReplMode::Orig,
                src_path: None,
                iso_size: node.size,
                sectors: node.sectors,
                new_lba: node.lba,
            });
        }
    }
    if !f1_rem.is_empty() || !raw_rem.is_empty() {
        bail!(
            "unmatched disc replacements: form1={:?} raw={:?}",
            f1_rem.keys().collect::<Vec<_>>(),
            raw_rem.keys().collect::<Vec<_>>()
        );
    }

    // Plan in-place layout; advance interleaved files and subdirectories past root_end when needed.
    let root_end = layout.root.lba + layout.root.sectors;
    let mov_dir_indices: Vec<usize> = layout
        .dirs
        .iter()
        .enumerate()
        .filter(|(_, d)| d.lba >= root_end)
        .map(|(i, _)| i)
        .collect();
    let mut new_dir_lba: BTreeMap<usize, u32> = layout
        .dirs
        .iter()
        .enumerate()
        .map(|(i, d)| (i, d.lba))
        .collect();

    #[derive(Clone, Copy)]
    enum Item {
        Dir(usize, u32, u32),
        File(usize, u32, u32),
    }
    let mut items: Vec<Item> = mov_dir_indices
        .iter()
        .map(|&i| Item::Dir(i, layout.dirs[i].lba, layout.dirs[i].sectors))
        .chain(
            planned
                .iter()
                .enumerate()
                .map(|(i, pf)| Item::File(i, pf.node.lba, pf.sectors)),
        )
        .collect();
    // On equal LBA the longest original extent comes first, so records that alias it can follow it.
    items.sort_by_key(|it| match *it {
        Item::Dir(i, lba, _) => (lba, std::cmp::Reverse(layout.dirs[i].sectors)),
        Item::File(i, lba, _) => (lba, std::cmp::Reverse(planned[i].node.sectors)),
    });

    let orig_data_end = items
        .iter()
        .map(|it| match *it {
            Item::Dir(_, lba, n) => lba + n,
            Item::File(i, lba, _) => lba + planned[i].node.sectors,
        })
        .chain(std::iter::once(root_end))
        .max()
        .unwrap_or(root_end);
    let postgap = layout.total_sectors.saturating_sub(orig_data_end);

    let mut cursor = root_end;
    let mut files_relocated = 0usize;
    let mut dirs_relocated = 0usize;
    let mut last_file: Option<usize> = None;
    let mut shared: BTreeSet<usize> = BTreeSet::new();
    for it in items {
        match it {
            Item::Dir(di, orig_lba, n) => {
                let start = orig_lba.max(cursor);
                if start != orig_lba {
                    dirs_relocated += 1;
                }
                new_dir_lba.insert(di, start);
                cursor = start + n;
            }
            Item::File(fi, orig_lba, n) => {
                if n == 0 {
                    continue; // an empty file owns no sector
                }
                let pf = &planned[fi];
                if let Some(oi) = last_file
                    && pf.node.sectors > 0
                    && orig_lba < planned[oi].node.lba + planned[oi].node.sectors
                {
                    // This record points into sectors already placed: keep sharing them.
                    let owner = &planned[oi];
                    let offset = orig_lba - owner.node.lba;
                    let same_source = pf.mode == owner.mode && pf.src_path == owner.src_path;
                    let fits = offset + pf.node.sectors <= owner.node.sectors;
                    if !same_source || !fits || (offset > 0 && pf.mode != ReplMode::Orig) {
                        bail!(
                            "'{}' and '{}' share disc sectors; replace both with the same file or neither",
                            owner.node.path, pf.node.path
                        );
                    }
                    let new_lba = owner.new_lba + offset;
                    planned[fi].new_lba = new_lba;
                    shared.insert(fi);
                    continue;
                }
                let start = orig_lba.max(cursor);
                if start != orig_lba {
                    files_relocated += 1;
                }
                planned[fi].new_lba = start;
                if planned[fi].node.sectors > 0 {
                    last_file = Some(fi);
                }
                cursor = start + n;
            }
        }
    }

    // Enforce fixed LBA locks before writing any bytes.
    for pf in &planned {
        if pf.new_lba != pf.node.lba
            && opts.fixed_lba_files.iter().any(|f| matches_key(&pf.node.path, f))
        {
            bail!(
                "fixed_lba_files violation: '{}' would move from LBA {} to {}",
                pf.node.path, pf.node.lba, pf.new_lba
            );
        }
    }

    let data_end = cursor.max(root_end);
    let out_cue = output_image.with_extension("cue");
    if opts.generate_cue && paths_same_file(source_image, &out_cue) {
        bail!("refusing to overwrite the source CUE {}", out_cue.display());
    }
    if is_m2
        && (data_end != orig_data_end || opts.generate_cue)
        && has_audio_sectors(&layout.bin_path, orig_data_end, layout.total_sectors)?
    {
        bail!(
            "{} has CD audio after the data track: moving it or writing a single-track CUE would break the music. Keep the data track size and generate_cue=false",
            layout.bin_path.display()
        );
    }
    let new_total = data_end
        .checked_add(postgap)
        .ok_or_else(|| anyhow!("rebuilt sector count overflow"))?;
    if opts.preserve_sector_count && new_total != layout.total_sectors {
        bail!(
            "preserve_sector_count failed: rebuilt {new_total} sectors != original {}",
            layout.total_sectors
        );
    }

    // Patch PVD, directory records, `.`/`..`, and L/M path tables in logical 2048-byte sector buffers.
    let mut src_reader = DiscImageReader::open(&layout.bin_path)?;
    let mut patched: BTreeMap<u32, [u8; FORM1_DATA]> = BTreeMap::new();
    let pvd_vol_new = if layout.vol_sectors == layout.total_sectors || layout.vol_sectors == 0 {
        new_total
    } else {
        data_end
    };
    {
        let pvd = get_patched(&mut src_reader, &mut patched, PVD_LBA)?;
        write_both32(&mut pvd[80..88], pvd_vol_new);
    }

    let mut dir_lba_map: BTreeMap<u32, u32> = BTreeMap::new();
    for &di in &mov_dir_indices {
        let d = &layout.dirs[di];
        let nl = new_dir_lba[&di];
        if nl != d.lba {
            dir_lba_map.insert(d.lba, nl);
            let db = get_patched(&mut src_reader, &mut patched, d.lba)?;
            write_both32(&mut db[2..10], nl);
            let pb = get_patched(&mut src_reader, &mut patched, d.rec_lba)?;
            write_both32(&mut pb[d.rec_off + 2..d.rec_off + 10], nl);
        }
    }
    if !dir_lba_map.is_empty() {
        for &di in &mov_dir_indices {
            let d = &layout.dirs[di];
            let sec = get_patched(&mut src_reader, &mut patched, d.lba)?;
            let dot_len = sec[0] as usize;
            if dot_len + 10 <= FORM1_DATA {
                let old_parent = u32::from_le_bytes(sec[dot_len + 2..dot_len + 6].try_into().unwrap());
                if let Some(&np) = dir_lba_map.get(&old_parent) {
                    write_both32(&mut sec[dot_len + 2..dot_len + 10], np);
                }
            }
        }
        patch_path_tables(&mut src_reader, &mut patched, &dir_lba_map)?;
    }

    for pf in &planned {
        let b = get_patched(&mut src_reader, &mut patched, pf.node.rec_lba)?;
        write_both32(&mut b[pf.node.rec_off + 2..pf.node.rec_off + 10], pf.new_lba);
        write_both32(&mut b[pf.node.rec_off + 10..pf.node.rec_off + 18], pf.iso_size);
    }
    drop(src_reader);

    // Stream rebuilt disc image to output path.
    if let Some(parent) = output_image.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut src_f = File::open(&layout.bin_path)?;
    let out_f = File::create(output_image)
        .with_context(|| format!("creating rebuilt disc {}", output_image.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, out_f);

    let by_lba_file: BTreeMap<u32, usize> = planned
        .iter()
        .enumerate()
        .filter(|(i, pf)| pf.sectors > 0 && !shared.contains(i))
        .map(|(i, pf)| (pf.new_lba, i))
        .collect();
    let by_lba_dir: BTreeMap<u32, usize> = mov_dir_indices
        .iter()
        .map(|&di| (new_dir_lba[&di], di))
        .collect();
    let orig_extents: Vec<(u32, u32)> = planned
        .iter()
        .map(|pf| (pf.node.lba, pf.node.lba + pf.node.sectors))
        .chain(
            mov_dir_indices
                .iter()
                .map(|&di| (layout.dirs[di].lba, layout.dirs[di].lba + layout.dirs[di].sectors)),
        )
        .collect();
    let is_stale = |lba: u32| orig_extents.iter().any(|&(a, b)| lba >= a && lba < b);
    let sub_mid = [0, 0, SM_DATA, 0];
    let sub_last = [0, 0, SM_EOF | SM_DATA | SM_EOR, 0];
    let zero_2048 = [0u8; FORM1_DATA];

    let mut lba = 0u32;
    let mut raw_buf = [0u8; SECTOR_2352];
    let mut sec2048 = [0u8; FORM1_DATA];
    while lba < data_end {
        if let Some(&di) = by_lba_dir.get(&lba) {
            let d = &layout.dirs[di];
            for s in 0..d.sectors {
                write_copied_or_patched(
                    &mut src_f,
                    &mut w,
                    is_m2,
                    d.lba + s,
                    lba + s,
                    patched.get(&(d.lba + s)),
                    &mut raw_buf,
                    &mut sec2048,
                )?;
            }
            lba += d.sectors;
            continue;
        }
        if let Some(&fi) = by_lba_file.get(&lba) {
            let pf = &planned[fi];
            match pf.mode {
                ReplMode::Orig => {
                    for s in 0..pf.sectors {
                        write_copied_or_patched(
                            &mut src_f,
                            &mut w,
                            is_m2,
                            pf.node.lba + s,
                            lba + s,
                            None,
                            &mut raw_buf,
                            &mut sec2048,
                        )?;
                    }
                }
                ReplMode::Raw => {
                    let mut rf = File::open(pf.src_path.as_ref().unwrap())?;
                    for s in 0..pf.sectors {
                        rf.read_exact(&mut raw_buf)?;
                        stamp_mode2_msf(&mut raw_buf, lba + s);
                        w.write_all(&raw_buf)?;
                    }
                }
                ReplMode::Form1 => {
                    let (first_sub, last_sub) = if is_m2 && pf.node.sectors > 0 {
                        read_raw_sector(&mut src_f, pf.node.lba, SECTOR_2352, &mut raw_buf)?;
                        let s0: [u8; 4] = raw_buf[16..20].try_into().unwrap();
                        read_raw_sector(
                            &mut src_f,
                            pf.node.lba + pf.node.sectors - 1,
                            SECTOR_2352,
                            &mut raw_buf,
                        )?;
                        let s1: [u8; 4] = raw_buf[16..20].try_into().unwrap();
                        if (s0[2] & SM_FORM2) == 0 && (s1[2] & SM_FORM2) == 0 {
                            (s0, s1)
                        } else {
                            (sub_mid, sub_last)
                        }
                    } else {
                        (sub_mid, sub_last)
                    };
                    let mut ff = File::open(pf.src_path.as_ref().unwrap())?;
                    let mut rem = pf.iso_size as usize;
                    for s in 0..pf.sectors {
                        sec2048.fill(0);
                        let take = rem.min(FORM1_DATA);
                        if take > 0 {
                            ff.read_exact(&mut sec2048[..take])?;
                            rem -= take;
                        }
                        if is_m2 {
                            let sub = if s + 1 == pf.sectors { last_sub } else { first_sub };
                            let built = build_mode2_form1_sector(lba + s, sub, &sec2048);
                            w.write_all(&built)?;
                        } else {
                            w.write_all(&sec2048)?;
                        }
                    }
                }
            }
            lba += pf.sectors;
            continue;
        }
        if lba < layout.total_sectors && !is_stale(lba) {
            write_copied_or_patched(
                &mut src_f,
                &mut w,
                is_m2,
                lba,
                lba,
                patched.get(&lba),
                &mut raw_buf,
                &mut sec2048,
            )?;
        } else if is_m2 {
            let built = build_mode2_form1_sector(lba, sub_mid, &zero_2048);
            w.write_all(&built)?;
        } else {
            w.write_all(&zero_2048)?;
        }
        lba += 1;
    }

    let tmpl_tail = layout.total_sectors - postgap;
    for i in 0..postgap {
        write_copied_or_patched(
            &mut src_f,
            &mut w,
            is_m2,
            tmpl_tail + i,
            data_end + i,
            None,
            &mut raw_buf,
            &mut sec2048,
        )?;
    }
    w.flush()?;

    let mut output_cue = None;
    if is_m2 && opts.generate_cue {
        let bin_name = output_image
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("invalid output image filename"))?;
        write_cue_file(&out_cue, bin_name, layout.geom)?;
        output_cue = Some(out_cue.to_string_lossy().into_owned());
    }

    Ok(RebuildReport {
        output_image: output_image.to_string_lossy().into_owned(),
        output_cue,
        geometry: if is_m2 { "MODE2/2352" } else { "ISO_2048" }.into(),
        orig_sectors: layout.total_sectors,
        new_sectors: new_total,
        files_replaced_form1: cnt_f1,
        files_replaced_raw: cnt_raw,
        files_relocated,
        dirs_relocated,
    })
}

fn get_patched<'a>(
    reader: &mut DiscImageReader,
    patched: &'a mut BTreeMap<u32, [u8; FORM1_DATA]>,
    lba: u32,
) -> Result<&'a mut [u8; FORM1_DATA]> {
    if !patched.contains_key(&lba) {
        let sec = reader.read_sector(lba)?;
        patched.insert(lba, sec);
    }
    Ok(patched.get_mut(&lba).unwrap())
}

fn patch_path_tables(
    reader: &mut DiscImageReader,
    patched: &mut BTreeMap<u32, [u8; FORM1_DATA]>,
    dir_lba_map: &BTreeMap<u32, u32>,
) -> Result<()> {
    let pvd = *get_patched(reader, patched, PVD_LBA)?;
    let pt_sz = u32::from_le_bytes(pvd[132..136].try_into().unwrap()) as usize;
    if pt_sz == 0 {
        return Ok(());
    }
    let pt_l = u32::from_le_bytes(pvd[140..144].try_into().unwrap());
    let pt_l_opt = u32::from_le_bytes(pvd[144..148].try_into().unwrap());
    let pt_m = u32::from_be_bytes(pvd[148..152].try_into().unwrap());
    let pt_m_opt = u32::from_be_bytes(pvd[152..156].try_into().unwrap());
    let n_sec = pt_sz.div_ceil(FORM1_DATA) as u32;
    for (pt_lba, is_be) in [(pt_l, false), (pt_l_opt, false), (pt_m, true), (pt_m_opt, true)] {
        if pt_lba == 0 {
            continue;
        }
        let mut buf = Vec::with_capacity(n_sec as usize * FORM1_DATA);
        for s in 0..n_sec {
            buf.extend_from_slice(get_patched(reader, patched, pt_lba + s)?);
        }
        let mut pos = 0usize;
        let mut changed = false;
        while pos < pt_sz && pos + 8 <= buf.len() && buf[pos] != 0 {
            let nlen = buf[pos] as usize;
            let old_l = if is_be {
                u32::from_be_bytes(buf[pos + 2..pos + 6].try_into().unwrap())
            } else {
                u32::from_le_bytes(buf[pos + 2..pos + 6].try_into().unwrap())
            };
            if let Some(&nl) = dir_lba_map.get(&old_l) {
                buf[pos + 2..pos + 6].copy_from_slice(&(if is_be { nl.to_be_bytes() } else { nl.to_le_bytes() }));
                changed = true;
            }
            pos += 8 + nlen + (nlen & 1);
        }
        if changed {
            for s in 0..n_sec {
                let dst = get_patched(reader, patched, pt_lba + s)?;
                dst.copy_from_slice(&buf[s as usize * FORM1_DATA..(s as usize + 1) * FORM1_DATA]);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_copied_or_patched<W: Write>(
    src_f: &mut File,
    w: &mut W,
    is_m2: bool,
    src_lba: u32,
    dst_lba: u32,
    patched: Option<&[u8; FORM1_DATA]>,
    raw_buf: &mut [u8; SECTOR_2352],
    sec2048: &mut [u8; FORM1_DATA],
) -> Result<()> {
    if is_m2 {
        read_raw_sector(src_f, src_lba, SECTOR_2352, raw_buf)?;
        if let Some(p) = patched {
            let sub: [u8; 4] = raw_buf[16..20].try_into().unwrap();
            let built = build_mode2_form1_sector(dst_lba, sub, p);
            w.write_all(&built)?;
        } else {
            if src_lba != dst_lba {
                stamp_mode2_msf(raw_buf, dst_lba);
            }
            w.write_all(raw_buf)?;
        }
    } else if let Some(p) = patched {
        w.write_all(p)?;
    } else {
        read_raw_sector(src_f, src_lba, FORM1_DATA, sec2048)?;
        w.write_all(sec2048)?;
    }
    Ok(())
}

#[derive(Clone, Debug, Default)]
pub struct VerifyOptions {
    pub reference_image: Option<PathBuf>,
    pub fixed_lba_files: Vec<String>,
    pub raw_unchanged_files: Vec<String>,
    pub expected_sectors: Option<u32>,
    pub max_ecc_sectors: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifyReport {
    pub passed: bool,
    pub geometry: String,
    pub total_sectors: u32,
    pub sectors_checked_ecc: u32,
    pub form1_sectors: u32,
    pub form2_sectors: u32,
    pub file_count: usize,
    pub raw_sectors_verified_unchanged: u64,
    pub errors: Vec<String>,
}

/// Verify a built disc image: Mode 2 sync/MSF/EDC/ECC, ISO9660 directory tree, fixed LBAs,
/// sector count, and optional bit-for-bit raw Form 2 payload parity against a reference image.
pub fn verify_disc(image_path: &Path, opts: &VerifyOptions) -> Result<VerifyReport> {
    let layout = parse_iso9660_layout(image_path)?;
    let is_m2 = layout.geom == SectorGeometry::MODE2_2352;
    let mut errors = Vec::new();
    let mut form1 = 0u32;
    let mut form2 = 0u32;
    let mut checked = 0u32;

    if let Some(exp) = opts.expected_sectors
        && layout.total_sectors != exp
    {
        errors.push(format!(
            "sector count {} != expected {exp}",
            layout.total_sectors
        ));
    }

    if is_m2 {
        let limit = opts
            .max_ecc_sectors
            .map(|m| m.min(layout.total_sectors))
            .unwrap_or(layout.total_sectors);
        let mut f = File::open(&layout.bin_path)?;
        let mut buf = [0u8; SECTOR_2352];
        for lba in 0..limit {
            f.read_exact(&mut buf)?;
            match verify_mode2_sector(&buf, lba) {
                Ok(true) => form2 += 1,
                Ok(false) => form1 += 1,
                Err(e) => {
                    if errors.len() < 50 {
                        errors.push(e.to_string());
                    }
                }
            }
            checked += 1;
        }
    }

    // Check file extents stay inside image bounds.
    for node in &layout.files {
        if node.lba > 0 && node.lba.saturating_add(node.sectors) > layout.total_sectors {
            errors.push(format!(
                "file '{}' LBA {}..{} extends past total_sectors {}",
                node.path,
                node.lba,
                node.lba + node.sectors,
                layout.total_sectors
            ));
        }
    }

    let mut raw_verified = 0u64;
    if let Some(ref ref_p) = opts.reference_image {
        let ref_layout = parse_iso9660_layout(ref_p)?;
        let ref_by_key: BTreeMap<String, &IsoNode> = ref_layout
            .files
            .iter()
            .map(|f| (norm_iso_key(&f.path), f))
            .collect();
        for key in &opts.fixed_lba_files {
            let cur = layout.files.iter().find(|f| matches_key(&f.path, key));
            let orig = ref_layout.files.iter().find(|f| matches_key(&f.path, key));
            match (cur, orig) {
                (Some(c), Some(o)) if c.lba != o.lba => errors.push(format!(
                    "fixed LBA file '{}' moved: {} -> {}",
                    c.path, o.lba, c.lba
                )),
                (None, Some(o)) => errors.push(format!("fixed LBA file '{}' missing", o.path)),
                _ => {}
            }
        }
        if !opts.raw_unchanged_files.is_empty() {
            let mut cur_f = File::open(&layout.bin_path)?;
            let mut ref_f = File::open(&ref_layout.bin_path)?;
            let mut cb = vec![0u8; layout.geom.sector_size];
            let mut rb = vec![0u8; ref_layout.geom.sector_size];
            let mut matched_any = BTreeSet::new();
            for node in &layout.files {
                let want = opts
                    .raw_unchanged_files
                    .iter()
                    .find(|k| matches_key(&node.path, k));
                let Some(wk) = want else { continue };
                matched_any.insert(wk.clone());
                let Some(rn) = ref_by_key.get(&norm_iso_key(&node.path)) else {
                    errors.push(format!("reference missing raw file '{}'", node.path));
                    continue;
                };
                if node.sectors != rn.sectors {
                    errors.push(format!(
                        "raw file '{}' sector count {} != ref {}",
                        node.path, node.sectors, rn.sectors
                    ));
                    continue;
                }
                let cmp_off = if is_m2 { 0x10 } else { 0 };
                for s in 0..node.sectors {
                    read_raw_sector(&mut cur_f, node.lba + s, layout.geom.sector_size, &mut cb)?;
                    read_raw_sector(&mut ref_f, rn.lba + s, ref_layout.geom.sector_size, &mut rb)?;
                    if cb[cmp_off..] != rb[cmp_off..] {
                        if errors.len() < 50 {
                            errors.push(format!(
                                "raw file '{}' sector +{} payload differs from reference",
                                node.path, s
                            ));
                        }
                        break;
                    }
                    raw_verified += 1;
                }
            }
            for wk in &opts.raw_unchanged_files {
                if !matched_any.contains(wk) {
                    errors.push(format!("raw_unchanged_files pattern '{wk}' matched no file"));
                }
            }
        }
    }

    Ok(VerifyReport {
        passed: errors.is_empty(),
        geometry: if is_m2 { "MODE2/2352" } else { "ISO_2048" }.into(),
        total_sectors: layout.total_sectors,
        sectors_checked_ecc: checked,
        form1_sectors: form1,
        form2_sectors: form2,
        file_count: layout.files.len(),
        raw_sectors_verified_unchanged: raw_verified,
        errors,
    })
}
