use crate::formats::{DecodedTexture, decode_any_texture, decode_tim_with_cluts, extract_tim_cluts};
use crate::media::{
    ContainerProfile, DiscImageReader, carve_textures_from_bytes, decompress_by_name,
};
use anyhow::{Context, Result};
use gt_core::{
    LayoutReviewStatus, OcrStage, RecreationTier, TextureFormat, TextureLayout, TextureRecord,
    TextureTypeId, TileAssemblySpec, TileReusePolicy, TileSlice, UpscaleEngine,
};
use image::{Rgba, RgbaImage, imageops};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use walkdir::WalkDir;

/// Standard `manifest_texturas.json` written for `/ocr`, Colab HD, and Recomp pipelines.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TextureManifestFile {
    pub version: u32,
    pub game_slug: String,
    pub source: String,
    pub total_textures: usize,
    pub total_layouts: usize,
    pub tile_groups: usize,
    pub outpaint_169_candidates: usize,
    pub textures: Vec<TextureRecord>,
    pub layouts: Vec<TextureLayout>,
}

/// Companion `manifest_outpaint_169.json` for 4:3 backgrounds/CGs queued for 16:9 Colab/NB3 outpainting.
/// Pre-rendered scenario constraint: outpainted side wings must strictly preserve the original walkable space
/// (exits, entrances, paths, and dead-ends must keep original size/distance; extend only non-walkable boundary scenery).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Outpaint169Manifest {
    pub game_slug: String,
    pub candidates: Vec<OutpaintCandidate>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OutpaintCandidate {
    pub texture_id: String,
    pub extracted_png: String,
    pub width: u32,
    pub height: u32,
    pub target_w_4x: u32,
    pub target_h_4x: u32,
}

/// Optional declarative tile-map (`tiles.toml`) for games whose screens are split into custom pieces.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TilesConfig {
    #[serde(default)]
    pub groups: Vec<TileGroupRule>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TileGroupRule {
    pub group_id: String,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    pub slices: Vec<TileRuleSlice>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TileRuleSlice {
    #[serde(alias = "file", alias = "texture", alias = "id")]
    pub pattern: String,
    pub x: u32,
    pub y: u32,
    #[serde(default, alias = "sx")]
    pub src_x: u32,
    #[serde(default, alias = "sy")]
    pub src_y: u32,
    #[serde(default, alias = "sw")]
    pub src_w: u32,
    #[serde(default, alias = "sh")]
    pub src_h: u32,
    #[serde(default, alias = "fx")]
    pub flip_x: bool,
    #[serde(default, alias = "fy")]
    pub flip_y: bool,
    #[serde(default, alias = "rot", alias = "rotation")]
    pub rotate_deg: u16,
    #[serde(default)]
    pub layer: u16,
    #[serde(default, alias = "anim")]
    pub anim_frame: Option<u16>,
    #[serde(default)]
    pub preserve_alpha: bool,
    #[serde(default, alias = "z")]
    pub z_order: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReusedTileConflict {
    pub texture_id: String,
    pub src_x: u32,
    pub src_y: u32,
    pub src_w: u32,
    pub src_h: u32,
    pub instances: usize,
    pub max_instance_mad: f32,
    pub policy_applied: String,
}

pub struct ResliceReport {
    pub outputs: Vec<(String, RgbaImage)>,
    pub reused_conflicts: Vec<ReusedTileConflict>,
    pub roundtrip_max_diff: u8,
    pub roundtrip_mismatched_px: usize,
    pub unique_slices_checked: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GridProbeResult {
    pub group_id: String,
    pub tile_count: usize,
    pub tile_w: u32,
    pub tile_h: u32,
    pub cols: u32,
    pub rows: u32,
    pub column_major: bool,
    pub seam_mad: f32,
    pub interior_mad: f32,
    pub seam_ratio: f32,
    pub rule: TileGroupRule,
}

/// Load a declarative tile map from `.toml`, `.json` (`{groups}` or bare array), or compact `.tsv`
/// (`group\tfile\tx\ty[\tsrc_x\tsrc_y\tsrc_w\tsrc_h\tflip_x\tflip_y\trot\tlayer\tanim\tpreserve_alpha\tz]`).
pub fn load_tiles_config(path: &Path) -> Result<TilesConfig> {
    let raw = fs::read_to_string(path).with_context(|| format!("reading tiles config {}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "json" {
        let trimmed = raw.trim_start();
        if trimmed.starts_with('[') {
            let groups: Vec<TileGroupRule> = serde_json::from_str(trimmed)
                .with_context(|| format!("parsing JSON tile group array {}", path.display()))?;
            return Ok(TilesConfig { groups });
        }
        return serde_json::from_str(&raw)
            .with_context(|| format!("parsing JSON tiles config {}", path.display()));
    }
    if ext == "tsv" {
        let mut by_group: BTreeMap<String, Vec<TileRuleSlice>> = BTreeMap::new();
        let parse_bool = |s: &str| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "y");
        for (line_idx, line) in raw.lines().enumerate() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 4 {
                continue;
            }
            if line_idx == 0 && cols[2].trim().eq_ignore_ascii_case("x") {
                continue;
            }
            let group = cols[0].trim().to_string();
            let pattern = cols[1].trim().to_string();
            let x: u32 = cols[2].trim().parse().unwrap_or(0);
            let y: u32 = cols[3].trim().parse().unwrap_or(0);
            let get_u32 = |i: usize| cols.get(i).and_then(|s| s.trim().parse().ok()).unwrap_or(0);
            let rot = cols.get(10).and_then(|s| s.trim().parse::<u16>().ok()).unwrap_or(0);
            let layer = cols.get(11).and_then(|s| s.trim().parse::<u16>().ok()).unwrap_or(0);
            let anim_frame = cols
                .get(12)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && *s != "-")
                .and_then(|s| s.parse::<u16>().ok());
            by_group.entry(group).or_default().push(TileRuleSlice {
                pattern,
                x,
                y,
                src_x: get_u32(4),
                src_y: get_u32(5),
                src_w: get_u32(6),
                src_h: get_u32(7),
                flip_x: cols.get(8).map(|s| parse_bool(s)).unwrap_or(false),
                flip_y: cols.get(9).map(|s| parse_bool(s)).unwrap_or(false),
                rotate_deg: normalize_rot(rot),
                layer,
                anim_frame,
                preserve_alpha: cols.get(13).map(|s| parse_bool(s)).unwrap_or(false),
                z_order: cols.get(14).and_then(|s| s.trim().parse().ok()).unwrap_or(0),
            });
        }
        let groups = by_group
            .into_iter()
            .map(|(group_id, slices)| TileGroupRule {
                group_id,
                width: None,
                height: None,
                slices,
            })
            .collect();
        return Ok(TilesConfig { groups });
    }
    toml::from_str(&raw).with_context(|| format!("parsing TOML tiles config {}", path.display()))
}

#[inline]
fn normalize_rot(deg: u16) -> u16 {
    match deg % 360 {
        90 => 90,
        180 => 180,
        270 => 270,
        _ => 0,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExtractOptions {
    pub game_slug: String,
    pub carve_unknown_binaries: bool,
    pub container_profile: Option<PathBuf>,
    pub tiles_config: Option<PathBuf>,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            game_slug: "game".into(),
            carve_unknown_binaries: true,
            container_profile: None,
            tiles_config: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExtractReport {
    pub textures: Vec<TextureRecord>,
    pub layouts: Vec<TextureLayout>,
    pub tile_assemblies: Vec<TileAssemblySpec>,
    pub manifest_path: String,
    pub outpaint_manifest_path: String,
    pub outpaint_169_count: usize,
}

/// Palette-invariant structural/silhouette fingerprint (0 tokens) so CLUT color variants cluster together.
pub fn compute_silhouette_hash(img: &RgbaImage) -> String {
    let w = img.width();
    let h = img.height();
    let small = imageops::resize(img, 32, 32, imageops::FilterType::Triangle);

    let mut lums = [0u8; 32 * 32];
    let mut alpha_bits = [0u8; 32 * 32];
    let mut sum_lum: u64 = 0;
    let mut opaque_cnt: u64 = 0;

    for (i, p) in small.pixels().enumerate() {
        let a = if p[3] >= 24 { 1u8 } else { 0u8 };
        alpha_bits[i] = a;
        // Perceptual luminance
        let lum = ((77u32 * p[0] as u32 + 150u32 * p[1] as u32 + 29u32 * p[2] as u32) >> 8) as u8;
        lums[i] = lum;
        if a == 1 {
            sum_lum += lum as u64;
            opaque_cnt += 1;
        }
    }

    let mean = if opaque_cnt > 0 {
        (sum_lum / opaque_cnt) as u8
    } else {
        128
    };

    // Pack dimensions + alpha mask + relative horizontal/vertical gradient signs (invariant to palette tint!).
    let mut sig = Vec::with_capacity(8 + 32 * 32 * 2);
    sig.extend_from_slice(&w.to_le_bytes());
    sig.extend_from_slice(&h.to_le_bytes());
    for y in 0..32usize {
        for x in 0..32usize {
            let idx = y * 32 + x;
            let a = alpha_bits[idx];
            let dx = if x + 1 < 32 {
                let d = lums[idx + 1] as i16 - lums[idx] as i16;
                if d.abs() < 14 { 0u8 } else if d > 0 { 1 } else { 2 }
            } else {
                0
            };
            let dy = if y + 1 < 32 {
                let d = lums[idx + 32] as i16 - lums[idx] as i16;
                if d.abs() < 14 { 0u8 } else if d > 0 { 1 } else { 2 }
            } else {
                0
            };
            // Relative brightness above/below mean for opaque pixels (captures text stroke shape).
            let rel = if a == 0 {
                0u8
            } else if lums[idx] >= mean {
                1u8
            } else {
                2u8
            };
            sig.push((a << 6) | (rel << 4) | (dx << 2) | dy);
        }
    }

    blake3::hash(&sig).to_hex().to_string()
}

/// Detect whether a texture is a 4:3 fullscreen background/CG candidate for 16:9 Colab outpainting.
pub fn is_4_3_outpaint_candidate(w: u32, h: u32, has_alpha: bool) -> bool {
    if has_alpha || w < 256 || h < 192 {
        return false;
    }
    let ratio = w as f32 / h as f32;
    (1.22..=1.48).contains(&ratio)
}

fn container_group_from_rel(rel: &str) -> String {
    match rel.rsplit_once('/') {
        Some((p, _)) if !p.is_empty() => p.to_string(),
        _ => "root".to_string(),
    }
}

fn assembly_base_key(group_id: &str) -> &str {
    for marker in ["_clut", "_c"] {
        if let Some((prefix, rest)) = group_id.rsplit_once(marker)
            && !rest.is_empty()
            && rest.chars().all(|c| c.is_ascii_digit())
        {
            return prefix;
        }
    }
    group_id
}

/// Original console files kept by the extraction so the export can patch them instead of rebuilding them.
const NATIVE_DIR: &str = "extracted_native";

pub(crate) fn native_ext(format: TextureFormat) -> Option<&'static str> {
    match format {
        TextureFormat::Tim => Some("tim"),
        TextureFormat::Tm2 => Some("tm2"),
        _ => None,
    }
}

/// Original `.tim`/`.tm2` saved next to the extracted PNG of `trec`.
pub(crate) fn native_path(trec: &TextureRecord) -> Option<PathBuf> {
    let root = Path::new(&trec.extracted_png).parent()?.parent()?;
    Some(root.join(NATIVE_DIR).join(format!("{}.{}", trec.id, native_ext(trec.format)?)))
}

/// Native pure-Rust texture extractor replacing ETE: supports ISO9660/UDF, BIN+CUE, `game.toml`, carver, and dump folders.
pub fn extract_textures(
    source: &Path,
    out_dir: &Path,
    opts: &ExtractOptions,
) -> Result<ExtractReport> {
    let raw_png_dir = out_dir.join("extracted_png");
    let native_dir = out_dir.join(NATIVE_DIR);
    let assembled_dir = out_dir.join("assembled_orig");
    fs::create_dir_all(&raw_png_dir)?;
    fs::create_dir_all(&native_dir)?;
    fs::create_dir_all(&assembled_dir)?;

    let mut raw_items: Vec<(
        String,
        Option<String>,
        Option<String>,
        Option<u64>,
        Option<u64>,
        DecodedTexture,
    )> = Vec::new();

    // 1. Optional declarative container profile (`game.toml`)
    if let Some(prof_path) = &opts.container_profile
        && prof_path.exists()
    {
        let raw = fs::read_to_string(prof_path)?;
        let prof: ContainerProfile = toml::from_str(&raw)?;
        for entry in prof.entries {
            let cont_path = if source.is_dir() {
                source.join(&entry.container_file)
            } else {
                PathBuf::from(&entry.container_file)
            };
            if let Ok(bytes) = fs::read(&cont_path) {
                let start = entry.offset as usize;
                let end = (start + entry.size as usize).min(bytes.len());
                if start < end
                    && let Ok(decomp) = decompress_by_name(&entry.compression, &bytes[start..end])
                    && let Ok(decoded) = decode_any_texture(&decomp, &entry.format_hint)
                {
                    for d in decoded {
                        let cgroup = Path::new(&entry.container_file)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .or_else(|| Some("game_toml".into()));
                        raw_items.push((
                            entry.name.clone(),
                            cgroup,
                            Some(cont_path.to_string_lossy().into_owned()),
                            Some(entry.offset),
                            Some(entry.size),
                            d,
                        ));
                    }
                }
            }
        }
    }

    // 2. Disc image (`.iso` / `.cue` / `.bin`) vs. folder vs. single texture file
    if source.is_file() {
        let ext = source
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "iso" | "cue" | "bin") {
            let mut reader = DiscImageReader::open(source)?;
            if let Ok(files) = reader.list_files() {
                let mut iso_blobs = Vec::new();
                let mut iso_sibling_cluts: BTreeMap<(String, u8), Vec<Vec<[u8; 4]>>> =
                    BTreeMap::new();
                for f in files {
                    if f.size == 0 || f.size > 64 * 1024 * 1024 {
                        continue;
                    }
                    let Ok(bytes) = reader.read_extent(f.lba, f.size) else {
                        continue;
                    };
                    let fext = Path::new(&f.path)
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let cgroup = container_group_from_rel(&f.path);
                    if fext == "tim"
                        && let Some((bpp, cluts)) = extract_tim_cluts(&bytes)
                        && !cluts.is_empty()
                    {
                        iso_sibling_cluts.entry((cgroup.clone(), bpp)).or_insert(cluts);
                    }
                    iso_blobs.push((f, fext, cgroup, bytes));
                }

                for (f, fext, cgroup, bytes) in iso_blobs {
                    if fext == "tim" {
                        let bpp_hint = bytes
                            .get(4)
                            .map(|fl| match fl & 0x03 {
                                0 => 4u8,
                                1 => 8u8,
                                2 => 16u8,
                                _ => 24u8,
                            })
                            .unwrap_or(0);
                        let fb = iso_sibling_cluts
                            .get(&(cgroup.clone(), bpp_hint))
                            .map(Vec::as_slice);
                        if let Ok(list) = decode_tim_with_cluts(&bytes, fb) {
                            for d in list {
                                raw_items.push((
                                    f.path.clone(),
                                    Some(cgroup.clone()),
                                    Some(source.to_string_lossy().into_owned()),
                                    Some((f.lba as u64) * (reader.geometry.sector_size as u64)),
                                    Some(f.size as u64),
                                    d,
                                ));
                            }
                        }
                    } else if is_direct_texture_ext(&fext)
                        && let Ok(list) = decode_any_texture(&bytes, &fext)
                    {
                        for d in list {
                            raw_items.push((
                                f.path.clone(),
                                Some(cgroup.clone()),
                                Some(source.to_string_lossy().into_owned()),
                                Some((f.lba as u64) * (reader.geometry.sector_size as u64)),
                                Some(f.size as u64),
                                d,
                            ));
                        }
                    } else if opts.carve_unknown_binaries {
                        for carved in carve_textures_from_bytes(&bytes) {
                            raw_items.push((
                                format!("{}@0x{:x}", f.path, carved.offset),
                                Some(f.path.clone()),
                                Some(source.to_string_lossy().into_owned()),
                                Some(carved.offset),
                                Some(carved.byte_len as u64),
                                carved.decoded,
                            ));
                        }
                    }
                }
            } else if opts.carve_unknown_binaries {
                // Raw disc/binary without ISO9660 PVD: carve raw bytes directly.
                let bytes = fs::read(source)?;
                for carved in carve_textures_from_bytes(&bytes) {
                    raw_items.push((
                        format!("carved@0x{:x}", carved.offset),
                        Some("carved".into()),
                        Some(source.to_string_lossy().into_owned()),
                        Some(carved.offset),
                        Some(carved.byte_len as u64),
                        carved.decoded,
                    ));
                }
            }
        } else {
            let bytes = fs::read(source)?;
            let name = source
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "texture".into());
            if let Ok(list) = decode_any_texture(&bytes, &ext) {
                for d in list {
                    raw_items.push((name.clone(), None, None, None, Some(bytes.len() as u64), d));
                }
            } else if opts.carve_unknown_binaries {
                for carved in carve_textures_from_bytes(&bytes) {
                    raw_items.push((
                        format!("{name}@0x{:x}", carved.offset),
                        Some(name.clone()),
                        Some(source.to_string_lossy().into_owned()),
                        Some(carved.offset),
                        Some(carved.byte_len as u64),
                        carved.decoded,
                    ));
                }
            }
        }
    } else if source.is_dir() {
        let all_files: Vec<PathBuf> = WalkDir::new(source)
            .into_iter()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_file())
            .map(|e| e.into_path())
            .collect();

        // Pre-collect CLUT palettes from sibling `.tim` files in the same container directory
        // so CLUT-less VRAM continuation strips inherit exact colors instead of grayscale!
        let mut sibling_cluts: BTreeMap<(String, u8), Vec<Vec<[u8; 4]>>> = BTreeMap::new();
        for path in &all_files {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext != "tim" {
                continue;
            }
            if let Ok(bytes) = fs::read(path)
                && let Some((bpp, cluts)) = extract_tim_cluts(&bytes)
                && !cluts.is_empty()
            {
                let rel_path = path
                    .strip_prefix(source)
                    .unwrap_or(path)
                    .to_string_lossy()
                    .replace('\\', "/");
                let cgroup = container_group_from_rel(&rel_path);
                sibling_cluts
                    .entry((cgroup, bpp))
                    .or_insert(cluts);
            }
        }

        let carved_flag = opts.carve_unknown_binaries;
        let extracted_batches: Vec<
            Vec<(
                String,
                Option<String>,
                Option<String>,
                Option<u64>,
                Option<u64>,
                DecodedTexture,
            )>,
        > = all_files
            .par_iter()
            .map(|path| {
                let mut local = Vec::new();
                let rel = path
                    .strip_prefix(source)
                    .unwrap_or(path)
                    .to_string_lossy()
                    .replace('\\', "/");
                let cgroup = Some(container_group_from_rel(&rel));
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let Ok(bytes) = fs::read(path) else {
                    return local;
                };
                if ext == "tim" {
                    let bpp_hint = bytes
                        .get(4)
                        .map(|f| match f & 0x03 {
                            0 => 4u8,
                            1 => 8u8,
                            2 => 16u8,
                            _ => 24u8,
                        })
                        .unwrap_or(0);
                    let fb = cgroup
                        .as_ref()
                        .and_then(|cg| sibling_cluts.get(&(cg.clone(), bpp_hint)))
                        .map(Vec::as_slice);
                    if let Ok(list) = decode_tim_with_cluts(&bytes, fb) {
                        for d in list {
                            local.push((
                                rel.clone(),
                                cgroup.clone(),
                                None,
                                None,
                                Some(bytes.len() as u64),
                                d,
                            ));
                        }
                    }
                } else if is_direct_texture_ext(&ext) {
                    if let Ok(list) = decode_any_texture(&bytes, &ext) {
                        for d in list {
                            local.push((
                                rel.clone(),
                                cgroup.clone(),
                                None,
                                None,
                                Some(bytes.len() as u64),
                                d,
                            ));
                        }
                    }
                } else if carved_flag
                    && matches!(ext.as_str(), "bin" | "dat" | "pak" | "arc" | "img" | "raw")
                {
                    for carved in carve_textures_from_bytes(&bytes) {
                        local.push((
                            format!("{rel}@0x{:x}", carved.offset),
                            Some(rel.clone()),
                            Some(rel.clone()),
                            Some(carved.offset),
                            Some(carved.byte_len as u64),
                            carved.decoded,
                        ));
                    }
                }
                local
            })
            .collect();

        for batch in extracted_batches {
            raw_items.extend(batch);
        }
    }

    // Sort deterministically before assigning IDs and writing canonical RGBA PNGs.
    raw_items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.5.clut_index.cmp(&b.5.clut_index)));

    let mut textures: Vec<TextureRecord> = Vec::with_capacity(raw_items.len());
    for (idx, (src_name, cgroup, cont_path, cont_off, cont_len, dec)) in
        raw_items.into_iter().enumerate()
    {
        let stem = sanitize_id(&src_name);
        let id = if dec.clut_index > 0 {
            format!("{:04}_{}_clut{}", idx + 1, stem, dec.clut_index)
        } else {
            format!("{:04}_{}", idx + 1, stem)
        };
        let png_path = raw_png_dir.join(format!("{id}.png"));
        dec.image
            .save(&png_path)
            .with_context(|| format!("saving extracted RGBA PNG {}", png_path.display()))?;
        if let (Some(bytes), Some(ext)) = (&dec.native, native_ext(dec.format)) {
            fs::write(native_dir.join(format!("{id}.{ext}")), bytes)?;
        }

        let raw_hash = blake3::hash(dec.image.as_raw()).to_hex().to_string();
        let sil_hash = compute_silhouette_hash(&dec.image);
        let layout_key = format!("lyt_{}", &sil_hash[..12]);
        let w = dec.image.width();
        let h = dec.image.height();

        textures.push(TextureRecord {
            id,
            source_path: src_name,
            extracted_png: png_path.to_string_lossy().into_owned(),
            format: dec.format,
            width: w,
            height: h,
            bpp: dec.bpp,
            has_alpha: dec.has_alpha,
            ps2_alpha: dec.ps2_alpha,
            clut_index: dec.clut_index,
            vram_x: dec.vram_x,
            vram_y: dec.vram_y,
            container_group: cgroup,
            container_path: cont_path,
            container_offset: cont_off,
            container_len: cont_len,
            blake3: raw_hash,
            silhouette_hash: sil_hash,
            layout_key,
            tile_group_id: None,
            is_169_candidate: is_4_3_outpaint_candidate(w, h, dec.has_alpha),
            ocr_has_text: None,
            ocr_stage: OcrStage::None,
            ocr_confidence: 0.0,
            ocr_boxes: Vec::new(),
            ocr_full_text: String::new(),
            scene_id: None,
        });
    }

    // 3. Detect & assemble split-screen/tiled textures (`tiles.toml`/`.json`/`.tsv`, regex, or 2D VRAM)
    let tile_cfg = opts
        .tiles_config
        .as_ref()
        .filter(|p| p.exists())
        .map(|p| load_tiles_config(p))
        .transpose()?;
    let tile_assemblies = detect_and_assemble_tiles(&mut textures, tile_cfg.as_ref(), &assembled_dir)?;

    // 4. Cluster CLUT/color variants into unique representative layouts (`TextureLayout`)
    let layouts = cluster_textures_to_layouts(&textures, &tile_assemblies);

    // 5. Write `manifest_texturas.json` + `manifest_outpaint_169.json`
    let outpaint_candidates: Vec<OutpaintCandidate> = textures
        .iter()
        .filter(|t| t.is_169_candidate)
        .map(|t| {
            let h4 = t.height * 4;
            let w4 = ((h4 as f32) * (16.0 / 9.0)).round() as u32;
            OutpaintCandidate {
                texture_id: t.id.clone(),
                extracted_png: t.extracted_png.clone(),
                width: t.width,
                height: t.height,
                target_w_4x: w4,
                target_h_4x: h4,
            }
        })
        .collect();

    let manifest_file = TextureManifestFile {
        version: 1,
        game_slug: opts.game_slug.clone(),
        source: source.to_string_lossy().into_owned(),
        total_textures: textures.len(),
        total_layouts: layouts.len(),
        tile_groups: tile_assemblies.len(),
        outpaint_169_candidates: outpaint_candidates.len(),
        textures: textures.clone(),
        layouts: layouts.clone(),
    };
    let manifest_path = out_dir.join("manifest_texturas.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest_file)?)?;

    let outpaint_manifest = Outpaint169Manifest {
        game_slug: opts.game_slug.clone(),
        candidates: outpaint_candidates.clone(),
    };
    let outpaint_path = out_dir.join("manifest_outpaint_169.json");
    fs::write(&outpaint_path, serde_json::to_string_pretty(&outpaint_manifest)?)?;

    Ok(ExtractReport {
        textures,
        layouts,
        tile_assemblies,
        manifest_path: manifest_path.to_string_lossy().into_owned(),
        outpaint_manifest_path: outpaint_path.to_string_lossy().into_owned(),
        outpaint_169_count: outpaint_candidates.len(),
    })
}

fn is_direct_texture_ext(ext: &str) -> bool {
    matches!(
        ext,
        "tim" | "tm2" | "tim2" | "png" | "tga" | "dds" | "bmp" | "webp" | "jpg" | "jpeg"
    )
}

fn sanitize_id(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "tex".into()
    } else if trimmed.len() > 48 {
        trimmed[trimmed.len() - 48..].to_string()
    } else {
        trimmed.to_string()
    }
}

/// Cluster textures by palette-invariant silhouette hash (or tile assembly base group) into representative layouts.
pub fn cluster_textures_to_layouts(
    textures: &[TextureRecord],
    tile_assemblies: &[TileAssemblySpec],
) -> Vec<TextureLayout> {
    let tile_map: BTreeMap<String, &TileAssemblySpec> = tile_assemblies
        .iter()
        .map(|a| (a.group_id.clone(), a))
        .collect();
    let tex_by_id: BTreeMap<&str, &TextureRecord> =
        textures.iter().map(|t| (t.id.as_str(), t)).collect();

    // Cluster multi-CLUT variants ONLY within the same `assembly_base_key` + assembled silhouette hash
    // so two unrelated opaque scenes never collapse onto each other!
    let mut tile_sil_cache: BTreeMap<String, String> = BTreeMap::new();
    for a in tile_assemblies {
        let base_g = sanitize_id(assembly_base_key(&a.group_id));
        let key = if let Ok(im) = image::open(&a.assembled_orig_path) {
            let sh = compute_silhouette_hash(&im.to_rgba8());
            format!("tile_{base_g}_{}", &sh[..10])
        } else {
            format!("tile_{}", a.group_id)
        };
        tile_sil_cache.insert(a.group_id.clone(), key);
    }

    let mut groups: BTreeMap<String, Vec<&TextureRecord>> = BTreeMap::new();
    for t in textures {
        let key = if let Some(gid) = &t.tile_group_id {
            tile_sil_cache
                .get(gid)
                .cloned()
                .unwrap_or_else(|| format!("tile_{gid}"))
        } else {
            t.layout_key.clone()
        };
        groups.entry(key).or_default().push(t);
    }

    // Ensure secondary `tiles.toml` groups targeting the same sheet also emit their own layouts!
    let mut emitted_tile_gids = std::collections::BTreeSet::new();
    for members in groups.values() {
        for m in members {
            if let Some(ref gid) = m.tile_group_id {
                emitted_tile_gids.insert(gid.clone());
            }
        }
    }
    let mut extra_tile_groups: BTreeMap<String, Vec<&TileAssemblySpec>> = BTreeMap::new();
    for a in tile_assemblies {
        if !emitted_tile_gids.contains(&a.group_id) {
            let k = tile_sil_cache
                .get(&a.group_id)
                .cloned()
                .unwrap_or_else(|| format!("tile_{}", a.group_id));
            extra_tile_groups.entry(k).or_default().push(a);
        }
    }

    let mut layouts = Vec::with_capacity(groups.len() + extra_tile_groups.len());
    for (idx, (key, members)) in groups.into_iter().enumerate() {
        let mut tile_specs_for_group: Vec<&TileAssemblySpec> = Vec::new();
        let mut seen_gids = std::collections::BTreeSet::new();
        for m in &members {
            if let Some(ref gid) = m.tile_group_id
                && seen_gids.insert(gid.as_str())
                && let Some(ts) = tile_map.get(gid)
            {
                tile_specs_for_group.push(*ts);
            }
        }

        let (rep, tile_spec, extra_specs, arquivo_rep, width, height, variantes) =
            if !tile_specs_for_group.is_empty() {
                let mut scored: Vec<(f32, &TileAssemblySpec)> = tile_specs_for_group
                    .iter()
                    .copied()
                    .map(|a| {
                        let s = image::open(&a.assembled_orig_path)
                            .map(|im| crate::upscale::score_clut_representative(&im.to_rgba8()))
                            .unwrap_or(0.0);
                        (s, a)
                    })
                    .collect();
                scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                let best_ts = scored[0].1;
                let extras: Vec<TileAssemblySpec> =
                    scored.iter().skip(1).map(|&(_, ts)| ts.clone()).collect();
                let rep = members
                    .iter()
                    .copied()
                    .find(|m| m.tile_group_id.as_deref() == Some(best_ts.group_id.as_str()))
                    .unwrap_or(members[0]);
                let vars: Vec<String> = scored
                    .iter()
                    .map(|(_, ts)| ts.assembled_orig_path.clone())
                    .collect();
                (
                    rep,
                    Some(best_ts.clone()),
                    extras,
                    best_ts.assembled_orig_path.clone(),
                    best_ts.width,
                    best_ts.height,
                    vars,
                )
            } else {
                let rep = if members.len() > 1 {
                    members
                        .iter()
                        .copied()
                        .max_by(|a, b| {
                            let sa = image::open(&a.extracted_png)
                                .map(|im| crate::upscale::score_clut_representative(&im.to_rgba8()))
                                .unwrap_or(0.0);
                            let sb = image::open(&b.extracted_png)
                                .map(|im| crate::upscale::score_clut_representative(&im.to_rgba8()))
                                .unwrap_or(0.0);
                            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .unwrap_or(members[0])
                } else {
                    members[0]
                };
                let vars = members.iter().map(|m| m.extracted_png.clone()).collect();
                (
                    rep,
                    None,
                    Vec::new(),
                    rep.extracted_png.clone(),
                    rep.width,
                    rep.height,
                    vars,
                )
            };

        let is_169 = is_4_3_outpaint_candidate(width, height, members.iter().any(|m| m.has_alpha));
        let wide_w = if is_169 {
            let w = ((height as f32) * (16.0 / 9.0)).round() as u32;
            (w + (w % 2)).max(width + 2)
        } else {
            0
        };
        let anchor_x = if is_169 {
            wide_w.saturating_sub(width) / 2
        } else {
            0
        };

        layouts.push(TextureLayout {
            id: (idx + 1) as u32,
            key,
            description: format!("Layout {}", rep.source_path),
            rep_texture_id: rep.id.clone(),
            arquivo_rep,
            variantes,
            width,
            height,
            has_alpha: members.iter().any(|m| m.has_alpha),
            ps2_alpha: members.iter().any(|m| m.ps2_alpha),
            font_used: "auto".into(),
            tile_assembly: tile_spec,
            extra_tile_assemblies: extra_specs,
            classification_locked: false,
            source_text: rep.ocr_full_text.clone(),
            translated_en: None,
            translated_pt_br: None,
            translated_path: None,
            translated_paths: BTreeMap::new(),
            recreation_tier: RecreationTier::Unset,
            review_status: LayoutReviewStatus::Pending,
            review_status_by_lang: BTreeMap::new(),
            round: 1,
            round_by_lang: BTreeMap::new(),
            previous_feedback: None,
            previous_feedback_by_lang: BTreeMap::new(),
            latest_feedback: None,
            propagated_variants: Vec::new(),
            propagated_variants_by_lang: BTreeMap::new(),
            texture_type: if is_169 {
                TextureTypeId::T1Wide169
            } else {
                TextureTypeId::T1Art
            },
            upscale_engine: UpscaleEngine::Nb3,
            is_169_outpaint: is_169,
            anchor_x,
            wide_w,
            uv_qa_by_lang: BTreeMap::new(),
            series_id: None,
            display_aspect: None,
        });
    }

    for (key, specs_list) in extra_tile_groups {
        let mut scored: Vec<(f32, &TileAssemblySpec)> = specs_list
            .into_iter()
            .map(|a| {
                let s = image::open(&a.assembled_orig_path)
                    .map(|im| crate::upscale::score_clut_representative(&im.to_rgba8()))
                    .unwrap_or(0.0);
                (s, a)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let best_ts = scored[0].1;
        let extras: Vec<TileAssemblySpec> =
            scored.iter().skip(1).map(|&(_, ts)| ts.clone()).collect();
        let vars: Vec<String> = scored
            .iter()
            .map(|(_, ts)| ts.assembled_orig_path.clone())
            .collect();
        let rep_tex = best_ts
            .slices
            .first()
            .and_then(|sl| tex_by_id.get(sl.texture_id.as_str()).copied());
        let has_alpha = rep_tex.map(|t| t.has_alpha).unwrap_or(true);
        let is_169 = is_4_3_outpaint_candidate(best_ts.width, best_ts.height, has_alpha);
        let next_id = (layouts.len() + 1) as u32;

        layouts.push(TextureLayout {
            id: next_id,
            key,
            description: format!("Layout {}", best_ts.group_id),
            rep_texture_id: rep_tex.map(|t| t.id.clone()).unwrap_or_default(),
            arquivo_rep: best_ts.assembled_orig_path.clone(),
            variantes: vars,
            width: best_ts.width,
            height: best_ts.height,
            has_alpha,
            ps2_alpha: rep_tex.map(|t| t.ps2_alpha).unwrap_or(false),
            font_used: "auto".into(),
            tile_assembly: Some(best_ts.clone()),
            extra_tile_assemblies: extras,
            classification_locked: false,
            source_text: String::new(),
            translated_en: None,
            translated_pt_br: None,
            translated_path: None,
            translated_paths: BTreeMap::new(),
            recreation_tier: RecreationTier::Unset,
            review_status: LayoutReviewStatus::Pending,
            review_status_by_lang: BTreeMap::new(),
            round: 1,
            round_by_lang: BTreeMap::new(),
            previous_feedback: None,
            previous_feedback_by_lang: BTreeMap::new(),
            latest_feedback: None,
            propagated_variants: Vec::new(),
            propagated_variants_by_lang: BTreeMap::new(),
            texture_type: if is_169 {
                TextureTypeId::T1Wide169
            } else {
                TextureTypeId::T1Art
            },
            upscale_engine: UpscaleEngine::Nb3,
            is_169_outpaint: is_169,
            anchor_x: 0,
            wide_w: 0,
            uv_qa_by_lang: BTreeMap::new(),
            series_id: None,
            display_aspect: None,
        });
    }

    layouts
}

/// Detect multi-part/split textures (`tiles.toml`, `*_r{row}_c{col}`, `*_part{n}`, or contiguous PS1 VRAM strips)
/// and assemble full composite canvases BEFORE classification & upscaling.
pub fn detect_and_assemble_tiles(
    textures: &mut [TextureRecord],
    cfg: Option<&TilesConfig>,
    assembled_dir: &Path,
) -> Result<Vec<TileAssemblySpec>> {
    let mut specs = Vec::new();
    let mut claimed_indices = std::collections::BTreeSet::new();

    // 1. Explicit `tiles.toml`/`.json`/`.tsv` groups with O(1) indexed lookup, multi-CLUT variants,
    //    sub-rects (`src_x/y/w/h`), rotation (`rotate_deg`), `flip_x/y`, `layer`, and `anim_frame`.
    if let Some(tc) = cfg {
        let mut by_id: HashMap<(u16, String), usize> = HashMap::new();
        let mut by_src: HashMap<(u16, String), usize> = HashMap::new();
        let mut by_fname: HashMap<(u16, String), usize> = HashMap::new();
        let mut cluts_by_key: HashMap<String, Vec<u16>> = HashMap::new();
        for (i, t) in textures.iter().enumerate() {
            let norm = t.source_path.replace('\\', "/");
            let fname = Path::new(&norm)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| norm.clone());
            by_id.entry((t.clut_index, t.id.clone())).or_insert(i);
            by_src.entry((t.clut_index, norm.clone())).or_insert(i);
            by_fname.entry((t.clut_index, fname.clone())).or_insert(i);
            for k in [t.id.as_str(), norm.as_str(), fname.as_str()] {
                cluts_by_key.entry(k.to_string()).or_default().push(t.clut_index);
            }
        }
        let lookup = |textures: &[TextureRecord], pat: &str, clut_idx: u16| -> Option<usize> {
            let norm = pat.replace('\\', "/");
            for c in [clut_idx, 0] {
                if let Some(&i) = by_id
                    .get(&(c, norm.clone()))
                    .or_else(|| by_src.get(&(c, norm.clone())))
                    .or_else(|| by_fname.get(&(c, norm.clone())))
                {
                    return Some(i);
                }
            }
            for c in [clut_idx, 0] {
                if let Some((i, _)) = textures.iter().enumerate().find(|(_, t)| {
                    t.clut_index == c && (t.source_path.contains(pat) || t.id.contains(pat))
                }) {
                    return Some(i);
                }
            }
            None
        };

        for g in &tc.groups {
            let mut cluts_present: std::collections::BTreeSet<u16> = std::collections::BTreeSet::new();
            for rule in &g.slices {
                let norm = rule.pattern.replace('\\', "/");
                if let Some(cs) = cluts_by_key.get(&norm) {
                    for &c in cs {
                        cluts_present.insert(c);
                    }
                } else {
                    for t in textures.iter() {
                        if t.source_path.contains(&rule.pattern) || t.id.contains(&rule.pattern) {
                            cluts_present.insert(t.clut_index);
                        }
                    }
                }
            }
            if cluts_present.is_empty() {
                cluts_present.insert(0);
            }
            // Split into `(layer, anim_frame)` sub-buckets so foreground occlusion masks and
            // alternate animation frames never flatten onto or overwrite the base background.
            let mut buckets: BTreeMap<(u16, Option<u16>), Vec<&TileRuleSlice>> = BTreeMap::new();
            for rule in &g.slices {
                let anim = rule.anim_frame.filter(|&a| a > 0);
                buckets.entry((rule.layer, anim)).or_default().push(rule);
            }
            let has_extra_buckets = buckets.len() > 1;
            for ((layer, anim), rules) in buckets {
                let is_base = layer == 0 && anim.is_none();
                let min_slices = if is_base && !has_extra_buckets { 2 } else { 1 };
                for &clut_idx in &cluts_present {
                    let mut slices = Vec::new();
                    let mut local_idxs = Vec::new();
                    for rule in &rules {
                        if let Some(tidx) = lookup(textures, &rule.pattern, clut_idx) {
                            let t = &textures[tidx];
                            let rot = normalize_rot(rule.rotate_deg);
                            let sw = if rule.src_w > 0 { rule.src_w } else { t.width };
                            let sh = if rule.src_h > 0 { rule.src_h } else { t.height };
                            let (dw, dh) = if rot == 90 || rot == 270 { (sh, sw) } else { (sw, sh) };
                            local_idxs.push(tidx);
                            slices.push(TileSlice {
                                texture_id: t.id.clone(),
                                file_path: t.extracted_png.clone(),
                                x: rule.x,
                                y: rule.y,
                                w: dw,
                                h: dh,
                                src_x: rule.src_x,
                                src_y: rule.src_y,
                                src_w: rule.src_w,
                                src_h: rule.src_h,
                                flip_x: rule.flip_x,
                                flip_y: rule.flip_y,
                                rotate_deg: rot,
                                layer: rule.layer,
                                anim_frame: rule.anim_frame,
                                preserve_alpha: rule.preserve_alpha || rule.layer > 0,
                                z_order: rule.z_order,
                            });
                        }
                    }
                    if slices.len() >= min_slices {
                        let mut gid = g.group_id.clone();
                        if layer > 0 {
                            gid.push_str(&format!("_layer{layer}"));
                        }
                        if let Some(af) = anim {
                            gid.push_str(&format!("_anim{af}"));
                        }
                        if clut_idx > 0 {
                            gid.push_str(&format!("_c{clut_idx}"));
                        }
                        for tidx in local_idxs {
                            claimed_indices.insert(tidx);
                            if textures[tidx].tile_group_id.is_none() {
                                textures[tidx].tile_group_id = Some(gid.clone());
                            }
                        }
                        let spec = build_and_save_assembly(
                            &gid,
                            slices,
                            g.width,
                            g.height,
                            assembled_dir,
                        )?;
                        specs.push(spec);
                    }
                }
            }
        }
    }

    // 2. Automatic grid / pixel-coord / split-strip pattern detection
    //    (`_r<r>_c<c>`, `_tile_<r>_<c>`, `_x<x>_y<y>`, `_part<n>`, `_L/_R`, `_top/_bot`)
    static TILE_RE: OnceLock<Regex> = OnceLock::new();
    let re = TILE_RE.get_or_init(|| {
        Regex::new(r"(?i)^(.+?)(?:_r(\d+)_c(\d+)|_tile_(\d+)_(\d+)|_x(\d+)_y(\d+)|_(?:part|p)(\d+)|_(top|bot|bottom|left|right|L|R))(?:\.[^.]+)?$").unwrap()
    });

    let mut auto_groups: BTreeMap<(String, String, &str, u16), Vec<(u32, u32, usize)>> =
        BTreeMap::new();
    for (idx, t) in textures.iter().enumerate() {
        if claimed_indices.contains(&idx) || t.tile_group_id.is_some() {
            continue;
        }
        let cgroup = t
            .container_group
            .clone()
            .unwrap_or_else(|| container_group_from_rel(&t.source_path));
        let fname = Path::new(&t.source_path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| t.source_path.clone());
        if let Some(caps) = re.captures(&fname) {
            let base = caps.get(1).map(|m| m.as_str()).unwrap_or("group").to_string();
            let (axis_kind, row, col) = if caps.get(2).is_some() || caps.get(4).is_some() {
                let r = caps
                    .get(2)
                    .or_else(|| caps.get(4))
                    .and_then(|m| m.as_str().parse().ok())
                    .unwrap_or(0);
                let c = caps
                    .get(3)
                    .or_else(|| caps.get(5))
                    .and_then(|m| m.as_str().parse().ok())
                    .unwrap_or(0);
                ("grid", r, c)
            } else if caps.get(6).is_some() && caps.get(7).is_some() {
                let px_x = caps.get(6).and_then(|m| m.as_str().parse().ok()).unwrap_or(0);
                let px_y = caps.get(7).and_then(|m| m.as_str().parse().ok()).unwrap_or(0);
                ("px", px_y, px_x)
            } else if let Some(part) = caps.get(8).and_then(|m| m.as_str().parse::<u32>().ok()) {
                ("part", part, 0)
            } else {
                let tag = caps
                    .get(9)
                    .map(|m| m.as_str().to_ascii_lowercase())
                    .unwrap_or_default();
                match tag.as_str() {
                    "top" => ("v", 0, 0),
                    "bot" | "bottom" => ("v", 1, 0),
                    "left" | "l" => ("h", 0, 0),
                    "right" | "r" => ("h", 0, 1),
                    _ => ("grid", 0, 0),
                }
            };
            auto_groups
                .entry((cgroup, base, axis_kind, t.clut_index))
                .or_default()
                .push((row, col, idx));
        }
    }

    for ((cgroup, base, axis_kind, clut_idx), mut items) in auto_groups {
        if items.len() < 2 {
            continue;
        }
        items.sort_by_key(|&(r, c, _)| (r, c));
        let (col_x, row_y) = if axis_kind == "px" {
            let min_x = items.iter().map(|&(_, c, _)| c).min().unwrap_or(0);
            let min_y = items.iter().map(|&(r, _, _)| r).min().unwrap_or(0);
            let cx: BTreeMap<u32, u32> = items.iter().map(|&(_, c, _)| (c, c - min_x)).collect();
            let ry: BTreeMap<u32, u32> = items.iter().map(|&(r, _, _)| (r, r - min_y)).collect();
            (cx, ry)
        } else {
            let mut col_widths: BTreeMap<u32, u32> = BTreeMap::new();
            let mut row_heights: BTreeMap<u32, u32> = BTreeMap::new();
            for &(r, c, idx) in &items {
                let t = &textures[idx];
                col_widths
                    .entry(c)
                    .and_modify(|w| *w = (*w).max(t.width))
                    .or_insert(t.width);
                row_heights
                    .entry(r)
                    .and_modify(|h| *h = (*h).max(t.height))
                    .or_insert(t.height);
            }
            let mut col_x = BTreeMap::new();
            let mut acc_x = 0u32;
            for (c, w) in col_widths {
                col_x.insert(c, acc_x);
                acc_x += w;
            }
            let mut row_y = BTreeMap::new();
            let mut acc_y = 0u32;
            for (r, h) in row_heights {
                row_y.insert(r, acc_y);
                acc_y += h;
            }
            (col_x, row_y)
        };

        let raw_gid = if clut_idx > 0 {
            format!("{cgroup}_{axis_kind}_{base}_c{clut_idx}")
        } else if cgroup != "root" {
            format!("{cgroup}_{axis_kind}_{base}")
        } else {
            format!("{axis_kind}_{base}")
        };
        let gid = sanitize_id(&raw_gid);
        let mut slices = Vec::new();
        for (r, c, idx) in items {
            claimed_indices.insert(idx);
            let t = &mut textures[idx];
            t.tile_group_id = Some(gid.clone());
            slices.push(TileSlice {
                texture_id: t.id.clone(),
                file_path: t.extracted_png.clone(),
                x: col_x[&c],
                y: row_y[&r],
                w: t.width,
                h: t.height,
                ..Default::default()
            });
        }
        let spec = build_and_save_assembly(&gid, slices, None, None, assembled_dir)?;
        specs.push(spec);
    }

    // 3. PS1/PS2 2D contiguous VRAM region stitching (handles 1D strips AND full 2D tile grids up to 512 tiles).
    let mut vram_buckets: BTreeMap<(String, u8, u16), Vec<usize>> = BTreeMap::new();
    for (idx, t) in textures.iter().enumerate() {
        if claimed_indices.contains(&idx) || t.tile_group_id.is_some() {
            continue;
        }
        if t.vram_x.is_some()
            && t.vram_y.is_some()
            && t.bpp > 0
            && t.width > 0
            && t.height > 0
            && let Some(ref cg) = t.container_group
        {
            vram_buckets
                .entry((cg.clone(), t.bpp, t.clut_index))
                .or_default()
                .push(idx);
        }
    }

    for ((cg, bpp, clut_idx), indices) in vram_buckets {
        if indices.len() < 2 {
            continue;
        }
        let rects: Vec<(usize, u32, u32, u32, u32)> = indices
            .iter()
            .filter_map(|&idx| {
                let t = &textures[idx];
                let num = (t.vram_x? as u32) * 16;
                if num % (bpp as u32) != 0 {
                    return None;
                }
                Some((idx, num / (bpp as u32), t.vram_y? as u32, t.width, t.height))
            })
            .collect();
        if rects.len() < 2 {
            continue;
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); rects.len()];
        let mut left_edges: HashMap<(u32, u32, u32), Vec<usize>> = HashMap::new();
        let mut top_edges: HashMap<(u32, u32, u32), Vec<usize>> = HashMap::new();
        for (i, &(_, x, y, w, h)) in rects.iter().enumerate() {
            left_edges.entry((x, y, h)).or_default().push(i);
            top_edges.entry((x, y, w)).or_default().push(i);
        }
        for (i, &(_, x, y, w, h)) in rects.iter().enumerate() {
            if let Some(ns) = left_edges.get(&(x + w, y, h)) {
                for &j in ns {
                    if i != j {
                        adj[i].push(j);
                        adj[j].push(i);
                    }
                }
            }
            if let Some(ns) = top_edges.get(&(x, y + h, w)) {
                for &j in ns {
                    if i != j {
                        adj[i].push(j);
                        adj[j].push(i);
                    }
                }
            }
        }

        let mut visited = vec![false; rects.len()];
        for start in 0..rects.len() {
            if visited[start] || adj[start].is_empty() {
                continue;
            }
            let mut comp = Vec::new();
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                comp.push(u);
                if comp.len() >= 512 {
                    break;
                }
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        q.push_back(v);
                    }
                }
            }
            if comp.len() < 2 {
                continue;
            }
            let min_x = comp.iter().map(|&i| rects[i].1).min().unwrap_or(0);
            let min_y = comp.iter().map(|&i| rects[i].2).min().unwrap_or(0);
            let max_x = comp.iter().map(|&i| rects[i].1 + rects[i].3).max().unwrap_or(0);
            let max_y = comp.iter().map(|&i| rects[i].2 + rects[i].4).max().unwrap_or(0);
            let total_w = max_x - min_x;
            let total_h = max_y - min_y;
            if total_w > 4096 || total_h > 4096 {
                continue;
            }
            // Reject duplicate/overlapping VRAM coordinates inside the same component.
            let mut overlaps = false;
            'chk: for a in 0..comp.len() {
                let (_, ax, ay, aw, ah) = rects[comp[a]];
                for b in (a + 1)..comp.len() {
                    let (_, bx, by, bw, bh) = rects[comp[b]];
                    if ax < bx + bw && bx < ax + aw && ay < by + bh && by < ay + ah {
                        overlaps = true;
                        break 'chk;
                    }
                }
            }
            if overlaps {
                continue;
            }
            comp.sort_by_key(|&i| (rects[i].2, rects[i].1));
            let first_vx = textures[rects[comp[0]].0].vram_x.unwrap_or(0);
            let gid = sanitize_id(&format!(
                "vram_{cg}_x{first_vx}_y{min_y}_{total_w}x{total_h}_c{clut_idx}"
            ));
            let mut slices = Vec::with_capacity(comp.len());
            for ci in comp {
                let (tidx, px_x, px_y, _, _) = rects[ci];
                claimed_indices.insert(tidx);
                let t = &mut textures[tidx];
                t.tile_group_id = Some(gid.clone());
                slices.push(TileSlice {
                    texture_id: t.id.clone(),
                    file_path: t.extracted_png.clone(),
                    x: px_x - min_x,
                    y: px_y - min_y,
                    w: t.width,
                    h: t.height,
                    ..Default::default()
                });
            }
            let spec = build_and_save_assembly(
                &gid,
                slices,
                Some(total_w),
                Some(total_h),
                assembled_dir,
            )?;
            specs.push(spec);
        }
    }

    Ok(specs)
}

fn blend_pixel_inline(dst: Rgba<u8>, src: Rgba<u8>) -> Rgba<u8> {
    let sa = src[3] as u32;
    if sa >= 250 || dst[3] == 0 {
        return src;
    }
    let da = dst[3] as u32;
    let inv = 255 - sa;
    let out_a = sa + (da * inv + 127) / 255;
    if out_a == 0 {
        return Rgba([0, 0, 0, 0]);
    }
    let mix = |sc: u8, dc: u8| -> u8 {
        let num = sc as u32 * sa + dc as u32 * da * inv / 255;
        (num / out_a).min(255) as u8
    };
    Rgba([mix(src[0], dst[0]), mix(src[1], dst[1]), mix(src[2], dst[2]), out_a.min(255) as u8])
}

fn build_and_save_assembly(
    group_id: &str,
    slices: Vec<TileSlice>,
    width_override: Option<u32>,
    height_override: Option<u32>,
    assembled_dir: &Path,
) -> Result<TileAssemblySpec> {
    let total_w = width_override
        .unwrap_or_else(|| slices.iter().map(|s| s.x + s.w).max().unwrap_or(1))
        .max(1);
    let total_h = height_override
        .unwrap_or_else(|| slices.iter().map(|s| s.y + s.h).max().unwrap_or(1))
        .max(1);
    let mut canvas = RgbaImage::from_pixel(total_w, total_h, Rgba([0, 0, 0, 0]));

    let mut order: Vec<usize> = (0..slices.len()).collect();
    order.sort_by_key(|&i| (slices[i].layer, slices[i].z_order, i));
    let mut piece_cache: HashMap<String, RgbaImage> = HashMap::new();

    for i in order {
        let sl = &slices[i];
        if !piece_cache.contains_key(&sl.file_path) {
            let loaded = image::open(&sl.file_path)?.to_rgba8();
            piece_cache.insert(sl.file_path.clone(), loaded);
        }
        let raw_piece = &piece_cache[&sl.file_path];
        let mut piece = if sl.src_w > 0 && sl.src_h > 0 {
            imageops::crop_imm(raw_piece, sl.src_x, sl.src_y, sl.src_w, sl.src_h).to_image()
        } else {
            raw_piece.clone()
        };
        piece = match normalize_rot(sl.rotate_deg) {
            90 => imageops::rotate90(&piece),
            180 => imageops::rotate180(&piece),
            270 => imageops::rotate270(&piece),
            _ => piece,
        };
        if sl.flip_x {
            piece = imageops::flip_horizontal(&piece);
        }
        if sl.flip_y {
            piece = imageops::flip_vertical(&piece);
        }
        for (px_x, px_y, src_px) in piece.enumerate_pixels() {
            if src_px[3] == 0 {
                continue;
            }
            let dx = sl.x + px_x;
            let dy = sl.y + px_y;
            if dx < total_w && dy < total_h {
                let dst_px = *canvas.get_pixel(dx, dy);
                canvas.put_pixel(dx, dy, blend_pixel_inline(dst_px, *src_px));
            }
        }
    }

    let out_png = assembled_dir.join(format!("{group_id}_assembled.png"));
    canvas.save(&out_png)?;

    Ok(TileAssemblySpec {
        group_id: group_id.to_string(),
        width: total_w,
        height: total_h,
        assembled_orig_path: out_png.to_string_lossy().into_owned(),
        assembled_trans_path: None,
        slices,
    })
}

/// Probe candidate `(cols, rows)` row-major and column-major grids for sequential uniform-size
/// tiles using border-pixel continuity (minimizing internal seam MAD).
pub fn probe_uniform_grid(
    textures: &[TextureRecord],
    cols_override: Option<u32>,
    group_id: &str,
) -> Result<GridProbeResult> {
    if textures.len() < 2 {
        anyhow::bail!("probe_uniform_grid requires at least 2 tiles");
    }
    let tw = textures[0].width;
    let th = textures[0].height;
    if tw < 2 || th < 2 || textures.iter().any(|t| t.width != tw || t.height != th) {
        anyhow::bail!("all tiles in probe_uniform_grid must share identical dimensions >= 2x2");
    }
    let imgs: Vec<RgbaImage> = textures
        .iter()
        .map(|t| image::open(&t.extracted_png).map(|im| im.to_rgba8()))
        .collect::<std::result::Result<_, _>>()?;
    let n = imgs.len() as u32;

    let mut interior_sum = 0u64;
    let mut interior_cnt = 0u64;
    for im in &imgs {
        for y in 0..th {
            for x in 0..tw.saturating_sub(1) {
                let a = im.get_pixel(x, y).0;
                let b = im.get_pixel(x + 1, y).0;
                interior_sum += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                    + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                    + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
                interior_cnt += 3;
            }
        }
        for y in 0..th.saturating_sub(1) {
            for x in 0..tw {
                let a = im.get_pixel(x, y).0;
                let b = im.get_pixel(x, y + 1).0;
                interior_sum += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                    + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                    + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
                interior_cnt += 3;
            }
        }
    }
    let interior_mad = (interior_sum as f64 / interior_cnt.max(1) as f64) as f32;

    let mut candidates: Vec<(u32, u32)> = Vec::new();
    if let Some(c) = cols_override.filter(|&c| c >= 1) {
        let r = n.div_ceil(c);
        candidates.push((c, r));
    } else {
        for c in 1..=n {
            if n % c == 0 {
                candidates.push((c, n / c));
            }
        }
    }

    let eval = |cols: u32, rows: u32, col_major: bool| -> f64 {
        let mut s = 0u64;
        let mut cnt = 0u64;
        let idx_at = |c: u32, r: u32| -> Option<usize> {
            let i = if col_major { c * rows + r } else { r * cols + c } as usize;
            (i < imgs.len()).then_some(i)
        };
        for r in 0..rows {
            for c in 0..cols {
                let Some(i) = idx_at(c, r) else { continue };
                if c + 1 < cols
                    && let Some(j) = idx_at(c + 1, r)
                {
                    for y in 0..th {
                        let a = imgs[i].get_pixel(tw - 1, y).0;
                        let b = imgs[j].get_pixel(0, y).0;
                        s += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                            + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                            + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
                        cnt += 3;
                    }
                }
                if r + 1 < rows
                    && let Some(j) = idx_at(c, r + 1)
                {
                    for x in 0..tw {
                        let a = imgs[i].get_pixel(x, th - 1).0;
                        let b = imgs[j].get_pixel(x, 0).0;
                        s += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                            + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                            + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
                        cnt += 3;
                    }
                }
            }
        }
        if cnt == 0 { f64::MAX } else { s as f64 / cnt as f64 }
    };

    let mut best = (f64::MAX, candidates[0].0, candidates[0].1, false);
    for (c, r) in candidates {
        for cm in [false, true] {
            let score = eval(c, r, cm);
            // Slightly prefer 2D aspect over degenerate 1xN on exact ties (e.g. solid tiles).
            let tie_pen = if (c == 1 || r == 1) && n >= 4 { 0.001 } else { 0.0 };
            if score + tie_pen < best.0 {
                best = (score + tie_pen, c, r, cm);
            }
        }
    }
    let (seam_mad, cols, rows, col_major) = (best.0 as f32, best.1, best.2, best.3);
    let mut slices = Vec::with_capacity(textures.len());
    for (i, t) in textures.iter().enumerate() {
        let iu = i as u32;
        let (c, r) = if col_major { (iu / rows, iu % rows) } else { (iu % cols, iu / cols) };
        slices.push(TileRuleSlice {
            pattern: t.id.clone(),
            x: c * tw,
            y: r * th,
            ..Default::default()
        });
    }
    let seam_ratio = seam_mad / interior_mad.max(1.0);
    Ok(GridProbeResult {
        group_id: group_id.to_string(),
        tile_count: textures.len(),
        tile_w: tw,
        tile_h: th,
        cols,
        rows,
        column_major: col_major,
        seam_mad: (seam_mad * 100.0).round() / 100.0,
        interior_mad: (interior_mad * 100.0).round() / 100.0,
        seam_ratio: (seam_ratio * 100.0).round() / 100.0,
        rule: TileGroupRule {
            group_id: group_id.to_string(),
            width: Some(cols * tw),
            height: Some(rows * th),
            slices,
        },
    })
}

/// Write a cyan 1px grid-overlay preview for an assembled scene so a visual reviewer can verify
/// tile placement before spending any NB3 call, returning the max internal seam jump ratio.
pub fn write_assembly_grid_preview(spec: &TileAssemblySpec, out_path: &Path) -> Result<f32> {
    let mut img = image::open(&spec.assembled_orig_path)?.to_rgba8();
    let w = img.width();
    let h = img.height();
    let mut max_jump = 1.0f32;
    let mut seen_x = std::collections::BTreeSet::new();
    let mut seen_y = std::collections::BTreeSet::new();
    for sl in &spec.slices {
        if sl.x > 0 && sl.x < w && seen_x.insert(sl.x) {
            max_jump = max_jump.max(crate::color::measure_seam_jump_vertical(&img, sl.x));
        }
        if sl.y > 0 && sl.y < h && seen_y.insert(sl.y) {
            max_jump = max_jump.max(crate::color::measure_seam_jump_horizontal(&img, sl.y));
        }
    }
    let blend_cyan = |p: &mut Rgba<u8>| {
        p[0] = (p[0] as u16 / 3) as u8;
        p[1] = ((p[1] as u16 + 510) / 3).min(255) as u8;
        p[2] = ((p[2] as u16 + 510) / 3).min(255) as u8;
        p[3] = 255;
    };
    for sl in &spec.slices {
        for x in sl.x..(sl.x + sl.w).min(w) {
            if sl.y < h {
                blend_cyan(img.get_pixel_mut(x, sl.y));
            }
            let by = (sl.y + sl.h).saturating_sub(1);
            if by < h {
                blend_cyan(img.get_pixel_mut(x, by));
            }
        }
        for y in sl.y..(sl.y + sl.h).min(h) {
            if sl.x < w {
                blend_cyan(img.get_pixel_mut(sl.x, y));
            }
            let rx = (sl.x + sl.w).saturating_sub(1);
            if rx < w {
                blend_cyan(img.get_pixel_mut(rx, y));
            }
        }
    }
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    img.save(out_path)?;
    Ok(max_jump)
}

/// Re-slice a translated/upscaled assembled image back into individual game tile pieces or source sheets.
pub fn reslice_tiles(
    assembled_img: &RgbaImage,
    spec: &TileAssemblySpec,
    scale_factor: u32,
) -> Result<Vec<(String, RgbaImage)>> {
    Ok(reslice_tiles_checked(assembled_img, spec, scale_factor, TileReusePolicy::WarnFirst)?.outputs)
}

/// Checked re-slicing with inverse flip/rotation, optional original-alpha preservation (`preserve_alpha`),
/// reused-tile conflict detection (`TileReusePolicy`), and pixel-exact roundtrip verification.
pub fn reslice_tiles_checked(
    assembled_img: &RgbaImage,
    spec: &TileAssemblySpec,
    scale_factor: u32,
    reuse_policy: TileReusePolicy,
) -> Result<ResliceReport> {
    let sc = scale_factor.max(1);
    let expected_w = spec.width * sc;
    let expected_h = spec.height * sc;
    let source = if assembled_img.width() != expected_w || assembled_img.height() != expected_h {
        imageops::resize(
            assembled_img,
            expected_w,
            expected_h,
            imageops::FilterType::Lanczos3,
        )
    } else {
        assembled_img.clone()
    };

    let mut orig_cache: HashMap<String, RgbaImage> = HashMap::new();
    fn load_orig<'a>(cache: &'a mut HashMap<String, RgbaImage>, path: &str) -> Option<&'a RgbaImage> {
        if !cache.contains_key(path)
            && let Ok(im) = image::open(path)
        {
            cache.insert(path.to_string(), im.to_rgba8());
        }
        cache.get(path)
    }

    type SlotKey = (String, u32, u32, u32, u32);
    let mut grouped: BTreeMap<SlotKey, Vec<(usize, RgbaImage)>> = BTreeMap::new();
    for (idx, sl) in spec.slices.iter().enumerate() {
        let mut sub = imageops::crop_imm(
            &source,
            sl.x * sc,
            sl.y * sc,
            sl.w * sc,
            sl.h * sc,
        )
        .to_image();
        // Exact inverse of assembly order (`crop -> rotate -> flip_x -> flip_y`).
        if sl.flip_y {
            sub = imageops::flip_vertical(&sub);
        }
        if sl.flip_x {
            sub = imageops::flip_horizontal(&sub);
        }
        sub = match normalize_rot(sl.rotate_deg) {
            90 => imageops::rotate270(&sub),
            180 => imageops::rotate180(&sub),
            270 => imageops::rotate90(&sub),
            _ => sub,
        };
        if sl.preserve_alpha
            && let Some(orig_full) = load_orig(&mut orig_cache, &sl.file_path)
        {
            let orig_piece = if sl.src_w > 0 && sl.src_h > 0 {
                imageops::crop_imm(orig_full, sl.src_x, sl.src_y, sl.src_w, sl.src_h).to_image()
            } else {
                orig_full.clone()
            };
            let filter = if orig_piece.width().max(orig_piece.height()) <= 64 {
                imageops::FilterType::Nearest
            } else {
                imageops::FilterType::Triangle
            };
            let mask = imageops::resize(&orig_piece, sub.width(), sub.height(), filter);
            for (sp, mp) in sub.pixels_mut().zip(mask.pixels()) {
                sp[3] = sp[3].min(mp[3]);
            }
            crate::upscale::enforce_atst_cutoff(&mut sub, crate::upscale::DEFAULT_ATST_CUTOFF);
            crate::postproc::bleed_alpha_rgb(&mut sub, 4);
        }
        let key: SlotKey = (sl.texture_id.clone(), sl.src_x, sl.src_y, sl.src_w, sl.src_h);
        grouped.entry(key).or_default().push((idx, sub));
    }

    let mut reused_conflicts = Vec::new();
    let mut resolved: BTreeMap<SlotKey, (usize, RgbaImage)> = BTreeMap::new();
    for (key, entries) in grouped {
        if entries.len() == 1 {
            let (i, img) = entries.into_iter().next().unwrap();
            resolved.insert(key, (i, img));
            continue;
        }
        let first = &entries[0].1;
        let mut max_mad = 0.0f32;
        for (_, other) in entries.iter().skip(1) {
            if other.dimensions() != first.dimensions() {
                continue;
            }
            let mut sum = 0u64;
            let mut cnt = 0u64;
            for (a, b) in first.pixels().zip(other.pixels()) {
                sum += (a[0] as i32 - b[0] as i32).unsigned_abs() as u64
                    + (a[1] as i32 - b[1] as i32).unsigned_abs() as u64
                    + (a[2] as i32 - b[2] as i32).unsigned_abs() as u64;
                cnt += 3;
            }
            max_mad = max_mad.max((sum as f32) / cnt.max(1) as f32);
        }
        let conflict = ReusedTileConflict {
            texture_id: key.0.clone(),
            src_x: key.1,
            src_y: key.2,
            src_w: key.3,
            src_h: key.4,
            instances: entries.len(),
            max_instance_mad: (max_mad * 100.0).round() / 100.0,
            policy_applied: reuse_policy.as_str().into(),
        };
        if reuse_policy == TileReusePolicy::Error && max_mad > 0.0 {
            anyhow::bail!(
                "reused tile conflict on '{}' ({} instances, max MAD {:.2}); re-run with warn_first|warn_last|average",
                conflict.texture_id,
                conflict.instances,
                conflict.max_instance_mad
            );
        }
        reused_conflicts.push(conflict);
        let chosen = match reuse_policy {
            TileReusePolicy::WarnLast => entries.into_iter().last().unwrap(),
            TileReusePolicy::Average => {
                let (w, h) = first.dimensions();
                let mut avg = RgbaImage::new(w, h);
                let n = entries.len() as u64;
                for y in 0..h {
                    for x in 0..w {
                        let mut s = [0u64; 4];
                        for (_, im) in &entries {
                            let p = im.get_pixel(x, y).0;
                            for k in 0..4 {
                                s[k] += p[k] as u64;
                            }
                        }
                        avg.put_pixel(x, y, Rgba([(s[0] / n) as u8, (s[1] / n) as u8, (s[2] / n) as u8, (s[3] / n) as u8]));
                    }
                }
                (entries[0].0, avg)
            }
            TileReusePolicy::WarnFirst | TileReusePolicy::Error => entries.into_iter().next().unwrap(),
        };
        resolved.insert(key, chosen);
    }

    let mut sheets: BTreeMap<String, RgbaImage> = BTreeMap::new();
    for ((tid, sx, sy, sw, sh), (slice_idx, sub)) in &resolved {
        let sl = &spec.slices[*slice_idx];
        if *sw == 0 || *sh == 0 {
            sheets.insert(tid.clone(), sub.clone());
            continue;
        }
        let sheet = sheets.entry(tid.clone()).or_insert_with(|| {
            if let Some(rgba) = load_orig(&mut orig_cache, &sl.file_path) {
                if sc > 1 {
                    let filter = if rgba.width().max(rgba.height()) <= 64 {
                        imageops::FilterType::Nearest
                    } else {
                        imageops::FilterType::Lanczos3
                    };
                    let mut up = imageops::resize(rgba, rgba.width() * sc, rgba.height() * sc, filter);
                    if rgba.pixels().any(|p| p[3] < 250) {
                        crate::upscale::enforce_atst_cutoff(&mut up, crate::upscale::DEFAULT_ATST_CUTOFF);
                        crate::postproc::bleed_alpha_rgb(&mut up, 4);
                    }
                    up
                } else {
                    rgba.clone()
                }
            } else {
                RgbaImage::from_pixel((sx + sw) * sc, (sy + sh) * sc, Rgba([0, 0, 0, 0]))
            }
        });
        imageops::replace(sheet, sub, (*sx * sc) as i64, (*sy * sc) as i64);
    }

    // Roundtrip check over unique, non-reused, non-alpha-masked slices.
    let reused_keys: std::collections::HashSet<&str> =
        reused_conflicts.iter().map(|c| c.texture_id.as_str()).collect();
    let mut rt_max_diff = 0u8;
    let mut rt_mismatched = 0usize;
    let mut rt_checked = 0usize;
    for sl in &spec.slices {
        if sl.preserve_alpha || reused_keys.contains(sl.texture_id.as_str()) {
            continue;
        }
        let Some(sheet) = sheets.get(&sl.texture_id) else { continue };
        let mut piece = if sl.src_w > 0 && sl.src_h > 0 {
            imageops::crop_imm(sheet, sl.src_x * sc, sl.src_y * sc, sl.src_w * sc, sl.src_h * sc).to_image()
        } else {
            sheet.clone()
        };
        piece = match normalize_rot(sl.rotate_deg) {
            90 => imageops::rotate90(&piece),
            180 => imageops::rotate180(&piece),
            270 => imageops::rotate270(&piece),
            _ => piece,
        };
        if sl.flip_x {
            piece = imageops::flip_horizontal(&piece);
        }
        if sl.flip_y {
            piece = imageops::flip_vertical(&piece);
        }
        rt_checked += 1;
        for y in 0..piece.height().min(sl.h * sc) {
            for x in 0..piece.width().min(sl.w * sc) {
                let gx = sl.x * sc + x;
                let gy = sl.y * sc + y;
                if gx >= source.width() || gy >= source.height() {
                    continue;
                }
                let a = piece.get_pixel(x, y).0;
                let b = source.get_pixel(gx, gy).0;
                let d = a[0].abs_diff(b[0]).max(a[1].abs_diff(b[1])).max(a[2].abs_diff(b[2])).max(a[3].abs_diff(b[3]));
                if d > 0 {
                    rt_mismatched += 1;
                    rt_max_diff = rt_max_diff.max(d);
                }
            }
        }
    }

    Ok(ResliceReport {
        outputs: sheets.into_iter().collect(),
        reused_conflicts,
        roundtrip_max_diff: rt_max_diff,
        roundtrip_mismatched_px: rt_mismatched,
        unique_slices_checked: rt_checked,
    })
}

/// Optional legacy fallback: import an old ETE `manifest.json` if the user still has one from a backup.
pub fn import_legacy_ete_manifest(manifest_path: &Path) -> Result<Vec<TextureRecord>> {
    let raw = fs::read_to_string(manifest_path)?;
    let val: serde_json::Value = serde_json::from_str(&raw)?;
    let arr = val
        .as_array()
        .or_else(|| val.get("textures").and_then(|v| v.as_array()))
        .or_else(|| val.get("items").and_then(|v| v.as_array()))
        .cloned()
        .unwrap_or_default();

    let mut out = Vec::new();
    for (i, item) in arr.into_iter().enumerate() {
        let png = item
            .get("png")
            .or_else(|| item.get("file"))
            .or_else(|| item.get("path"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if png.is_empty() {
            continue;
        }
        let p = Path::new(&png);
        let (w, h, has_alpha, raw_hash, sil_hash) = if let Ok(im) = image::open(p) {
            let rgba = im.to_rgba8();
            (
                rgba.width(),
                rgba.height(),
                rgba.pixels().any(|px| px[3] < 255),
                blake3::hash(rgba.as_raw()).to_hex().to_string(),
                compute_silhouette_hash(&rgba),
            )
        } else {
            (
                item.get("width").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                item.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                true,
                gt_core::blake3_hex(&png),
                gt_core::blake3_hex(&png),
            )
        };
        out.push(TextureRecord {
            id: format!("ete_{:04}", i + 1),
            source_path: png.clone(),
            extracted_png: png,
            format: TextureFormat::Png,
            width: w,
            height: h,
            bpp: 32,
            has_alpha,
            ps2_alpha: false,
            clut_index: 0,
            vram_x: None,
            vram_y: None,
            container_group: None,
            container_path: Some(manifest_path.to_string_lossy().into_owned()),
            container_offset: None,
            container_len: None,
            blake3: raw_hash,
            silhouette_hash: sil_hash.clone(),
            layout_key: format!("lyt_{}", &sil_hash[..12.min(sil_hash.len())]),
            tile_group_id: None,
            is_169_candidate: is_4_3_outpaint_candidate(w, h, has_alpha),
            ocr_has_text: None,
            ocr_stage: OcrStage::None,
            ocr_confidence: 0.0,
            ocr_boxes: Vec::new(),
            ocr_full_text: String::new(),
            scene_id: None,
        });
    }
    Ok(out)
}
