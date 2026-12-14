use crate::formats::{DecodedTexture, decode_any_texture, decode_tim_with_cluts, extract_tim_cluts};
use crate::media::{
    ContainerProfile, DiscImageReader, carve_textures_from_bytes, decompress_by_name,
};
use anyhow::{Context, Result};
use gt_core::{
    LayoutReviewStatus, OcrStage, RecreationTier, TextureFormat, TextureLayout, TextureRecord,
    TextureTypeId, TileAssemblySpec, TileSlice, UpscaleEngine,
};
use image::{Rgba, RgbaImage, imageops};
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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

/// Companion `manifest_outpaint_169.json` for 4:3 backgrounds/CGs queued for 16:9 Colab outpainting.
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
    pub pattern: String,
    pub x: u32,
    pub y: u32,
    #[serde(default)]
    pub src_x: u32,
    #[serde(default)]
    pub src_y: u32,
    #[serde(default)]
    pub src_w: u32,
    #[serde(default)]
    pub src_h: u32,
    #[serde(default)]
    pub flip_x: bool,
    #[serde(default)]
    pub flip_y: bool,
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

/// Native pure-Rust texture extractor replacing ETE: supports ISO9660/UDF, BIN+CUE, `game.toml`, carver, and dump folders.
pub fn extract_textures(
    source: &Path,
    out_dir: &Path,
    opts: &ExtractOptions,
) -> Result<ExtractReport> {
    let raw_png_dir = out_dir.join("extracted_png");
    let assembled_dir = out_dir.join("assembled_orig");
    fs::create_dir_all(&raw_png_dir)?;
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
                        raw_items.push((
                            entry.name.clone(),
                            None,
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
                    if is_direct_texture_ext(&fext)
                        && let Ok(list) = decode_any_texture(&bytes, &fext)
                    {
                        for d in list {
                            let cgroup = f.path.rsplit_once('/').map(|(p, _)| p.to_string());
                            raw_items.push((
                                f.path.clone(),
                                cgroup,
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
                let parent_rel = path
                    .parent()
                    .and_then(|p| p.strip_prefix(source).ok())
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_default();
                sibling_cluts
                    .entry((parent_rel, bpp))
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
                let cgroup = path
                    .parent()
                    .and_then(|p| p.strip_prefix(source).ok())
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .filter(|s| !s.is_empty());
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
                    let fb = sibling_cluts
                        .get(&(cgroup.clone().unwrap_or_default(), bpp_hint))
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

    // 3. Detect & assemble split-screen/tiled textures (either via `tiles.toml` or `_r{row}_c{col}` pattern)
    let tile_cfg = opts
        .tiles_config
        .as_ref()
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| toml::from_str::<TilesConfig>(&s).ok());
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

/// Cluster textures by palette-invariant silhouette hash (or tile assembly group) into representative layouts.
pub fn cluster_textures_to_layouts(
    textures: &[TextureRecord],
    tile_assemblies: &[TileAssemblySpec],
) -> Vec<TextureLayout> {
    let tile_map: BTreeMap<String, &TileAssemblySpec> = tile_assemblies
        .iter()
        .map(|a| (a.group_id.clone(), a))
        .collect();

    // Cluster multi-CLUT variants of identical assembled geometries by assembled image silhouette hash.
    let mut tile_sil_cache: BTreeMap<String, String> = BTreeMap::new();
    for a in tile_assemblies {
        let key = if let Ok(im) = image::open(&a.assembled_orig_path) {
            let sh = compute_silhouette_hash(&im.to_rgba8());
            format!("tile_sil_{}", &sh[..12])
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

    let mut layouts = Vec::with_capacity(groups.len());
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

        let (rep, tile_spec, arquivo_rep, width, height, variantes) =
            if !tile_specs_for_group.is_empty() {
                let best_ts = tile_specs_for_group
                    .iter()
                    .copied()
                    .max_by(|a, b| {
                        let sa = image::open(&a.assembled_orig_path)
                            .map(|im| crate::upscale::score_clut_representative(&im.to_rgba8()))
                            .unwrap_or(0.0);
                        let sb = image::open(&b.assembled_orig_path)
                            .map(|im| crate::upscale::score_clut_representative(&im.to_rgba8()))
                            .unwrap_or(0.0);
                        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap_or(tile_specs_for_group[0]);
                let rep = members
                    .iter()
                    .copied()
                    .find(|m| m.tile_group_id.as_deref() == Some(best_ts.group_id.as_str()))
                    .unwrap_or(members[0]);
                let vars: Vec<String> = tile_specs_for_group
                    .iter()
                    .map(|ts| ts.assembled_orig_path.clone())
                    .collect();
                (
                    rep,
                    Some(best_ts.clone()),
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
                (rep, None, rep.extracted_png.clone(), rep.width, rep.height, vars)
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

    // 1. Explicit `tiles.toml` groups (supports cropped sub-rects src_x/y/w/h + flip_x/flip_y)
    if let Some(tc) = cfg {
        for g in &tc.groups {
            let mut slices = Vec::new();
            let mut local_idxs = Vec::new();
            for rule in &g.slices {
                if let Some((tidx, t)) = textures
                    .iter()
                    .enumerate()
                    .find(|(_, t)| t.source_path.contains(&rule.pattern) || t.id.contains(&rule.pattern))
                {
                    let sw = if rule.src_w > 0 { rule.src_w } else { t.width };
                    let sh = if rule.src_h > 0 { rule.src_h } else { t.height };
                    local_idxs.push(tidx);
                    slices.push(TileSlice {
                        texture_id: t.id.clone(),
                        file_path: t.extracted_png.clone(),
                        x: rule.x,
                        y: rule.y,
                        w: sw,
                        h: sh,
                        src_x: rule.src_x,
                        src_y: rule.src_y,
                        src_w: rule.src_w,
                        src_h: rule.src_h,
                        flip_x: rule.flip_x,
                        flip_y: rule.flip_y,
                    });
                }
            }
            if slices.len() >= 2 {
                for tidx in local_idxs {
                    claimed_indices.insert(tidx);
                    if textures[tidx].tile_group_id.is_none() {
                        textures[tidx].tile_group_id = Some(g.group_id.clone());
                    }
                }
                let spec = build_and_save_assembly(
                    &g.group_id,
                    slices,
                    g.width,
                    g.height,
                    assembled_dir,
                )?;
                specs.push(spec);
            }
        }
    }

    // 2. Automatic grid / split-strip pattern detection (`_r<r>_c<c>`, `_tile_<r>_<c>`, `_part<n>`, `_L/_R`, `_top/_bot`)
    static TILE_RE: OnceLock<Regex> = OnceLock::new();
    let re = TILE_RE.get_or_init(|| {
        Regex::new(r"(?i)^(.+?)(?:_r(\d+)_c(\d+)|_tile_(\d+)_(\d+)|_(?:part|p)(\d+)|_(top|bot|bottom|left|right|L|R))(?:\.[^.]+)?$").unwrap()
    });

    let mut auto_groups: BTreeMap<String, Vec<(u32, u32, usize)>> = BTreeMap::new();
    for (idx, t) in textures.iter().enumerate() {
        if claimed_indices.contains(&idx) || t.tile_group_id.is_some() {
            continue;
        }
        let fname = Path::new(&t.source_path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| t.source_path.clone());
        if let Some(caps) = re.captures(&fname) {
            let base = caps.get(1).map(|m| m.as_str()).unwrap_or("group");
            let group_key = if t.clut_index > 0 {
                format!("{base}_clut{}", t.clut_index)
            } else {
                base.to_string()
            };
            let (row, col) = if caps.get(2).is_some() || caps.get(4).is_some() {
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
                (r, c)
            } else if let Some(part) = caps.get(6).and_then(|m| m.as_str().parse::<u32>().ok()) {
                (part, 0)
            } else {
                let tag = caps
                    .get(7)
                    .map(|m| m.as_str().to_ascii_lowercase())
                    .unwrap_or_default();
                match tag.as_str() {
                    "top" => (0, 0),
                    "bot" | "bottom" => (1, 0),
                    "left" | "l" => (0, 0),
                    "right" | "r" => (0, 1),
                    _ => (0, 0),
                }
            };
            auto_groups.entry(group_key).or_default().push((row, col, idx));
        }
    }

    for (base, mut items) in auto_groups {
        if items.len() < 2 {
            continue;
        }
        items.sort_by_key(|&(r, c, _)| (r, c));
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

        let gid = sanitize_id(&base);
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

    // 3. PS1/PS2 contiguous VRAM strip auto-assembly within the same `(container_group, bpp, clut_index)`
    let mut vram_buckets: BTreeMap<(String, u8, u16), Vec<usize>> = BTreeMap::new();
    for (idx, t) in textures.iter().enumerate() {
        if claimed_indices.contains(&idx) || t.tile_group_id.is_some() {
            continue;
        }
        if t.vram_x.is_some()
            && t.vram_y.is_some()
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
        let mut by_col: BTreeMap<(u16, u32), Vec<usize>> = BTreeMap::new();
        for &idx in &indices {
            let t = &textures[idx];
            by_col
                .entry((t.vram_x.unwrap_or(0), t.width))
                .or_default()
                .push(idx);
        }
        for ((vx, w), mut col_idxs) in by_col {
            if col_idxs.len() < 2 || col_idxs.len() > 16 {
                continue;
            }
            col_idxs.sort_by_key(|&i| textures[i].vram_y.unwrap_or(0));
            let base_vy = textures[col_idxs[0]].vram_y.unwrap_or(0);
            let mut expected_vy = base_vy;
            let mut total_h = 0u32;
            let mut valid = true;
            for &i in &col_idxs {
                let vy = textures[i].vram_y.unwrap_or(0);
                if vy != expected_vy {
                    valid = false;
                    break;
                }
                total_h += textures[i].height;
                expected_vy = expected_vy.saturating_add(textures[i].height as u16);
            }
            if !valid || total_h > 2048 || w > 2048 {
                continue;
            }
            let gid = sanitize_id(&format!("vram_{cg}_x{vx}_c{clut_idx}"));
            let mut slices = Vec::with_capacity(col_idxs.len());
            let mut cur_y = 0u32;
            for i in col_idxs {
                claimed_indices.insert(i);
                let t = &mut textures[i];
                t.tile_group_id = Some(gid.clone());
                slices.push(TileSlice {
                    texture_id: t.id.clone(),
                    file_path: t.extracted_png.clone(),
                    x: 0,
                    y: cur_y,
                    w: t.width,
                    h: t.height,
                    ..Default::default()
                });
                cur_y += t.height;
            }
            let spec = build_and_save_assembly(&gid, slices, Some(w), Some(total_h), assembled_dir)?;
            specs.push(spec);
        }

        let mut by_row: BTreeMap<(u16, u32), Vec<usize>> = BTreeMap::new();
        for &idx in &indices {
            if claimed_indices.contains(&idx) {
                continue;
            }
            let t = &textures[idx];
            by_row
                .entry((t.vram_y.unwrap_or(0), t.height))
                .or_default()
                .push(idx);
        }
        for ((vy, h), mut row_idxs) in by_row {
            if row_idxs.len() < 2 || row_idxs.len() > 16 {
                continue;
            }
            row_idxs.sort_by_key(|&i| textures[i].vram_x.unwrap_or(0));
            let base_vx = textures[row_idxs[0]].vram_x.unwrap_or(0);
            let mut expected_vx = base_vx;
            let mut total_w = 0u32;
            let mut valid = true;
            for &i in &row_idxs {
                let vx = textures[i].vram_x.unwrap_or(0);
                let stride_words = ((textures[i].width * (bpp as u32)) / 16) as u16;
                if vx != expected_vx || stride_words == 0 {
                    valid = false;
                    break;
                }
                total_w += textures[i].width;
                expected_vx = expected_vx.saturating_add(stride_words);
            }
            if !valid || total_w > 2048 || h > 2048 {
                continue;
            }
            let gid = sanitize_id(&format!("vram_{cg}_y{vy}_c{clut_idx}"));
            let mut slices = Vec::with_capacity(row_idxs.len());
            let mut cur_x = 0u32;
            for i in row_idxs {
                claimed_indices.insert(i);
                let t = &mut textures[i];
                t.tile_group_id = Some(gid.clone());
                slices.push(TileSlice {
                    texture_id: t.id.clone(),
                    file_path: t.extracted_png.clone(),
                    x: cur_x,
                    y: 0,
                    w: t.width,
                    h: t.height,
                    ..Default::default()
                });
                cur_x += t.width;
            }
            let spec = build_and_save_assembly(&gid, slices, Some(total_w), Some(h), assembled_dir)?;
            specs.push(spec);
        }
    }

    Ok(specs)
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

    for sl in &slices {
        let raw_piece = image::open(&sl.file_path)?.to_rgba8();
        let mut piece = if sl.src_w > 0 && sl.src_h > 0 {
            imageops::crop_imm(&raw_piece, sl.src_x, sl.src_y, sl.src_w, sl.src_h).to_image()
        } else {
            raw_piece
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
                if src_px[3] >= 250 {
                    canvas.put_pixel(dx, dy, *src_px);
                } else {
                    imageops::overlay(&mut canvas, &RgbaImage::from_pixel(1, 1, *src_px), dx as i64, dy as i64);
                }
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

/// Re-slice a translated/upscaled assembled image back into individual game tile pieces or source sheets (supports 1x or 4x scale).
pub fn reslice_tiles(
    assembled_img: &RgbaImage,
    spec: &TileAssemblySpec,
    scale_factor: u32,
) -> Result<Vec<(String, RgbaImage)>> {
    let expected_w = spec.width * scale_factor;
    let expected_h = spec.height * scale_factor;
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

    let uses_subrects = spec
        .slices
        .iter()
        .any(|s| s.src_w > 0 || s.src_h > 0 || s.flip_x || s.flip_y);

    if !uses_subrects {
        let mut out = Vec::with_capacity(spec.slices.len());
        for sl in &spec.slices {
            let sub = imageops::crop_imm(
                &source,
                sl.x * scale_factor,
                sl.y * scale_factor,
                sl.w * scale_factor,
                sl.h * scale_factor,
            )
            .to_image();
            out.push((sl.texture_id.clone(), sub));
        }
        return Ok(out);
    }

    let mut sheets: BTreeMap<String, RgbaImage> = BTreeMap::new();
    for sl in &spec.slices {
        let mut sub = imageops::crop_imm(
            &source,
            sl.x * scale_factor,
            sl.y * scale_factor,
            sl.w * scale_factor,
            sl.h * scale_factor,
        )
        .to_image();
        if sl.flip_x {
            sub = imageops::flip_horizontal(&sub);
        }
        if sl.flip_y {
            sub = imageops::flip_vertical(&sub);
        }

        if sl.src_w == 0 || sl.src_h == 0 {
            sheets.insert(sl.texture_id.clone(), sub);
            continue;
        }

        let sheet = sheets.entry(sl.texture_id.clone()).or_insert_with(|| {
            if let Ok(orig) = image::open(&sl.file_path) {
                let rgba = orig.to_rgba8();
                if scale_factor > 1 {
                    imageops::resize(
                        &rgba,
                        rgba.width() * scale_factor,
                        rgba.height() * scale_factor,
                        imageops::FilterType::Lanczos3,
                    )
                } else {
                    rgba
                }
            } else {
                RgbaImage::from_pixel(
                    (sl.src_x + sl.src_w) * scale_factor,
                    (sl.src_y + sl.src_h) * scale_factor,
                    Rgba([0, 0, 0, 0]),
                )
            }
        });
        imageops::replace(
            sheet,
            &sub,
            (sl.src_x * scale_factor) as i64,
            (sl.src_y * scale_factor) as i64,
        );
    }

    Ok(sheets.into_iter().collect())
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
