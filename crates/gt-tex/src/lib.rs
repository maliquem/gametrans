pub mod color;
pub mod disc_write;
pub mod font_pack;
pub mod formats;
pub mod manifest;
pub mod media;
pub mod native;
pub mod postproc;
pub mod render;
pub mod review_html;
pub mod upscale;

pub use color::{
    ColorQa, apply_color_lock, choose_solid_mask_mode, count_mask_residue_wings,
    detect_active_trim, detect_shift_and_crop, extract_dominant_palette_hex, mean_luma_chroma,
    measure_seam_jump_horizontal, measure_seam_jump_vertical, oklab_to_srgb, srgb_to_oklab,
    stitch_macro_tiles,
};
pub use formats::{
    DecodedTexture, decode_any_texture, decode_tim, decode_tm2, encode_tim, encode_tm2,
    ps1_5551_to_rgba, ps2_alpha_to_u8, ps2_csm1_toggle, ps2_unswizzle_8bpp, rgba_to_ps1_5551,
    u8_to_ps2_alpha,
};
pub use manifest::{
    ExtractOptions, ExtractReport, GridProbeResult, Outpaint169Manifest, ResliceReport,
    ReusedTileConflict, TextureManifestFile, TileGroupRule, TileRuleSlice, TilesConfig,
    cluster_textures_to_layouts, compute_silhouette_hash, detect_and_assemble_tiles,
    extract_textures, import_legacy_ete_manifest, load_tiles_config, probe_uniform_grid,
    reslice_tiles, reslice_tiles_checked, write_assembly_grid_preview,
};
pub use media::{
    CarvedTexture, ContainerProfile, DiscFileEntry, DiscImageReader, SectorGeometry,
    carve_textures_from_bytes, compress_and_verify_roundtrip, decompress_by_name, lzss_compress,
    lzss_decompress, rle_compress, rle_decompress,
};
pub use postproc::{
    ColabAuditItem, ColabAuditReport, DualTrackExportReport, ExportOptions, RgbaValidation,
    audit_colab_hd_pack, bleed_alpha_rgb, disassemble_single_layout, export_colab_upload_zip,
    export_dual_track, export_dual_track_with_opts, propagate_clut_variant,
    recover_rgba_from_reference, validate_rgba_hygiene,
};
pub use render::{
    ClearMode, FontPresetsConfig, TypographySpec, load_font_preset, render_truetype_font_grid,
    render_typography_tier1, upscale_bitmap_font_sdf,
};
pub use review_html::{TsvImportSummary, generate_texture_conference_html, import_review_tsv, shown_image_hash};
pub use upscale::{
    ATLAS_CANVAS_SIZE, ClassifyReport, DEFAULT_ATST_CUTOFF, DEFAULT_WAVE_SIZE,
    DirectLayoutIngestReport, IngestedCellResult, PlanClassificationItem, UpscalePlanOptions,
    UpscalePlanReport, WaveScriptInfo, build_upscale_plan, build_upscale_prompt,
    choose_chroma_mode, classify_and_separate_textures, classify_layout_auto,
    composite_on_chroma, count_atst_noise, count_chroma_residue, enforce_atst_cutoff,
    extract_rgba_clean, ingest_direct_layouts, measure_uv_qa, render_run_workflow_wave_script,
    render_run_workflow_wave_script_chunked, score_clut_representative, unpack_and_qa_atlas,
    unpack_and_qa_atlas_with_opts, write_qa_report,
};

#[cfg(test)]
mod tests {
    use super::*;
    use gt_core::{LayoutReviewStatus, TargetLang, TextureFormat};
    use image::{Rgb, RgbImage, Rgba, RgbaImage};
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn tim_and_tm2_roundtrip_preserve_dimensions_and_ps2_alpha() {
        let mut img = RgbaImage::new(16, 16);
        for y in 0..16 {
            for x in 0..16 {
                let px = if x < 4 {
                    Rgba([0, 0, 0, 0])
                } else if y < 8 {
                    Rgba([220, 180, 40, 255])
                } else {
                    Rgba([40, 120, 240, 128])
                };
                img.put_pixel(x, y, px);
            }
        }

        // PS1 TIM 8bpp round-trip
        let tim_bytes = encode_tim(&img, 8).unwrap();
        let tim_dec = decode_tim(&tim_bytes).unwrap();
        assert_eq!(tim_dec.len(), 1);
        assert_eq!(tim_dec[0].image.dimensions(), (16, 16));
        assert_eq!(tim_dec[0].image.get_pixel(0, 0)[3], 0);
        assert!(tim_dec[0].image.get_pixel(8, 2)[3] > 200);

        // PS2 TM2 4bpp IDTEX4 round-trip
        let tm2_4 = encode_tm2(&img, 4).unwrap();
        let dec4 = decode_tm2(&tm2_4).unwrap();
        assert_eq!(dec4[0].bpp, 4);
        assert_eq!(dec4[0].image.dimensions(), (16, 16));
        assert_eq!(dec4[0].image.get_pixel(0, 0)[3], 0);
        assert_eq!(dec4[0].image.get_pixel(8, 2)[3], 255);

        // PS2 TM2 8bpp CSM1 + 32bpp PS2 0..128 alpha round-trip
        let tm2_8 = encode_tm2(&img, 8).unwrap();
        let dec8 = decode_tm2(&tm2_8).unwrap();
        assert_eq!(dec8[0].image.dimensions(), (16, 16));
        assert!(dec8[0].ps2_alpha);
        assert_eq!(dec8[0].image.get_pixel(0, 0)[3], 0);
        assert_eq!(dec8[0].image.get_pixel(8, 2)[3], 255);

        let tm2_32 = encode_tm2(&img, 32).unwrap();
        let dec32 = decode_tm2(&tm2_32).unwrap();
        assert_eq!(dec32[0].image.get_pixel(8, 12)[3], 128);
        assert_eq!(ps2_alpha_to_u8(u8_to_ps2_alpha(255)), 255);
        assert_eq!(ps2_alpha_to_u8(u8_to_ps2_alpha(0)), 0);
    }

    #[test]
    fn carver_extracts_embedded_tim2_odd_png_and_aligned_tim_without_losing_alignment() {
        let mut img = RgbaImage::from_pixel(8, 8, Rgba([200, 50, 50, 255]));
        img.put_pixel(0, 0, Rgba([0, 0, 0, 0]));
        let tm2 = encode_tm2(&img, 32).unwrap();
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageRgba8(img.clone())
            .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .unwrap();
        let tim = encode_tim(&img, 16).unwrap();

        let mut blob = vec![0xAAu8; 32];
        blob.extend_from_slice(&tm2);
        // Place PNG at an odd offset so its end is NOT 4-byte aligned, then pad to 4-byte boundary for TIM!
        blob.push(0x33);
        blob.extend_from_slice(&png_bytes);
        while blob.len() % 4 != 0 {
            blob.push(0x77);
        }
        blob.extend_from_slice(&tim);

        let carved = carve_textures_from_bytes(&blob);
        assert_eq!(carved.len(), 3, "expected TM2 + PNG + aligned TIM after odd PNG");
        assert_eq!(carved[0].decoded.format, TextureFormat::Tm2);
        assert_eq!(carved[1].decoded.format, TextureFormat::Png);
        assert_eq!(carved[2].decoded.format, TextureFormat::Tim);
    }

    #[test]
    fn disc_reader_iso9660_bin_cue_mode2_and_udf_extract_embedded_textures() {
        let dir = tempdir().unwrap();
        let img = RgbaImage::from_pixel(8, 8, Rgba([240, 200, 50, 255]));
        let tim = encode_tim(&img, 16).unwrap();
        let tm2 = encode_tm2(&img, 8).unwrap();

        // 1) Synthetic ISO9660 `.iso` (2048 bytes/sector) with `MENU.TIM` at LBA 20
        let mut iso = vec![0u8; 25 * 2048];
        let pvd = 16 * 2048;
        iso[pvd] = 1;
        iso[pvd + 1..pvd + 6].copy_from_slice(b"CD001");
        iso[pvd + 158..pvd + 162].copy_from_slice(&18u32.to_le_bytes()); // root LBA 18
        iso[pvd + 166..pvd + 170].copy_from_slice(&2048u32.to_le_bytes()); // root size
        let root = 18 * 2048;
        let name = b"MENU.TIM;1";
        let rec_len = (33 + name.len() + ((33 + name.len()) % 2)) as u8;
        iso[root] = rec_len;
        iso[root + 2..root + 6].copy_from_slice(&20u32.to_le_bytes());
        iso[root + 10..root + 14].copy_from_slice(&(tim.len() as u32).to_le_bytes());
        iso[root + 25] = 0; // regular file
        iso[root + 32] = name.len() as u8;
        iso[root + 33..root + 33 + name.len()].copy_from_slice(name);
        iso[20 * 2048..20 * 2048 + tim.len()].copy_from_slice(&tim);

        let iso_path = dir.path().join("ps2_iso9660.iso");
        fs::write(&iso_path, &iso).unwrap();
        let mut r_iso = DiscImageReader::open(&iso_path).unwrap();
        assert_eq!(r_iso.geometry, SectorGeometry::ISO_2048);
        let iso_files = r_iso.list_files().unwrap();
        assert_eq!(iso_files.len(), 1);
        assert_eq!(iso_files[0].path, "MENU.TIM");
        let ext_iso = extract_textures(&iso_path, &dir.path().join("out_iso"), &ExtractOptions::default()).unwrap();
        assert_eq!(ext_iso.textures.len(), 1);
        assert_eq!(ext_iso.textures[0].format, TextureFormat::Tim);

        // 2) Synthetic PS1 Mode 2 / 2352 `.bin` + `.cue` wrapping the same ISO9660 sectors at offset +24
        let mut bin2352 = vec![0u8; 25 * 2352];
        for s in 0..25 {
            bin2352[s * 2352 + 24..s * 2352 + 24 + 2048]
                .copy_from_slice(&iso[s * 2048..(s + 1) * 2048]);
        }
        let bin_path = dir.path().join("ps1_disc.bin");
        let cue_path = dir.path().join("ps1_disc.cue");
        fs::write(&bin_path, &bin2352).unwrap();
        fs::write(
            &cue_path,
            "FILE \"ps1_disc.bin\" BINARY\n  TRACK 01 MODE2/2352\n    INDEX 01 00:00:00\n",
        )
        .unwrap();
        let mut r_cue = DiscImageReader::open(&cue_path).unwrap();
        assert_eq!(r_cue.geometry, SectorGeometry::MODE2_2352);
        assert_eq!(r_cue.list_files().unwrap()[0].path, "MENU.TIM");

        // 3) Synthetic Pure ECMA-167 UDF `.iso` (no ISO9660 PVD at sector 16; AVDP at sector 256) with `HUD.TM2`
        let mut udf = vec![0u8; 270 * 2048];
        // Sector 256: AVDP (tag 2), VDS at sector 32 (len 4096)
        let avdp = 256 * 2048;
        udf[avdp..avdp + 2].copy_from_slice(&2u16.to_le_bytes());
        udf[avdp + 16..avdp + 20].copy_from_slice(&4096u32.to_le_bytes());
        udf[avdp + 20..avdp + 24].copy_from_slice(&32u32.to_le_bytes());
        // Sector 32: Partition Descriptor (tag 5), partition start = sector 260
        let pd = 32 * 2048;
        udf[pd..pd + 2].copy_from_slice(&5u16.to_le_bytes());
        udf[pd + 188..pd + 192].copy_from_slice(&260u32.to_le_bytes());
        // Sector 33: Logical Volume Descriptor (tag 6), FSD at partition-relative block 0
        let lvd = 33 * 2048;
        udf[lvd..lvd + 2].copy_from_slice(&6u16.to_le_bytes());
        udf[lvd + 252..lvd + 256].copy_from_slice(&0u32.to_le_bytes());
        // Sector 260 (part+0): File Set Descriptor (tag 256), root ICB at part+1
        let fsd = 260 * 2048;
        udf[fsd..fsd + 2].copy_from_slice(&256u16.to_le_bytes());
        udf[fsd + 404..fsd + 408].copy_from_slice(&1u32.to_le_bytes());
        // Sector 261 (part+1): Root Dir File Entry (tag 261, file_type=4, short_ad -> dir data at part+2)
        let root_fe = 261 * 2048;
        udf[root_fe..root_fe + 2].copy_from_slice(&261u16.to_le_bytes());
        udf[root_fe + 27] = 4; // dir
        udf[root_fe + 56..root_fe + 64].copy_from_slice(&64u64.to_le_bytes()); // dir len
        udf[root_fe + 172..root_fe + 176].copy_from_slice(&8u32.to_le_bytes()); // l_ad
        udf[root_fe + 176..root_fe + 180].copy_from_slice(&64u32.to_le_bytes()); // short_ad len
        udf[root_fe + 180..root_fe + 184].copy_from_slice(&2u32.to_le_bytes()); // short_ad loc = part+2
        // Sector 262 (part+2): FID (tag 257) for `HUD.TM2`, child ICB = part+3
        let fid = 262 * 2048;
        udf[fid..fid + 2].copy_from_slice(&257u16.to_le_bytes());
        udf[fid + 18] = 0; // regular file
        let udf_name = b"\x08HUD.TM2"; // CS0 compression id 8 + ASCII
        udf[fid + 19] = udf_name.len() as u8;
        udf[fid + 24..fid + 28].copy_from_slice(&3u32.to_le_bytes()); // child ICB = part+3
        udf[fid + 38..fid + 38 + udf_name.len()].copy_from_slice(udf_name);
        // Sector 263 (part+3): Child File Entry (tag 261, file_type=5, data at part+4)
        let f_fe = 263 * 2048;
        udf[f_fe..f_fe + 2].copy_from_slice(&261u16.to_le_bytes());
        udf[f_fe + 27] = 5; // regular file
        udf[f_fe + 56..f_fe + 64].copy_from_slice(&(tm2.len() as u64).to_le_bytes());
        udf[f_fe + 172..f_fe + 176].copy_from_slice(&8u32.to_le_bytes());
        udf[f_fe + 176..f_fe + 180].copy_from_slice(&(tm2.len() as u32).to_le_bytes());
        udf[f_fe + 180..f_fe + 184].copy_from_slice(&4u32.to_le_bytes()); // data = part+4 (sector 264)
        udf[264 * 2048..264 * 2048 + tm2.len()].copy_from_slice(&tm2);

        let udf_path = dir.path().join("ps2_pure_udf.iso");
        fs::write(&udf_path, &udf).unwrap();
        let mut r_udf = DiscImageReader::open(&udf_path).unwrap();
        let udf_files = r_udf.list_files().unwrap();
        assert_eq!(udf_files.len(), 1);
        assert_eq!(udf_files[0].path, "HUD.TM2");
        let ext_udf = extract_textures(&udf_path, &dir.path().join("out_udf"), &ExtractOptions::default()).unwrap();
        assert_eq!(ext_udf.textures.len(), 1);
        assert_eq!(ext_udf.textures[0].format, TextureFormat::Tm2);
    }

    #[test]
    fn container_profile_dds_and_legacy_ete_import_work() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();

        // 1) Declarative `game.toml` with LZSS-compressed TIM inside `pack.arc`
        let img = RgbaImage::from_pixel(8, 8, Rgba([100, 220, 120, 255]));
        let tim = encode_tim(&img, 8).unwrap();
        let tim_lzss = compress_and_verify_roundtrip("lzss", &tim).unwrap();
        let mut arc = vec![0x00u8; 16];
        arc.extend_from_slice(&tim_lzss);
        fs::write(src.join("pack.arc"), &arc).unwrap();
        let prof_path = dir.path().join("game.toml");
        fs::write(
            &prof_path,
            format!(
                "game_slug = \"jh1\"\n[[entries]]\nname = \"hud_lzss.tim\"\ncontainer_file = \"pack.arc\"\noffset = 16\nsize = {}\ncompression = \"lzss\"\nformat_hint = \"tim\"\n",
                tim_lzss.len()
            ),
        )
        .unwrap();

        // 2) Uncompressed BGRA8 `.dds` file
        let mut dds = vec![0u8; 128 + 4 * 4 * 4];
        dds[0..4].copy_from_slice(b"DDS ");
        dds[4..8].copy_from_slice(&124u32.to_le_bytes());
        dds[12..16].copy_from_slice(&4u32.to_le_bytes()); // height
        dds[16..20].copy_from_slice(&4u32.to_le_bytes()); // width
        dds[80..84].copy_from_slice(&0x41u32.to_le_bytes()); // DDPF_RGB | DDPF_ALPHAPIXELS
        dds[88..92].copy_from_slice(&32u32.to_le_bytes()); // 32bpp
        dds[92..96].copy_from_slice(&0x00FF_0000u32.to_le_bytes()); // BGRA R mask
        for px in dds[128..].chunks_exact_mut(4) {
            px.copy_from_slice(&[10, 20, 230, 255]); // BGRA -> RGBA [230, 20, 10, 255]
        }
        fs::write(src.join("icon.dds"), &dds).unwrap();

        let ext = extract_textures(
            &src,
            &dir.path().join("out"),
            &ExtractOptions {
                game_slug: "jh1".into(),
                carve_unknown_binaries: false,
                container_profile: Some(prof_path),
                tiles_config: None,
            },
        )
        .unwrap();
        assert_eq!(ext.textures.len(), 2);
        assert!(ext.textures.iter().any(|t| t.format == TextureFormat::Tim));
        assert!(ext.textures.iter().any(|t| t.format == TextureFormat::Dds));

        // 3) Legacy ETE `manifest.json` import
        let sample_png = dir.path().join("ete_tex.png");
        img.save(&sample_png).unwrap();
        let ete_mf = dir.path().join("ete_manifest.json");
        fs::write(
            &ete_mf,
            serde_json::json!({"textures": [{"path": sample_png.to_string_lossy()}]}).to_string(),
        )
        .unwrap();
        let imported = import_legacy_ete_manifest(&ete_mf).unwrap();
        assert_eq!(imported.len(), 1);
        assert_eq!(imported[0].width, 8);
    }

    #[test]
    fn colab_audit_catches_missing_169_drifted_center_non_rgba_and_alpha_loss() {
        let dir = tempdir().unwrap();
        let orig_dir = dir.path().join("orig");
        fs::create_dir_all(&orig_dir).unwrap();

        // 4:3 opaque CG candidate (256x192 -> 4x = 1024x768, 16:9 target = 1365x768)
        let cg_orig = RgbaImage::from_pixel(256, 192, Rgba([60, 110, 180, 255]));
        // Transparent HUD texture (16x16 -> 4x = 64x64)
        let mut hud_orig = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        for y in 4..12 {
            for x in 4..12 {
                hud_orig.put_pixel(x, y, Rgba([240, 220, 100, 255]));
            }
        }
        cg_orig.save(orig_dir.join("bg.png")).unwrap();
        hud_orig.save(orig_dir.join("hud.png")).unwrap();

        let ext = extract_textures(&orig_dir, &dir.path().join("work"), &ExtractOptions::default()).unwrap();
        assert_eq!(ext.outpaint_169_count, 1);

        // Passing Colab HD folder (valid 16:9 outpaint matching 4x center + valid 4x RGBA transparent HUD)
        let good_dir = dir.path().join("colab_good");
        fs::create_dir_all(&good_dir).unwrap();
        for t in &ext.textures {
            if t.is_169_candidate {
                let mut wide = RgbaImage::from_pixel(1366, 768, Rgba([30, 60, 100, 255]));
                let center = image::imageops::resize(&cg_orig, 1024, 768, image::imageops::FilterType::Lanczos3);
                image::imageops::replace(&mut wide, &center, (1366 - 1024) / 2, 0);
                wide.save(good_dir.join(format!("{}.png", t.id))).unwrap();
            } else {
                let mut up = image::imageops::resize(&hud_orig, 64, 64, image::imageops::FilterType::Lanczos3);
                enforce_atst_cutoff(&mut up, DEFAULT_ATST_CUTOFF);
                bleed_alpha_rgb(&mut up, 6);
                up.save(good_dir.join(format!("{}.png", t.id))).unwrap();
            }
        }
        let ok_rep = audit_colab_hd_pack(&good_dir, &ext.textures).unwrap();
        assert!(ok_rep.passed, "expected good Colab pack to pass: {:?}", ok_rep.failing_items);

        // Failing Colab HD folder: 16:9 candidate missing expansion (only 1024x768) + HUD saved as opaque RGB8 (alpha lost!)
        let bad_dir = dir.path().join("colab_bad");
        fs::create_dir_all(&bad_dir).unwrap();
        for t in &ext.textures {
            if t.is_169_candidate {
                let not_wide = RgbaImage::from_pixel(1024, 768, Rgba([250, 10, 10, 255]));
                not_wide.save(bad_dir.join(format!("{}.png", t.id))).unwrap();
            } else {
                let rgb_only = RgbImage::from_pixel(64, 64, Rgb([240, 220, 100]));
                rgb_only.save(bad_dir.join(format!("{}.png", t.id))).unwrap();
            }
        }
        let bad_rep = audit_colab_hd_pack(&bad_dir, &ext.textures).unwrap();
        assert!(!bad_rep.passed);
        assert_eq!(bad_rep.failing_items.len(), 2);
    }

    #[test]
    fn lzss_rle_and_zlib_roundtrip_verified() {
        let sample = b"JACK HUNTER PS1 TEXTURE HEADER AAAAAAAAAAAAAAAAABBBBBBBBBBBBBBBB TEST 1234567890 JACK HUNTER!";
        for codec in ["lzss", "rle", "zlib"] {
            let enc = compress_and_verify_roundtrip(codec, sample).unwrap();
            let dec = decompress_by_name(codec, &enc).unwrap();
            assert_eq!(dec.as_slice(), sample, "codec {codec} failed roundtrip");
        }
    }

    #[test]
    fn clut_clustering_tiles_assembly_tier1_render_and_tsv_rounds_work() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();

        // Create two color variants (same silhouette: transparent bg + white/gold rectangle)
        let mut v1 = RgbaImage::from_pixel(64, 32, Rgba([0, 0, 0, 0]));
        let mut v2 = RgbaImage::from_pixel(64, 32, Rgba([0, 0, 0, 0]));
        for y in 8..24 {
            for x in 10..54 {
                v1.put_pixel(x, y, Rgba([240, 240, 240, 255]));
                v2.put_pixel(x, y, Rgba([240, 190, 60, 255]));
            }
        }
        v1.save(src.join("btn_normal.png")).unwrap();
        v2.save(src.join("btn_hover.png")).unwrap();

        // Create 2x1 tiled screen (`title_r0_c0.png`, `title_r0_c1.png`)
        let t0 = RgbaImage::from_pixel(32, 32, Rgba([30, 40, 90, 255]));
        let t1 = RgbaImage::from_pixel(32, 32, Rgba([90, 40, 30, 255]));
        t0.save(src.join("title_r0_c0.png")).unwrap();
        t1.save(src.join("title_r0_c1.png")).unwrap();

        let out_dir = dir.path().join("out");
        let rep = extract_textures(
            &src,
            &out_dir,
            &ExtractOptions {
                game_slug: "jh1".into(),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(rep.textures.len(), 4);
        assert_eq!(rep.tile_assemblies.len(), 1);
        assert_eq!(rep.tile_assemblies[0].width, 64);
        assert_eq!(rep.tile_assemblies[0].height, 32);
        // 2 color variants collapsed into 1 layout + 1 tiled layout = 2 total layouts!
        assert_eq!(rep.layouts.len(), 2);

        // Tier 1 pure-Rust render + RGBA hygiene + bleed_alpha_rgb
        let rendered = render_typography_tier1(
            &v1,
            &TypographySpec {
                text: "START".into(),
                clear_mode: ClearMode::Transparent,
                ..Default::default()
            },
        )
        .unwrap();
        let hyg = validate_rgba_hygiene(&rendered, true, true);
        assert!(hyg.valid, "hygiene issues: {:?}", hyg.issues);
        assert!(hyg.transparent_pixels > 0);
        assert_eq!(hyg.dark_halo_risk_pixels, 0);

        // Conference HTML + TSV round import (per-language isolation EN vs PT-BR)
        let mut layouts = rep.layouts.clone();
        let trans_png = out_dir.join("btn_en.png");
        rendered.save(&trans_png).unwrap();
        layouts[0].translated_path = Some(trans_png.to_string_lossy().into_owned());
        layouts[0]
            .translated_paths
            .insert(TargetLang::En, trans_png.to_string_lossy().into_owned());

        let html_path = out_dir.join("conferencia_r1.html");
        let (_, card_cnt) = generate_texture_conference_html(
            "Jack Hunter 1",
            "jh1",
            TargetLang::En,
            1,
            &layouts,
            false,
            &html_path,
        )
        .unwrap();
        assert_eq!(card_cnt, 2);
        let html = fs::read_to_string(&html_path).unwrap();
        assert!(html.contains("Exportar TSV"));
        assert!(html.contains("Montada (2 peças)"));

        let tsv_path = out_dir.join("r1.tsv");
        let hashes: Vec<_> =
            layouts.iter().map(|l| shown_image_hash(l, TargetLang::En).unwrap()).collect();
        assert!(html.contains(&format!(r#"data-img="{}""#, hashes[0])));
        let tsv = format!(
            "id\tlayout\tarquivo_rep\tvariantes\tstatus\tjustificativa\timagem\n{}\t{}\trep\t2\taprovado\t\t{}\n{}\t{}\trep2\t2\trecusado\tCentralizar título\t{}\n",
            layouts[0].id, layouts[0].key, hashes[0], layouts[1].id, layouts[1].key, hashes[1]
        );
        fs::write(&tsv_path, tsv).unwrap();

        // An approval given to an older image, or to another language, is not accepted.
        RgbaImage::new(8, 8).save(&trans_png).unwrap();
        let old = import_review_tsv(&tsv_path, TargetLang::En, &mut layouts.clone()).unwrap();
        assert_eq!((old.approved_count, old.ignored_rows.len()), (0, 1), "{:?}", old.ignored_rows);
        rendered.save(&trans_png).unwrap();
        let pt = import_review_tsv(&tsv_path, TargetLang::PtBr, &mut layouts.clone()).unwrap();
        assert_eq!(pt.approved_count, 0);

        let imp = import_review_tsv(&tsv_path, TargetLang::En, &mut layouts).unwrap();
        assert_eq!(imp.approved_count, 1);
        assert_eq!(imp.rejected_count, 1);
        assert_eq!(layouts[0].review_status_for(TargetLang::En), LayoutReviewStatus::Approved);
        assert_eq!(layouts[1].review_status_for(TargetLang::En), LayoutReviewStatus::Rejected);
        assert_eq!(
            layouts[1].previous_feedback_for(TargetLang::En),
            Some("Centralizar título")
        );

        // Dual-track export (Trilha A 1x + Trilha B 4x HD)
        let dual = export_dual_track(
            &layouts,
            &rep.textures,
            TargetLang::En,
            &out_dir.join("dual"),
            true,
        )
        .unwrap();
        assert_eq!(dual.layouts_exported, 1);
        assert_eq!(dual.skipped_unapproved, 1);
        assert!(!dual.track_a_files.is_empty());
        assert!(!dual.track_b_files.is_empty());
    }

    #[test]
    fn nanobanana_upscale_pack_despill_atst_uv_iou_clut_and_169_work() {
        use gt_core::{ChromaMode, TextureTypeId, UpscaleEngine};
        use std::collections::BTreeMap;

        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();

        // 1. Chroma conflict avoidance checks:
        //    - Green sprite must avoid Green chroma and pick Magenta!
        let mut green_icon = RgbaImage::from_pixel(32, 32, Rgba([0, 0, 0, 0]));
        for y in 6..26 {
            for x in 6..26 {
                green_icon.put_pixel(x, y, Rgba([10, 245, 10, 255]));
            }
        }
        assert_eq!(choose_chroma_mode(&[&green_icon]), ChromaMode::Magenta);

        //    - Pure white soft-alpha glow sprite picks Luma!
        let mut glow = RgbaImage::from_pixel(32, 32, Rgba([0, 0, 0, 0]));
        for y in 8..24 {
            for x in 8..24 {
                glow.put_pixel(x, y, Rgba([255, 255, 255, 140]));
            }
        }
        assert_eq!(choose_chroma_mode(&[&glow]), ChromaMode::Luma);

        // 2. Despill + strict ATST cutoff eliminates green bleed and leaves 0 pixels in alpha 1..19
        let mut red_icon = RgbaImage::from_pixel(32, 32, Rgba([0, 0, 0, 0]));
        for y in 6..26 {
            for x in 6..26 {
                red_icon.put_pixel(x, y, Rgba([220, 40, 40, 255]));
            }
        }
        let chroma_in = composite_on_chroma(&red_icon, ChromaMode::Green);
        // Simulate slight NB3 green spill on edge pixel
        let mut noisy = chroma_in.clone();
        noisy.put_pixel(5, 10, Rgba([20, 220, 20, 255]));
        let extracted = extract_rgba_clean(&noisy, ChromaMode::Green, DEFAULT_ATST_CUTOFF);
        assert_eq!(count_atst_noise(&extracted, DEFAULT_ATST_CUTOFF), 0);
        assert_eq!(extracted.get_pixel(0, 0)[3], 0);
        assert_eq!(extracted.get_pixel(16, 16)[3], 255);

        // 3. Multi-region CLUT propagation (Case B: gold border + blue core -> gold border + red core)
        let mut rep_gem = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        let mut var_gem = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        for y in 2..14 {
            for x in 2..14 {
                let border = x < 4 || x >= 12 || y < 4 || y >= 12;
                if border {
                    rep_gem.put_pixel(x, y, Rgba([220, 190, 60, 255]));
                    var_gem.put_pixel(x, y, Rgba([220, 190, 60, 255]));
                } else {
                    rep_gem.put_pixel(x, y, Rgba([30, 80, 230, 255])); // blue gem
                    var_gem.put_pixel(x, y, Rgba([230, 40, 40, 255])); // red gem
                }
            }
        }
        let rep_hd = image::imageops::resize(&rep_gem, 64, 64, image::imageops::FilterType::Nearest);
        let prop_hd = propagate_clut_variant(&rep_gem, &var_gem, &rep_hd);
        let center_px = prop_hd.get_pixel(32, 32);
        assert!(center_px[0] > center_px[2] + 60, "Case B CLUT should shift blue gem to red: {:?}", center_px);

        // 4. Full economical plan: 4 distinct 32x32 icons (pack into 1x 4x4 atlas!) + 1x 4:3 scene (T1-Wide) + 3D wall (Skip3D) + font (T8 TrueType)
        for i in 0..4u32 {
            let mut ic = RgbaImage::from_pixel(32, 32, Rgba([0, 0, 0, 0]));
            for y in (4 + i * 2)..(26 - i) {
                for x in (4 + i)..(28 - i * 2) {
                    ic.put_pixel(x, y, Rgba([220, (60 + i * 35) as u8, 40, 255]));
                }
            }
            ic.save(src.join(format!("icon_{i}.png"))).unwrap();
        }
        let cg = RgbaImage::from_pixel(256, 192, Rgba([60, 95, 160, 255]));
        cg.save(src.join("scene_castle.png")).unwrap();
        let wall3d = RgbaImage::from_pixel(128, 128, Rgba([110, 105, 100, 255]));
        wall3d.save(src.join("wall_stone_3d.png")).unwrap();
        let mut font = RgbaImage::from_pixel(128, 128, Rgba([0, 0, 0, 0]));
        for gy in 0..4u32 {
            for gx in 0..4u32 {
                for dy in 4..24 {
                    for dx in 6..22 {
                        font.put_pixel(gx * 32 + dx, gy * 32 + dy, Rgba([245, 245, 245, 255]));
                    }
                }
            }
        }
        font.save(src.join("font_kanji.png")).unwrap();

        let ext = extract_textures(
            &src,
            &dir.path().join("work"),
            &ExtractOptions {
                game_slug: "jh1".into(),
                ..Default::default()
            },
        )
        .unwrap();

        let mut layouts = ext.layouts.clone();
        let upscale_dir = dir.path().join("work").join("upscale");

        // Default target_runtime (`Emulator`) MUST keep 4:3 scene as T1Art (no 16:9 outpainting!).
        let emu_plan = build_upscale_plan(
            "Jack Hunter",
            "jh1",
            &[],
            &ext.textures,
            &mut layouts.clone(),
            &BTreeMap::new(),
            &upscale_dir.join("emu"),
            &UpscalePlanOptions::default(),
        )
        .unwrap();
        assert_eq!(emu_plan.target_runtime, gt_core::TargetRuntime::Emulator);
        assert!(
            emu_plan
                .classifications
                .iter()
                .all(|c| c.texture_type != TextureTypeId::T1Wide169),
            "default Emulator runtime must not emit T1-Wide 16:9 outpaints"
        );
        // Opaque 256x192 4:3 T1Art must pack into native 4:3 (1024x768) without black letterbox bars!
        let art_job = emu_plan
            .atlas_jobs
            .iter()
            .find(|j| j.texture_type == TextureTypeId::T1Art)
            .expect("expected T1Art job");
        assert_eq!(art_job.aspect_ratio.as_deref(), Some("4:3"));
        assert_eq!((art_job.canvas_w, art_job.canvas_h), (1024, 768));

        // Pilot sample selects strictly 1 representative per present NB3 type (1x T3 + 1x T1-Wide = 2 jobs!)
        let pilot = build_upscale_plan(
            "Jack Hunter",
            "jh1",
            &["hand-painted 90s anime".into()],
            &ext.textures,
            &mut layouts,
            &BTreeMap::new(),
            &upscale_dir.join("pilot"),
            &UpscalePlanOptions {
                pilot_only: true,
                target_runtime: gt_core::TargetRuntime::Recomp,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(pilot.nb3_atlas_jobs_total, 2, "pilot should pack 1x T3 + 1x T1-Wide");
        assert_eq!(pilot.skipped_3d_layouts, 1);
        assert_eq!(pilot.truetype_layouts, 1);

        // Full plan packs all 4 T3 icons into a SINGLE 4x4 1024x1024 atlas + 1 T1-Wide = 2 total NB3 calls for 7 textures (-71%+)!
        let plan = build_upscale_plan(
            "Jack Hunter",
            "jh1",
            &["hand-painted 90s anime".into()],
            &ext.textures,
            &mut layouts,
            &BTreeMap::new(),
            &upscale_dir.join("full"),
            &UpscalePlanOptions {
                target_runtime: gt_core::TargetRuntime::Recomp,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(plan.total_textures, 7);
        assert_eq!(plan.nb3_atlas_jobs_total, 2);
        assert!(plan.calls_saved_vs_naive_pct > 70.0);
        assert_eq!(plan.waves.len(), 1);
        let wave_py = fs::read_to_string(&plan.waves[0].workflow_script_path).unwrap();
        assert!(wave_py.contains("await parallel(batch, run_job)"));
        assert!(wave_py.contains("async def run_job"));
        assert!(wave_py.contains("PROGRESS_PATH"));
        assert!(wave_py.contains("except Exception"));
        assert!(wave_py.contains("image-generator"));
        assert!(!wave_py.contains("\nreturn "));

        let grid_job = plan
            .atlas_jobs
            .iter()
            .find(|j| j.grid_cols == 4 && j.grid_rows == 4)
            .expect("expected 4x4 packed atlas for 32x32 icons");
        assert_eq!(grid_job.cells.len(), 4);
        assert_eq!(grid_job.texture_type, TextureTypeId::T3SmallIcon);
        assert_eq!(grid_job.engine, UpscaleEngine::Nb3);

        // Simulate NB3 returning the 1024x1024 atlas input & unpack -> exact 128x128 4x cells, 0 ATST noise, IoU >= 0.95!
        let cells = unpack_and_qa_atlas(
            grid_job,
            std::path::Path::new(&grid_job.input_png),
            &mut layouts,
            &dir.path().join("trans"),
            &dir.path().join("prop"),
            &dir.path().join("uv_diff"),
        )
        .unwrap();
        assert_eq!(cells.len(), 4);
        for c in &cells {
            assert_eq!((c.width, c.height), (128, 128));
            assert_eq!(c.qa.atst_noise_pixels, 0);
            assert!(c.qa.uv_iou >= 0.95, "expected IoU >= 0.95, got {}", c.qa.uv_iou);
            assert_eq!(c.qa.status, "ok");
            assert!(std::path::Path::new(c.qa.uv_diff_path.as_deref().unwrap()).exists());
        }

        // Unpack 16:9 widescreen job: raw input still has solid mask bars -> MUST trigger mask_residue alert!
        let wide_job = plan
            .atlas_jobs
            .iter()
            .find(|j| j.texture_type == TextureTypeId::T1Wide169)
            .expect("expected T1-Wide 16:9 job");
        assert!(wide_job.mask_mode.is_some(), "16:9 input must use a solid zero-conflict mask");
        let wcells_raw = unpack_and_qa_atlas(
            wide_job,
            std::path::Path::new(&wide_job.input_png),
            &mut layouts.clone(),
            &dir.path().join("trans_raw"),
            &dir.path().join("prop_raw"),
            &dir.path().join("uv_diff_raw"),
        )
        .unwrap();
        assert!(wcells_raw[0].qa.mask_residue_px > 0);
        assert_eq!(wcells_raw[0].qa.status, "alert");

        // Completed 16:9 output (mask strips cleanly filled) -> ok + Trilha B/C preserve 16:9 while Trilha A crops 4:3!
        let clean_wide_path = dir.path().join("clean_wide.png");
        RgbaImage::from_pixel(wide_job.canvas_w, wide_job.canvas_h, Rgba([60, 95, 160, 255]))
            .save(&clean_wide_path)
            .unwrap();
        let wcells = unpack_and_qa_atlas(
            wide_job,
            &clean_wide_path,
            &mut layouts,
            &dir.path().join("trans"),
            &dir.path().join("prop"),
            &dir.path().join("uv_diff"),
        )
        .unwrap();
        assert_eq!(wcells.len(), 1);
        assert_eq!(wcells[0].qa.mask_residue_px, 0);
        assert_eq!(wcells[0].qa.status, "ok");
        assert!(wcells[0].width > 256 * 4);
        assert_eq!(wcells[0].height, 192 * 4);
        assert!(wcells[0].qa.center_mad_169.unwrap() <= 3.0);

        for l in &mut layouts {
            l.review_status = LayoutReviewStatus::Approved;
            l.review_status_by_lang
                .insert(TargetLang::En, LayoutReviewStatus::Approved);
        }
        let dual = export_dual_track(
            &layouts,
            &ext.textures,
            TargetLang::En,
            &dir.path().join("dual_wide"),
            true,
        )
        .unwrap();
        let wide_b = dual
            .track_b_files
            .iter()
            .find(|p| p.contains("scene_castle"))
            .expect("missing 16:9 Trilha B file");
        let (bw, bh) = image::image_dimensions(wide_b).unwrap();
        assert!(bw > 1024 && bh == 768, "Trilha B must preserve 16:9 HD ({bw}x{bh})");
        let wide_a = dual
            .track_a_files
            .iter()
            .find(|p| p.contains("scene_castle"))
            .expect("missing 4:3 Trilha A file");
        assert_eq!(image::image_dimensions(wide_a).unwrap(), (256, 192));
    }

    fn make_raw_tim_8bpp(
        vx: u16,
        vy: u16,
        w: u16,
        h: u16,
        fill_idx: u8,
        clut_rgb555: Option<&[u16]>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0x0000_0010u32.to_le_bytes());
        let has_clut = clut_rgb555.is_some();
        out.extend_from_slice(&(if has_clut { 0x09u32 } else { 0x01u32 }).to_le_bytes());
        if let Some(pal) = clut_rgb555 {
            let bnum = 12u32 + (pal.len() as u32) * 2;
            out.extend_from_slice(&bnum.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&480u16.to_le_bytes());
            out.extend_from_slice(&(pal.len() as u16).to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            for &c in pal {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        let raw_w = w / 2;
        let img_bnum = 12u32 + (raw_w as u32) * (h as u32) * 2;
        out.extend_from_slice(&img_bnum.to_le_bytes());
        out.extend_from_slice(&vx.to_le_bytes());
        out.extend_from_slice(&vy.to_le_bytes());
        out.extend_from_slice(&raw_w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.resize(out.len() + (raw_w as usize) * (h as usize) * 2, fill_idx);
        out
    }

    #[test]
    fn vram_strip_assembly_sibling_clut_subrect_flip_and_sprite_separation_work() {
        use gt_core::{TextureTypeId, UpscaleEngine};
        use std::collections::BTreeMap;

        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        let slot_dir = src.join("slot_3610");
        let spr_dir = src.join("sprites");
        fs::create_dir_all(&slot_dir).unwrap();
        fs::create_dir_all(&spr_dir).unwrap();

        // 1) Multi-part TIM VRAM vertical stack inside `slot_3610`: top has CLUT (index 1 -> pure red 0x001F),
        //    bottom omits its CLUT block (flags=0x01) and stacks right below at y=16!
        let mut pal = vec![0u16; 256];
        pal[1] = 0x001F; // bright red ABGR1555
        let tim_top = make_raw_tim_8bpp(384, 0, 16, 16, 1, Some(&pal));
        let tim_bot = make_raw_tim_8bpp(384, 16, 16, 8, 1, None);
        fs::write(slot_dir.join("00_bg.tim"), &tim_top).unwrap();
        fs::write(slot_dir.join("01_bg.tim"), &tim_bot).unwrap();

        // 2) Sub-rect & flipped piece assembly via `tiles.toml` (symmetrical portrait sheet -> full head)
        let mut sheet = RgbaImage::from_pixel(32, 16, Rgba([0, 0, 0, 0]));
        for y in 0..16 {
            for x in 0..16 {
                sheet.put_pixel(x, y, Rgba([40, 180, 240, 255]));
            }
        }
        sheet.save(src.join("portrait_parts.png")).unwrap();
        let tiles_toml = dir.path().join("tiles.toml");
        fs::write(
            &tiles_toml,
            "[[groups]]\ngroup_id = \"portrait_full\"\nwidth = 32\nheight = 16\n[[groups.slices]]\npattern = \"portrait_parts.png\"\nsrc_x = 0\nsrc_y = 0\nsrc_w = 16\nsrc_h = 16\nx = 0\ny = 0\n[[groups.slices]]\npattern = \"portrait_parts.png\"\nsrc_x = 0\nsrc_y = 0\nsrc_w = 16\nsrc_h = 16\nx = 16\ny = 0\nflip_x = true\n",
        )
        .unwrap();

        // 3) Sprite isolated cleanly from upscale
        let mut spr = RgbaImage::from_pixel(32, 32, Rgba([0, 0, 0, 0]));
        for y in 4..28 {
            for x in 8..24 {
                spr.put_pixel(x, y, Rgba([240, 220, 40, 255]));
            }
        }
        spr.save(spr_dir.join("hero_battle.png")).unwrap();

        let work = dir.path().join("work");
        let ext = extract_textures(
            &src,
            &work,
            &ExtractOptions {
                game_slug: "vp".into(),
                tiles_config: Some(tiles_toml),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(ext.tile_assemblies.len(), 2);
        let vram_asm = ext
            .tile_assemblies
            .iter()
            .find(|a| a.group_id.contains("vram_slot_3610"))
            .expect("expected VRAM stack assembly");
        assert_eq!((vram_asm.width, vram_asm.height), (16, 24));
        let assembled_img = image::open(&vram_asm.assembled_orig_path).unwrap().to_rgba8();
        // Bottom half (y=20) inherited sibling CLUT red instead of grayscale!
        assert!(assembled_img.get_pixel(4, 20)[0] > 230 && assembled_img.get_pixel(4, 20)[1] < 20);

        let port_asm = ext
            .tile_assemblies
            .iter()
            .find(|a| a.group_id == "portrait_full")
            .expect("expected subrect portrait assembly");
        let resliced = reslice_tiles(
            &image::open(&port_asm.assembled_orig_path).unwrap().to_rgba8(),
            port_asm,
            2,
        )
        .unwrap();
        assert_eq!(resliced.len(), 1);
        assert_eq!(resliced[0].1.dimensions(), (64, 32));

        let mut layouts = ext.layouts.clone();
        let cls_rep = classify_and_separate_textures(
            &ext.textures,
            &mut layouts,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &work.join("classified"),
        )
        .unwrap();
        assert_eq!(cls_rep.sprites_separated, 1);
        assert_eq!(cls_rep.upscale_candidates, 2);
        assert!(layouts.iter().any(|l| {
            l.texture_type == TextureTypeId::Sprite && l.upscale_engine == UpscaleEngine::SkipSprite
        }));
        let spr_folder = std::path::Path::new(&cls_rep.folders["05_sprites_separados"]);
        assert_eq!(fs::read_dir(spr_folder).unwrap().count(), 1);

        // Upscale plan skips sprites by default, includes them only when `include_sprites: true`.
        let skip_plan = build_upscale_plan(
            "VP",
            "vp",
            &[],
            &ext.textures,
            &mut layouts.clone(),
            &BTreeMap::new(),
            &work.join("up_no_spr"),
            &UpscalePlanOptions::default(),
        )
        .unwrap();
        assert_eq!(skip_plan.sprites_layouts, 1);
        assert_eq!(skip_plan.nb3_layouts, 2);

        let inc_plan = build_upscale_plan(
            "VP",
            "vp",
            &[],
            &ext.textures,
            &mut layouts,
            &BTreeMap::new(),
            &work.join("up_with_spr"),
            &UpscalePlanOptions {
                include_sprites: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(inc_plan.sprites_layouts, 0);
        assert_eq!(inc_plan.nb3_layouts, 3);
    }

    #[test]
    fn horizontal_vram_named_strips_multi_group_subrects_and_locked_classification_work() {
        use gt_core::{LayoutReviewStatus, TargetLang, TextureTypeId, UpscaleEngine};
        use std::collections::BTreeMap;

        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        let hz_dir = src.join("stage_hz");
        let menu_dir = src.join("menu");
        let battle_dir = src.join("battle");
        fs::create_dir_all(&hz_dir).unwrap();
        fs::create_dir_all(&menu_dir).unwrap();
        fs::create_dir_all(&battle_dir).unwrap();

        // 1) Horizontal contiguous VRAM 8bpp pair (width=16 -> stride = 8 VRAM words: x=0 and x=8 at y=0)
        let mut pal = vec![0u16; 256];
        pal[1] = 0x7C00; // bright blue ABGR1555
        fs::write(hz_dir.join("00_left.tim"), make_raw_tim_8bpp(0, 0, 16, 16, 1, Some(&pal))).unwrap();
        fs::write(hz_dir.join("01_right.tim"), make_raw_tim_8bpp(8, 0, 16, 16, 1, None)).unwrap();

        // 2) Named strips with colliding filenames in different subdirs (`menu/bg_top/bot`, `battle/bg_L/R`)
        RgbaImage::from_pixel(16, 8, Rgba([200, 40, 40, 255])).save(menu_dir.join("bg_top.png")).unwrap();
        RgbaImage::from_pixel(16, 8, Rgba([220, 60, 60, 255])).save(menu_dir.join("bg_bot.png")).unwrap();
        RgbaImage::from_pixel(8, 16, Rgba([40, 200, 40, 255])).save(battle_dir.join("bg_L.png")).unwrap();
        RgbaImage::from_pixel(8, 16, Rgba([60, 220, 60, 255])).save(battle_dir.join("bg_R.png")).unwrap();

        // 3) Multiple `[[groups]]` slicing different subrects of the SAME sheet
        let mut sheet = RgbaImage::from_pixel(32, 32, Rgba([10, 10, 10, 255]));
        for y in 0..16 {
            for x in 0..16 {
                sheet.put_pixel(x, y, Rgba([240, 200, 50, 255]));
                sheet.put_pixel(x + 16, y + 16, Rgba([50, 200, 240, 255]));
            }
        }
        sheet.save(src.join("shared_sheet.png")).unwrap();
        let tiles_toml = dir.path().join("tiles_multi.toml");
        fs::write(
            &tiles_toml,
            "[[groups]]\ngroup_id = \"grp_a\"\nwidth = 16\nheight = 16\n[[groups.slices]]\npattern = \"shared_sheet.png\"\nsrc_x = 0\nsrc_y = 0\nsrc_w = 16\nsrc_h = 16\nx = 0\ny = 0\n[[groups.slices]]\npattern = \"shared_sheet.png\"\nsrc_x = 0\nsrc_y = 0\nsrc_w = 16\nsrc_h = 16\nx = 0\ny = 0\n[[groups]]\ngroup_id = \"grp_b\"\nwidth = 16\nheight = 16\n[[groups.slices]]\npattern = \"shared_sheet.png\"\nsrc_x = 16\nsrc_y = 16\nsrc_w = 16\nsrc_h = 16\nx = 0\ny = 0\n[[groups.slices]]\npattern = \"shared_sheet.png\"\nsrc_x = 16\nsrc_y = 16\nsrc_w = 16\nsrc_h = 16\nx = 0\ny = 0\n",
        )
        .unwrap();

        // 4) Carved UI texture at hex offset `@0x100120` must NOT be misclassified as a sprite!
        RgbaImage::from_pixel(64, 64, Rgba([20, 40, 80, 0])).save(src.join("ui_panel@0x100120.png")).unwrap();
        // 5) Folder named `backgrounds/` must NOT false-match `"ground"` in 3D heuristic!
        let bg_dir = src.join("backgrounds");
        fs::create_dir_all(&bg_dir).unwrap();
        RgbaImage::from_pixel(64, 64, Rgba([120, 90, 60, 255])).save(bg_dir.join("room_01.png")).unwrap();

        let work = dir.path().join("work");
        let ext = extract_textures(
            &src,
            &work,
            &ExtractOptions {
                game_slug: "test".into(),
                tiles_config: Some(tiles_toml),
                ..Default::default()
            },
        )
        .unwrap();

        // Expect: 1 horizontal VRAM (32x16), 2 separate folder named strips (16x16 & 16x16), and BOTH grp_a + grp_b!
        assert_eq!(ext.tile_assemblies.len(), 5);
        assert!(ext.tile_assemblies.iter().any(|a| a.group_id.contains("stage_hz") && a.width == 32 && a.height == 16));
        assert!(ext.tile_assemblies.iter().any(|a| a.group_id.contains("menu_v_bg") && a.width == 16 && a.height == 16));
        assert!(ext.tile_assemblies.iter().any(|a| a.group_id.contains("battle_h_bg") && a.width == 16 && a.height == 16));
        assert!(ext.layouts.iter().any(|l| l.tile_assembly.as_ref().map(|t| t.group_id == "grp_a").unwrap_or(false)));
        assert!(ext.layouts.iter().any(|l| l.tile_assembly.as_ref().map(|t| t.group_id == "grp_b").unwrap_or(false)));

        let mut layouts = ext.layouts.clone();
        let ui_key = layouts
            .iter()
            .find(|l| l.description.contains("ui_panel@0x100120"))
            .unwrap()
            .key
            .clone();
        let cls_before = classify_and_separate_textures(
            &ext.textures,
            &mut layouts,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &work.join("cls1"),
        )
        .unwrap();
        assert_eq!(cls_before.sprites_separated, 0, "@0x100120 carved UI must not match sprite tag heuristic");
        assert_eq!(cls_before.skipped_3d_layouts, 0, "backgrounds/ folder must not false-match ground 3D heuristic");

        // Lock classification via tex_classify override and ensure build_upscale_plan preserves it!
        let mut tov = BTreeMap::new();
        tov.insert(ui_key.clone(), TextureTypeId::T2UiFrame);
        let mut eov = BTreeMap::new();
        eov.insert(ui_key.clone(), UpscaleEngine::SkipSprite);
        classify_and_separate_textures(&ext.textures, &mut layouts, &tov, &eov, &work.join("cls2")).unwrap();
        assert_eq!(layouts.iter().find(|l| l.key == ui_key).unwrap().upscale_engine, UpscaleEngine::SkipSprite);

        build_upscale_plan(
            "Test",
            "test",
            &[],
            &ext.textures,
            &mut layouts,
            &BTreeMap::new(),
            &work.join("up"),
            &UpscalePlanOptions::default(),
        )
        .unwrap();
        assert_eq!(
            layouts.iter().find(|l| l.key == ui_key).unwrap().upscale_engine,
            UpscaleEngine::SkipSprite,
            "locked tex_classify override must persist through build_upscale_plan"
        );

        // Dual-track export over both sub-rect groups on `shared_sheet.png` merges both rectangles cleanly!
        for l in &mut layouts {
            if let Some(ref ts) = l.tile_assembly
                && (ts.group_id == "grp_a" || ts.group_id == "grp_b")
            {
                let outp = work.join(format!("{}.png", ts.group_id));
                let fill = if ts.group_id == "grp_a" { Rgba([255, 0, 0, 255]) } else { Rgba([0, 255, 0, 255]) };
                RgbaImage::from_pixel(16, 16, fill).save(&outp).unwrap();
                l.translated_paths.insert(TargetLang::En, outp.to_string_lossy().into_owned());
                l.review_status_by_lang.insert(TargetLang::En, LayoutReviewStatus::Approved);
            }
        }
        let dual = export_dual_track(&layouts, &ext.textures, TargetLang::En, &work.join("dual"), true).unwrap();
        assert_eq!(dual.layouts_exported, 2);
        let sheet_out = image::open(dual.track_a_files.iter().find(|p| p.contains("shared_sheet")).unwrap()).unwrap().to_rgba8();
        assert_eq!(*sheet_out.get_pixel(4, 4), Rgba([255, 0, 0, 255]));
        assert_eq!(*sheet_out.get_pixel(20, 20), Rgba([0, 255, 0, 255]));

        // Alpha-aware semantic classification: backgrounds/portraits with alpha stay T1Art,
        // battle_stages/field_tile_atlases route to Skip3d, credits route to TrueType,
        // and opaque UI plates stay T2UiFrame.
        let mut tex_bg = ext.textures[0].clone();
        tex_bg.source_path = "backgrounds/field_scenes/castle_window.png".into();
        let mut lyt_bg = layouts[0].clone();
        lyt_bg.key = "lyt_bg".into();
        lyt_bg.description = tex_bg.source_path.clone();
        lyt_bg.has_alpha = true;
        lyt_bg.is_169_outpaint = false;
        lyt_bg.source_text.clear();
        lyt_bg.tile_assembly = None;
        lyt_bg.width = 320;
        lyt_bg.height = 240;
        assert_eq!(classify_layout_auto(&lyt_bg, Some(&tex_bg)).0, TextureTypeId::T1Art);

        // Opaque 256x192 portrait (`is_169_candidate=true`) must stay T1Art (no fake 16:9 wings).
        let mut tex_port = tex_bg.clone();
        tex_port.source_path = "art/portraits/slot_4805.tim".into();
        tex_port.is_169_candidate = true;
        let mut lyt_port = lyt_bg.clone();
        lyt_port.has_alpha = false;
        lyt_port.is_169_outpaint = true;
        lyt_port.description = tex_port.source_path.clone();
        assert_eq!(classify_layout_auto(&lyt_port, Some(&tex_port)).0, TextureTypeId::T1Art);

        let mut tex_stage = tex_bg.clone();
        tex_stage.source_path = "stages_3d/battle_stages/slot_1100.tim".into();
        let mut lyt_stage = lyt_bg.clone();
        lyt_stage.description = tex_stage.source_path.clone();
        assert_eq!(classify_layout_auto(&lyt_stage, Some(&tex_stage)).0, TextureTypeId::Skip3d);

        // Sword icon inside `ui/icons/` must NOT hit generic 3D `sword` filter.
        let mut tex_sword_ui = tex_bg.clone();
        tex_sword_ui.source_path = "ui/icons/sword_01.tim".into();
        let mut lyt_sword_ui = lyt_bg.clone();
        lyt_sword_ui.description = tex_sword_ui.source_path.clone();
        lyt_sword_ui.width = 32;
        lyt_sword_ui.height = 32;
        assert_eq!(classify_layout_auto(&lyt_sword_ui, Some(&tex_sword_ui)).0, TextureTypeId::T3SmallIcon);

        let mut tex_cred = tex_bg.clone();
        tex_cred.source_path = "ui\\credits\\slot_3633.tim".into();
        let mut lyt_cred = lyt_bg.clone();
        lyt_cred.description = tex_cred.source_path.clone();
        assert_eq!(classify_layout_auto(&lyt_cred, Some(&tex_cred)).0, TextureTypeId::T7ProseCalligraphy);

        // Opaque 4:3 UI plate (`is_169_outpaint=true`) must stay T2UiFrame, not T1Wide169,
        // and its NB3 prompt must not ask for flat chroma extraction when opaque.
        let mut tex_ui_opaque = tex_bg.clone();
        tex_ui_opaque.source_path = "ui/interface/start_menu_panel.tim".into();
        tex_ui_opaque.is_169_candidate = true;
        let mut lyt_ui_opaque = lyt_bg.clone();
        lyt_ui_opaque.has_alpha = false;
        lyt_ui_opaque.is_169_outpaint = true;
        lyt_ui_opaque.texture_type = TextureTypeId::T2UiFrame;
        lyt_ui_opaque.description = tex_ui_opaque.source_path.clone();
        assert_eq!(classify_layout_auto(&lyt_ui_opaque, Some(&tex_ui_opaque)).0, TextureTypeId::T2UiFrame);
        let ui_prompt = build_upscale_prompt(
            "Test",
            TextureTypeId::T2UiFrame,
            1,
            1,
            gt_core::ChromaMode::Opaque,
            TargetLang::En,
            &[],
            &[0],
            &[lyt_ui_opaque],
            std::path::Path::new("ui.png"),
        );
        assert!(!ui_prompt.contains("CHROMA"), "opaque T2 prompt must not demand chroma extraction");

        let wide_prompt = build_upscale_prompt(
            "Test",
            TextureTypeId::T1Wide169,
            1,
            1,
            gt_core::ChromaMode::Opaque,
            TargetLang::En,
            &[],
            &[0],
            &[lyt_bg],
            std::path::Path::new("scene_169.png"),
        );
        assert!(
            wide_prompt.contains("walkable area") && wide_prompt.contains("dead-ends"),
            "16:9 outpainting prompt must enforce original walkable space and exit/dead-end bounds"
        );
    }

    #[test]
    fn refinements_edge_despill_oklab_lock_anchor_macro_tiles_sdf_and_tiled_169_work() {
        use gt_core::{
            ChromaMode, ColorLockMode, LayoutReviewStatus, TargetLang, TargetRuntime,
            TextureTypeId, TileReusePolicy, UpscaleEngine,
        };
        use std::collections::BTreeMap;

        let dir = tempdir().unwrap();

        // 1. Edge-only despill preserves interior olive-green RGB while still removing #00FF00 background!
        let mut olive = RgbaImage::from_pixel(20, 20, Rgba([0, 255, 0, 255]));
        for y in 4..16 {
            for x in 4..16 {
                olive.put_pixel(x, y, Rgba([80, 118, 60, 255]));
            }
        }
        let cleaned = extract_rgba_clean(&olive, ChromaMode::Green, DEFAULT_ATST_CUTOFF);
        assert_eq!(cleaned.get_pixel(0, 0)[3], 0);
        assert_eq!(*cleaned.get_pixel(10, 10), Rgba([80, 118, 60, 255]), "interior green must not be desaturated");

        // 2. OKLab Wavelet color lock restores drifted dark charcoal-blue back to original!
        let orig_dark = RgbaImage::from_pixel(32, 32, Rgba([40, 50, 75, 255]));
        let drifted_warm = RgbaImage::from_pixel(128, 128, Rgba([160, 125, 85, 255]));
        let (locked, cqa) = apply_color_lock(
            &orig_dark,
            &drifted_warm,
            ColorLockMode::Wavelet,
            false,
            4,
            false,
            0,
            0,
            DEFAULT_ATST_CUTOFF,
        );
        assert!(cqa.applied);
        assert!(cqa.delta_e_raw > 20.0);
        assert!(cqa.delta_e < 4.0, "color lock should crush drift: got ΔE={}", cqa.delta_e);
        assert!(locked.get_pixel(64, 64)[2] > locked.get_pixel(64, 64)[0]);

        // 3. SAD shift alignment catches a (+3, -2) offset inside a padded canvas.
        let mut pat = RgbaImage::from_pixel(32, 32, Rgba([10, 10, 10, 255]));
        for y in 10..22 {
            for x in 10..22 {
                pat.put_pixel(x, y, Rgba([240, 200, 60, 255]));
            }
        }
        let mut padded = RgbaImage::from_pixel(64, 64, Rgba([10, 10, 10, 255]));
        image::imageops::replace(&mut padded, &pat, 16 + 3, 16 - 2);
        let (_, dx, dy) = detect_shift_and_crop(&pat, &padded, 16, 16, 32, 32, 6, false);
        assert_eq!((dx, dy), (3, -2));

        // 4. Series packing + approved STYLE ANCHOR for T4 buttons (`Strip2x4`!) + per-cell mapping
        let btn_src = dir.path().join("btns");
        fs::create_dir_all(&btn_src).unwrap();
        for i in 0..4u32 {
            let mut b = RgbaImage::from_pixel(128, 48, Rgba([0, 0, 0, 0]));
            for y in 4..44 {
                for x in (6 + i * 2)..(120 - i) {
                    b.put_pixel(x, y, Rgba([45, 50, 65, 255]));
                }
            }
            b.save(btn_src.join(format!("floor_B{i}F.png"))).unwrap();
        }
        let bext = extract_textures(&btn_src, &dir.path().join("bwork"), &ExtractOptions::default()).unwrap();
        let mut blayouts = bext.layouts.clone();
        blayouts.sort_by(|a, b| a.description.cmp(&b.description));
        let anchor_png = dir.path().join("approved_b0.png");
        RgbaImage::from_pixel(256, 96, Rgba([45, 50, 65, 255])).save(&anchor_png).unwrap();
        for (i, l) in blayouts.iter_mut().enumerate() {
            l.source_text = format!("地下{i}階");
            l.translated_en = Some(format!("B{i}F"));
            l.texture_type = TextureTypeId::T4UiButtonsText;
            l.upscale_engine = UpscaleEngine::Nb3Translated;
            if i == 0 {
                l.review_status_by_lang.insert(TargetLang::En, LayoutReviewStatus::Approved);
                l.translated_paths.insert(TargetLang::En, anchor_png.to_string_lossy().into_owned());
            }
        }
        let bplan = build_upscale_plan(
            "Test",
            "t",
            &[],
            &bext.textures,
            &mut blayouts,
            &BTreeMap::new(),
            &dir.path().join("bup"),
            &UpscalePlanOptions::default(),
        )
        .unwrap();
        assert_eq!(bplan.nb3_atlas_jobs_total, 1, "all 3 remaining T4 buttons must pack together");
        let bj = &bplan.atlas_jobs[0];
        assert_eq!((bj.grid_cols, bj.grid_rows), (2, 4));
        assert!(bj.cells[0].is_anchor, "slot 0 must be the approved STYLE ANCHOR");
        assert!(bj.prompt.contains("STYLE ANCHOR"));
        assert!(bj.prompt.contains("Replace \"地下1階\" with \"B1F\""));
        assert!(bj.prompt.contains("PALETTE LOCK"));
        let b_ing = unpack_and_qa_atlas(
            bj,
            std::path::Path::new(&bj.input_png),
            &mut blayouts,
            &dir.path().join("btrans"),
            &dir.path().join("bprop"),
            &dir.path().join("buv"),
        )
        .unwrap();
        assert_eq!(b_ing.len(), 3, "anchor cell must be skipped on ingest");

        // 5. Macro-tiling for an 800x400 scene (`max_single_shot_1x=512, overlap=64`) -> 2 parts -> stitches to 1600x800
        let msrc = dir.path().join("macro");
        fs::create_dir_all(&msrc).unwrap();
        RgbaImage::from_pixel(800, 400, Rgba([70, 100, 130, 255])).save(msrc.join("scroll_bg.png")).unwrap();
        let mext = extract_textures(&msrc, &dir.path().join("mwork"), &ExtractOptions::default()).unwrap();
        let mut mlayouts = mext.layouts.clone();
        let mplan = build_upscale_plan(
            "Test",
            "t",
            &[],
            &mext.textures,
            &mut mlayouts,
            &BTreeMap::new(),
            &dir.path().join("mup"),
            &UpscalePlanOptions {
                scale: 2,
                max_single_shot_1x: 512,
                macro_overlap_1x: 64,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(mplan.macro_tile_jobs, 2);
        let r0 = unpack_and_qa_atlas(
            &mplan.atlas_jobs[0],
            std::path::Path::new(&mplan.atlas_jobs[0].input_png),
            &mut mlayouts,
            &dir.path().join("mtrans"),
            &dir.path().join("mprop"),
            &dir.path().join("muv"),
        )
        .unwrap();
        assert_eq!(r0[0].qa.status, "pending_macro_1/2");
        let r1 = unpack_and_qa_atlas(
            &mplan.atlas_jobs[1],
            std::path::Path::new(&mplan.atlas_jobs[1].input_png),
            &mut mlayouts,
            &dir.path().join("mtrans"),
            &dir.path().join("mprop"),
            &dir.path().join("muv"),
        )
        .unwrap();
        assert_eq!((r1[0].width, r1[0].height), (1600, 800));
        assert!(r1[0].qa.seam_jump.unwrap() <= 1.2);

        // 6. 2D VRAM 2x2 stitching + TSV map with rotation=90 + probe_uniform_grid + tiled 16:9 export (NO squash!)
        let vsrc = dir.path().join("vram2d");
        fs::create_dir_all(&vsrc).unwrap();
        let mut pal = vec![0u16; 256];
        pal[1] = 0x03E0;
        for gy in 0..2u16 {
            for gx in 0..2u16 {
                let tim = make_raw_tim_8bpp(gx * 8, gy * 16, 16, 16, 1, Some(&pal));
                fs::write(vsrc.join(format!("t_{gy}_{gx}.tim")), &tim).unwrap();
            }
        }
        let vext = extract_textures(&vsrc, &dir.path().join("vwork"), &ExtractOptions::default()).unwrap();
        assert_eq!(vext.tile_assemblies.len(), 1, "2x2 VRAM tiles must stitch into 1 2D assembly");
        assert_eq!((vext.tile_assemblies[0].width, vext.tile_assemblies[0].height), (32, 32));

        // TSV + rotate_deg=90 roundtrip & tiled 16:9 export -> Trilha B stays exact 4:3 (128x96 per tile), Trilha C has full 16:9!
        let tsrc = dir.path().join("tsv_scene");
        fs::create_dir_all(&tsrc).unwrap();
        let mut left_tile = RgbaImage::from_pixel(160, 240, Rgba([200, 40, 40, 255]));
        left_tile.put_pixel(10, 20, Rgba([250, 250, 250, 255]));
        let right_tile = RgbaImage::from_pixel(160, 240, Rgba([40, 200, 40, 255]));
        left_tile.save(tsrc.join("p0.png")).unwrap();
        right_tile.save(tsrc.join("p1.png")).unwrap();
        let tsv_map = dir.path().join("scene.tsv");
        fs::write(&tsv_map, "group\tfile\tx\ty\nroom1\tp0.png\t0\t0\nroom1\tp1.png\t160\t0\n").unwrap();
        let text = extract_textures(
            &tsrc,
            &dir.path().join("twork"),
            &ExtractOptions {
                tiles_config: Some(tsv_map),
                ..Default::default()
            },
        )
        .unwrap();
        let mut tlyts = text.layouts.clone();
        // Fake 2x 16:9 outpainted assembled scene (wide_w=428, anchor_x=54 -> 2x = 856x480)
        // Paint left/right wings blue, center-left red, center-right green!
        let mut wide2x = RgbaImage::from_pixel(856, 480, Rgba([30, 30, 200, 255]));
        for y in 0..480 {
            for x in 0..320 {
                wide2x.put_pixel(108 + x, y, Rgba([200, 40, 40, 255]));
                wide2x.put_pixel(108 + 320 + x, y, Rgba([40, 200, 40, 255]));
            }
        }
        let wide_p = dir.path().join("room1_wide2x.png");
        wide2x.save(&wide_p).unwrap();
        tlyts[0].is_169_outpaint = true;
        tlyts[0].wide_w = 428;
        tlyts[0].anchor_x = 54;
        tlyts[0].translated_paths.insert(TargetLang::En, wide_p.to_string_lossy().into_owned());
        tlyts[0].review_status_by_lang.insert(TargetLang::En, LayoutReviewStatus::Approved);
        let texp = export_dual_track_with_opts(
            &tlyts,
            &text.textures,
            TargetLang::En,
            &dir.path().join("texp"),
            true,
            ExportOptions {
                target_runtime: TargetRuntime::Recomp,
                scale: 2,
                reuse_policy: TileReusePolicy::WarnFirst,
                preserve_tree: false,
            },
        )
        .unwrap();
        assert!(texp.recomp_manifest_path.is_some());
        assert!(!texp.track_c_files.is_empty());
        let p0_hd = texp.track_b_files.iter().find(|p| p.contains("p0")).unwrap();
        let p0_im = image::open(p0_hd).unwrap().to_rgba8();
        assert_eq!(p0_im.dimensions(), (320, 480));
        // Far-left pixel (x=2) MUST be red (NOT blue wing from squashing 16:9 into 4:3!).
        assert!(p0_im.get_pixel(2, 240)[0] > 180 && p0_im.get_pixel(2, 240)[2] < 60);

        // 7. SDF bitmap font 4x + preset TOML + TrueType grid
        let mut glyph = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        for y in 3..13 {
            for x in 6..10 {
                glyph.put_pixel(x, y, Rgba([255, 240, 200, 255]));
            }
        }
        let sdf = upscale_bitmap_font_sdf(&glyph, 4);
        assert_eq!(sdf.dimensions(), (64, 64));
        assert_eq!(count_atst_noise(&sdf, DEFAULT_ATST_CUTOFF), 0);
        assert!(sdf.get_pixel(32, 32)[3] > 240);

        let preset_toml = dir.path().join("font_presets.toml");
        fs::write(&preset_toml, "[presets.hud]\nfixed_font_px = 40.0\noutline_px = 2\n").unwrap();
        let pspec = load_font_preset(&preset_toml, "hud").unwrap();
        assert_eq!(pspec.fixed_font_px, Some(40.0));
        let fgrid = render_truetype_font_grid("AÁÇ", 3, 1, 48, 48, &pspec).unwrap();
        assert_eq!(fgrid.dimensions(), (144, 48));

        // 8. Rotation 90 + preserve_alpha + TileReusePolicy::Error/Average + probe_uniform_grid
        let rsrc = dir.path().join("rot");
        fs::create_dir_all(&rsrc).unwrap();
        let mut rtile = RgbaImage::from_pixel(4, 8, Rgba([0, 0, 0, 0]));
        rtile.put_pixel(0, 0, Rgba([255, 10, 10, 255]));
        rtile.put_pixel(3, 7, Rgba([10, 255, 10, 255]));
        rtile.save(rsrc.join("r0.png")).unwrap();
        let rtsv = dir.path().join("rot.tsv");
        fs::write(
            &rtsv,
            "group\tfile\tx\ty\tsrc_x\tsrc_y\tsrc_w\tsrc_h\tflip_x\tflip_y\trot\tlayer\tanim\tpreserve_alpha\tz\n\
             rg\tr0.png\t0\t0\t0\t0\t0\t0\t0\t0\t90\t1\t-\t1\t0\n\
             rg\tr0.png\t8\t0\t0\t0\t0\t0\t0\t0\t90\t1\t-\t1\t0\n",
        )
        .unwrap();
        let rext = extract_textures(
            &rsrc,
            &dir.path().join("rwork"),
            &ExtractOptions { tiles_config: Some(rtsv), ..Default::default() },
        )
        .unwrap();
        let rspec = &rext.tile_assemblies[0];
        assert!(rspec.group_id.contains("_layer1"));
        assert_eq!((rspec.width, rspec.height), (16, 4));
        let mut diff_asm = image::open(&rspec.assembled_orig_path).unwrap().to_rgba8();
        // Paint second reused instance slightly different to trigger reuse conflict under Error!
        diff_asm.put_pixel(15, 0, Rgba([100, 10, 10, 255]));
        assert!(reslice_tiles_checked(&diff_asm, rspec, 1, TileReusePolicy::Error).is_err());
        let avg_rep = reslice_tiles_checked(&diff_asm, rspec, 1, TileReusePolicy::Average).unwrap();
        assert_eq!(avg_rep.reused_conflicts.len(), 1);
        assert!(avg_rep.reused_conflicts[0].max_instance_mad > 0.0);
        let orig_back = &avg_rep.outputs[0].1;
        assert_eq!(orig_back.dimensions(), (4, 8));
        // Transparent pixel stays transparent (`preserve_alpha`) and rotated (0,0) red stays in (0,0)!
        assert_eq!(orig_back.get_pixel(2, 4)[3], 0);
        assert!(orig_back.get_pixel(0, 0)[0] > 150);

        // probe_uniform_grid recovers 3x2 row-major grid from a smooth gradient sliced into 6 tiles.
        let psrc = dir.path().join("probe");
        fs::create_dir_all(&psrc).unwrap();
        let mut grad = RgbaImage::new(24, 16);
        for y in 0..16u32 {
            for x in 0..24u32 {
                grad.put_pixel(x, y, Rgba([(x * 10) as u8, (y * 15) as u8, 80, 255]));
            }
        }
        let mut idx = 0u32;
        for r in 0..2u32 {
            for c in 0..3u32 {
                image::imageops::crop_imm(&grad, c * 8, r * 8, 8, 8)
                    .to_image()
                    .save(psrc.join(format!("tile_{idx:02}.png")))
                    .unwrap();
                idx += 1;
            }
        }
        let pext = extract_textures(&psrc, &dir.path().join("pwork"), &ExtractOptions::default()).unwrap();
        let probed = probe_uniform_grid(&pext.textures, None, "grad_scene").unwrap();
        assert_eq!((probed.cols, probed.rows, probed.column_major), (3, 2, false));

        // 9. Regression (analise #1, #3): T1-Wide with bottom transparent strip + asymmetric side alpha
        //    must keep chroma_mode=Opaque, trim vertically only, detect mask residue, keep green art opaque,
        //    and restore bottom alpha=0 padding!
        let wsrc = dir.path().join("ps2_wide");
        fs::create_dir_all(&wsrc).unwrap();
        let mut ps2_bg = RgbaImage::from_pixel(256, 192, Rgba([20, 210, 20, 255]));
        for y in 176..192 {
            for x in 0..256 {
                ps2_bg.put_pixel(x, y, Rgba([0, 0, 0, 0]));
            }
        }
        for y in 0..176 {
            for x in 0..8 {
                ps2_bg.put_pixel(x, y, Rgba([0, 0, 0, 0]));
            }
        }
        ps2_bg.save(wsrc.join("ps2_scene.png")).unwrap();
        let wext = extract_textures(&wsrc, &dir.path().join("wwork"), &ExtractOptions::default()).unwrap();
        let mut wlyts = wext.layouts.clone();
        let mut tov = BTreeMap::new();
        tov.insert(wlyts[0].key.clone(), TextureTypeId::T1Wide169);
        let wplan = build_upscale_plan(
            "Test",
            "t",
            &[],
            &wext.textures,
            &mut wlyts,
            &BTreeMap::new(),
            &dir.path().join("wup"),
            &UpscalePlanOptions {
                scale: 2,
                target_runtime: TargetRuntime::Recomp,
                type_overrides: tov,
                ..Default::default()
            },
        )
        .unwrap();
        let wj = &wplan.atlas_jobs[0];
        assert_eq!(wj.chroma_mode, ChromaMode::Opaque);
        assert_eq!(wj.cells[0].active_trim, Some([0, 0, 256, 176]));
        let wraw = unpack_and_qa_atlas(
            wj,
            std::path::Path::new(&wj.input_png),
            &mut wlyts.clone(),
            &dir.path().join("wt_raw"),
            &dir.path().join("wp_raw"),
            &dir.path().join("wu_raw"),
        )
        .unwrap();
        assert!(wraw[0].qa.mask_residue_px > 0, "mask residue must not be erased by chroma-key");
        let wfill_p = dir.path().join("ps2_wide_ok.png");
        RgbaImage::from_pixel(wj.canvas_w, wj.canvas_h, Rgba([20, 210, 20, 255]))
            .save(&wfill_p)
            .unwrap();
        let wok = unpack_and_qa_atlas(
            wj,
            &wfill_p,
            &mut wlyts,
            &dir.path().join("wt_ok"),
            &dir.path().join("wp_ok"),
            &dir.path().join("wu_ok"),
        )
        .unwrap();
        let wok_im = image::open(&wok[0].output_png).unwrap().to_rgba8();
        assert_eq!(wok_im.get_pixel(wok_im.width() / 2, 100)[3], 255, "green interior must stay opaque");
        assert_eq!(wok_im.get_pixel(wok_im.width() / 2, 184 * 2)[3], 0, "bottom trim padding must be restored");

        // 10. Regression (analise #2): stale macro part with different total must NOT trigger premature stitch.
        let stale_dir = dir.path().join("stale_macro");
        fs::create_dir_all(&stale_dir).unwrap();
        let safe_mk = mlayouts[0].key.clone();
        fs::write(stale_dir.join(format!("{safe_mk}_s2_t4_mt001.json")), "{}").unwrap();
        RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 255]))
            .save(stale_dir.join(format!("{safe_mk}_s2_t4_mt001.png")))
            .unwrap();
        let r_stale = unpack_and_qa_atlas_with_opts(
            &mplan.atlas_jobs[0],
            std::path::Path::new(&mplan.atlas_jobs[0].input_png),
            &mut mlayouts.clone(),
            &dir.path().join("mtrans2"),
            &dir.path().join("mprop2"),
            &dir.path().join("muv2"),
            &stale_dir,
            None,
        )
        .unwrap();
        assert_eq!(r_stale[0].qa.status, "pending_macro_1/2");

        // 11. Regression (analise #4): apostrophe in filename must be JS-escaped inside openZoom onclick.
        let mut ap_lyt = wlyts[0].clone();
        ap_lyt.arquivo_rep = "king's_field.png".into();
        ap_lyt.translated_paths.clear();
        ap_lyt.translated_path = None;
        let ap_html_p = dir.path().join("ap.html");
        generate_texture_conference_html("T", "t", TargetLang::En, 1, &[ap_lyt], false, &ap_html_p).unwrap();
        let ap_html = fs::read_to_string(&ap_html_p).unwrap();
        assert!(ap_html.contains("king\\'s_field.png"), "apostrophe must be JS-escaped in onclick");
    }

    #[test]
    fn ingest_direct_layouts_applies_color_lock_atst_qa_and_skips_approved() {
        let dir = tempdir().unwrap();
        let orig_a = dir.path().join("orig_a.png");
        let orig_b = dir.path().join("orig_b.png");
        let up_a = dir.path().join("up_a.png");
        let up_b = dir.path().join("up_b.png");

        let mut im_a = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        for y in 4..12 {
            for x in 4..12 {
                im_a.put_pixel(x, y, Rgba([180, 90, 40, 255]));
            }
        }
        im_a.save(&orig_a).unwrap();

        let mut im_ua = RgbaImage::from_pixel(64, 64, Rgba([10, 20, 30, 8]));
        for y in 16..48 {
            for x in 16..48 {
                im_ua.put_pixel(x, y, Rgba([180, 90, 40, 255]));
            }
        }
        im_ua.save(&up_a).unwrap();

        let im_b = RgbaImage::from_pixel(8, 8, Rgba([50, 120, 200, 255]));
        im_b.save(&orig_b).unwrap();
        RgbaImage::from_pixel(32, 32, Rgba([50, 120, 200, 255]))
            .save(&up_b)
            .unwrap();

        let make_lyt = |key: &str, p: &std::path::Path, has_alpha: bool, approved: bool| {
            let mut lyt = gt_core::TextureLayout {
                id: 1,
                key: key.to_string(),
                description: String::new(),
                rep_texture_id: key.to_string(),
                arquivo_rep: p.to_string_lossy().into_owned(),
                variantes: Vec::new(),
                width: 16,
                height: 16,
                has_alpha,
                ps2_alpha: false,
                font_used: String::new(),
                tile_assembly: None,
                extra_tile_assemblies: Vec::new(),
                classification_locked: false,
                source_text: String::new(),
                translated_en: None,
                translated_pt_br: None,
                translated_path: None,
                translated_paths: std::collections::BTreeMap::new(),
                recreation_tier: gt_core::RecreationTier::default(),
                review_status: if approved {
                    LayoutReviewStatus::Approved
                } else {
                    LayoutReviewStatus::Pending
                },
                review_status_by_lang: std::collections::BTreeMap::new(),
                round: 1,
                round_by_lang: std::collections::BTreeMap::new(),
                previous_feedback: None,
                previous_feedback_by_lang: std::collections::BTreeMap::new(),
                latest_feedback: None,
                propagated_variants: Vec::new(),
                propagated_variants_by_lang: std::collections::BTreeMap::new(),
                texture_type: gt_core::TextureTypeId::T1Art,
                upscale_engine: gt_core::UpscaleEngine::Nb3,
                is_169_outpaint: false,
                anchor_x: 0,
                wide_w: 0,
                uv_qa_by_lang: std::collections::BTreeMap::new(),
                series_id: None,
                display_aspect: None,
            };
            if approved {
                lyt.review_status_by_lang
                    .insert(TargetLang::En, LayoutReviewStatus::Approved);
            }
            lyt
        };

        let mut layouts = vec![
            make_lyt("lyt_alpha", &orig_a, true, false),
            make_lyt("lyt_done", &orig_b, false, true),
        ];
        // Configure CLUT variant + stale 16:9 flag (must clear on 4:3 input) on lyt_alpha,
        // and verify invalid scale=0 errors cleanly.
        let orig_var = dir.path().join("orig_a_var.png");
        let mut im_var = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        for y in 4..12 {
            for x in 4..12 {
                im_var.put_pixel(x, y, Rgba([40, 120, 200, 255]));
            }
        }
        im_var.save(&orig_var).unwrap();
        layouts[0].variantes.push(orig_var.to_string_lossy().into_owned());
        layouts[0].texture_type = gt_core::TextureTypeId::T1Wide169;
        layouts[0].is_169_outpaint = true;
        layouts[0].wide_w = 24;
        layouts[0].anchor_x = 4;

        let bad_scale = ingest_direct_layouts(
            &mut layouts,
            &[("lyt_alpha".to_string(), up_a.clone())],
            TargetLang::En,
            0,
            false,
            None,
            "Riven + SeedVR2",
            &dir.path().join("trans"),
            &dir.path().join("prop"),
            &dir.path().join("uv"),
        );
        assert!(bad_scale.is_err(), "scale=0 must fail explicitly");

        let items = vec![
            ("lyt_alpha".to_string(), up_a),
            ("lyt_done".to_string(), up_b.clone()),
        ];

        let rep = ingest_direct_layouts(
            &mut layouts,
            &items,
            TargetLang::En,
            4,
            false,
            None,
            "Riven + SeedVR2",
            &dir.path().join("trans"),
            &dir.path().join("prop"),
            &dir.path().join("uv"),
        )
        .unwrap();

        assert_eq!(rep.cells.len(), 1);
        assert_eq!(rep.skipped_approved, vec!["lyt_done"]);
        assert_eq!(rep.cells[0].qa.atst_noise_pixels, 0);
        assert!(rep.cells[0].qa.uv_iou > 0.99);
        assert_eq!(rep.cells[0].qa.status, "ok");
        assert_eq!(rep.cells[0].propagated_variants, 1);
        assert!(!layouts[0].is_169_outpaint, "stale 16:9 flag must clear on 4:3 input");
        assert_eq!(layouts[0].wide_w, 0);
        assert_eq!(layouts[0].texture_type, gt_core::TextureTypeId::T1Art);
        assert!(layouts[0].translated_path.is_some());
        assert!(layouts[0].font_used.starts_with("Riven + SeedVR2"));

        // Verify wide 16:9 input preserves outpaint dimensions & flag.
        let mut wide_lyt = make_lyt("lyt_wide", &orig_b, false, false);
        wide_lyt.width = 8;
        wide_lyt.height = 8;
        wide_lyt.is_169_outpaint = true;
        wide_lyt.wide_w = 12;
        wide_lyt.anchor_x = 2;
        wide_lyt.texture_type = gt_core::TextureTypeId::T1Wide169;
        let up_wide = dir.path().join("up_wide.png");
        RgbaImage::from_pixel(48, 32, Rgba([50, 120, 200, 255]))
            .save(&up_wide)
            .unwrap();
        let mut wide_vec = vec![wide_lyt];
        let wrep = ingest_direct_layouts(
            &mut wide_vec,
            &[("lyt_wide".to_string(), up_wide)],
            TargetLang::En,
            4,
            false,
            None,
            "NB3",
            &dir.path().join("trans"),
            &dir.path().join("prop"),
            &dir.path().join("uv"),
        )
        .unwrap();
        assert!(wide_vec[0].is_169_outpaint);
        assert_eq!(wrep.cells[0].width, 48);

        let forced = ingest_direct_layouts(
            &mut layouts,
            &[("lyt_done".to_string(), up_b)],
            TargetLang::En,
            4,
            true,
            None,
            "Riven + SeedVR2",
            &dir.path().join("trans"),
            &dir.path().join("prop"),
            &dir.path().join("uv"),
        )
        .unwrap();
        assert_eq!(forced.cells.len(), 1);
        assert!(forced.skipped_approved.is_empty());
    }

    #[test]
    fn disc_write_mode2_rebuild_shifts_subdir_preserves_form2_and_checks_ecc() {
        use disc_write::*;
        let dir = tempdir().unwrap();
        // Build a valid 30-sector PS1 MODE2/2352 disc:
        // 16: PVD, 17: VDT, 18: L-path, 19: M-path, 20: root dir (A.BIN + SUB),
        // 21: A.BIN (1 sector), 22: SUB dir (B.XA), 23: B.XA (1 Form 2 raw sector), 24..29: postgap.
        let total = 30usize;
        let sub_data = [0u8, 0, 0x08, 0];
        let sub_eof = [0u8, 0, 0x89, 0];
        let mut raw = vec![0u8; total * SECTOR_2352];
        let put_f1 = |buf: &mut [u8], lba: u32, sub: [u8; 4], data: &[u8]| {
            let s = build_mode2_form1_sector(lba, sub, data);
            buf[lba as usize * SECTOR_2352..(lba as usize + 1) * SECTOR_2352].copy_from_slice(&s);
        };
        for lba in 0..total as u32 {
            put_f1(&mut raw, lba, sub_data, &[]);
        }
        let mut pvd = [0u8; 2048];
        pvd[0] = 1;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[80..84].copy_from_slice(&(total as u32).to_le_bytes());
        pvd[84..88].copy_from_slice(&(total as u32).to_be_bytes());
        pvd[132..136].copy_from_slice(&22u32.to_le_bytes()); // path table size: 10 (root) + 12 (SUB)
        pvd[140..144].copy_from_slice(&18u32.to_le_bytes());
        pvd[148..152].copy_from_slice(&19u32.to_be_bytes());
        pvd[158..162].copy_from_slice(&20u32.to_le_bytes());
        pvd[166..170].copy_from_slice(&2048u32.to_le_bytes());
        put_f1(&mut raw, 16, sub_data, &pvd);

        let mut pt_l = [0u8; 2048];
        pt_l[0] = 1; pt_l[2..6].copy_from_slice(&20u32.to_le_bytes()); pt_l[6..8].copy_from_slice(&1u16.to_le_bytes());
        pt_l[10] = 3; pt_l[12..16].copy_from_slice(&22u32.to_le_bytes()); pt_l[16..18].copy_from_slice(&1u16.to_le_bytes()); pt_l[18..21].copy_from_slice(b"SUB");
        put_f1(&mut raw, 18, sub_eof, &pt_l);
        let mut pt_m = [0u8; 2048];
        pt_m[0] = 1; pt_m[2..6].copy_from_slice(&20u32.to_be_bytes()); pt_m[6..8].copy_from_slice(&1u16.to_be_bytes());
        pt_m[10] = 3; pt_m[12..16].copy_from_slice(&22u32.to_be_bytes()); pt_m[16..18].copy_from_slice(&1u16.to_be_bytes()); pt_m[18..21].copy_from_slice(b"SUB");
        put_f1(&mut raw, 19, sub_eof, &pt_m);

        let write_rec = |sec: &mut [u8], pos: usize, lba: u32, sz: u32, flags: u8, name: &[u8]| -> usize {
            let len = 33 + name.len() + ((33 + name.len()) & 1);
            sec[pos] = len as u8;
            sec[pos + 2..pos + 6].copy_from_slice(&lba.to_le_bytes());
            sec[pos + 6..pos + 10].copy_from_slice(&lba.to_be_bytes());
            sec[pos + 10..pos + 14].copy_from_slice(&sz.to_le_bytes());
            sec[pos + 14..pos + 18].copy_from_slice(&sz.to_be_bytes());
            sec[pos + 25] = flags;
            sec[pos + 32] = name.len() as u8;
            sec[pos + 33..pos + 33 + name.len()].copy_from_slice(name);
            pos + len
        };
        let mut root = [0u8; 2048];
        let mut p = write_rec(&mut root, 0, 20, 2048, 0x02, b"\x00");
        p = write_rec(&mut root, p, 20, 2048, 0x02, b"\x01");
        p = write_rec(&mut root, p, 21, 100, 0x00, b"A.BIN;1");
        let _ = write_rec(&mut root, p, 22, 2048, 0x02, b"SUB");
        put_f1(&mut raw, 20, sub_eof, &root);
        put_f1(&mut raw, 21, sub_eof, b"OLD");

        let mut subd = [0u8; 2048];
        let mut sp = write_rec(&mut subd, 0, 22, 2048, 0x02, b"\x00");
        sp = write_rec(&mut subd, sp, 20, 2048, 0x02, b"\x01");
        let _ = write_rec(&mut subd, sp, 23, 2048, 0x00, b"B.XA;1");
        put_f1(&mut raw, 22, sub_eof, &subd);

        // Form 2 XA sector at LBA 23 with valid Form 2 EDC.
        let mut f2 = [0u8; SECTOR_2352];
        stamp_mode2_msf(&mut f2, 23);
        let f2_sub = [0x01, 0x02, 0x64, 0x01]; // Form 2 audio + realtime
        f2[16..20].copy_from_slice(&f2_sub);
        f2[20..24].copy_from_slice(&f2_sub);
        for (i, b) in f2[24..0x92C].iter_mut().enumerate() {
            *b = ((i * 7 + 3) & 0xFF) as u8;
        }
        let f2_edc = compute_edc(&f2[0x10..0x92C]);
        f2[0x92C..0x930].copy_from_slice(&f2_edc.to_le_bytes());
        raw[23 * SECTOR_2352..24 * SECTOR_2352].copy_from_slice(&f2);

        let src_bin = dir.path().join("orig.bin");
        let src_cue = dir.path().join("orig.cue");
        fs::write(&src_bin, &raw).unwrap();
        write_cue_file(&src_cue, "orig.bin", SectorGeometry::MODE2_2352).unwrap();

        // Replace A.BIN with a 3000-byte file (grows 1 -> 2 sectors, shifting SUB to 23 & B.XA to 24!).
        let big_a = dir.path().join("a_new.bin");
        fs::write(&big_a, vec![0x5Au8; 3000]).unwrap();
        let out_bin = dir.path().join("mod.bin");

        // Refuses overwriting source.
        assert!(rebuild_iso9660(&src_cue, &src_bin, &RebuildOptions::default()).is_err());

        // Fixed LBA lock catches moving B.XA.
        let mut locked = RebuildOptions::default();
        locked.form1_replacements.insert("A.BIN".into(), big_a.clone());
        locked.fixed_lba_files.push("SUB/B.XA".into());
        assert!(rebuild_iso9660(&src_cue, &out_bin, &locked).is_err());

        // Rebuild succeeds, preserves postgap (30 -> 31), generates .cue, shifts SUB & B.XA.
        let mut opts = RebuildOptions {
            fixed_lba_files: vec!["A.BIN".into()],
            generate_cue: true,
            ..Default::default()
        };
        opts.form1_replacements.insert("A.BIN".into(), big_a);
        let rep = rebuild_iso9660(&src_cue, &out_bin, &opts).unwrap();
        assert_eq!(rep.new_sectors, 31);
        assert_eq!(rep.dirs_relocated, 1);
        assert_eq!(rep.files_relocated, 1);
        assert!(out_bin.with_extension("cue").is_file());
        // Verify both Path Table L (LE) and Path Table M (BE) updated SUB 22 -> 23.
        let mut out_reader = DiscImageReader::open(&out_bin).unwrap();
        assert_eq!(&out_reader.read_sector(18).unwrap()[12..16], &23u32.to_le_bytes());
        assert_eq!(&out_reader.read_sector(19).unwrap()[12..16], &23u32.to_be_bytes());

        // Verify passes 100% EDC/ECC/MSF + fixed LBA A.BIN + raw B.XA bit-for-bit against orig!
        let vrep = verify_disc(
            &out_bin.with_extension("cue"),
            &VerifyOptions {
                reference_image: Some(src_cue),
                fixed_lba_files: vec!["A.BIN".into()],
                raw_unchanged_files: vec!["SUB/*.XA".into()],
                expected_sectors: Some(31),
                max_ecc_sectors: None,
            },
        )
        .unwrap();
        assert!(vrep.passed, "verify errors: {:?}", vrep.errors);
        assert_eq!(vrep.form2_sectors, 1);
        assert_eq!(vrep.raw_sectors_verified_unchanged, 1);

        // Corrupt 1 byte in rebuilt sector 21 -> verify MUST catch it.
        let mut bad = fs::read(&out_bin).unwrap();
        bad[21 * SECTOR_2352 + 40] ^= 0xFF;
        fs::write(&out_bin, &bad).unwrap();
        let vbad = verify_disc(&out_bin, &VerifyOptions::default()).unwrap();
        assert!(!vbad.passed);
    }

    #[test]
    fn export_puts_pixels_back_into_the_original_tim() {
        // 4bpp TIM, 16x8, at VRAM (640, 256), with two palettes at (320, 500).
        let mut tim = Vec::new();
        let u16s = |out: &mut Vec<u8>, v: &[u16]| v.iter().for_each(|n| out.extend_from_slice(&n.to_le_bytes()));
        u16s(&mut tim, &[0x10, 0, 0x08, 0]);
        u16s(&mut tim, &[12 + 64, 0, 320, 500, 16, 2]);
        for row in 0..2u16 {
            // Grey, then yellow.
            let pal: Vec<u16> = (0..16u16).map(|i| (i * 6).min(31) * (0x0421 - row * 0x0400)).collect();
            u16s(&mut tim, &pal);
        }
        let header = tim.len() + 12;
        u16s(&mut tim, &[12 + 64, 0, 640, 256, 4, 8]);
        tim.extend((0..64u8).map(|i| if i % 8 < 4 { 0x00 } else { 0x51 }));

        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("MENU.TIM"), &tim).unwrap();
        let opts = ExtractOptions {
            game_slug: "t".into(),
            carve_unknown_binaries: false,
            container_profile: None,
            tiles_config: None,
        };
        let mut rep = extract_textures(&src, &dir.path().join("out"), &opts).unwrap();
        assert_eq!(rep.textures.len(), 2);
        assert_eq!(rep.layouts.len(), 1);

        // The translation paints one transparent corner with a colour the palette already has.
        let mut img = image::open(&rep.layouts[0].arquivo_rep).unwrap().to_rgba8();
        let ink = *img.get_pixel(8, 0);
        img.put_pixel(0, 0, ink);
        let png = dir.path().join("pt.png");
        img.save(&png).unwrap();
        rep.layouts[0].translated_paths.insert(TargetLang::PtBr, png.to_string_lossy().into_owned());
        let dual = export_dual_track_with_opts(
            &rep.layouts,
            &rep.textures,
            TargetLang::PtBr,
            &dir.path().join("dual"),
            false,
            ExportOptions { scale: 1, preserve_tree: true, ..Default::default() },
        )
        .unwrap();
        assert!(dual.roundtrip_warnings.is_empty(), "{:?}", dual.roundtrip_warnings);
        assert!(dual.native_missing.is_empty());

        let tims: Vec<_> = dual.track_a_files.iter().filter(|f| f.ends_with(".tim")).collect();
        assert_eq!(tims.len(), 2);
        for f in tims {
            let out = fs::read(f).unwrap();
            assert_eq!(out.len(), tim.len());
            assert_eq!(out[..header], tim[..header], "position, palettes and sizes must stay");
            let changed: Vec<usize> = (header..tim.len()).filter(|&i| out[i] != tim[i]).collect();
            assert_eq!(changed, [header]);
            assert_eq!(out[header], 0x01);
        }
        // The two palettes do not overwrite each other when names follow the source tree.
        let pngs: std::collections::BTreeSet<_> = dual.track_b_files.iter().collect();
        assert_eq!(pngs.len(), 2);
    }

    #[test]
    fn disc_rebuild_keeps_aliases_shared_and_empty_files_free() {
        use disc_write::*;
        let dir = tempdir().unwrap();
        let mut iso = vec![0u8; 24 * 2048];
        let both32 = |b: &mut [u8], v: u32| {
            b[..4].copy_from_slice(&v.to_le_bytes());
            b[4..8].copy_from_slice(&v.to_be_bytes());
        };
        let pvd = 16 * 2048;
        iso[pvd] = 1;
        iso[pvd + 1..pvd + 6].copy_from_slice(b"CD001");
        both32(&mut iso[pvd + 80..], 24);
        iso[pvd + 158..pvd + 162].copy_from_slice(&18u32.to_le_bytes());
        iso[pvd + 166..pvd + 170].copy_from_slice(&2048u32.to_le_bytes());
        let mut pos = 18 * 2048;
        let records: [(&[u8], u32, u32); 4] =
            [(b"A.BIN;1", 20, 2048), (b"ALIAS.BIN;1", 20, 2048), (b"EMPTY.BIN;1", 20, 0), (b"B.BIN;1", 21, 2048)];
        for (name, lba, size) in records {
            let len = (33 + name.len()).next_multiple_of(2);
            iso[pos] = len as u8;
            both32(&mut iso[pos + 2..], lba);
            both32(&mut iso[pos + 10..], size);
            iso[pos + 32] = name.len() as u8;
            iso[pos + 33..pos + 33 + name.len()].copy_from_slice(name);
            pos += len;
        }
        iso[20 * 2048..21 * 2048].fill(b'A');
        iso[21 * 2048..22 * 2048].fill(b'B');
        let src = dir.path().join("src.iso");
        let out = dir.path().join("out.iso");
        fs::write(&src, &iso).unwrap();

        rebuild_iso9660(&src, &out, &RebuildOptions::default()).unwrap();
        assert!(fs::read(&out).unwrap() == iso, "a rebuild without replacements must be identical");

        // Music in other files of the CUE sheet: a generated single-track CUE would lose it.
        fs::write(
            dir.path().join("game.cue"),
            "FILE \"src.iso\" BINARY\n  TRACK 01 MODE1/2048\nFILE \"t2.bin\" BINARY\n  TRACK 02 AUDIO\n",
        )
        .unwrap();
        let with_cue = RebuildOptions { generate_cue: true, ..Default::default() };
        assert!(rebuild_iso9660(&src, &out, &with_cue).unwrap_err().to_string().contains("more than one track"));

        let big = dir.path().join("big.bin");
        fs::write(&big, vec![b'Z'; 3000]).unwrap();
        let mut opts = RebuildOptions::default();
        opts.form1_replacements.insert("A.BIN".into(), big.clone());
        assert!(rebuild_iso9660(&src, &out, &opts).is_err(), "replacing one of two aliases is ambiguous");
        opts.form1_replacements.insert("ALIAS.BIN".into(), big);
        assert_eq!(rebuild_iso9660(&src, &out, &opts).unwrap().new_sectors, 25);
        let files = DiscImageReader::open(&out).unwrap().list_files().unwrap();
        let lba = |n: &str| files.iter().find(|f| f.path == n).unwrap().lba;
        assert_eq!((lba("A.BIN"), lba("ALIAS.BIN"), lba("B.BIN")), (20, 20, 22));
        assert_eq!(fs::read(&out).unwrap()[22 * 2048], b'B');
    }

    #[test]
    fn font_pack_measures_widths_and_packs_1bpp_4bpp() {
        let mut img = RgbaImage::from_pixel(16, 8, Rgba([0, 0, 0, 0]));
        // Cell 0 (0..8): 1 pixel at x=0,y=0. Cell 1 (8..16): opaque x=8..16,y=0.
        img.put_pixel(0, 0, Rgba([255, 255, 255, 255]));
        for x in 8..16 {
            img.put_pixel(x, 0, Rgba([255, 255, 255, 255]));
        }
        let b1 = font_pack::pack_grid_tiles(&img, 2, 1, 8, 8, 1, true, 128);
        assert_eq!(b1.len(), 16);
        assert_eq!(b1[0], 0x80); // MSB-first
        assert_eq!(b1[8], 0xFF);
        let b4 = font_pack::pack_grid_tiles(&img, 2, 1, 8, 8, 4, true, 128);
        assert_eq!(b4.len(), 64);
        assert_eq!(b4[0], 0xF0);
    }

    #[test]
    fn only_rejected_plan_keeps_approved_widescreen_and_export_recovers_wide_png() {
        let dir = tempdir().unwrap();
        let orig_p = dir.path().join("room.png");
        let wide_p = dir.path().join("room_wide_4x.png");
        let rej_p = dir.path().join("wire.png");
        RgbaImage::from_pixel(16, 12, Rgba([40, 80, 120, 255]))
            .save(&orig_p)
            .unwrap();
        let mut wide_im = RgbaImage::from_pixel(88, 48, Rgba([10, 200, 10, 255]));
        for y in 0..48 {
            for x in 12..76 {
                wide_im.put_pixel(x, y, Rgba([200, 60, 40, 255]));
            }
        }
        wide_im.save(&wide_p).unwrap();
        RgbaImage::from_pixel(16, 12, Rgba([220, 40, 20, 255]))
            .save(&rej_p)
            .unwrap();

        let mk_tex = |id: &str, lkey: &str, p: &std::path::Path| gt_core::TextureRecord {
            id: id.into(),
            source_path: format!("backgrounds/field_scenes/{id}.png"),
            extracted_png: p.to_string_lossy().into_owned(),
            format: TextureFormat::Png,
            width: 16,
            height: 12,
            bpp: 8,
            has_alpha: false,
            ps2_alpha: false,
            clut_index: 0,
            vram_x: None,
            vram_y: None,
            container_group: None,
            container_path: None,
            container_offset: None,
            container_len: None,
            blake3: id.into(),
            silhouette_hash: id.into(),
            layout_key: lkey.into(),
            tile_group_id: None,
            is_169_candidate: true,
            ocr_has_text: None,
            ocr_stage: gt_core::OcrStage::default(),
            ocr_confidence: 0.0,
            ocr_boxes: Vec::new(),
            ocr_full_text: String::new(),
            scene_id: None,
        };
        let textures = vec![
            mk_tex("t_wide", "lyt_wide_ok", &orig_p),
            mk_tex("t_rej", "lyt_rej", &rej_p),
        ];

        let wide_lyt = gt_core::TextureLayout {
            id: 1,
            key: "lyt_wide_ok".into(),
            description: "room".into(),
            rep_texture_id: "t_wide".into(),
            arquivo_rep: orig_p.to_string_lossy().into_owned(),
            variantes: vec![orig_p.to_string_lossy().into_owned()],
            width: 16,
            height: 12,
            has_alpha: false,
            ps2_alpha: false,
            font_used: "NB3".into(),
            tile_assembly: None,
            extra_tile_assemblies: Vec::new(),
            classification_locked: false,
            source_text: String::new(),
            translated_en: None,
            translated_pt_br: None,
            translated_path: Some(wide_p.to_string_lossy().into_owned()),
            translated_paths: [(TargetLang::En, wide_p.to_string_lossy().into_owned())].into_iter().collect(),
            recreation_tier: gt_core::RecreationTier::default(),
            review_status: LayoutReviewStatus::Approved,
            review_status_by_lang: [(TargetLang::En, LayoutReviewStatus::Approved)].into_iter().collect(),
            round: 1,
            round_by_lang: std::collections::BTreeMap::new(),
            previous_feedback: None,
            previous_feedback_by_lang: std::collections::BTreeMap::new(),
            latest_feedback: None,
            propagated_variants: Vec::new(),
            propagated_variants_by_lang: std::collections::BTreeMap::new(),
            texture_type: gt_core::TextureTypeId::T1Wide169,
            upscale_engine: gt_core::UpscaleEngine::Nb3,
            is_169_outpaint: true,
            anchor_x: 3,
            wide_w: 22,
            uv_qa_by_lang: std::collections::BTreeMap::new(),
            series_id: None,
            display_aspect: Some("4:3".into()),
        };
        let mut rej_lyt = wide_lyt.clone();
        rej_lyt.id = 2;
        rej_lyt.key = "lyt_rej".into();
        rej_lyt.rep_texture_id = "t_rej".into();
        rej_lyt.arquivo_rep = rej_p.to_string_lossy().into_owned();
        rej_lyt.variantes = vec![rej_p.to_string_lossy().into_owned()];
        rej_lyt.review_status = LayoutReviewStatus::Rejected;
        rej_lyt.review_status_by_lang = [(TargetLang::En, LayoutReviewStatus::Rejected)].into_iter().collect();

        let mut layouts = vec![wide_lyt, rej_lyt];
        for only_rej in [true, false] {
            let plan_opts = UpscalePlanOptions {
                only_rejected: only_rej,
                target_runtime: gt_core::TargetRuntime::Emulator,
                ..Default::default()
            };
            let plan = build_upscale_plan(
                "Test",
                "test",
                &[],
                &textures,
                &mut layouts,
                &std::collections::BTreeMap::new(),
                &dir.path().join("upscale"),
                &plan_opts,
            )
            .unwrap();
            assert!(layouts[0].is_169_outpaint, "approved wide layout must not lose 16:9 flag (only_rej={only_rej})");
            assert_eq!(layouts[0].wide_w, 22);
            assert_eq!(layouts[0].texture_type, gt_core::TextureTypeId::T1Wide169);
            assert_eq!(plan.classifications[0].texture_type, gt_core::TextureTypeId::T1Wide169);
        }

        // Also confirm export_dual_track_with_opts recovers wide dimensions, crops (not squashes) center in Emulator/Trilha A, and emits Trilha C in Recomp.
        layouts[0].is_169_outpaint = false;
        layouts[0].wide_w = 0;
        let emu_rep = export_dual_track_with_opts(
            &layouts[..1],
            &textures,
            TargetLang::En,
            &dir.path().join("dist_emu"),
            true,
            ExportOptions {
                target_runtime: gt_core::TargetRuntime::Emulator,
                scale: 4,
                reuse_policy: gt_core::TileReusePolicy::WarnFirst,
                preserve_tree: false,
            },
        )
        .unwrap();
        assert!(emu_rep.trilha_c_dir.is_none());
        let a_im = image::open(&emu_rep.track_a_files[0]).unwrap().to_rgba8();
        let b_im = image::open(&emu_rep.track_b_files[0]).unwrap().to_rgba8();
        assert_eq!(a_im.dimensions(), (16, 12));
        assert_eq!(b_im.dimensions(), (64, 48));
        assert_eq!(a_im.get_pixel(0, 0), &Rgba([200, 60, 40, 255]), "edge of Trilha A must come from center crop, not green wing");
        assert_eq!(b_im.get_pixel(0, 0), &Rgba([200, 60, 40, 255]), "edge of Trilha B in Emulator must come from center crop, not green wing");

        let rep = export_dual_track_with_opts(
            &layouts[..1],
            &textures,
            TargetLang::En,
            &dir.path().join("dist"),
            true,
            ExportOptions {
                target_runtime: gt_core::TargetRuntime::Recomp,
                scale: 4,
                reuse_policy: gt_core::TileReusePolicy::WarnFirst,
                preserve_tree: false,
            },
        )
        .unwrap();
        assert!(rep.trilha_c_dir.is_some());
        assert_eq!(rep.track_c_files.len(), 3, "expected 16:9 + wing_l + wing_r");
    }
}
