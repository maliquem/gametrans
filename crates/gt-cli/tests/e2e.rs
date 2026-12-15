use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use tempfile::tempdir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_gametrans")
}

fn run_cli(args: &[&str]) -> Value {
    let out = Command::new(bin())
        .env("GAMETRANS_DISABLE_PRISMA_PIPE", "1")
        .args(args)
        .output()
        .expect("spawn gametrans");
    assert!(
        out.status.success(),
        "CLI failed {:?}:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("CLI returned valid JSON")
}

#[test]
fn end_to_end_series_mcp_pipeline_html_and_prisma_backup() {
    let tmp = tempdir().unwrap();
    let series_dir = tmp.path().join("series_jack_hunter");
    let proj_dir = tmp.path().join("game_jh1");
    let src_dir = tmp.path().join("assets");
    let bk_dir = tmp.path().join("prisma_backup");
    fs::create_dir_all(&src_dir).unwrap();

    // Sample Japanese script + graphic asset.
    fs::write(
        src_dir.join("opening_cutscene.json"),
        serde_json::to_string_pretty(&json!({
            "scenes": [{
                "id": "op_01",
                "arc_id": "arc_01",
                "is_key_scene": true,
                "lines": [
                    {"line_id": "L1", "speaker_id": "jack", "source": "おい、その聖遺物をよこせ！"},
                    {"line_id": "L2", "speaker_id": "elena", "source": "ふふ…%s、焦るなよ。"}
                ]
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(src_dir.join("title_logo.png"), b"\x89PNG\r\n\x1a\nFAKE").unwrap();

    // 1. Initialize shared Series + linked Game via CLI.
    let s_out = run_cli(&[
        "series-init",
        "--dir",
        series_dir.to_str().unwrap(),
        "--slug",
        "jack-hunter",
        "--name",
        "Jack Hunter Series",
        "--source-lang",
        "ja",
    ]);
    let series_db = s_out["series_db"].as_str().unwrap();

    run_cli(&[
        "init",
        "--project-dir",
        proj_dir.to_str().unwrap(),
        "--slug",
        "jh1",
        "--name",
        "Jack Hunter 1",
        "--source-lang",
        "ja",
        "--source-dir",
        src_dir.to_str().unwrap(),
        "--series-db",
        series_db,
        "--backup-dir",
        bk_dir.to_str().unwrap(),
    ]);

    // 2. Scan + editorial sample + cost estimate.
    let scan = run_cli(&["scan", "--project-dir", proj_dir.to_str().unwrap()]);
    assert_eq!(scan["scenes_indexed"], 1);
    assert_eq!(scan["graphic_assets"], 1);

    let sample = run_cli(&["sample", "--project-dir", proj_dir.to_str().unwrap()]);
    assert_eq!(sample["total_scenes"], 1);
    assert!(!sample["representative_excerpts"].as_array().unwrap().is_empty());

    let est = run_cli(&["estimate", "--project-dir", proj_dir.to_str().unwrap()]);
    assert_eq!(est["pending_scenes"], 1);
    assert_eq!(est["key_scenes"], 1);

    // 3. Drive the real MCP stdio JSON-RPC server through the full locked workflow!
    let mut child = Command::new(bin())
        .env("GAMETRANS_DISABLE_PRISMA_PIPE", "1")
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn gametrans mcp");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut rpc = |req: Value| -> Value {
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).expect("valid JSON-RPC reply")
    };

    let init_r = rpc(json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}));
    assert_eq!(init_r["result"]["serverInfo"]["name"], "gametrans");

    let list_r = rpc(json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}));
    assert!(list_r["result"]["tools"].as_array().unwrap().len() >= 34);

    let call_tool = |rpc_fn: &mut dyn FnMut(Value) -> Value, id: u64, name: &str, args: Value| -> Value {
        let r = rpc_fn(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        }));
        assert!(
            !r["result"].get("isError").and_then(|v| v.as_bool()).unwrap_or(false),
            "MCP tool {name} returned error: {r}"
        );
        let txt = r["result"]["content"][0]["text"].as_str().unwrap();
        serde_json::from_str(txt).unwrap()
    };

    let pdir = proj_dir.to_str().unwrap();

    // Upsert glossary term & promote to shared series!
    call_tool(
        &mut rpc,
        3,
        "glossary_upsert",
        json!({
            "project_dir": pdir,
            "entries": [{
                "source": "聖遺物",
                "aliases": [],
                "en": "Relic",
                "pt_br": "Relíquia",
                "category": "lore",
                "notes": "Shared across trilogy",
                "locked_by_user": true,
                "scope": "game"
            }]
        }),
    );
    let prom = call_tool(
        &mut rpc,
        4,
        "glossary_promote_to_series",
        json!({"project_dir": pdir, "terms": ["聖遺物"], "lock": true}),
    );
    assert_eq!(prom["promoted_terms"][0], "聖遺物");

    // Verify bible_sync(to_series=true) releases SeriesDb before syncing project markdown (no redb lock error)
    let bs = call_tool(
        &mut rpc,
        41,
        "bible_sync",
        json!({"project_dir": pdir, "to_series": true, "bible": {"tone_overview": "Dry noir", "era_setting": "", "core_themes": [], "leitmotifs": [], "arc_tones": {}, "prose_guidelines": "", "style_anchors": [], "forbidden_anachronisms_en": [], "forbidden_anachronisms_pt": [], "custom_slop_blacklist_en": [], "custom_slop_blacklist_pt": [], "en_contractions_policy": "", "cjk_honorifics_policy": "", "technical_rules": ""}}),
    );
    assert_eq!(bs["scope"], "series");

    // Verify scene_context_pack returns inline lines + category
    let ctx = call_tool(
        &mut rpc,
        42,
        "scene_context_pack",
        json!({"project_dir": pdir, "scene_id": "op_01"}),
    );
    assert_eq!(ctx["lines"].as_array().unwrap().len(), 2);

    // Step 1 -> Step 2 (EN & PT-BR, auto 0-token lint) -> Step 3!
    call_tool(
        &mut rpc,
        5,
        "scene_submit_step",
        json!({
            "project_dir": pdir,
            "step": "step1",
            "payload": {
                "scene_id": "op_01",
                "source_lang": "ja",
                "summary": "Jack demands the Relic; Elena teases him calmly.",
                "tone_profile": "tense_banter",
                "beats": [],
                "invariants": ["Jack wants the Relic immediately.", "Elena stays composed."],
                "cjk_notes": [],
                "model_used": "gemini-4-neon",
                "created_at": "2026-12-13T17:00:00Z"
            }
        }),
    );

    let s2_en = call_tool(
        &mut rpc,
        6,
        "scene_submit_step",
        json!({
            "project_dir": pdir,
            "step": "step2",
            "payload": {
                "scene_id": "op_01",
                "target_lang": "en",
                "lines": {
                    "L1": "Hand over that Relic. Now.",
                    "L2": "Easy there, %s. No need to lose your head."
                },
                "translator_notes": "Punchy banter",
                "model_used": "gemini-4-carbon",
                "attempt": 1,
                "created_at": "2026-12-13T17:01:00Z"
            }
        }),
    );
    assert_eq!(s2_en["lint"]["passed"], true);

    let s2_pt = call_tool(
        &mut rpc,
        7,
        "scene_submit_step",
        json!({
            "project_dir": pdir,
            "step": "step2",
            "payload": {
                "scene_id": "op_01",
                "target_lang": "pt-BR",
                "lines": {
                    "L1": "Passa essa Relíquia pra cá. Agora.",
                    "L2": "Calma, %s... não precisa perder a cabeça."
                },
                "translator_notes": "Ritmo natural PT-BR",
                "model_used": "gemini-4-carbon",
                "attempt": 1,
                "created_at": "2026-12-13T17:01:30Z"
            }
        }),
    );
    assert_eq!(s2_pt["lint"]["passed"], true);

    for (id, lang) in [(8u64, "en"), (9u64, "pt-BR")] {
        let s3 = call_tool(
            &mut rpc,
            id,
            "scene_submit_step",
            json!({
                "project_dir": pdir,
                "step": "step3",
                "payload": {
                    "scene_id": "op_01",
                    "target_lang": lang,
                    "approved": true,
                    "has_real_conflict": false,
                    "issues": [],
                    "summary": "Fidelity, glossary and voice verified.",
                    "model_used": "gemini-4-hydrogen",
                    "created_at": "2026-12-13T17:02:00Z"
                }
            }),
        );
        assert_eq!(s3["state"], "reviewed");
    }

    // Editorial HTML + Export pack + automatic Prisma backup!
    let html = call_tool(
        &mut rpc,
        10,
        "review_editorial_html",
        json!({"project_dir": pdir, "only_key_or_conflicts": true}),
    );
    assert_eq!(html["scenes_included"], 1);
    assert!(std::path::Path::new(html["html_path"].as_str().unwrap()).exists());

    let exp = call_tool(
        &mut rpc,
        11,
        "export_translation_pack",
        json!({"project_dir": pdir, "auto_backup_prisma": true}),
    );
    assert_eq!(exp["exported_files"].as_array().unwrap().len(), 2);
    assert_eq!(exp["prisma_backup"]["skipped_unchanged"], false);
    assert!(
        std::path::Path::new(exp["prisma_backup"]["receipt"]["pack_path"].as_str().unwrap())
            .exists()
    );

    drop(stdin);
    let _ = child.wait();
}

#[test]
fn end_to_end_textures_ocr_recreate_conference_colab_dual_track_and_prisma_backup() {
    use image::{Rgba, RgbaImage};

    let tmp = tempdir().unwrap();
    let proj_dir = tmp.path().join("game_jh_tex");
    let src_dir = tmp.path().join("tex_assets");
    let bk_dir = tmp.path().join("prisma_backup");
    fs::create_dir_all(&src_dir).unwrap();

    // 1. Build real PS2 4bpp .TM2 HUD button (transparent bg + bright text block) + flat solid terrain PNG + 2 tiled PNGs.
    let mut hud = RgbaImage::from_pixel(96, 32, Rgba([0, 0, 0, 0]));
    for y in 8..24 {
        for x in 12..84 {
            hud.put_pixel(x, y, Rgba([240, 220, 140, 255]));
        }
    }
    let tm2_bytes = gt_tex::encode_tm2(&hud, 4).unwrap();
    fs::write(src_dir.join("menu_start.tm2"), tm2_bytes).unwrap();

    // Flat non-text terrain texture -> Stage 0 pre-filter must discard at 0 tokens!
    let terrain = RgbaImage::from_pixel(64, 64, Rgba([40, 90, 45, 255]));
    terrain.save(src_dir.join("grass_flat.png")).unwrap();

    // Split-screen 2x1 title screen (`title_r0_c0.png` + `title_r0_c1.png`)
    let tile0 = RgbaImage::from_pixel(48, 32, Rgba([20, 30, 70, 255]));
    let tile1 = RgbaImage::from_pixel(48, 32, Rgba([70, 30, 20, 255]));
    tile0.save(src_dir.join("title_r0_c0.png")).unwrap();
    tile1.save(src_dir.join("title_r0_c1.png")).unwrap();

    run_cli(&[
        "init",
        "--project-dir",
        proj_dir.to_str().unwrap(),
        "--slug",
        "jh_tex",
        "--name",
        "Jack Hunter Textures",
        "--source-lang",
        "ja",
        "--source-dir",
        src_dir.to_str().unwrap(),
        "--backup-dir",
        bk_dir.to_str().unwrap(),
    ]);

    // Drive the real MCP server through Phases 2, 3, and 4!
    let mut child = Command::new(bin())
        .env("GAMETRANS_DISABLE_PRISMA_PIPE", "1")
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn gametrans mcp");
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |req: Value| -> Value {
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).expect("valid JSON-RPC reply")
    };
    let call_tool = |rpc_fn: &mut dyn FnMut(Value) -> Value, id: u64, name: &str, args: Value| -> Value {
        let r = rpc_fn(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        }));
        assert!(
            !r["result"].get("isError").and_then(|v| v.as_bool()).unwrap_or(false),
            "MCP tool {name} returned error: {r}"
        );
        serde_json::from_str(r["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    let pdir = proj_dir.to_str().unwrap();

    // Phase 2: Native texture extraction (TIM/TM2/PNG + tile assembly + manifest)
    let ext = call_tool(&mut rpc, 1, "tex_extract", json!({ "project_dir": pdir }));
    assert_eq!(ext["textures_extracted"], 4);
    assert_eq!(ext["tile_assemblies"], 1);
    assert_eq!(ext["unique_layouts"], 3);
    assert!(std::path::Path::new(ext["manifest_texturas"].as_str().unwrap()).exists());

    // Phase 2: Stage 0 0-token pre-filter OCR run (discards flat grass at 0 tokens!)
    let ocr = call_tool(
        &mut rpc,
        2,
        "tex_ocr_run",
        json!({ "project_dir": pdir, "enable_stage2_vision": false }),
    );
    assert!(ocr["prefilter_skipped_no_text"].as_u64().unwrap() >= 1);

    // Read manifest to find the TM2 HUD layout key and tiled title layout key
    let mf_raw = fs::read_to_string(ext["manifest_texturas"].as_str().unwrap()).unwrap();
    let mf: Value = serde_json::from_str(&mf_raw).unwrap();
    let layouts = mf["layouts"].as_array().unwrap();
    let tm2_layout_key = layouts
        .iter()
        .find(|l| l["description"].as_str().unwrap_or("").contains("menu_start.tm2"))
        .unwrap()["key"]
        .as_str()
        .unwrap()
        .to_string();
    let tile_layout_key = layouts
        .iter()
        .find(|l| l["key"].as_str().unwrap_or("").starts_with("tile_"))
        .unwrap()["key"]
        .as_str()
        .unwrap()
        .to_string();

    // Phase 3 Tier 1 (0-token pure-Rust typography) on TM2 HUD button in BOTH EN and PT-BR (verifying zero overwrite!)
    let t1_en = call_tool(
        &mut rpc,
        3,
        "tex_recreate",
        json!({
            "project_dir": pdir,
            "mode": "tier1_rust",
            "layout_key": tm2_layout_key,
            "target_lang": "en",
            "text_override": "NEW GAME"
        }),
    );
    assert_eq!(t1_en["rgba_hygiene"]["valid"], true);
    assert_eq!(t1_en["rgba_hygiene"]["dark_halo_risk_pixels"], 0);

    let t1_pt = call_tool(
        &mut rpc,
        31,
        "tex_recreate",
        json!({
            "project_dir": pdir,
            "mode": "tier1_rust",
            "layout_key": tm2_layout_key,
            "target_lang": "pt-BR",
            "text_override": "NOVO JOGO"
        }),
    );
    assert_eq!(t1_pt["rgba_hygiene"]["valid"], true);
    assert_ne!(t1_en["translated_png"], t1_pt["translated_png"]);

    // Phase 3 Tier 3 (Antigravity Nano Banana MCP job bridge + RGBA recovery!) on tiled title
    let t3_job = call_tool(
        &mut rpc,
        4,
        "tex_recreate",
        json!({
            "project_dir": pdir,
            "mode": "tier3_next_job",
            "layout_key": tile_layout_key,
            "target_lang": "en",
            "text_override": "JACK HUNTER"
        }),
    );
    assert_eq!(t3_job["has_job"], true);
    let fake_nb_out = tmp.path().join("nano_banana_out.png");
    RgbaImage::from_pixel(96, 32, Rgba([220, 180, 70, 255]))
        .save(&fake_nb_out)
        .unwrap();
    let t3_sub = call_tool(
        &mut rpc,
        5,
        "tex_recreate",
        json!({
            "project_dir": pdir,
            "mode": "tier3_submit",
            "layout_key": tile_layout_key,
            "target_lang": "en",
            "text_override": "JACK HUNTER",
            "submitted_png_path": fake_nb_out.to_str().unwrap()
        }),
    );
    assert!(std::path::Path::new(t3_sub["cleaned_png"].as_str().unwrap()).exists());
    // Tiled layouts must NOT corrupt slices via CLUT propagation!
    assert_eq!(t3_sub["propagated_variants"], 0);

    // Phase 3: Conference HTML + per-language TSV round import (EN approved, PT-BR approved independently)
    let conf = call_tool(
        &mut rpc,
        6,
        "tex_review_html",
        json!({ "project_dir": pdir, "target_lang": "en", "round": 1 }),
    );
    assert_eq!(conf["layouts_included"], 3);
    let html_str = fs::read_to_string(conf["html_path"].as_str().unwrap()).unwrap();
    assert!(html_str.contains("Montada (2 peças)"));
    assert!(html_str.contains("RGBA Transparente (PS2 0..128)"));
    assert!(html_str.contains("/en/"));

    let tsv_path = tmp.path().join("r1.tsv");
    fs::write(
        &tsv_path,
        format!(
            "id\tlayout\tarquivo_rep\tvariantes\tstatus\tjustificativa\n1\t{tm2_layout_key}\trep\t1\taprovado\t\n2\t{tile_layout_key}\trep\t2\taprovado\t\n"
        ),
    )
    .unwrap();
    let imp_en = call_tool(
        &mut rpc,
        7,
        "tex_review_import_tsv",
        json!({ "project_dir": pdir, "target_lang": "en", "tsv_path": tsv_path.to_str().unwrap() }),
    );
    assert_eq!(imp_en["approved_count"], 2);

    let imp_pt = call_tool(
        &mut rpc,
        71,
        "tex_review_import_tsv",
        json!({ "project_dir": pdir, "target_lang": "pt-BR", "tsv_path": tsv_path.to_str().unwrap() }),
    );
    assert_eq!(imp_pt["approved_count"], 2);

    // Phase 3: Lightweight Colab upload zip export + audit_hd check via MCP
    let colab = call_tool(
        &mut rpc,
        8,
        "tex_colab_pack",
        json!({ "project_dir": pdir, "action": "export_upload" }),
    );
    assert!(std::path::Path::new(colab["zip_path"].as_str().unwrap()).exists());
    let bad_audit = call_tool(
        &mut rpc,
        81,
        "tex_colab_pack",
        json!({ "project_dir": pdir, "action": "audit_hd", "colab_hd_path": colab["zip_path"].as_str().unwrap() }),
    );
    assert_eq!(bad_audit["passed"], false);

    // Phase 4: Dual-Track (/inserir-iso Trilha A 1x 4bpp TIM/TM2/resliced + Trilha B 4x HD) for BOTH EN and PT-BR + Prisma backup!
    let exp = call_tool(
        &mut rpc,
        9,
        "tex_export_pack",
        json!({ "project_dir": pdir, "require_approved": true, "auto_backup_prisma": true }),
    );
    assert_eq!(exp["dual_track_by_lang"]["en"]["layouts_exported"], 2);
    assert_eq!(exp["dual_track_by_lang"]["pt-BR"]["layouts_exported"], 1);
    // Verify Trilha A preserved 4bpp `.tm2` alongside `.png` and re-sliced the 2 tiles!
    let a_files: Vec<&str> = exp["dual_track_by_lang"]["en"]["track_a_files"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    let tm2_out = a_files
        .iter()
        .find(|p| p.ends_with(".tm2"))
        .expect("missing native 1x .tm2 in Trilha A");
    let redecoded_tm2 = gt_tex::decode_tm2(&fs::read(tm2_out).unwrap()).unwrap();
    assert_eq!(redecoded_tm2[0].bpp, 4, "Trilha A must preserve 4bpp TM2!");
    assert_eq!(exp["prisma_backup"]["skipped_unchanged"], false);
    assert!(
        std::path::Path::new(exp["prisma_backup"]["receipt"]["pack_path"].as_str().unwrap())
            .exists()
    );

    drop(stdin);
    let _ = child.wait();
}

#[test]
fn end_to_end_nanobanana_upscale_plan_wave_cache_ingest_and_html() {
    use image::{Rgba, RgbaImage};

    let tmp = tempdir().unwrap();
    let proj_dir = tmp.path().join("game_nb3");
    let src_dir = tmp.path().join("tex_nb3");
    let bk_dir = tmp.path().join("prisma_backup");
    fs::create_dir_all(&src_dir).unwrap();

    // 4 distinct 32x32 transparent icons (pack into 1x 4x4 atlas!) + 1 CLUT color variant of icon_0
    for i in 0..4u32 {
        let mut ic = RgbaImage::from_pixel(32, 32, Rgba([0, 0, 0, 0]));
        for y in (4 + i * 2)..(26 - i) {
            for x in (4 + i)..(28 - i * 2) {
                ic.put_pixel(x, y, Rgba([230, (60 + i * 40) as u8, 40, 255]));
            }
        }
        ic.save(src_dir.join(format!("cursor_{i}.png"))).unwrap();
        if i == 0 {
            let mut variant = ic.clone();
            for p in variant.pixels_mut() {
                if p[3] > 0 {
                    p[0] = 60;
                    p[1] = 180;
                    p[2] = 240;
                }
            }
            variant.save(src_dir.join("cursor_0_blue_clut.png")).unwrap();
        }
    }
    // 1x 4:3 opaque scene (T1-Wide 16:9) + 1x 3D terrain (Skip3D -> 0 NB3 quota!)
    RgbaImage::from_pixel(256, 192, Rgba([50, 90, 150, 255]))
        .save(src_dir.join("bg_town.png"))
        .unwrap();
    RgbaImage::from_pixel(128, 128, Rgba([70, 110, 60, 255]))
        .save(src_dir.join("terrain_grass.png"))
        .unwrap();

    run_cli(&[
        "init",
        "--project-dir",
        proj_dir.to_str().unwrap(),
        "--slug",
        "jh_nb3",
        "--name",
        "Jack Hunter NB3",
        "--source-lang",
        "ja",
        "--source-dir",
        src_dir.to_str().unwrap(),
        "--backup-dir",
        bk_dir.to_str().unwrap(),
    ]);

    let mut child = Command::new(bin())
        .env("GAMETRANS_DISABLE_PRISMA_PIPE", "1")
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn gametrans mcp");
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |req: Value| -> Value {
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).expect("valid JSON-RPC reply")
    };
    let call_tool = |rpc_fn: &mut dyn FnMut(Value) -> Value, id: u64, name: &str, args: Value| -> Value {
        let r = rpc_fn(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        }));
        assert!(
            !r["result"].get("isError").and_then(|v| v.as_bool()).unwrap_or(false),
            "MCP tool {name} returned error: {r}"
        );
        serde_json::from_str(r["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    let pdir = proj_dir.to_str().unwrap();

    let ext = call_tool(&mut rpc, 1, "tex_extract", json!({ "project_dir": pdir }));
    assert_eq!(ext["textures_extracted"], 7);
    assert_eq!(ext["unique_layouts"], 6); // cursor_0 + cursor_0_blue_clut collapsed!

    // Classify into separated category folders (01..05) before planning upscale!
    let cls = call_tool(&mut rpc, 101, "tex_classify", json!({ "project_dir": pdir }));
    assert_eq!(cls["total_layouts"], 6);
    assert!(std::path::Path::new(cls["folders"]["05_sprites_separados"].as_str().unwrap()).exists());

    // 0. Default target_runtime is `emulator` -> 4:3 scene stays T1 (no 16:9 outpainting!).
    let emu_plan = call_tool(
        &mut rpc,
        19,
        "tex_upscale_plan",
        json!({ "project_dir": pdir, "target_lang": "en" }),
    );
    assert_eq!(emu_plan["target_runtime"], "emulator");
    assert!(
        emu_plan["classifications"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["type_code"] != "T1-Wide")
    );

    // 1. Pilot sample (Step 1) with target_runtime=recomp: 1 per type (1x T3 + 1x T1-Wide)
    let pilot = call_tool(
        &mut rpc,
        2,
        "tex_upscale_plan",
        json!({ "project_dir": pdir, "target_lang": "en", "pilot_only": true, "target_runtime": "recomp" }),
    );
    assert_eq!(pilot["nb3_atlas_jobs_total"], 2);
    assert_eq!(pilot["skipped_3d_layouts"], 1);

    // 2. Full plan (recomp): 7 textures -> 2 NB3 atlas calls (-71.4% calls!) + wave_01.py script
    let plan = call_tool(
        &mut rpc,
        3,
        "tex_upscale_plan",
        json!({ "project_dir": pdir, "target_lang": "en", "scale": 4, "wave_size": 10, "target_runtime": "recomp" }),
    );
    assert_eq!(plan["nb3_atlas_jobs_total"], 2);
    assert_eq!(plan["nb3_calls_needed"], 2);
    assert!(plan["calls_saved_vs_naive_pct"].as_f64().unwrap() > 70.0);
    assert_eq!(plan["waves"].as_array().unwrap().len(), 1);
    assert!(std::path::Path::new(plan["waves"][0]["workflow_script_path"].as_str().unwrap()).exists());

    // 3. Wave dispatch packet for Antigravity `run_workflow` (1 wakeup/wave)
    let wave = call_tool(
        &mut rpc,
        4,
        "tex_upscale_run_wave",
        json!({ "project_dir": pdir, "wave_index": 1, "provider": "antigravity_workflow" }),
    );
    assert_eq!(wave["dispatched_count"], 2);

    // 4. Simulate NB3 returning raw images (for 16:9, replace solid mask strips with clean blue) -> ingest!
    let clean_wide_out = tmp.path().join("clean_wide_raw.png");
    let jobs = wave["jobs"].as_array().unwrap();
    let results: Vec<Value> = jobs
        .iter()
        .map(|j| {
            let aid = j["atlas_id"].as_str().unwrap();
            let inp = j["input_png"].as_str().unwrap();
            let outp = if aid.contains("t1_wide") {
                let (w, h) = image::image_dimensions(inp).unwrap();
                RgbaImage::from_pixel(w, h, Rgba([50, 90, 150, 255]))
                    .save(&clean_wide_out)
                    .unwrap();
                clean_wide_out.to_string_lossy().into_owned()
            } else {
                inp.to_string()
            };
            json!({
                "atlas_id": aid,
                "output_path": outp
            })
        })
        .collect();
    let ing = call_tool(
        &mut rpc,
        5,
        "tex_upscale_ingest",
        json!({ "project_dir": pdir, "results": results, "model_used": "NanoBanana 3" }),
    );
    assert_eq!(ing["atlases_ingested"], 2);
    assert_eq!(ing["layouts_updated"], 5); // 4 icons + 1 16:9 scene!
    assert_eq!(ing["qa_alert"], 0, "unexpected qa_alert: {ing}");
    assert!(std::path::Path::new(ing["qa_reports"]["en"].as_str().unwrap()).exists());

    // 4b. Zero-quota `force_reingest` with `color_lock=strict` reprocesses cached atlases without NB3 calls!
    let reing = call_tool(
        &mut rpc,
        51,
        "tex_upscale_ingest",
        json!({ "project_dir": pdir, "force_reingest": true, "color_lock": "strict" }),
    );
    assert_eq!(reing["atlases_ingested"], 2);
    assert_eq!(reing["qa_alert"], 0);

    // 5. Re-running `tex_upscale_plan` with unchanged inputs MUST hit immutable BLAKE3 cache -> 0 NB3 calls!
    let cached_plan = call_tool(
        &mut rpc,
        6,
        "tex_upscale_plan",
        json!({ "project_dir": pdir, "target_lang": "en", "scale": 4, "target_runtime": "recomp" }),
    );
    assert_eq!(cached_plan["nb3_cached_hits"], 2);
    assert_eq!(cached_plan["nb3_calls_needed"], 0);

    // 6. Upgraded conference HTML includes Fundo toggle, Zoom modal, UV IoU badge, and UV Diff details!
    let html = call_tool(
        &mut rpc,
        7,
        "tex_review_html",
        json!({ "project_dir": pdir, "target_lang": "en", "round": 1 }),
    );
    let html_src = fs::read_to_string(html["html_path"].as_str().unwrap()).unwrap();
    assert!(html_src.contains("cycleBg()"));
    assert!(html_src.contains("openZoom("));
    assert!(html_src.contains("UV IoU"));
    assert!(html_src.contains("Mapa UV Diff"));
    assert!(html_src.contains("T1-Wide"));
    assert!(html_src.contains("toggleBlink"));
    assert!(html_src.contains("Modo: 1 por vez"));

    // 7. Regression (analise #5): explicit missing font preset alongside typography must fail loudly!
    let bad_preset = rpc(json!({
        "jsonrpc": "2.0",
        "id": 77,
        "method": "tools/call",
        "params": {
            "name": "tex_recreate",
            "arguments": {
                "project_dir": pdir,
                "mode": "font_grid",
                "preset": "missing_preset",
                "font_presets_path": tmp.path().join("does_not_exist.toml").to_string_lossy(),
                "typography": { "text": "A" }
            }
        }
    }));
    assert_eq!(bad_preset["result"]["isError"], true);

    drop(stdin);
    let _ = child.wait();
}
