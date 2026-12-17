use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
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

    // A rejection must reach the next writer with the right draft and language.
    let mut audit = json!({
        "scene_id":"op_01", "target_lang":"pt-BR", "approved":false,
        "has_real_conflict":false, "model_used":"test", "summary":"Tom",
        "issues":[{"line_id":"L2","kind":"voice","detail":"Preservar a provocação.",
                   "blocks_approval":true}]
    });
    call_tool(&mut rpc, 71, "scene_submit_step",
        json!({"project_dir":pdir,"step":"step3","payload":audit}));
    let retry = call_tool(&mut rpc, 72, "scene_next",
        json!({"project_dir":pdir,"target_lang":"pt-BR"}));
    assert_eq!(retry["next_step"], "step2");
    assert_eq!(retry["previous_audit"]["issues"][0]["detail"], "Preservar a provocação.");
    let mut draft = retry["previous_step2"].clone();
    assert_eq!(draft["lines"]["L2"], "Calma, %s... não precisa perder a cabeça.");
    draft["lines"]["L2"] = json!("Que pressa é essa, %s?");
    call_tool(&mut rpc, 73, "scene_submit_step",
        json!({"project_dir":pdir,"step":"step2","payload":draft}));

    // A tie-break cannot install a rewrite that loses a placeholder.
    audit["has_real_conflict"] = json!(true);
    call_tool(&mut rpc, 74, "scene_submit_step",
        json!({"project_dir":pdir,"step":"step3","payload":audit}));
    let vote = |text: &str| {
        let votes: Vec<_> = ["writer_1","writer_2","master"].iter().map(|role| {
            json!({"voter_role":role,"model_used":"test","chosen_lines":{"L2":text},"rationale":"tone"})
        }).collect();
        json!({"project_dir":pdir,"step":"step4","payload":{
            "scene_id":"op_01","target_lang":"pt-BR","votes":votes,"winning_lines":{"L2":text}
        }})
    };
    let bad = rpc(json!({"jsonrpc":"2.0","id":75,"method":"tools/call","params":{
        "name":"scene_submit_step","arguments":vote("Que pressa!")
    }}));
    assert!(bad.to_string().contains("TAG_MISMATCH"), "{bad}");
    let pending = call_tool(&mut rpc, 76, "scene_next",
        json!({"project_dir":pdir,"target_lang":"pt-BR"}));
    assert_eq!(pending["next_step"], "step4");
    assert_eq!(pending["step2"]["lines"]["L2"], draft["lines"]["L2"]);
    let resolved = call_tool(&mut rpc, 77, "scene_submit_step", vote("Está com pressa, %s?"));
    assert_eq!(resolved["state"], "reviewed");

    {
        let (id, lang) = (8u64, "en");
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

    // The user's TSV names the image each card showed.
    let write_tsv = |html: &str| {
        let image_of = |key: &str| {
            let card = html.split("<article").find(|c| c.contains(&format!("data-key=\"{key}\""))).unwrap();
            card.split("data-img=\"").nth(1).unwrap().split('"').next().unwrap().to_string()
        };
        let path = tmp.path().join("r1.tsv");
        fs::write(
            &path,
            format!(
                "id\tlayout\tarquivo_rep\tvariantes\tstatus\tjustificativa\timagem\n1\t{tm2_layout_key}\trep\t1\taprovado\t\t{}\n2\t{tile_layout_key}\trep\t2\taprovado\t\t{}\n",
                image_of(&tm2_layout_key),
                image_of(&tile_layout_key)
            ),
        )
        .unwrap();
        path
    };
    let tsv_path = write_tsv(&html_str);
    let imp_en = call_tool(
        &mut rpc,
        7,
        "tex_review_import_tsv",
        json!({ "project_dir": pdir, "target_lang": "en", "tsv_path": tsv_path.to_str().unwrap() }),
    );
    assert_eq!(imp_en["approved_count"], 2);

    let conf_pt = call_tool(
        &mut rpc,
        72,
        "tex_review_html",
        json!({ "project_dir": pdir, "target_lang": "pt-BR", "round": 1 }),
    );
    let tsv_path = write_tsv(&fs::read_to_string(conf_pt["html_path"].as_str().unwrap()).unwrap());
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

    // The pack brings back the database and the translated images, in the same places.
    let restored = tmp.path().join("restored");
    let back = call_tool(
        &mut rpc,
        10,
        "backup_restore",
        json!({ "pack_path": exp["prisma_backup"]["receipt"]["pack_path"], "out_dir": restored.to_str().unwrap() }),
    );
    assert_eq!(back["digest_matches_manifest"], true, "{back}");
    assert!(back["warning"].as_str().unwrap().contains("move the restored folder"), "{back}");
    assert!(restored.join(".gametrans/project.redb").is_file());
    assert!(restored.join(".gametrans/textures/translated/en").read_dir().unwrap().next().is_some());
    assert!(!restored.join(".gametrans/textures/extracted_png").exists());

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

#[test]
fn fmv_undub_pipeline_gate_and_export() {
    let tmp = tempdir().unwrap();
    let pdir_p = tmp.path().join("proj");
    let audio_dir = tmp.path().join("audio");
    fs::create_dir_all(&audio_dir).unwrap();
    let wav = audio_dir.join("op_jp.wav");
    let mp3 = audio_dir.join("ed_jp.mp3");
    fs::write(&wav, b"RIFF0000WAVE").unwrap();
    fs::write(&mp3, b"ID3").unwrap();

    // Seed project + one localized EN line to verify HTML/SRT pull Step 2 text from project.redb.
    let src_dir = tmp.path().join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        src_dir.join("fmv.json"),
        serde_json::to_string(&json!({
            "scenes": [{
                "id": "fmv_op",
                "arc_id": "fmv_op",
                "is_key_scene": true,
                "lines": [{"line_id": "FMV_OP_001", "speaker_id": "Hero", "source": "行くぞ！"}]
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let pdir = pdir_p.to_str().unwrap();
    run_cli(&[
        "init",
        "--project-dir", pdir,
        "--slug", "demo",
        "--name", "Demo Game",
        "--source-dir", src_dir.to_str().unwrap(),
    ]);
    run_cli(&["scan", "--project-dir", pdir]);

    let mut child = Command::new(bin())
        .arg("mcp")
        .env("GAMETRANS_DISABLE_PRISMA_PIPE", "1")
        .env("GAMETRANS_AUDIO_PYTHON", tmp.path().join("missing_py.exe"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |req: Value| -> Value {
        writeln!(stdin, "{}", req).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };

    let list_r = rpc(json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}));
    let names: Vec<&str> = list_r["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(names.len() >= 38, "expected >=38 tools, got {}", names.len());
    for expected in ["fmv_init", "fmv_align", "fmv_review_html", "fmv_apply_edits"] {
        assert!(names.contains(&expected), "missing MCP tool {expected}");
    }

    // Submit Step 1 & Step 2 EN (including </script> to verify HTML escaping).
    let s1 = rpc(json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step1","payload":{"scene_id":"fmv_op","source_lang":"ja","summary":"ok","tone_profile":"urgent","beats":[],"invariants":[],"cjk_notes":[],"model_used":"test","created_at":"2026-12-15T12:00:00Z"}}}}));
    assert_ne!(s1["result"]["isError"], true, "{s1}");
    let s2 = rpc(json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step2","payload":{"scene_id":"fmv_op","target_lang":"en","lines":{"FMV_OP_001":"Let's go! </script>"},"translator_notes":"","model_used":"test","attempt":1,"created_at":"2026-12-15T12:01:00Z"}}}}));
    assert_ne!(s2["result"]["isError"], true, "{s2}");

    // 1. fmv_init warns on MP3 and reports missing audio_venv.
    let init_r = rpc(json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"fmv_init","arguments":{
        "project_dir": pdir,
        "fmvs": [
            {
                "slug": "op",
                "title": "Opening",
                "disc": 1,
                "fps": 15.0,
                "duration_sec": 20.0,
                "audio_path": wav.to_string_lossy(),
                "cues": [
                    {"source": "行くぞ！", "speaker": "Hero", "start": 1.0, "end": 2.0},
                    {"source": "うおお！", "speaker": "Boss", "start": 3.0, "end": 4.0},
                    {"source": "よし。", "speaker": "Hero", "start": 5.0, "end": 6.0}
                ]
            },
            {
                "slug": "ed",
                "fps": 30.0,
                "duration_sec": 10.0,
                "audio_path": mp3.to_string_lossy(),
                "cues": [{"source": "終わり", "start": 1.0, "end": 2.0}]
            }
        ]
    }}}));
    assert_ne!(init_r["result"]["isError"], true, "{init_r}");
    let init_v: Value = serde_json::from_str(init_r["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(init_v["fmv_count"], 2);
    assert_eq!(init_v["total_cues"], 4);
    assert_eq!(init_v["warnings"].as_array().unwrap().len(), 1);
    assert_eq!(init_v["audio_python_ready"], false);

    // 2. fmv_align fails loudly when audio_venv is missing.
    let bad_align = rpc(json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"fmv_align","arguments":{"project_dir":pdir}}}));
    assert_eq!(bad_align["result"]["isError"], true);

    // 3. fmv_review_html renders standalone HTML with escaped </script> and localized line.
    let rev_r = rpc(json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"fmv_review_html","arguments":{"project_dir":pdir}}}));
    assert_ne!(rev_r["result"]["isError"], true, "{rev_r}");
    let rev_v: Value = serde_json::from_str(rev_r["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let html = fs::read_to_string(rev_v["html_path"].as_str().unwrap()).unwrap();
    assert!(html.contains(r"Let's go! <\/script>"));
    assert!(!html.contains("Let's go! </script>"));

    // 4. fmv_apply_edits rejects unknown line_id and frame-level overlap at 15 fps.
    let bad_lid = rpc(json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"fmv_apply_edits","arguments":{"project_dir":pdir,"edits":{"FMV_NOPE_999":{"start":1.0}}}}}));
    assert_eq!(bad_lid["result"]["isError"], true);
    let bad_ov = rpc(json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"fmv_apply_edits","arguments":{"project_dir":pdir,"edits":{"FMV_OP_002":{"start":2.02,"end":3.0}}}}}));
    assert_eq!(bad_ov["result"]["isError"], true);

    // 5. Without approve=true, export of fmv_index.json / SRT is blocked, while scenes JSON is emitted.
    let blk_r = rpc(json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"fmv_apply_edits","arguments":{"project_dir":pdir,"edits":{"FMV_OP_002":{"skip":true},"FMV_OP_003":{"start":5.2,"end":6.4}}}}}));
    assert_ne!(blk_r["result"]["isError"], true, "{blk_r}");
    let blk_v: Value = serde_json::from_str(blk_r["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(blk_v["export_blocked"], true);
    assert!(std::path::Path::new(blk_v["scenes_path"].as_str().unwrap()).exists());
    assert!(!pdir_p.join(".gametrans/fmv/export/fmv_index.json").exists());

    // 6. With approve=true, exports fmv_index.json (preserving line_id 003) and SRT (omitting skipped 002).
    let ok_r = rpc(json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"fmv_apply_edits","arguments":{"project_dir":pdir,"approve":true}}}));
    assert_ne!(ok_r["result"]["isError"], true, "{ok_r}");
    let ok_v: Value = serde_json::from_str(ok_r["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(ok_v["export_blocked"], false);
    assert_eq!(ok_v["active_cues"], 3);
    assert_eq!(ok_v["skipped_cues"], 1);
    let srt = fs::read_to_string(pdir_p.join(".gametrans/fmv/export/srt/op_en.srt")).unwrap();
    assert!(srt.contains("Let's go! </script>"));
    assert!(!srt.contains("うおお！"));
    assert!(srt.contains("00:00:05,200 --> 00:00:06,400"));

    // 7. Path-traversal slug and unsafe line_id rejected.
    let bad_slug = rpc(json!({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"fmv_init","arguments":{"project_dir":pdir,"fmvs":[{"slug":"../evil","fps":15.0,"duration_sec":5.0,"audio_path":wav.to_string_lossy()}]}}}));
    assert_eq!(bad_slug["result"]["isError"], true);
    let bad_cue_id = rpc(json!({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"fmv_init","arguments":{"project_dir":pdir,"fmvs":[{"slug":"ok","fps":15.0,"duration_sec":5.0,"audio_path":wav.to_string_lossy(),"cues":[{"line_id":"../bad","source":"あ"}]}]}}}));
    assert_eq!(bad_cue_id["result"]["isError"], true);

    // 8. Regressions (analise #2, #5, #7): bare --out filename, SOURCE dropdown, total_frames=0 export.
    assert!(html.contains("curLang === 'source' ? c.source"));
    let bare_out = Command::new(bin())
        .current_dir(tmp.path())
        .args(["fmv-review-html", "--project-dir", pdir, "--out", "bare_review.html"])
        .output()
        .unwrap();
    assert!(bare_out.status.success(), "bare --out failed: {}", String::from_utf8_lossy(&bare_out.stderr));
    assert!(tmp.path().join("bare_review.html").is_file());

    let mp = pdir_p.join(".gametrans/fmv/manifest.json");
    let mut mf: Value = serde_json::from_str(&fs::read_to_string(&mp).unwrap()).unwrap();
    mf["fmvs"][0]["total_frames"] = json!(0);
    fs::write(&mp, serde_json::to_string(&mf).unwrap()).unwrap();
    let ok2 = rpc(json!({"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"fmv_apply_edits","arguments":{"project_dir":pdir,"approve":true}}}));
    assert_ne!(ok2["result"]["isError"], true, "{ok2}");
    let idx: Value = serde_json::from_str(&fs::read_to_string(pdir_p.join(".gametrans/fmv/export/fmv_index.json")).unwrap()).unwrap();
    assert_eq!(idx[0]["cues"][0]["start_frame"], 15);
    assert_eq!(idx[0]["cues"][2]["end_frame"], 96);

    drop(stdin);
    let _ = child.wait();

    // 9. Regression (analise #3): fmv_align --slugs ed preserves edited `op` despite stale align_result.json.
    if let Ok(py) = Command::new("python").arg("--version").output()
        && py.status.success()
    {
        let mock_py = tmp.path().join("mock_py.cmd");
        let work_dir = pdir_p.join(".gametrans/fmv/work");
        fs::create_dir_all(&work_dir).unwrap();
        fs::write(
            work_dir.join("align_result.json"),
            serde_json::to_string(&json!({
                "fmvs": {
                    "op": {"cues": [{"line_id":"FMV_OP_001","start":9.9,"end":10.9,"old_start":1.0,"old_end":2.0}]},
                    "ed": {"cues": [{"line_id":"FMV_ED_001","start":4.0,"end":5.0,"old_start":1.0,"old_end":2.0}]}
                }
            })).unwrap(),
        ).unwrap();
        fs::write(&mock_py, "@echo {\"ok\":true}\r\n").unwrap();
        let st = Command::new(bin())
            .args([
                "fmv-align", "--project-dir", pdir, "--mode", "align",
                "--slugs", "ed", "--python", mock_py.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st.status.success(), "mock fmv-align failed: {}", String::from_utf8_lossy(&st.stderr));
        let mf2: Value = serde_json::from_str(&fs::read_to_string(&mp).unwrap()).unwrap();
        assert_eq!(mf2["fmvs"][0]["cues"][0]["start"], 1.0); // untouched!
        assert_eq!(mf2["fmvs"][1]["cues"][0]["start"], 4.0); // updated!
    }
}

#[test]
fn western_insertion_pipeline_and_disc_pack() {
    let tmp = tempdir().unwrap();
    let pdir_p = tmp.path().join("proj");
    let src_dir = tmp.path().join("scripts");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        src_dir.join("dlg.json"),
        serde_json::to_string_pretty(&json!({
            "scenes": [{
                "id": "s_intro",
                "lines": [
                    {"line_id": "L1", "source": "「%s、回復薬を%d個！」"},
                    {"line_id": "L2", "source": "はい"}
                ]
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let pdir = pdir_p.to_str().unwrap();
    run_cli(&[
        "init", "--project-dir", pdir, "--slug", "demo", "--name", "Demo",
        "--source-lang", "ja", "--source-dir", src_dir.to_str().unwrap(),
    ]);
    run_cli(&["scan", "--project-dir", pdir]);

    let mut child = Command::new(bin())
        .env("GAMETRANS_DISABLE_PRISMA_PIPE", "1")
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |req: Value| -> Value {
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };

    // Submit Step 1-3 for PT-BR with accented chars & smart quotes.
    let s1 = rpc(json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step1","payload":{"scene_id":"s_intro","source_lang":"ja","summary":"ok","tone_profile":"t","beats":[],"invariants":[],"cjk_notes":[],"model_used":"t"}}}}));
    assert_ne!(s1["result"]["isError"], true, "{s1}");
    let s2 = rpc(json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step2","payload":{"scene_id":"s_intro","target_lang":"pt-BR","lines":{"L1":"“%s, %d poções!”","L2":"Sim"},"model_used":"t"}}}}));
    assert_ne!(s2["result"]["isError"], true, "{s2}");
    let s3 = rpc(json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step3","payload":{"scene_id":"s_intro","target_lang":"pt-BR","approved":true,"has_real_conflict":false,"issues":[],"summary":"ok","model_used":"t"}}}}));
    assert_ne!(s3["result"]["isError"], true, "{s3}");

    // 1. insert_init with ps1_sjis_jp writes profile + guide.
    let init = rpc(json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"insert_init","arguments":{"project_dir":pdir,"preset":"ps1_sjis_jp"}}}));
    assert_ne!(init["result"]["isError"], true, "{init}");
    let init_v: Value = serde_json::from_str(init["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(std::path::Path::new(init_v["profile_path"].as_str().unwrap()).is_file());
    assert!(std::path::Path::new(init_v["guide_path"].as_str().unwrap()).is_file());

    // 2. insert_rules catches PT-BR in Shift-JIS, SOV->SVO multi-var, and unverified critical quirks.
    let rules = rpc(json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"insert_rules","arguments":{"project_dir":pdir,"include_guide":true}}}));
    assert_ne!(rules["result"]["isError"], true, "{rules}");
    let rules_v: Value = serde_json::from_str(rules["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let risk_ids: Vec<&str> = rules_v["risks"].as_array().unwrap().iter().filter_map(|r| r["id"].as_str()).collect();
    assert!(risk_ids.contains(&"PT_BR_DIACRITICS_ENCODING"), "{risk_ids:?}");
    assert!(risk_ids.contains(&"SOV_SVO_MULTI_VAR"), "{risk_ids:?}");
    assert!(risk_ids.contains(&"UNVERIFIED_CRITICAL_QUIRKS"), "{risk_ids:?}");
    assert!(rules_v["guide_markdown"].as_str().unwrap().contains("Regras de Inserção"));

    // 3. scene_context_pack and scene_next expose insertion_hints; unknown target_ids & xdelta overwrite rejected.
    let ctx = rpc(json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"scene_context_pack","arguments":{"project_dir":pdir,"scene_id":"s_intro"}}}));
    let ctx_v: Value = serde_json::from_str(ctx["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(ctx_v["insertion_hints"]["encoding"], "shift_jis");
    let nxt = rpc(json!({"jsonrpc":"2.0","id":61,"method":"tools/call","params":{"name":"scene_next","arguments":{"project_dir":pdir,"target_lang":"en"}}}));
    let nxt_v: Value = serde_json::from_str(nxt["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(nxt_v["insertion_hints"]["encoding"], "shift_jis");

    // 4. insert_font_plan detects missing PT-BR chars and generates remap + 1bpp atlas + font_widths.json.
    let fp = rpc(json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"insert_font_plan","arguments":{"project_dir":pdir,"target_langs":["pt-BR"],"generate_remap":true,"start_hex":"E0","end_hex":"FF","render_atlas":true,"cell_w":12,"cell_h":12,"bpp":1}}}));
    assert_ne!(fp["result"]["isError"], true, "{fp}");
    let fp_v: Value = serde_json::from_str(fp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(fp_v["remap_count"].as_u64().unwrap() > 10);
    assert!(std::path::Path::new(fp_v["remap_tbl_path"].as_str().unwrap()).is_file());
    assert!(std::path::Path::new(fp_v["atlas_png_path"].as_str().unwrap()).is_file());
    assert!(std::path::Path::new(fp_v["atlas_bin_path"].as_str().unwrap()).is_file());
    assert!(std::path::Path::new(fp_v["font_widths_path"].as_str().unwrap()).is_file());

    // 5. insert_prepare blocks under ps1_sjis_jp (unverified quirks + disallowed PT-BR diacritics).
    let blk = rpc(json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"insert_prepare","arguments":{"project_dir":pdir,"target_lang":"pt-BR"}}}));
    let blk_v: Value = serde_json::from_str(blk["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(blk_v["export_blocked"], true);
    assert!(blk_v["counts_by_code"]["DISALLOWED_DIACRITIC"].as_u64().unwrap() >= 1);

    // 6. Switch to UTF-8 profile with a pointer_table LZSS-compressed binary target & pass gate.
    let mut clean_bin_raw = vec![0u8; 0x60];
    // A menu line nobody translated, where the first target would otherwise start writing.
    clean_bin_raw[8..16].copy_from_slice(b"ORIGINAL");
    let clean_bin_lzss = gt_tex::compress_and_verify_roundtrip("lzss", &clean_bin_raw).unwrap();
    let in_file = pdir_p.join("clean.lzss");
    let out_file = pdir_p.join("patched.lzss");
    let slot_file = pdir_p.join("slots.json");
    fs::write(&in_file, &clean_bin_lzss).unwrap();
    fs::write(
        &slot_file,
        serde_json::to_string(&json!({
            "L1": {"pointer_offset": 0},
            "L2": {"pointer_offset": 4}
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(pdir_p.join("slots_menu.json"), r#"{"L2":{"pointer_offset":88},"L9":{"pointer_offset":92,"orig_offset":8,"orig_len":8}}"#).unwrap();
    let prof_toml = format!(
        r#"
[game]
slug = "demo"
title = "Demo"
platform = "PS2"
target_langs = ["pt-BR"]
[encoding]
kind = "utf8"
terminator_hex = "00"
string_align = 4
[normalization]
fold_smart_quotes = true
diacritics = "keep"
[tags]
ordered_tags = ["%s", "%d"]
[wrap]
mode = "preserve_manual"
[boxes.default]
forbid_empty = true
[[targets]]
id = "main_script"
kind = "pointer_table"
source_file = "clean.lzss"
output_file = "patched.lzss"
compression = "lzss"
slot_map_path = "slots.json"
pointer_kind = "u32_le"
align = 4
regions = [{{ start = 8, end = 80 }}]
reserved_ranges = []
[[targets]]
id = "menu"
kind = "pointer_table"
source_file = "clean.lzss"
output_file = "patched.lzss"
compression = "lzss"
slot_map_path = "slots_menu.json"
pointer_kind = "u32_le"
align = 4
regions = [{{ start = 8, end = 80 }}]
"#
    );
    fs::write(pdir_p.join(".gametrans/insertion_profile.toml"), prof_toml).unwrap();

    let ok_p = rpc(json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"insert_prepare","arguments":{"project_dir":pdir,"target_lang":"pt-BR"}}}));
    assert_ne!(ok_p["result"]["isError"], true, "{ok_p}");
    let ok_v: Value = serde_json::from_str(ok_p["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(ok_v["gate_passed"], true, "{ok_v}");
    assert_eq!(ok_v["export_blocked"], false);

    // 7. insert_apply writes LZSS-compressed patched.lzss without touching clean.lzss.
    let app = rpc(json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"insert_apply","arguments":{"project_dir":pdir,"target_lang":"pt-BR"}}}));
    assert_ne!(app["result"]["isError"], true, "{app}");
    let app_v: Value = serde_json::from_str(app["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(app_v["targets_processed"], 2);
    assert_eq!(fs::read(&in_file).unwrap(), clean_bin_lzss);
    let dec = gt_tex::decompress_by_name("lzss", &fs::read(&out_file).unwrap()).unwrap();
    let p1 = u32::from_le_bytes(dec[0..4].try_into().unwrap()) as usize;
    assert!(dec[p1..].starts_with("\"%s, %d poções!\"".as_bytes()), "second target erased the first one's patches");
    for ptr in [4, 88] {
        let at = u32::from_le_bytes(dec[ptr..ptr + 4].try_into().unwrap()) as usize;
        assert!(dec[at..].starts_with(b"Sim\0"), "pointer {ptr}");
    }
    assert_eq!(&dec[8..16], b"ORIGINAL", "the first target wrote over the second one's untranslated line");
    // Applying only one of the targets that share an output would drop the other's patches.
    let half = rpc(json!({"jsonrpc":"2.0","id":101,"method":"tools/call","params":{"name":"insert_apply","arguments":{"project_dir":pdir,"target_lang":"pt-BR","target_ids":"menu"}}}));
    assert_eq!(half["result"]["isError"], true, "{half}");

    // 8. disc_pack inspect + verify on a tiny valid MODE2/2352 disc via MCP.
    let mut disc = vec![0u8; 22 * gt_tex::disc_write::SECTOR_2352];
    for lba in 0..22u32 {
        let s = gt_tex::disc_write::build_mode2_form1_sector(lba, [0, 0, 0x08, 0], &[]);
        disc[lba as usize * 2352..(lba as usize + 1) * 2352].copy_from_slice(&s);
    }
    let mut pvd = [0u8; 2048];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[80..84].copy_from_slice(&22u32.to_le_bytes());
    pvd[158..162].copy_from_slice(&18u32.to_le_bytes());
    pvd[166..170].copy_from_slice(&2048u32.to_le_bytes());
    let spvd = gt_tex::disc_write::build_mode2_form1_sector(16, [0, 0, 0x08, 0], &pvd);
    disc[16 * 2352..17 * 2352].copy_from_slice(&spvd);
    let disc_p = tmp.path().join("tiny.bin");
    fs::write(&disc_p, &disc).unwrap();
    let dv = rpc(json!({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"disc_pack","arguments":{"action":"verify","source_image":disc_p.to_str().unwrap()}}}));
    assert_ne!(dv["result"]["isError"], true, "{dv}");
    let dv_v: Value = serde_json::from_str(dv["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(dv_v["passed"], true, "{dv_v}");
    assert_eq!(dv_v["sectors_checked_ecc"], 22);

    // 9. Check the editorial tool alongside insertion and disc safety.
    let bad_t = rpc(json!({"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"insert_apply","arguments":{"project_dir":pdir,"target_lang":"pt-BR","target_ids":"nope"}}}));
    assert_eq!(bad_t["result"]["isError"], true);
    let bad_xd = rpc(json!({"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"disc_pack","arguments":{"action":"xdelta","source_image":disc_p.to_str().unwrap(),"modified_image":disc_p.to_str().unwrap(),"patch_path":disc_p.to_str().unwrap()}}}));
    assert_eq!(bad_xd["result"]["isError"], true);
    let tl = rpc(json!({"jsonrpc":"2.0","id":12,"method":"tools/list","params":{}}));
    let tools=tl["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(),47);
    assert!(tools.iter().any(|t|t["name"]=="editorial"));
    assert!(tools.iter().any(|t|t["name"]=="insert_qa_vision"));

    drop(stdin);
    let _ = child.wait();
}

#[test]
fn multi_agent_leases_mcp_profiles_selective_impact_tsv_import_and_batch_jsonl() {
    let tmp = tempdir().unwrap();
    let pdir_p = tmp.path().join("proj");
    let src_dir = tmp.path().join("scripts");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        src_dir.join("ch1.json"),
        serde_json::to_string_pretty(&json!({
            "scenes": [
                {"id": "s_a", "arc_id": "a1", "lines": [{"line_id": "L1", "speaker_id": "rei", "source": "遺物を守れ。"}]},
                {"id": "s_b", "arc_id": "a1", "lines": [{"line_id": "L1", "speaker_id": "rei", "source": "急げ。"}]}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let pdir = pdir_p.to_str().unwrap();
    run_cli(&[
        "init", "--project-dir", pdir, "--slug", "ag", "--name", "Agentic",
        "--source-lang", "ja", "--source-dir", src_dir.to_str().unwrap(),
    ]);
    run_cli(&["scan", "--project-dir", pdir]);

    // Start MCP server with --profile editorial (focused agent tool surface).
    let mut child = Command::new(bin())
        .env("GAMETRANS_DISABLE_PRISMA_PIPE", "1")
        .args(["mcp", "--profile", "editorial"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |req: Value| -> Value {
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };

    // 1. Editorial profile exposes compact toolset (22 tools instead of 46).
    let tl = rpc(json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}));
    let tools = tl["result"]["tools"].as_array().unwrap();
    assert!(tools.len() >= 18 && tools.len() <= 24, "got {} tools", tools.len());
    assert!(!tools.iter().any(|t| t["name"] == "disc_pack"));

    // 2. Parallel subagent lease: subagent_1 claims s_a step1, so subagent_2 automatically gets s_b step1!
    let c1 = rpc(json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"scene_next","arguments":{"project_dir":pdir,"agent_id":"subagent_1","lease_secs":120}}}));
    let v1: Value = serde_json::from_str(c1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(v1["scene"]["id"], "s_a");
    assert_eq!(v1["lease"]["agent_id"], "subagent_1");

    let c2 = rpc(json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scene_next","arguments":{"project_dir":pdir,"agent_id":"subagent_2","lease_secs":120}}}));
    let v2: Value = serde_json::from_str(c2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(v2["scene"]["id"], "s_b");

    // 3. Batch JSONL import brings s_a and s_b through Steps 1-3 cleanly.
    rpc(json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"glossary_upsert","arguments":{"project_dir":pdir,"entries":[{"source":"遺物","en":"Relic","pt_br":"Relíquia","category":"item","notes":"","locked_by_user":true}]}}}));
    let batch_out = tmp.path().join("batch_done.jsonl");
    let rows = [
        json!({"key":"step1|s_a","text": json!({"summary":"Guard the relic.","tone_profile":"urgent"}).to_string()}),
        json!({"key":"step1|s_b","text": json!({"summary":"Hurry.","tone_profile":"urgent"}).to_string()}),
        json!({"key":"step2|s_a|en","text": json!({"lines":{"L1":"Protect the Relic."}}).to_string()}),
        json!({"key":"step2|s_a|pt-BR","text": json!({"lines":{"L1":"Proteja a Relíquia."}}).to_string()}),
        json!({"key":"step2|s_b|en","text": json!({"lines":{"L1":"Hurry up."}}).to_string()}),
        json!({"key":"step2|s_b|pt-BR","text": json!({"lines":{"L1":"Depressa."}}).to_string()}),
        json!({"key":"step3|s_a|en","text": json!({"approved":true,"has_real_conflict":false,"summary":"ok"}).to_string()}),
        json!({"key":"step3|s_a|pt-BR","text": json!({"approved":true,"has_real_conflict":false,"summary":"ok"}).to_string()}),
        json!({"key":"step3|s_b|en","text": json!({"approved":true,"has_real_conflict":false,"summary":"ok"}).to_string()}),
        json!({"key":"step3|s_b|pt-BR","text": json!({"approved":true,"has_real_conflict":false,"summary":"ok"}).to_string()}),
    ];
    let body: String = rows.iter().map(|r| format!("{r}
")).collect();
    fs::write(&batch_out, body).unwrap();

    let bi = rpc(json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"batch_run","arguments":{"project_dir":pdir,"mode":"import_jsonl","jsonl_path":batch_out.to_str().unwrap()}}}));
    assert_ne!(bi["result"]["isError"], true, "{bi}");
    let biv: Value = serde_json::from_str(bi["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(biv["imported_step3"], 4);

    // 4. Selective impact: adding a PT-BR-only variant reopens ONLY s_a PT-BR (Step 1 and s_a EN stay Reviewed!).
    rpc(json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"editorial","arguments":{"project_dir":pdir,"action":"impact"}}}));
    let cfg_ed = rpc(json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"editorial","arguments":{"project_dir":pdir,"action":"configure","variants":[{"source":"遺物","lang":"pt-BR","forms":["Relíquias"]}]}}}));
    let cfg_v: Value = serde_json::from_str(cfg_ed["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(cfg_v["reopened"], json!(["s_a"]));

    let nxt = rpc(json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"scene_next","arguments":{"project_dir":pdir}}}));
    let nxt_v: Value = serde_json::from_str(nxt["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(nxt_v["next_step"], "step2", "Step 1 must NOT be discarded by PT-BR-only variant change!");
    assert_eq!(nxt_v["target_lang"], "pt-BR");

    // Put s_a PT-BR back to Reviewed using the new approved variant "Relíquias".
    rpc(json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step2","payload":{"scene_id":"s_a","target_lang":"pt-BR","lines":{"L1":"Proteja as Relíquias."},"model_used":"t"}}}}));
    rpc(json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step3","payload":{"scene_id":"s_a","target_lang":"pt-BR","approved":true,"has_real_conflict":false,"summary":"ok","model_used":"t"}}}}));

    // 5. Editorial HTML + TSV import: approve s_a EN to Audited, reject s_a PT-BR for revision, ignore stale s_b hash!
    let html = rpc(json!({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"review_editorial_html","arguments":{"project_dir":pdir}}}));
    let hv: Value = serde_json::from_str(html["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let html_body = fs::read_to_string(hv["html_path"].as_str().unwrap()).unwrap();
    assert!(html_body.contains("data-hash-en="));
    assert!(html_body.contains("data-hash-pt="));

    let tsv_p = tmp.path().join("revisao.tsv");
    fs::write(
        &tsv_p,
        "scene_id	target_lang	status	draft_hash	justificativa
s_a	en	aprovado		Perfeito
s_a	pt-BR	recusado		Usar imperativo na 2a pessoa: Protege as Relíquias.
s_b	en	aprovado	deadbeef_stale_hash	Mudou
",
    )
    .unwrap();

    let imp = rpc(json!({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"review_editorial_html","arguments":{"project_dir":pdir,"import_tsv_path":tsv_p.to_str().unwrap()}}}));
    assert_ne!(imp["result"]["isError"], true, "{imp}");
    let imp_v: Value = serde_json::from_str(imp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(imp_v["approved_count"], 1);
    assert_eq!(imp_v["rejected_count"], 1);
    assert_eq!(imp_v["ignored_rows"].as_array().unwrap().len(), 1);

    // s_a PT-BR is now queued for Step 2 with the human TSV feedback attached in previous_audit!
    let rev_next = rpc(json!({"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"scene_next","arguments":{"project_dir":pdir}}}));
    let rev_v: Value = serde_json::from_str(rev_next["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(rev_v["scene"]["id"], "s_a");
    assert_eq!(rev_v["target_lang"], "pt-BR");
    assert!(rev_v["previous_audit"]["summary"].as_str().unwrap().contains("Protege as Relíquias"));

    // 6. Approving a Step1Done (previously rejected) draft via TSV must transition cleanly to Audited!
    let tsv_reapprove = tmp.path().join("reapprove.tsv");
    fs::write(
        &tsv_reapprove,
        "scene_id\ttarget_lang\tstatus\tdraft_hash\tjustificativa\ns_a\tpt-BR\taprovado\t\tAprovado direto\n",
    )
    .unwrap();
    let imp2 = rpc(json!({"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"review_editorial_html","arguments":{"project_dir":pdir,"import_tsv_path":tsv_reapprove.to_str().unwrap()}}}));
    assert_ne!(imp2["result"]["isError"], true, "{imp2}");
    let imp2_v: Value = serde_json::from_str(imp2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(imp2_v["approved_count"], 1);

    // 7. Invalid target_lang in import_tsv_path must return an explicit error (not silently apply to all langs).
    let bad_lang = rpc(json!({"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"review_editorial_html","arguments":{"project_dir":pdir,"import_tsv_path":tsv_reapprove.to_str().unwrap(),"target_lang":"ptbr"}}}));
    assert_eq!(bad_lang["result"]["isError"], true, "{bad_lang}");

    drop(stdin);
    let _ = child.wait();
}

#[test]
fn insert_qa_vision_and_disc_pack_xdelta_gate_e2e() {
    let tmp = tempdir().unwrap();
    let pdir_p = tmp.path().join("proj");
    let src_dir = tmp.path().join("scripts");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        src_dir.join("dlg.json"),
        serde_json::to_string_pretty(&json!({
            "scenes": [{
                "id": "s_relic",
                "lines": [
                    {"line_id": "L1", "source": "「ドラゴンの遺物だ！」"},
                    {"line_id": "L2", "source": "○ボタンを押せ"}
                ]
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    let pdir = pdir_p.to_str().unwrap();
    run_cli(&[
        "init", "--project-dir", pdir, "--slug", "vproj", "--name", "Vision Proj",
        "--source-lang", "ja", "--source-dir", src_dir.to_str().unwrap(),
    ]);
    run_cli(&["scan", "--project-dir", pdir]);

    let mut child = Command::new(bin())
        .env("GAMETRANS_DISABLE_PRISMA_PIPE", "1")
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |req: Value| -> Value {
        writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };

    // 1. Approve scene in PT-BR with diacritics ("Relíquia do Dragão!") and configure pc_utf8 + [disc].require_vision_gate.
    let s1 = rpc(json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step1","payload":{"scene_id":"s_relic","source_lang":"ja","summary":"ok","tone_profile":"t","beats":[],"invariants":[],"cjk_notes":[],"model_used":"t"}}}}));
    assert_ne!(s1["result"]["isError"], true, "{s1}");
    let s2 = rpc(json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step2","payload":{"scene_id":"s_relic","target_lang":"pt-BR","lines":{"L1":"Relíquia do Dragão!","L2":"Pressione ○"},"model_used":"t"}}}}));
    assert_ne!(s2["result"]["isError"], true, "{s2}");
    let s3 = rpc(json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"scene_submit_step","arguments":{"project_dir":pdir,"step":"step3","payload":{"scene_id":"s_relic","target_lang":"pt-BR","approved":true,"has_real_conflict":false,"issues":[],"summary":"ok","model_used":"t"}}}}));
    assert_ne!(s3["result"]["isError"], true, "{s3}");

    let init_r = rpc(json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"insert_init","arguments":{"project_dir":pdir,"preset":"pc_utf8"}}}));
    assert_ne!(init_r["result"]["isError"], true, "{init_r}");
    let prof_p = pdir_p.join(".gametrans").join("insertion_profile.toml");
    let mut prof_txt = fs::read_to_string(&prof_p).unwrap();
    if prof_txt.contains("[normalization]") {
        prof_txt = prof_txt.replacen(
            "[normalization]",
            "[normalization]\nallow_eastern_chars = [\"○\"]",
            1,
        );
    } else {
        prof_txt.push_str("\n[normalization]\nallow_eastern_chars = [\"○\"]\n");
    }
    prof_txt.push_str("\n[disc]\nformat = \"iso_2048\"\nrequire_vision_gate = true\n");
    fs::write(&prof_p, prof_txt).unwrap();

    let fp = rpc(json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"insert_font_plan","arguments":{"project_dir":pdir,"target_langs":["pt-BR"],"render_atlas":true,"cell_w":12,"cell_h":12,"bpp":4}}}));
    assert_ne!(fp["result"]["isError"], true, "{fp}");
    let fp_v: Value = serde_json::from_str(fp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let atlas_p = PathBuf::from(fp_v["atlas_png_path"].as_str().unwrap());
    assert!(atlas_p.is_file());

    let prep = rpc(json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"insert_prepare","arguments":{"project_dir":pdir,"target_lang":"pt-BR"}}}));
    assert_ne!(prep["result"]["isError"], true, "{prep}");
    let prep_v: Value = serde_json::from_str(prep["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(prep_v["gate_passed"], true, "{prep_v}");

    // 2. Synthetic clean.iso & modified.iso.
    let clean_iso = tmp.path().join("clean.iso");
    let mod_iso = tmp.path().join("modified.iso");
    let patch_out = tmp.path().join("out.xdelta");
    fs::write(&clean_iso, vec![0x11u8; 4096]).unwrap();
    fs::write(&mod_iso, vec![0x22u8; 4096]).unwrap();

    // 3. ocr_status + plan -> scaffolds inherit font_atlas_path, font_widths_path, allow_eastern_chars and ledger registers Pending.
    let ocr_st = rpc(json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"insert_qa_vision","arguments":{"action":"ocr_status"}}}));
    assert_ne!(ocr_st["result"]["isError"], true, "{ocr_st}");

    let plan = rpc(json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"insert_qa_vision","arguments":{"action":"plan","project_dir":pdir,"target_lang":"pt-BR","binary_path":mod_iso.to_str().unwrap(),"max_samples":10,"enable_paddle_ocr":false}}}));
    assert_ne!(plan["result"]["isError"], true, "{plan}");
    let plan_v: Value = serde_json::from_str(plan["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let checkpoints = plan_v["checkpoints"].as_array().unwrap();
    assert!(!checkpoints.is_empty());
    let first_manifest_p = PathBuf::from(checkpoints[0]["manifest_path"].as_str().unwrap());
    let first_manifest: Value = serde_json::from_str(&fs::read_to_string(&first_manifest_p).unwrap()).unwrap();
    assert!(first_manifest["l10n"]["font_atlas_path"].as_str().is_some());
    assert!(first_manifest["l10n"]["font_widths_path"].as_str().is_some());
    assert_eq!(first_manifest["l10n"]["allow_eastern_chars"], json!(["○"]));

    // 4. disc_pack xdelta must be blocked BEFORE calling xdelta3 while scenes are Pending!
    let blk_xd = rpc(json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"disc_pack","arguments":{"action":"xdelta","project_dir":pdir,"source_image":clean_iso.to_str().unwrap(),"modified_image":mod_iso.to_str().unwrap(),"patch_path":patch_out.to_str().unwrap()}}}));
    assert_eq!(blk_xd["result"]["isError"], true, "{blk_xd}");
    assert!(blk_xd["result"]["content"][0]["text"].as_str().unwrap().contains("Pending"));

    // 5. check on an empty defective PNG fails (passed == false).
    let blank_png = tmp.path().join("blank.png");
    image::RgbaImage::from_pixel(320, 80, image::Rgba([16, 18, 28, 255]))
        .save(&blank_png)
        .unwrap();
    let chk_bad = rpc(json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"insert_qa_vision","arguments":{"action":"check","project_dir":pdir,"target_lang":"pt-BR","image_path":blank_png.to_str().unwrap(),"expected_text":"Relíquia do Dragão!","roi":[16,16,240,28],"enable_paddle_ocr":false}}}));
    assert_ne!(chk_bad["result"]["isError"], true, "{chk_bad}");
    let chk_bad_v: Value = serde_json::from_str(chk_bad["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(chk_bad_v["passed"], false, "{chk_bad_v}");

    // 6. Render a valid screenshot PNG copying visible glyph cells from font_atlas.png and pass every checkpoint via run_scene.
    let atlas_img = image::open(&atlas_p).unwrap().to_rgba8();
    let mut non_empty_cells: Vec<(u32, u32)> = Vec::new();
    let cols = atlas_img.width() / 12;
    let rows = atlas_img.height() / 12;
    for r in 0..rows {
        for c in 0..cols {
            let x0 = c * 12;
            let y0 = r * 12;
            let has_ink = (0..12).any(|dy| (0..12).any(|dx| atlas_img.get_pixel(x0 + dx, y0 + dy)[3] >= 96));
            if has_ink {
                non_empty_cells.push((x0, y0));
            }
        }
    }
    assert!(!non_empty_cells.is_empty());
    let prep_json: Value = serde_json::from_str(
        &fs::read_to_string(pdir_p.join(".gametrans").join("insert").join("prepared_pt-BR.json"))
            .unwrap(),
    )
    .unwrap();
    let prep_entries = prep_json["entries"].as_array().unwrap();

    for (idx, cp) in checkpoints.iter().enumerate() {
        let qa_id = cp["qa_scene_id"].as_str().unwrap();
        let line_id = cp["manifest"]["l10n"]["expected_boxes"][0]["line_id"]
            .as_str()
            .unwrap();
        let box_w_px = prep_entries
            .iter()
            .find(|e| e["line_id"].as_str() == Some(line_id))
            .and_then(|e| e["box_w_px"].as_f64())
            .unwrap_or(80.0);
        let max_end_x = 12 + (box_w_px.floor() as u32).saturating_sub(4).max(28);
        let mut shot = image::RgbaImage::from_pixel(320, 80, image::Rgba([16, 18, 28, 255]));
        let mut cursor_x = 18u32;
        let mut cell_i = 0usize;
        while cursor_x + 12 <= max_end_x {
            let (sx, sy) = non_empty_cells[cell_i % non_empty_cells.len()];
            for dy in 0..12 {
                for dx in 0..12 {
                    let px = *atlas_img.get_pixel(sx + dx, sy + dy);
                    if px[3] > 32 && cursor_x + dx < max_end_x {
                        shot.put_pixel(cursor_x + dx, 22 + dy, image::Rgba([240, 240, 245, 255]));
                    }
                }
            }
            cursor_x += 7;
            cell_i += 1;
        }
        let valid_png = tmp.path().join(format!("valid_capture_{idx}.png"));
        shot.save(&valid_png).unwrap();

        let rs = rpc(json!({"jsonrpc":"2.0","id":100 + idx,"method":"tools/call","params":{"name":"insert_qa_vision","arguments":{"action":"run_scene","project_dir":pdir,"target_lang":"pt-BR","qa_scene_id":qa_id,"image_path":valid_png.to_str().unwrap(),"roi":[12,14,240,32],"enable_paddle_ocr":false}}}));
        assert_ne!(rs["result"]["isError"], true, "{rs}");
        let rs_v: Value = serde_json::from_str(rs["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(rs_v["passed"], true, "{rs_v}");
    }

    let st_ok = rpc(json!({"jsonrpc":"2.0","id":200,"method":"tools/call","params":{"name":"insert_qa_vision","arguments":{"action":"status","project_dir":pdir,"binary_path":mod_iso.to_str().unwrap()}}}));
    assert_ne!(st_ok["result"]["isError"], true, "{st_ok}");
    let st_ok_v: Value = serde_json::from_str(st_ok["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(st_ok_v["ready_for_gallery"], true, "{st_ok_v}");

    let gal = rpc(json!({"jsonrpc":"2.0","id":201,"method":"tools/call","params":{"name":"insert_qa_vision","arguments":{"action":"gallery","project_dir":pdir,"binary_path":mod_iso.to_str().unwrap()}}}));
    assert_ne!(gal["result"]["isError"], true, "{gal}");
    assert!(pdir_p.join(".gametrans").join("vision").join("gallery.html").is_file());

    // 7. Mutate 1 byte of modified.iso -> status transitions automatically to Stale and disc_pack xdelta blocks again!
    let mut mutated = fs::read(&mod_iso).unwrap();
    mutated[0] ^= 0xFF;
    fs::write(&mod_iso, mutated).unwrap();

    let st_stale = rpc(json!({"jsonrpc":"2.0","id":202,"method":"tools/call","params":{"name":"insert_qa_vision","arguments":{"action":"status","project_dir":pdir,"binary_path":mod_iso.to_str().unwrap()}}}));
    assert_ne!(st_stale["result"]["isError"], true, "{st_stale}");
    let st_stale_v: Value = serde_json::from_str(st_stale["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(st_stale_v["ready_for_gallery"], false, "{st_stale_v}");
    assert!(st_stale_v["blocking_scenes"][0].as_str().unwrap().contains("Stale"));

    let blk_stale = rpc(json!({"jsonrpc":"2.0","id":203,"method":"tools/call","params":{"name":"disc_pack","arguments":{"action":"xdelta","project_dir":pdir,"source_image":clean_iso.to_str().unwrap(),"modified_image":mod_iso.to_str().unwrap(),"patch_path":patch_out.to_str().unwrap()}}}));
    assert_eq!(blk_stale["result"]["isError"], true, "{blk_stale}");
    assert!(blk_stale["result"]["content"][0]["text"].as_str().unwrap().contains("Stale"));

    drop(stdin);
    let _ = child.wait();
}
