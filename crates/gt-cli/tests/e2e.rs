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
    assert!(list_r["result"]["tools"].as_array().unwrap().len() >= 19);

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
