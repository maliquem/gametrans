pub mod backend;
pub mod config;
pub mod orchestrator;
pub mod prompts;

pub use backend::*;
pub use config::*;
pub use orchestrator::*;
pub use prompts::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_json_handles_fences_and_raw() {
        let fenced = "Sure! Here is your result:\n```json\n{\"approved\": true, \"issues\": []}\n```\n";
        let v = extract_json_payload(fenced).unwrap();
        assert_eq!(v["approved"], true);
    }

    #[test]
    fn cli_roles_price_as_zero_extra_api_credit() {
        let mut cfg = ProvidersConfig::default();
        assert_eq!(cfg.fast.display_model(), "gemini-helium-medium");
        assert_eq!(cfg.writer.display_model(), "gemini-helium-high");
        assert_eq!(cfg.key_writer.display_model(), "gemini-4-neon-high");
        assert_eq!(cfg.master.display_model(), "gemini-4-carbon-high");
        cfg.master = RoleTarget::Cli {
            tool: CliTool::Claude,
            model: Some("claude-opus-4-6".into()),
            command: None,
            extra_args: vec![],
            timeout_secs: 180,
        };
        let table = cfg.to_pricing_table();
        assert_eq!(table.master.mode, gt_core::RoleExecutionMode::CliSubscription);
        assert_eq!(table.writer.mode, gt_core::RoleExecutionMode::ApiCredit);
        assert_eq!(table.key_writer.mode, gt_core::RoleExecutionMode::ApiCredit);
        assert_eq!(table.writer.input_per_1m_usd, 1.50);
        assert_eq!(table.key_writer.input_per_1m_usd, 3.00);
    }

    #[test]
    fn scene_needs_key_writer_escalates_key_scenes_and_cjk_poetry_or_wordplay() {
        use chrono::Utc;
        use gt_core::{CjkLineNote, Scene, SceneCategory, SourceLang, Step1Fidelity};
        use std::collections::BTreeMap;

        let mut sc = Scene {
            id: "s_gen".into(),
            file_path: "a.json".into(),
            order_index: 0,
            arc_id: None,
            category: SceneCategory::Dialogue,
            is_key_scene: false,
            lines: vec![],
            source_blake3: "h".into(),
            state_by_lang: BTreeMap::new(),
        };
        let mut s1 = Step1Fidelity {
            scene_id: "s_gen".into(),
            source_lang: SourceLang::Ja,
            summary: "Routine shop conversation".into(),
            tone_profile: "casual".into(),
            beats: vec![],
            invariants: vec!["Preserve item price".into()],
            cjk_notes: vec![],
            model_used: "gemini-helium-high".into(),
            created_at: Utc::now(),
        };
        assert!(!scene_needs_key_writer(&sc, Some(&s1)));

        s1.cjk_notes.push(CjkLineNote {
            line_id: "L1".into(),
            resolved_subject: None,
            addressee: None,
            register_level: None,
            register_shift: None,
            idiom_or_pun: Some("kakekotoba: homophonic pivot between pine and waiting in tanka.".into()),
            subtext: None,
        });
        assert!(scene_needs_key_writer(&sc, Some(&s1)));

        s1.cjk_notes.clear();
        sc.is_key_scene = true;
        assert!(scene_needs_key_writer(&sc, Some(&s1)));
    }

    #[tokio::test]
    async fn vwf_shorten_overflows_rewrites_only_overflowing_lines_via_mock_api() {
        use chrono::Utc;
        use gt_context::{FontMetrics, LintConfig};
        use gt_core::{
            ProjectDb, ProjectMeta, Scene, SceneCategory, SceneLine, SceneState, SourceLang,
            Step1Fidelity, Step2Localization, Step3Audit, TargetLang, blake3_hex,
        };
        use std::collections::BTreeMap;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let db = ProjectDb::open(dir.path().join("project.redb")).unwrap();
        db.save_meta(&ProjectMeta {
            slug: "vwf_test".into(),
            name: "VWF Test".into(),
            series_slug: None,
            series_db_path: None,
            source_lang: SourceLang::Ja,
            target_langs: vec![TargetLang::En],
            source_dir: "src".into(),
            docs_dir: "docs".into(),
            backup_dir: None,
            creative_direction_approved: true,
            cost_approved: true,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .unwrap();

        let mut states = BTreeMap::new();
        states.insert(TargetLang::En, SceneState::Pending);
        db.upsert_scenes(&[Scene {
            id: "s1".into(),
            file_path: "a.json".into(),
            order_index: 0,
            arc_id: None,
            category: SceneCategory::Ui,
            is_key_scene: false,
            lines: vec![
                SceneLine {
                    line_id: "L1".into(),
                    speaker_id: None,
                    source: "開始".into(),
                    box_index: 0,
                    max_px: Some(80),
                    max_lines: Some(1),
                    tags: vec![],
                    notes: None,
                    locked_by_user: false,
                },
                SceneLine {
                    line_id: "L2".into(),
                    speaker_id: None,
                    source: "冒険を始める".into(),
                    box_index: 1,
                    max_px: Some(80),
                    max_lines: Some(1),
                    tags: vec![],
                    notes: None,
                    locked_by_user: false,
                },
            ],
            source_blake3: blake3_hex("x"),
            state_by_lang: states,
        }])
        .unwrap();

        db.submit_step1(Step1Fidelity {
            scene_id: "s1".into(),
            source_lang: SourceLang::Ja,
            summary: "Menu".into(),
            tone_profile: "ui".into(),
            beats: vec![],
            invariants: vec![],
            cjk_notes: vec![],
            model_used: "mock".into(),
            created_at: Utc::now(),
        })
        .unwrap();

        let mut lines = BTreeMap::new();
        lines.insert("L1".into(), "Start".into()); // 5 * 8px = 40px <= 80px (compliant!)
        lines.insert(
            "L2".into(),
            "Begin your grand adventure right now".into(), // far > 80px / 1 line -> VWF_LINE_OVERFLOW!
        );
        db.submit_step2(Step2Localization {
            scene_id: "s1".into(),
            target_lang: TargetLang::En,
            lines,
            translator_notes: None,
            model_used: "mock".into(),
            attempt: 1,
            created_at: Utc::now(),
        })
        .unwrap();

        let (addr, seen) = mock_server(vec![
            (200, reply("no json here")),
            (200, reply("{\"lines\": {\"L1\": \"Unrequested\", \"L2\": \"New Quest\"}}")),
        ])
        .await;

        let mut cfg = ProvidersConfig::default();
        cfg.writer = RoleTarget::Api {
            provider: ApiProvider::OpenAiCompat,
            model: "mock-writer".into(),
            api_key_env: "MOCK_KEY".into(),
            base_url: Some(format!("http://{addr}/v1")),
            use_batch: false,
            use_context_cache: false,
            temperature: Some(0.0),
            is_local: true,
        };
        let lint_cfg = LintConfig {
            font: Some(FontMetrics {
                default_glyph_px: 8,
                space_px: 4,
                ..Default::default()
            }),
            max_crutch_in_window: 5,
            ..Default::default()
        };

        // The scene was already approved when the font limit came in.
        db.record_lint(gt_context::lint_scene(
            &db.get_scene("s1").unwrap(),
            TargetLang::En,
            &db.get_step2("s1", TargetLang::En).unwrap().unwrap().lines,
            &db.merged_knowledge().unwrap(),
            &BTreeMap::new(),
            &LintConfig::default(),
        ).0)
        .unwrap();
        db.submit_step3(Step3Audit {
            scene_id: "s1".into(),
            target_lang: TargetLang::En,
            approved: true,
            has_real_conflict: false,
            issues: vec![],
            summary: "ok".into(),
            model_used: "mock".into(),
            created_at: Utc::now(),
        })
        .unwrap();

        // An unreadable reply leaves the draft and its audit alone.
        let rep = shorten_vwf_overflows(&db, &cfg, &lint_cfg, TargetLang::En, 1).await.unwrap();
        assert_eq!((rep.lines_shortened, rep.remaining_overflows), (0, 1));
        assert!(db.get_step3("s1", TargetLang::En).unwrap().is_some());

        let rep = shorten_vwf_overflows(&db, &cfg, &lint_cfg, TargetLang::En, 3)
            .await
            .unwrap();

        assert_eq!(rep.scenes_checked, 1);
        assert_eq!(rep.lines_shortened, 1);
        assert_eq!(rep.remaining_overflows, 0);
        // Verify compliant line L1 was NEVER sent to the LLM (JSON body embeds escaped \"L2\").
        let req_text = seen.lock().unwrap().last().unwrap().clone();
        let body_json = req_text.split("\r\n\r\n").nth(1).unwrap_or("");
        let parsed_req: serde_json::Value = serde_json::from_str(body_json).unwrap();
        let user_msg = parsed_req["messages"][1]["content"].as_str().unwrap();
        assert!(user_msg.contains("\"L2\""), "expected L2 in prompt: {user_msg}");
        assert!(!user_msg.contains("\"L1\""), "compliant L1 should NOT be sent: {user_msg}");
        let final_s2 = db.get_step2("s1", TargetLang::En).unwrap().unwrap();
        assert_eq!(final_s2.lines["L1"], "Start");
        assert_eq!(final_s2.lines["L2"], "New Quest");
        // The approved draft can still be recovered.
        let kept: Step2Localization = db.editorial("previous/s1|en").unwrap().unwrap();
        assert_eq!(kept.lines["L2"], "Begin your grand adventure right now");
    }

    fn reply(content: &str) -> String {
        serde_json::json!({ "choices": [{ "message": { "content": content } }] }).to_string()
    }

    /// Local HTTP server that gives one answer per request, in order, and keeps what it received.
    async fn mock_server(
        replies: Vec<(u16, String)>,
    ) -> (std::net::SocketAddr, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        tokio::spawn(async move {
            for (status, body) in replies {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 16384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                log.lock().unwrap().push(String::from_utf8_lossy(&buf[..n]).to_string());
                let resp = format!(
                    "HTTP/1.1 {status} X\r\nRetry-After: 0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });
        (addr, seen)
    }

    #[tokio::test]
    async fn busy_provider_is_retried_and_a_refused_key_is_not() {
        let prompt = BuiltPrompt { system_cacheable: "s".into(), user_prompt: "u".into() };
        let role = |addr| RoleTarget::Api {
            provider: ApiProvider::OpenAiCompat,
            model: "m".into(),
            api_key_env: "MOCK_KEY".into(),
            base_url: Some(format!("http://{addr}/v1")),
            use_batch: false,
            use_context_cache: false,
            temperature: None,
            is_local: true,
        };
        let client = http_client().unwrap();

        let (addr, seen) =
            mock_server(vec![(429, "slow down".into()), (503, "<html>".into()), (200, reply("ok"))]).await;
        assert_eq!(invoke_role(&client, &role(addr), &prompt, 10).await.unwrap().text, "ok");
        assert_eq!(seen.lock().unwrap().len(), 3);

        let (addr, seen) = mock_server(vec![(401, "bad key".into()), (200, reply("ok"))]).await;
        let err = invoke_role(&client, &role(addr), &prompt, 10).await.unwrap_err();
        assert!(is_provider_unavailable(&err), "{err:#}");
        assert_eq!(seen.lock().unwrap().len(), 1);

        // A request the provider rejects is about that scene only.
        let (addr, _) = mock_server(vec![(400, "too long".into())]).await;
        let err = invoke_role(&client, &role(addr), &prompt, 10).await.unwrap_err();
        assert!(!is_provider_unavailable(&err), "{err:#}");
    }

    #[test]
    fn batch_jsonl_export_and_import_roundtrip_enforces_lint_and_fsm() {
        use chrono::Utc;
        use gt_context::LintConfig;
        use gt_core::*;
        use std::collections::BTreeMap;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let db = ProjectDb::open(dir.path().join("project.redb")).unwrap();
        db.save_meta(&ProjectMeta {
            slug: "batch_rt".into(),
            name: "Batch RT".into(),
            series_slug: None,
            series_db_path: None,
            source_lang: SourceLang::Ja,
            target_langs: vec![TargetLang::En, TargetLang::PtBr],
            source_dir: "src".into(),
            docs_dir: "docs".into(),
            backup_dir: None,
            creative_direction_approved: true,
            cost_approved: true,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .unwrap();
        db.upsert_scenes(&[Scene {
            id: "s1".into(),
            file_path: "a.json".into(),
            order_index: 0,
            arc_id: None,
            category: SceneCategory::Dialogue,
            is_key_scene: false,
            lines: vec![SceneLine {
                line_id: "L1".into(),
                speaker_id: Some("rei".into()),
                source: "待て。".into(),
                box_index: 0,
                max_px: None,
                max_lines: None,
                tags: vec![],
                notes: None,
                locked_by_user: false,
            }],
            source_blake3: blake3_hex("x"),
            state_by_lang: BTreeMap::new(),
        }])
        .unwrap();

        let cfg = ProvidersConfig::default();
        let req_path = dir.path().join("req_s1.jsonl");
        let exp1 = export_stage_batch_jsonl(&db, &cfg, "step1", &req_path).unwrap();
        assert_eq!(exp1.request_count, 1);

        // Simulate Gemini, OpenAI, and Anthropic Batch API responses across Steps 1, 2, and 3!
        let resp_path = dir.path().join("responses.jsonl");
        let s1_txt = serde_json::json!({
            "summary": "Rei stops them.",
            "tone_profile": "tense",
            "beats": [],
            "invariants": ["short command"],
            "cjk_notes": []
        }).to_string();
        let s2_en_txt = serde_json::json!({ "lines": { "L1": "Hold it." } }).to_string();
        let s2_pt_txt = serde_json::json!({ "lines": { "L1": "Espera." } }).to_string();
        let s3_ok_txt = serde_json::json!({
            "approved": true,
            "has_real_conflict": false,
            "issues": [],
            "summary": "Crisp."
        }).to_string();
        let rows = [
            serde_json::json!({
                "key": "step1|s1",
                "response": {
                    "modelVersion": "gemini-4-neon",
                    "candidates": [{"content": {"parts": [{"text": s1_txt}]}}]
                }
            }),
            serde_json::json!({
                "custom_id": "step2|s1|en",
                "response": {
                    "status_code": 200,
                    "body": {
                        "model": "gpt-batch",
                        "choices": [{"message": {"content": s2_en_txt}}]
                    }
                }
            }),
            serde_json::json!({
                "custom_id": "step2|s1|pt-BR",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "model": "claude-batch",
                        "content": [{"text": s2_pt_txt}]
                    }
                }
            }),
            serde_json::json!({
                "key": "step3|s1|en",
                "response": {
                    "candidates": [{"content": {"parts": [{"text": s3_ok_txt}]}}]
                }
            }),
            serde_json::json!({
                "key": "step3|s1|pt-BR",
                "response": {
                    "candidates": [{"content": {"parts": [{"text": s3_ok_txt}]}}]
                }
            }),
        ];
        let body: String = rows.iter().map(|r| format!("{}\n", r)).collect();
        std::fs::write(&resp_path, body).unwrap();

        let imp = import_stage_batch_jsonl(&db, &LintConfig::default(), &resp_path).unwrap();
        assert_eq!(imp.imported_step1, 1);
        assert_eq!(imp.imported_step2, 2);
        assert_eq!(imp.lint_passed, 2);
        assert_eq!(imp.imported_step3, 2);
        assert_eq!(imp.skipped_or_failed, 0, "errors: {:?}", imp.errors);

        let sc = db.get_scene("s1").unwrap();
        assert_eq!(sc.state_by_lang.get(&TargetLang::En), Some(&SceneState::Reviewed));
        assert_eq!(sc.state_by_lang.get(&TargetLang::PtBr), Some(&SceneState::Reviewed));
    }
}
