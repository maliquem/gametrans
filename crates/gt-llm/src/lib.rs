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
    }

    #[tokio::test]
    async fn vwf_shorten_overflows_rewrites_only_overflowing_lines_via_mock_api() {
        use chrono::Utc;
        use gt_context::{FontMetrics, LintConfig};
        use gt_core::{
            ProjectDb, ProjectMeta, Scene, SceneCategory, SceneLine, SceneState, SourceLang,
            Step1Fidelity, Step2Localization, TargetLang, blake3_hex,
        };
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};
        use tempfile::tempdir;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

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

        // Start local mock OpenAI-compatible server capturing the exact HTTP request body.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_body = Arc::new(Mutex::new(String::new()));
        let seen_clone = seen_body.clone();
        let srv = tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = vec![0u8; 16384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                *seen_clone.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).to_string();
                let body = serde_json::json!({
                    "choices": [{
                        "message": { "content": "{\"lines\": {\"L2\": \"New Quest\"}}" }
                    }]
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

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
                glyph_widths: BTreeMap::new(),
                allowed_charset: std::collections::BTreeSet::new(),
            }),
            strict_slop_blocking: false,
            max_crutch_in_window: 5,
        };

        let rep = shorten_vwf_overflows(&db, &cfg, &lint_cfg, TargetLang::En, 3)
            .await
            .unwrap();
        let _ = srv.await;

        assert_eq!(rep.scenes_checked, 1);
        assert_eq!(rep.lines_shortened, 1);
        assert_eq!(rep.remaining_overflows, 0);
        // Verify compliant line L1 was NEVER sent to the LLM (JSON body embeds escaped \"L2\").
        let req_text = seen_body.lock().unwrap().clone();
        let body_json = req_text.split("\r\n\r\n").nth(1).unwrap_or("");
        let parsed_req: serde_json::Value = serde_json::from_str(body_json).unwrap();
        let user_msg = parsed_req["messages"][1]["content"].as_str().unwrap();
        assert!(user_msg.contains("\"L2\""), "expected L2 in prompt: {user_msg}");
        assert!(!user_msg.contains("\"L1\""), "compliant L1 should NOT be sent: {user_msg}");
        let final_s2 = db.get_step2("s1", TargetLang::En).unwrap().unwrap();
        assert_eq!(final_s2.lines["L1"], "Start");
        assert_eq!(final_s2.lines["L2"], "New Quest");
    }
}
