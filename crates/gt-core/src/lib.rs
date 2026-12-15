pub mod cost;
pub mod db;
pub mod error;
pub mod types;

pub use cost::*;
pub use db::{ProjectDb, SeriesDb};
pub use error::{CoreError, CoreResult};
pub use types::*;

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    fn sample_scene() -> Scene {
        Scene {
            id: "ch01_s01".into(),
            file_path: "scripts/ch01.json".into(),
            order_index: 1,
            arc_id: Some("arc_01".into()),
            category: SceneCategory::Cutscene,
            is_key_scene: true,
            lines: vec![SceneLine {
                line_id: "L001".into(),
                speaker_id: Some("jack".into()),
                source: "おい、待てよ。".into(),
                box_index: 0,
                max_px: Some(240),
                max_lines: Some(3),
                tags: vec![],
                notes: None,
                locked_by_user: false,
            }],
            source_blake3: blake3_hex("おい、待てよ。"),
            state_by_lang: BTreeMap::new(),
        }
    }

    #[test]
    fn anti_shortcut_fsm_blocks_out_of_order_steps() {
        let dir = tempdir().unwrap();
        let db = ProjectDb::open(dir.path().join("project.redb")).unwrap();
        db.save_meta(&ProjectMeta {
            slug: "jh1".into(),
            name: "Jack Hunter 1".into(),
            series_slug: None,
            series_db_path: None,
            source_lang: SourceLang::Ja,
            target_langs: vec![TargetLang::En, TargetLang::PtBr],
            source_dir: "src".into(),
            docs_dir: "docs/traducao".into(),
            backup_dir: None,
            creative_direction_approved: true,
            cost_approved: true,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .unwrap();
        db.upsert_scenes(&[sample_scene()]).unwrap();

        // Step 2 before Step 1 MUST fail!
        let s2 = Step2Localization {
            scene_id: "ch01_s01".into(),
            target_lang: TargetLang::En,
            lines: BTreeMap::from([("L001".into(), "Hey, hold on.".into())]),
            translator_notes: None,
            model_used: "gemini-4-carbon".into(),
            attempt: 1,
            created_at: Utc::now(),
        };
        assert!(matches!(db.submit_step2(s2.clone()), Err(CoreError::GateViolation(_))));

        // Step 1 succeeds and unlocks Step 2.
        db.submit_step1(Step1Fidelity {
            scene_id: "ch01_s01".into(),
            source_lang: SourceLang::Ja,
            summary: "Jack calls out urgently.".into(),
            tone_profile: "tense_banter".into(),
            beats: vec![],
            invariants: vec!["Jack stops the addressee abruptly.".into()],
            cjk_notes: vec![],
            model_used: "gemini-4-neon".into(),
            created_at: Utc::now(),
        })
        .unwrap();
        db.submit_step2(s2.clone()).unwrap();

        // Step 3 before Rust Lint MUST fail!
        let s3 = Step3Audit {
            scene_id: "ch01_s01".into(),
            target_lang: TargetLang::En,
            approved: true,
            has_real_conflict: false,
            issues: vec![],
            summary: "Clean.".into(),
            model_used: "gemini-4-hydrogen".into(),
            created_at: Utc::now(),
        };
        assert!(matches!(db.submit_step3(s3.clone()), Err(CoreError::GateViolation(_))));

        // Record passing Lint -> Step 3 succeeds -> state becomes Reviewed -> mark_audited works.
        let lint = LintReport {
            scene_id: "ch01_s01".into(),
            target_lang: TargetLang::En,
            passed: true,
            hard_errors: vec![],
            style_warnings: vec![],
            failing_line_ids: vec![],
            checked_at: Utc::now(),
        };
        db.record_lint(lint.clone()).unwrap();
        let mut rejected = s3.clone();
        rejected.issues.push(AuditIssue {
            line_id: "L001".into(),
            kind: "voice".into(),
            detail: "Keep the abrupt command.".into(),
            blocks_approval: true,
        });
        assert!(db.submit_step3(rejected.clone()).is_err());
        rejected.approved = false;
        db.submit_step3(rejected).unwrap();
        db.record_lint(lint.clone()).unwrap();
        assert!(db.submit_step3(s3.clone()).is_err());
        db.submit_step2(s2).unwrap();
        assert!(db.get_step3("ch01_s01", TargetLang::En).unwrap().is_none());
        assert!(db.submit_step3(s3.clone()).is_err());
        db.record_lint(lint.clone()).unwrap();
        let sc = db.submit_step3(s3).unwrap();
        assert_eq!(sc.state_by_lang.get(&TargetLang::En), Some(&SceneState::Reviewed));
        let sc = db.mark_audited("ch01_s01", TargetLang::En).unwrap();
        assert_eq!(sc.state_by_lang.get(&TargetLang::En), Some(&SceneState::Audited));
        let sc = db.record_lint(lint).unwrap();
        assert_eq!(sc.state_by_lang[&TargetLang::En], SceneState::Audited);
    }

    #[test]
    fn series_inheritance_protects_locked_terms() {
        let dir = tempdir().unwrap();
        let series_path = dir.path().join("series.redb");
        let sdb = SeriesDb::open(&series_path).unwrap();
        sdb.init_meta(&SeriesMeta {
            slug: "jack-hunter".into(),
            name: "Jack Hunter Series".into(),
            source_lang: SourceLang::Ja,
            target_langs: vec![TargetLang::En, TargetLang::PtBr],
            description: "Shared universe across PS1 games.".into(),
            games: vec!["jh1".into()],
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .unwrap();
        sdb.upsert_glossary(GlossaryEntry {
            source: "聖遺物".into(),
            aliases: vec![],
            en: "Relic".into(),
            pt_br: "Relíquia".into(),
            category: "lore".into(),
            notes: "Canonical across all games.".into(),
            locked_by_user: true,
            scope: KnowledgeScope::Series,
        })
        .unwrap();
        drop(sdb);

        let pdb = ProjectDb::open(dir.path().join("jh2.redb")).unwrap();
        pdb.save_meta(&ProjectMeta {
            slug: "jh2".into(),
            name: "Jack Hunter 2".into(),
            series_slug: Some("jack-hunter".into()),
            series_db_path: Some(series_path.to_string_lossy().into_owned()),
            source_lang: SourceLang::Ja,
            target_langs: vec![TargetLang::En, TargetLang::PtBr],
            source_dir: "src".into(),
            docs_dir: "docs/traducao".into(),
            backup_dir: None,
            creative_direction_approved: false,
            cost_approved: false,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .unwrap();

        // Attempting to override a series-locked term must be rejected.
        let conflict = pdb.upsert_glossary(
            GlossaryEntry {
                source: "聖遺物".into(),
                aliases: vec![],
                en: "Artifact".into(),
                pt_br: "Artefato".into(),
                category: "lore".into(),
                notes: "".into(),
                locked_by_user: false,
                scope: KnowledgeScope::Game,
            },
            false,
        );
        assert!(matches!(conflict, Err(CoreError::LockedConflict(_))));

        let merged = pdb.merged_knowledge().unwrap();
        assert_eq!(merged.series_name.as_deref(), Some("Jack Hunter Series"));
        assert_eq!(merged.glossary.len(), 1);
        assert_eq!(merged.glossary[0].en, "Relic");

        let mut term = merged.glossary[0].clone();
        term.aliases.push("神器".into());
        pdb.upsert_glossary(term.clone(), false).unwrap();
        assert_eq!(pdb.merged_knowledge().unwrap().glossary[0].aliases, ["神器"]);
        term.en = "Artifact".into();
        let series = pdb.open_linked_series().unwrap().unwrap();
        assert!(series.upsert_glossary(term).is_err());
        let mut voice = VoiceProfile {
            speaker_id: "jack".into(),
            display_name_en: "Jack".into(),
            display_name_pt: "Jack".into(),
            formality: "informal".into(),
            vocabulary: "plain".into(),
            cadence: "clipped".into(),
            verbal_tics: vec![],
            pronouns_cjk: "俺".into(),
            uses_en_contractions: Some(true),
            signature_lines_en: vec![],
            signature_lines_pt: vec![],
            notes: String::new(),
            locked_by_user: true,
            scope: KnowledgeScope::Series,
            grammatical_gender: Some("masculine".into()),
            uses_pt_oral_reductions: Some(true),
        };
        series.upsert_voice(voice.clone()).unwrap();
        voice.cadence = "florid".into();
        assert!(series.upsert_voice(voice.clone()).is_err());
        drop(series);
        assert!(pdb.upsert_voice(voice.clone(), false).is_err());
        pdb.upsert_voice(voice, true).unwrap();
        assert_eq!(pdb.merged_knowledge().unwrap().voices["jack"].cadence, "clipped");
    }

    #[test]
    fn leases_prevent_parallel_collisions_and_selective_reopen_preserves_sibling_lang() {
        let dir = tempdir().unwrap();
        let db = ProjectDb::open(dir.path().join("project.redb")).unwrap();
        db.save_meta(&ProjectMeta {
            slug: "lease_test".into(),
            name: "Lease Test".into(),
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
        db.upsert_scenes(&[sample_scene()]).unwrap();

        // Agent A claims Step 1; Agent B cannot claim it while unexpired.
        let l_a = db
            .try_claim_lease("ch01_s01|step1", "ch01_s01", "step1", None, "agent_a", 120)
            .unwrap();
        assert!(l_a.is_some());
        assert!(db.is_leased_by_other("ch01_s01|step1", Some("agent_b")).unwrap());
        assert!(!db.is_leased_by_other("ch01_s01|step1", Some("agent_a")).unwrap());
        let l_b = db
            .try_claim_lease("ch01_s01|step1", "ch01_s01", "step1", None, "agent_b", 120)
            .unwrap();
        assert!(l_b.is_none());

        // Submitting Step 1 automatically clears the Step 1 lease.
        db.submit_step1(Step1Fidelity {
            scene_id: "ch01_s01".into(),
            source_lang: SourceLang::Ja,
            summary: "Jack calls out.".into(),
            tone_profile: "urgent".into(),
            beats: vec![],
            invariants: vec![],
            cjk_notes: vec![],
            model_used: "test".into(),
            created_at: Utc::now(),
        })
        .unwrap();
        assert!(!db.is_leased_by_other("ch01_s01|step1", Some("agent_b")).unwrap());

        // Advance both EN and PT-BR to Reviewed.
        for (lang, txt) in [(TargetLang::En, "Hey, wait."), (TargetLang::PtBr, "Ei, espera.")] {
            db.submit_step2(Step2Localization {
                scene_id: "ch01_s01".into(),
                target_lang: lang,
                lines: BTreeMap::from([("L001".into(), txt.into())]),
                translator_notes: None,
                model_used: "test".into(),
                attempt: 1,
                created_at: Utc::now(),
            })
            .unwrap();
            db.record_lint(LintReport {
                scene_id: "ch01_s01".into(),
                target_lang: lang,
                passed: true,
                hard_errors: vec![],
                style_warnings: vec![],
                failing_line_ids: vec![],
                checked_at: Utc::now(),
            })
            .unwrap();
            db.submit_step3(Step3Audit {
                scene_id: "ch01_s01".into(),
                target_lang: lang,
                approved: true,
                has_real_conflict: false,
                issues: vec![],
                summary: "ok".into(),
                model_used: "test".into(),
                created_at: Utc::now(),
            })
            .unwrap();
        }

        // Selective reopen on PT-BR only MUST keep Step 1 and EN Reviewed!
        db.reopen_editorial_selective(&[], &[("ch01_s01".into(), TargetLang::PtBr)])
            .unwrap();
        let sc = db.get_scene("ch01_s01").unwrap();
        assert!(db.get_step1("ch01_s01").unwrap().is_some());
        assert_eq!(sc.state_by_lang.get(&TargetLang::En), Some(&SceneState::Reviewed));
        assert_eq!(sc.state_by_lang.get(&TargetLang::PtBr), Some(&SceneState::Step1Done));
        let prev_pt: Step2Localization = db.editorial("previous/ch01_s01|pt-BR").unwrap().unwrap();
        assert_eq!(prev_pt.lines["L001"], "Ei, espera.");
    }
}
