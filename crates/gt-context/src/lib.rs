pub mod compiler;
mod continuity;
pub use continuity::*;
pub mod insert;
pub mod lint;
pub mod markdown_sync;
pub mod scanner;
pub mod vitality;

pub use compiler::*;
pub use lint::*;
pub use markdown_sync::*;
pub use scanner::*;
pub use vitality::*;

#[cfg(test)]
mod tests {
    use super::*;
    use gt_core::*;
    use std::collections::BTreeMap;

    #[test]
    fn surgical_compiler_filters_only_scene_terms_and_voices() {
        let mut knowledge = MergedKnowledge::default();
        knowledge.bible.tone_overview = "Dry gothic noir".into();
        for i in 0..100 {
            knowledge.glossary.push(GlossaryEntry {
                source: format!("用語{i}"),
                aliases: vec![],
                en: format!("Term{i}"),
                pt_br: format!("Termo{i}"),
                category: "lore".into(),
                notes: "long description padding for token measurement test".into(),
                locked_by_user: false,
                scope: KnowledgeScope::Game,
            });
        }
        knowledge.glossary.push(GlossaryEntry {
            source: "聖遺物".into(),
            aliases: vec![],
            en: "Relic".into(),
            pt_br: "Relíquia".into(),
            category: "lore".into(),
            notes: "".into(),
            locked_by_user: true,
            scope: KnowledgeScope::Series,
        });
        for i in 0..20 {
            knowledge.voices.insert(
                format!("npc_{i}"),
                VoiceProfile {
                    speaker_id: format!("npc_{i}"),
                    display_name_en: format!("NPC {i}"),
                    display_name_pt: format!("NPC {i}"),
                    formality: "casual".into(),
                    vocabulary: "plain".into(),
                    cadence: "short".into(),
                    verbal_tics: vec![],
                    pronouns_cjk: "ore".into(),
                    uses_en_contractions: Some(true),
                    signature_lines_en: vec![],
                    signature_lines_pt: vec![],
                    notes: "filler".into(),
                    locked_by_user: false,
                    scope: KnowledgeScope::Game,
                    ..Default::default()
                },
            );
        }
        let scene = Scene {
            id: "s1".into(),
            file_path: "a.json".into(),
            order_index: 0,
            arc_id: Some("arc1".into()),
            category: SceneCategory::Dialogue,
            is_key_scene: false,
            lines: vec![SceneLine {
                line_id: "L1".into(),
                speaker_id: Some("npc_3".into()),
                source: "その聖遺物を渡せ。".into(),
                box_index: 0,
                max_px: None,
                max_lines: None,
                tags: vec![],
                notes: None,
                locked_by_user: false,
            }],
            source_blake3: blake3_hex("x"),
            state_by_lang: BTreeMap::new(),
        };

        let pack = compile_surgical_context(&scene, &knowledge, None, None);
        assert_eq!(pack.matched_glossary.len(), 1);
        assert_eq!(pack.matched_glossary[0].en, "Relic");
        assert_eq!(pack.active_voices.len(), 1);
        assert_eq!(pack.active_voices[0].speaker_id, "npc_3");
        assert!(pack.saved_pct > 70.0, "expected >70% savings, got {}", pack.saved_pct);
    }

    #[test]
    fn deterministic_lint_catches_tags_cjk_vwf_glossary_and_ai_slop() {
        let mut knowledge = MergedKnowledge::default();
        knowledge.glossary.push(GlossaryEntry {
            source: "聖遺物".into(),
            aliases: vec![],
            en: "Relic".into(),
            pt_br: "Relíquia".into(),
            category: "lore".into(),
            notes: "".into(),
            locked_by_user: true,
            scope: KnowledgeScope::Series,
        });

        let scene = Scene {
            id: "s1".into(),
            file_path: "a.json".into(),
            order_index: 5,
            arc_id: None,
            category: SceneCategory::Dialogue,
            is_key_scene: false,
            lines: vec![
                SceneLine {
                    line_id: "L1".into(),
                    speaker_id: Some("jack".into()),
                    source: "聖遺物を%sに渡せ！".into(),
                    box_index: 0,
                    max_px: Some(80),
                    max_lines: Some(1),
                    tags: vec!["%s".into()],
                    notes: None,
                    locked_by_user: false,
                },
                SceneLine {
                    line_id: "L2".into(),
                    speaker_id: Some("jack".into()),
                    source: "フッ…".into(),
                    box_index: 1,
                    max_px: None,
                    max_lines: None,
                    tags: vec![],
                    notes: None,
                    locked_by_user: false,
                },
            ],
            source_blake3: blake3_hex("x"),
            state_by_lang: BTreeMap::new(),
        };

        let translations = BTreeMap::from([
            // Missing %s tag, wrong glossary term ("Artifact" instead of locked "Relic"), residual CJK, overflows 80px
            ("L1".into(), "Hand the Artifact over now 聖!".into()),
            // AI cliché + overused crutch
            ("L2".into(), "Well, well... he couldn't help but smirk.".into()),
        ]);
        let recent_crutches = BTreeMap::from([("well, well".into(), 3)]);
        let cfg = LintConfig {
            font: Some(FontMetrics {
                default_glyph_px: 8,
                space_px: 4,
                ..Default::default()
            }),
            ..Default::default()
        };

        let (report, log) = lint_scene(
            &scene,
            TargetLang::En,
            &translations,
            &knowledge,
            &recent_crutches,
            &cfg,
        );
        assert!(!report.passed);
        let err_codes: Vec<&str> = report.hard_errors.iter().map(|e| e.code.as_str()).collect();
        assert!(err_codes.contains(&"TAG_MISMATCH"));
        assert!(err_codes.contains(&"RESIDUAL_CJK"));
        assert!(err_codes.contains(&"GLOSSARY_LOCKED_VIOLATION"));
        assert!(err_codes.contains(&"VWF_LINE_OVERFLOW"));

        let warn_codes: Vec<&str> = report.style_warnings.iter().map(|w| w.code.as_str()).collect();
        assert!(warn_codes.contains(&"AI_SLOP_OR_ANACHRONISM"));
        assert!(warn_codes.contains(&"CRUTCH_REPETITION"));
        assert_eq!(log.hits.get("well, well"), Some(&1));
    }

    #[test]
    fn page_split_lint_and_scene_id_gold_priority_and_step_defaults() {
        // 1. Gold sample scene_id priority beats unrelated earlier samples
        let mut knowledge = MergedKnowledge::default();
        for i in 1..=3 {
            knowledge.gold_samples.push(GoldSample {
                id: format!("g{i}"),
                mood_tag: "drama".into(),
                scene_id: Some(format!("scene_{i}")),
                source_excerpt: "x".into(),
                en_gold: "y".into(),
                pt_br_gold: "".into(),
                why_it_works: "z".into(),
                approved_by_user: true,
            });
        }
        let scene = Scene {
            id: "scene_3".into(),
            file_path: "a.json".into(),
            order_index: 0,
            arc_id: None,
            category: SceneCategory::Cutscene,
            is_key_scene: true,
            lines: vec![
                SceneLine {
                    line_id: "P1".into(),
                    speaker_id: None,
                    source: "A\n{PAGE}\nB".into(),
                    box_index: 0,
                    max_px: Some(200),
                    max_lines: Some(4),
                    tags: vec!["{PAGE}".into()],
                    notes: None,
                    locked_by_user: false,
                },
                SceneLine {
                    line_id: "P2".into(),
                    speaker_id: None,
                    source: "Hi".into(),
                    box_index: 1,
                    max_px: Some(200),
                    max_lines: Some(1),
                    tags: vec![],
                    notes: None,
                    locked_by_user: false,
                },
            ],
            source_blake3: blake3_hex("x"),
            state_by_lang: BTreeMap::new(),
        };
        let pack = compile_surgical_context(&scene, &knowledge, None, None);
        assert_eq!(pack.matched_gold_samples[0].id, "g3");

        // 2. {PAGE} with CRLF and spaces passes both VWF and no-font lint, while trailing blank lines still fail!
        let tr = BTreeMap::from([
            ("P1".into(), "Line 1\r\nLine 2\r\n{PAGE} \r\nLine 3\r\nLine 4".into()),
            ("P2".into(), "Hi\n\n\n".into()),
        ]);
        let font_cfg = LintConfig {
            font: Some(FontMetrics {
                default_glyph_px: 8,
                space_px: 4,
                ..Default::default()
            }),
            ..Default::default()
        };
        let (rep_font, _) = lint_scene(&scene, TargetLang::En, &tr, &knowledge, &BTreeMap::new(), &font_cfg);
        assert!(!rep_font.failing_line_ids.contains(&"P1".to_string()));
        assert!(rep_font.failing_line_ids.contains(&"P2".to_string()));

        let no_font_cfg = LintConfig::default();
        let (rep_nf, _) = lint_scene(&scene, TargetLang::En, &tr, &knowledge, &BTreeMap::new(), &no_font_cfg);
        assert!(!rep_nf.failing_line_ids.contains(&"P1".to_string()));
        assert!(rep_nf.failing_line_ids.contains(&"P2".to_string()));

        // 3. Step1/Step2/Step3/Step4 serde defaults allow omitting created_at & optional arrays
        let s1: Step1Fidelity = serde_json::from_str(
            r#"{"scene_id":"s1","source_lang":"ja","summary":"ok","tone_profile":"t","model_used":"m"}"#
        ).unwrap();
        assert_eq!(s1.scene_id, "s1");
        let s2: Step2Localization = serde_json::from_str(
            r#"{"scene_id":"s1","target_lang":"en","lines":{"L1":"hi"},"model_used":"m"}"#
        ).unwrap();
        assert_eq!(s2.attempt, 1);

        // 4. LeftmostLongest prevents prefix term (フレイ=Freya) from false-matching longer term (フレイア=Frei),
        //    and max_lines is evaluated per {PAGE} rather than summed across all pages.
        let mut kg = MergedKnowledge::default();
        kg.glossary.push(GlossaryEntry {
            source: "フレイ".into(),
            en: "Freya".into(),
            pt_br: "Freya".into(),
            category: "character".into(),
            notes: "".into(),
            aliases: vec![],
            scope: KnowledgeScope::Series,
            locked_by_user: true,
        });
        kg.glossary.push(GlossaryEntry {
            source: "フレイア".into(),
            en: "Frei".into(),
            pt_br: "Frei".into(),
            category: "character".into(),
            notes: "".into(),
            aliases: vec![],
            scope: KnowledgeScope::Series,
            locked_by_user: true,
        });
        let hits = match_glossary("フレイアとの会話", &kg.glossary);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].en, "Frei");

        let multipage = Scene {
            id: "s_mp".into(),
            file_path: "mp.json".into(),
            order_index: 1,
            arc_id: None,
            category: SceneCategory::Cutscene,
            is_key_scene: false,
            lines: vec![SceneLine {
                line_id: "MP1".into(),
                speaker_id: None,
                source: "フレイアとの会話\n{PAGE}\n次\n{PAGE}\n終".into(),
                box_index: 0,
                max_px: Some(200),
                max_lines: Some(3),
                tags: vec!["{PAGE}".into(), "{PAGE}".into()],
                notes: None,
                locked_by_user: false,
            }],
            source_blake3: blake3_hex("mp"),
            state_by_lang: BTreeMap::new(),
        };
        let mp_tr = BTreeMap::from([(
            "MP1".into(),
            "Conversation with Frei.\nLine 2\n{PAGE}\nPage 2 line 1\nPage 2 line 2\n{PAGE}\nPage 3 line 1\nPage 3 line 2".into(),
        )]);
        let (rep_mp, _) = lint_scene(&multipage, TargetLang::En, &mp_tr, &kg, &BTreeMap::new(), &font_cfg);
        assert!(rep_mp.passed, "expected per-page & LeftmostLongest pass, got: {:?}", rep_mp.hard_errors);
        let (rep_mp_nf, _) = lint_scene(&multipage, TargetLang::En, &mp_tr, &kg, &BTreeMap::new(), &no_font_cfg);
        assert!(rep_mp_nf.passed, "expected no-font per-page pass, got: {:?}", rep_mp_nf.hard_errors);

        // One page exceeding max_lines=3 must still fail in both font and no-font modes
        let mp_fail = BTreeMap::from([(
            "MP1".into(),
            "Conversation with Frei.\nL2\nL3\nL4\n{PAGE}\nOk\n{PAGE}\nOk".into(),
        )]);
        let (rep_f1, _) = lint_scene(&multipage, TargetLang::En, &mp_fail, &kg, &BTreeMap::new(), &font_cfg);
        assert!(!rep_f1.passed);
        let (rep_f2, _) = lint_scene(&multipage, TargetLang::En, &mp_fail, &kg, &BTreeMap::new(), &no_font_cfg);
        assert!(!rep_f2.passed);

        // 5. Katakana & ASCII boundary guards + slop empty-pattern UTF-8 safety & prefix-pair matching
        kg.glossary.push(GlossaryEntry {
            source: "ルシオ".into(),
            en: "Lucian".into(),
            pt_br: "Lucian".into(),
            category: "character".into(),
            notes: "".into(),
            aliases: vec!["ﾙｼｵ".into()],
            scope: KnowledgeScope::Series,
            locked_by_user: true,
        });
        kg.glossary.push(GlossaryEntry {
            source: "ホーリー・レイ".into(),
            en: "Holy Ray".into(),
            pt_br: "Holy Ray".into(),
            category: "skill".into(),
            notes: "".into(),
            aliases: vec![],
            scope: KnowledgeScope::Game,
            locked_by_user: false,
        });
        kg.glossary.push(GlossaryEntry {
            source: "Dr. Cid".into(),
            en: "Dr. Cid".into(),
            pt_br: "Dr. Cid".into(),
            category: "character".into(),
            notes: "".into(),
            aliases: vec![],
            scope: KnowledgeScope::Game,
            locked_by_user: false,
        });
        assert!(match_glossary("ファルシオン", &kg.glossary).is_empty());
        assert!(match_glossary("ﾌｧﾙｼｵﾝ", &kg.glossary).is_empty());
        assert!(match_glossary("ロング・フレイル", &kg.glossary).is_empty());
        assert!(match_glossary("ホーリー・レイピア", &kg.glossary).is_empty());
        assert!(match_glossary("Dr. Cider", &kg.glossary).is_empty());
        assert_eq!(match_glossary("ルシオ・レナス", &kg.glossary).len(), 1);
        assert_eq!(match_glossary("フレイ様", &kg.glossary)[0].en, "Freya");
        assert_eq!(match_glossary("Dr. Cid spoke", &kg.glossary)[0].en, "Dr. Cid");

        // Empty slop pattern on UTF-8 + prefix pair ("ok"/"okay") + whole-word "bro" & "tch"
        kg.bible.custom_slop_blacklist_en = vec!["".into(), "ok".into(), "okay".into(), "bro".into()];
        let slop_scene = Scene {
            id: "s_slop".into(),
            file_path: "s.json".into(),
            order_index: 2,
            arc_id: None,
            category: SceneCategory::Cutscene,
            is_key_scene: false,
            lines: vec![
                SceneLine {
                    line_id: "SL1".into(),
                    speaker_id: None,
                    source: "test1".into(),
                    box_index: 0,
                    max_px: None,
                    max_lines: None,
                    tags: vec![],
                    notes: None,
                    locked_by_user: false,
                },
                SceneLine {
                    line_id: "SL2".into(),
                    speaker_id: None,
                    source: "test2".into(),
                    box_index: 1,
                    max_px: None,
                    max_lines: None,
                    tags: vec![],
                    notes: None,
                    locked_by_user: false,
                },
            ],
            source_blake3: blake3_hex("slop"),
            state_by_lang: BTreeMap::new(),
        };
        let slop_tr = BTreeMap::from([
            ("SL1".into(), "Bronze watch and catch — É isso.".into()),
            ("SL2".into(), "That is okay.".into()),
        ]);
        let recent_tch = BTreeMap::from([("tch".into(), 5u32)]);
        let (rep_sl, _) = lint_scene(&slop_scene, TargetLang::En, &slop_tr, &kg, &recent_tch, &no_font_cfg);
        assert!(rep_sl.passed);
        assert!(
            !rep_sl.style_warnings.iter().any(|w| w.line_id == "SL1"),
            "Bronze/watch/catch should not trigger bro/tch: {:?}",
            rep_sl.style_warnings
        );
        assert!(
            rep_sl.style_warnings.iter().any(|w| w.line_id == "SL2" && w.message.contains("'okay'")),
            "Prefix pair should still match 'okay': {:?}",
            rep_sl.style_warnings
        );
    }

    #[test]
    fn default_continuity_unicode_slop_profile_lint_flat_chunking_and_mattr_work() {
        use chrono::Utc;
        use tempfile::tempdir;

        // 1. Default linear continuity without explicit editorial.parents populates approved_memory & translated_last_lines!
        let dir = tempdir().unwrap();
        let db = ProjectDb::open(dir.path().join("project.redb")).unwrap();
        db.save_meta(&ProjectMeta {
            slug: "cont".into(),
            name: "Continuity".into(),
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

        let s1 = Scene {
            id: "ch1_01".into(),
            file_path: "ch1.json".into(),
            order_index: 0,
            arc_id: Some("intro".into()),
            category: SceneCategory::Dialogue,
            is_key_scene: false,
            lines: vec![SceneLine {
                line_id: "L1".into(),
                speaker_id: Some("lin".into()),
                source: "待て。".into(),
                box_index: 0,
                max_px: None,
                max_lines: None,
                tags: vec![],
                notes: None,
                locked_by_user: false,
            }],
            source_blake3: blake3_hex("1"),
            state_by_lang: BTreeMap::from([(TargetLang::PtBr, SceneState::Reviewed)]),
        };
        let s2 = Scene {
            id: "ch1_02".into(),
            file_path: "ch1.json".into(),
            order_index: 1,
            arc_id: Some("intro".into()),
            category: SceneCategory::Dialogue,
            is_key_scene: false,
            lines: vec![SceneLine {
                line_id: "L1".into(),
                speaker_id: Some("lin".into()),
                source: "行くぞ。".into(),
                box_index: 0,
                max_px: None,
                max_lines: None,
                tags: vec![],
                notes: None,
                locked_by_user: false,
            }],
            source_blake3: blake3_hex("2"),
            state_by_lang: BTreeMap::new(),
        };
        db.upsert_scenes(&[s1.clone(), s2.clone()]).unwrap();
        db.submit_step1(Step1Fidelity {
            scene_id: "ch1_01".into(),
            source_lang: SourceLang::Ja,
            summary: "Lin stops.".into(),
            tone_profile: "tense".into(),
            beats: vec![],
            invariants: vec![],
            cjk_notes: vec![],
            model_used: "m".into(),
            created_at: Utc::now(),
        })
        .unwrap();
        db.submit_step2(Step2Localization {
            scene_id: "ch1_01".into(),
            target_lang: TargetLang::PtBr,
            lines: BTreeMap::from([("L1".into(), "Espera aí, tu.".into())]),
            translator_notes: None,
            model_used: "m".into(),
            attempt: 1,
            created_at: Utc::now(),
        })
        .unwrap();
        db.record_lint(LintReport {
            scene_id: "ch1_01".into(),
            target_lang: TargetLang::PtBr,
            passed: true,
            hard_errors: vec![],
            style_warnings: vec![],
            failing_line_ids: vec![],
            checked_at: Utc::now(),
        })
        .unwrap();
        db.submit_step3(Step3Audit {
            scene_id: "ch1_01".into(),
            target_lang: TargetLang::PtBr,
            approved: true,
            has_real_conflict: false,
            issues: vec![],
            summary: "ok".into(),
            model_used: "m".into(),
            created_at: Utc::now(),
        })
        .unwrap();

        let all = db.list_scenes().unwrap();
        let k = db.merged_knowledge().unwrap();
        assert!(k.editorial.parents.is_empty());
        let pack = route_context(&db, &all, &all[1], &k, None).unwrap();
        assert_eq!(pack.approved_memory.len(), 1);
        assert_eq!(pack.approved_memory[0].text, "Espera aí, tu.");
        assert_eq!(
            pack.prev_scene_tail.unwrap().translated_last_lines[&TargetLang::PtBr][0],
            "[lin] Espera aí, tu."
        );

        // 2. Accented uppercase PT-BR slop + Callback echo + Unified InsertionProfile TAG_ORDER_CHANGED in lint_scene!
        let mut kg = MergedKnowledge::default();
        kg.bible.custom_slop_blacklist_pt = vec!["é um espetáculo".into(), "à deriva".into()];
        kg.callbacks.push(CallbackEntry {
            id: "cb1".into(),
            kind: CallbackKind::Foreshadowing,
            trigger_phrases: vec!["約束の鐘".into()],
            origin_scene_id: "ch0_00".into(),
            canonical_en: "the promised bell".into(),
            canonical_pt_br: "o sino prometido".into(),
            notes: "exact phrase".into(),
            scope: KnowledgeScope::Series,
        });
        let mut prof = crate::insert::InsertionProfile::from_preset("pc_utf8", "demo", "Demo", "ja").unwrap();
        prof.tags.ordered_tags = vec!["%s".into(), "%d".into()];

        let sc_lint = Scene {
            id: "ch2_01".into(),
            file_path: "ch2.json".into(),
            order_index: 2,
            arc_id: None,
            category: SceneCategory::Dialogue,
            is_key_scene: false,
            lines: vec![SceneLine {
                line_id: "L1".into(),
                speaker_id: Some("lin".into()),
                source: "約束の鐘を%sに%d回鳴らせ。".into(),
                box_index: 0,
                max_px: None,
                max_lines: None,
                tags: vec!["%s".into(), "%d".into()],
                notes: None,
                locked_by_user: false,
            }],
            source_blake3: blake3_hex("3"),
            state_by_lang: BTreeMap::new(),
        };
        let tr_pt = BTreeMap::from([(
            "L1".into(),
            "É um espetáculo tocar o sino %d vezes para %s.".into(),
        )]);
        let lcfg = LintConfig {
            insertion_profile: Some((prof, dir.path().to_path_buf())),
            ..Default::default()
        };
        let (rep, _) = lint_scene(&sc_lint, TargetLang::PtBr, &tr_pt, &kg, &BTreeMap::new(), &lcfg);
        assert!(
            rep.hard_errors.iter().any(|e| e.code == "TAG_ORDER_CHANGED"),
            "expected TAG_ORDER_CHANGED from unified profile lint, got {:?}",
            rep.hard_errors
        );
        assert!(
            rep.style_warnings.iter().any(|w| w.code == "AI_SLOP_OR_ANACHRONISM"),
            "expected accented uppercase É um espetáculo match, got {:?}",
            rep.style_warnings
        );
        assert!(
            rep.style_warnings.iter().any(|w| w.code == "CALLBACK_ECHO_DIVERGENCE"),
            "expected CALLBACK_ECHO_DIVERGENCE when canonical phrase missing, got {:?}",
            rep.style_warnings
        );

        // 3. Flat file > 40 lines splits cleanly into sub-scenes
        let src_dir = dir.path().join("flat_src");
        std::fs::create_dir_all(&src_dir).unwrap();
        let big_txt: String = (1..=95).map(|i| format!("リン：テスト行{i}です。\n")).collect();
        std::fs::write(src_dir.join("big.txt"), big_txt).unwrap();
        let scan = scan_directory(&src_dir, &[TargetLang::En]).unwrap();
        assert_eq!(scan.total_lines, 95);
        assert!(scan.scenes.len() >= 3, "expected >=3 chunked scenes, got {}", scan.scenes.len());
        assert!(scan.scenes.iter().all(|s| s.lines.len() <= 40));

        // 4. Vitality strips control tags from trigrams and computes MATTR-100
        let vit_sc = Scene {
            id: "v1".into(),
            file_path: "v.json".into(),
            order_index: 0,
            arc_id: None,
            category: SceneCategory::Dialogue,
            is_key_scene: false,
            lines: (1..=6)
                .map(|i| SceneLine {
                    line_id: format!("L{i}"),
                    speaker_id: Some("hero".into()),
                    source: "x".into(),
                    box_index: i,
                    max_px: None,
                    max_lines: None,
                    tags: vec!["{COLOR:01}".into()],
                    notes: None,
                    locked_by_user: false,
                })
                .collect(),
            source_blake3: blake3_hex("v"),
            state_by_lang: BTreeMap::new(),
        };
        let vit_s2 = BTreeMap::from([(
            "v1".to_string(),
            Step2Localization {
                scene_id: "v1".into(),
                target_lang: TargetLang::En,
                lines: (1..=6)
                    .map(|i| (format!("L{i}"), format!("{{COLOR:01}} Word{i} unique{i} fresh{i}")))
                    .collect(),
                translator_notes: None,
                model_used: "m".into(),
                attempt: 1,
                created_at: Utc::now(),
            },
        )]);
        let vrep = compute_vitality_report(&[vit_sc], &BTreeMap::new(), &vit_s2, TargetLang::En);
        assert!(
            !vrep.top_repeated_trigrams.iter().any(|(t, _)| t.contains("color")),
            "control tags should not enter trigrams: {:?}",
            vrep.top_repeated_trigrams
        );
        assert!(vrep.speaker_stats[0].mattr_100 > 0.9);

        // 5. Unrelated file with arc_id=None must NOT inherit continuity from another file
        let mut s_other_file = s2.clone();
        s_other_file.id = "ch2_other".into();
        s_other_file.file_path = "ch2.json".into();
        s_other_file.order_index = 2;
        s_other_file.arc_id = None;
        let mut s1_no_arc = s1.clone();
        s1_no_arc.arc_id = None;
        db.upsert_scenes(&[s1_no_arc, s_other_file.clone()]).unwrap();
        let all2 = db.list_scenes().unwrap();
        let pack_iso = route_context(&db, &all2, &all2[2], &k, None).unwrap();
        assert!(pack_iso.prev_scene_tail.is_none());
        assert!(pack_iso.approved_memory.is_empty());

        // 6. Broken InsertionProfile (missing .tbl) must emit PROFILE_LOAD_ERROR instead of silently passing
        let mut bad_prof = crate::insert::InsertionProfile::from_preset("pc_utf8", "bad", "Bad", "ja").unwrap();
        bad_prof.encoding.kind = "tbl".into();
        bad_prof.encoding.tbl_path = Some("does_not_exist.tbl".into());
        let bad_cfg = LintConfig {
            insertion_profile: Some((bad_prof, dir.path().to_path_buf())),
            ..Default::default()
        };
        let (bad_rep, _) = lint_scene(&sc_lint, TargetLang::PtBr, &tr_pt, &kg, &BTreeMap::new(), &bad_cfg);
        assert!(!bad_rep.passed);
        assert!(bad_rep.hard_errors.iter().any(|e| e.code == "PROFILE_LOAD_ERROR"));
    }
}
