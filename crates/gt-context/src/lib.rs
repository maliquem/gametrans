pub mod compiler;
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
                glyph_widths: BTreeMap::new(),
                allowed_charset: Default::default(),
            }),
            strict_slop_blocking: false,
            max_crutch_in_window: 3,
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
                glyph_widths: BTreeMap::new(),
                allowed_charset: Default::default(),
            }),
            strict_slop_blocking: false,
            max_crutch_in_window: 3,
        };
        let (rep_font, _) = lint_scene(&scene, TargetLang::En, &tr, &knowledge, &BTreeMap::new(), &font_cfg);
        assert!(!rep_font.failing_line_ids.contains(&"P1".to_string()));
        assert!(rep_font.failing_line_ids.contains(&"P2".to_string()));

        let no_font_cfg = LintConfig { font: None, strict_slop_blocking: false, max_crutch_in_window: 3 };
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
}
