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
}
