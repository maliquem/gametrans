use gt_context::{compile_surgical_context, lint_scene};
use gt_core::*;
use gt_llm::*;
use serde_json::{from_value, json};

fn scene(source: &str) -> Scene {
    from_value(json!({
        "id":"gate", "file_path":"dialogue.json", "order_index":1,
        "arc_id":"betrayal", "category":"dialogue", "is_key_scene":true,
        "lines":[{"line_id":"L1","source":source,"speaker_id":"guard_10",
                  "tags":[],"box_index":2,"notes":"behind the door","max_lines":1}],
        "source_blake3":"test","state_by_lang":{}
    }))
    .unwrap()
}

#[test]
fn writing_audit_and_vote_share_the_correct_voice_and_silent_listener() {
    let sc = scene("기다려.");
    let mut knowledge = MergedKnowledge::default();
    knowledge
        .bible
        .arc_tones
        .insert("betrayal".into(), "barely contained anger".into());
    for id in ["guard_1", "guard_10", "captain"] {
        let voice = from_value(json!({
            "speaker_id":id,"display_name_en":"Guard","display_name_pt":"Guarda",
            "formality":"changing","vocabulary":"plain","cadence":"clipped",
            "verbal_tics":[],"pronouns_cjk":"나","signature_lines_en":["Stay put."],
            "signature_lines_pt":["Fica aí."],"notes":"rarely raises his voice"
        }))
        .unwrap();
        knowledge.voices.insert(id.into(), voice);
    }
    knowledge.relations.push(
        from_value(json!({
            "from_speaker":"guard_10","to_speaker":"captain","arc_id":"betrayal",
            "tone":"defiant","address_en":"you","address_pt":"você","notes":"drops the title"
        }))
        .unwrap(),
    );
    for mood in ["anger", "comedy"] {
        knowledge.gold_samples.push(
            from_value(json!({
                "id":mood,"mood_tag":mood,"source_excerpt":"멈춰.",
                "en_gold":"Stop.","pt_br_gold":"Para.","why_it_works":"one breath",
                "approved_by_user":true
            }))
            .unwrap(),
        );
    }
    let s1 = from_value(json!({
        "scene_id":"gate","source_lang":"ko","summary":"The guard gives an order.",
        "tone_profile":"anger","model_used":"test",
        "cjk_notes":[{"line_id":"L1","addressee":"captain","register_shift":"banmal"}]
    }))
    .unwrap();
    let pack = compile_surgical_context(&sc, &knowledge, Some(&s1), None);
    assert_eq!(pack.active_voices.len(), 2);
    assert_eq!(pack.active_relations.len(), 1);
    assert_eq!(pack.matched_gold_samples.len(), 1);
    for (lang, signature, other, gold) in [
        (TargetLang::En, "Stay put.", "Fica aí.", "Stop."),
        (TargetLang::PtBr, "Fica aí.", "Stay put.", "Para."),
    ] {
        let s2 = from_value(json!({
            "scene_id":"gate","target_lang":lang,"model_used":"test","lines":{"L1":"draft"}
        }))
        .unwrap();
        let s3 = from_value(json!({
            "scene_id":"gate","target_lang":lang,"model_used":"test",
            "approved":false,"has_real_conflict":false,"summary":"lost the shift"
        }))
        .unwrap();
        let revision = build_revision_prompt(&sc, &pack, &s1, &s2, &s3);
        assert!(revision.user_prompt.contains("lost the shift"));
        assert!(revision.user_prompt.contains("draft"));
        for prompt in [
            build_step2_prompt(&sc, &pack, &s1, lang, None),
            build_step3_prompt(&sc, &pack, &s1, &s2, lang),
            build_step4_vote_prompt(&sc, &pack, &s1, &s2, &s3, lang),
        ] {
            for cue in [
                signature,
                gold,
                "drops the title",
                "banmal",
                "barely contained anger",
                "behind the door",
                "max_lines=1",
                "rarely raises his voice",
            ] {
                assert!(prompt.user_prompt.contains(cue), "missing {cue}");
            }
            assert!(!prompt.user_prompt.contains(other));
        }
    }
}

#[test]
fn locked_terms_must_be_visible_words_in_both_languages() {
    let mut knowledge = MergedKnowledge::default();
    knowledge.glossary.push(
        from_value(json!({
            "source":"太阳","aliases":["太陽"],"en":"Sun","pt_br":"Sol","category":"lore",
            "notes":"","locked_by_user":true
        }))
        .unwrap(),
    );
    for (source, lang, wrong, right) in [
        ("太阳", TargetLang::En, "Sunday", "The Sun’s light"),
        ("太陽", TargetLang::PtBr, "soldado", "O SOL!"),
        ("太阳{Sol}", TargetLang::PtBr, "{Sol}", "Sol {Sol}"),
    ] {
        let sc = scene(source);
        let check = |text: &str| {
            lint_scene(
                &sc,
                lang,
                &[("L1".to_owned(), text.to_owned())].into(),
                &knowledge,
                &Default::default(),
                &Default::default(),
            )
            .0
        };
        assert_eq!(
            check(wrong).hard_errors[0].code,
            "GLOSSARY_LOCKED_VIOLATION"
        );
        assert!(check(right).passed);
    }
}
