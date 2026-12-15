use super::*;
use crate::ops::*;

#[test]
fn editorial_workflow() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let src = dir.join("src");
    std::fs::create_dir(&src)?;
    let script = json!({"scenes":[
        {"id":"root","lines":[{"id":"x","source":"来い","speaker":"rei"}]},
        {"id":"other","lines":[{"id":"x","source":"秘密","speaker":"rei"}]},
        {"id":"gate","lines":[{"id":"x","source":"遺物","speaker":"rei"}]}
    ]});
    std::fs::write(src.join("a.json"), script.to_string())?;
    op_project_init(
        dir,
        "demo",
        "Demo",
        SourceLang::Ja,
        vec![TargetLang::PtBr],
        &src,
        None,
        None,
    )?;
    op_project_scan(dir, None)?;
    let term = |name: &str| {
        serde_json::from_value(json!({"source":"遺物","en":"Relic","pt_br":name,"category":"item","notes":"","locked_by_user":true})).unwrap()
    };
    op_glossary_upsert(dir, vec![term("Relíquia")], false)?;
    assert!(run(dir, json!({"action":"configure","parents":{"root":"gate"}})).is_err());
    run(
        dir,
        json!({"action":"configure","parents":{"root":null,"other":"root","gate":"root"},
        "variants":[{"source":"遺物","lang":"pt-BR","forms":["Relíquias"],"scene_id":"gate"}],"blind_review":true}),
    )?;
    for (id, text) in [
        ("root", "Venha."),
        ("other", "Segredo."),
        ("gate", "Relíquias"),
    ] {
        op_scene_submit_step(
            dir,
            "step1",
            json!({"scene_id":id,"source_lang":"ja","summary":"private","tone_profile":"urgent","model_used":"test"}),
        )?;
        let s2 = op_scene_submit_step(
            dir,
            "step2",
            json!({"scene_id":id,"target_lang":"pt-BR","lines":{"x":text},"model_used":"test"}),
        )?;
        assert_eq!(s2["lint"]["passed"], true);
        let task = op_scene_next(dir, None)?;
        assert_eq!(task["next_step"], "blind");
        assert!(!task.to_string().contains("private"));
        let audit = json!({"scene_id":id,"target_lang":"pt-BR","approved":true,"has_real_conflict":false,"summary":"ok","model_used":"test"});
        assert!(op_scene_submit_step(dir, "step3", audit.clone()).is_err());
        run(
            dir,
            json!({"action":"feedback","scene_id":id,"target_lang":"pt-BR","draft_id":task["draft_id"],"feedback":"clear"}),
        )?;
        let next = op_scene_next(dir, None)?;
        assert_eq!(next["blind_feedback"], "clear");
        op_scene_submit_step(dir, "step3", audit)?;
    }
    let pack = op_scene_context(dir, "gate")?;
    assert_eq!(pack["prev_scene_tail"]["scene_id"], "root");
    assert_eq!(pack["approved_memory"][0]["text"], "Venha.");
    assert!(!pack.to_string().contains("Segredo."));
    let ballot = run(
        dir,
        json!({"action":"compare","scene_id":"gate","target_lang":"pt-BR","id":"one","second":{"x":"Objetos"}}),
    )?;
    assert_eq!(ballot, run(dir, json!({"action":"ballot","id":"one"}))?);
    assert!(!ballot.to_string().contains("遺物"));
    assert!(run(dir, json!({"action":"result","id":"one"})).is_err());
    let scores = json!({"voice":4,"naturalness":4,"timing":5,"clarity":5});
    let result = run(
        dir,
        json!({"action":"score","id":"one","scores":{"A":scores,"B":scores},"line_id":"x","evidence":"Both short."}),
    )?;
    assert_eq!(result["style_winner"], "tie");
    assert!(
        result["hard_errors_in_ballot_order"]
            .to_string()
            .contains("GLOSSARY_LOCKED_VIOLATION")
    );
    assert_eq!(run(dir, json!({"action":"result","id":"one"}))?, result);
    let changed = op_glossary_upsert(dir, vec![term("Artefato")], true)?;
    assert_eq!(changed["reopened"], json!(["gate"]));
    assert_eq!(op_scene_next(dir, None)?["next_step"], "step1");
    assert_eq!(
        run(
            dir,
            json!({"action":"previous","scene_id":"gate","target_lang":"pt-BR"})
        )?["lines"]["x"],
        "Relíquias"
    );
    Ok(())
}
