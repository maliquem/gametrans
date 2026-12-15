use anyhow::{Context, Result, ensure};
#[cfg(test)]
mod tests;
use gt_context::{blind_key, blind_lines, route_context};
use gt_core::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    hash::{BuildHasher, RandomState},
    path::Path,
};

type Fingerprints = BTreeMap<String, String>;

fn s1_key(scene_id: &str) -> String {
    format!("s1|{scene_id}")
}

fn lang_fp_key(scene_id: &str, lang: TargetLang) -> String {
    format!("lang|{scene_id}|{}", lang.as_str())
}

fn snapshot(db: &ProjectDb) -> Result<Fingerprints> {
    let meta = db.get_meta()?;
    let all = db.list_scenes()?;
    let k = db.merged_knowledge()?;
    let mut map = Fingerprints::default();
    for sc in &all {
        let Some(s1) = db.get_step1(&sc.id)? else {
            continue;
        };
        let ctx = route_context(db, &all, sc, &k, Some(&s1))?;
        let b = &k.bible;

        // 1. Shared Step 1 fingerprint (source lines, arc, core Bible, paired glossary, base voices/relations/callbacks).
        let base_voices: Vec<_> = ctx
            .active_voices
            .iter()
            .map(|v| {
                (
                    &v.speaker_id,
                    &v.display_name_en,
                    &v.display_name_pt,
                    &v.pronouns_cjk,
                    &v.formality,
                    &v.cadence,
                    &v.notes,
                )
            })
            .collect();
        let base_relations: Vec<_> = ctx
            .active_relations
            .iter()
            .map(|r| {
                (
                    &r.from_speaker,
                    &r.to_speaker,
                    &r.arc_id,
                    &r.tone,
                    &r.address_en,
                    &r.address_pt,
                    &r.notes,
                )
            })
            .collect();
        let s1_data = json!([
            sc.lines,
            sc.arc_id,
            sc.category,
            ctx.cacheable_bible_core,
            ctx.arc_tone,
            ctx.matched_glossary,
            base_voices,
            base_relations,
            ctx.active_callbacks,
            ctx.prev_scene_tail
                .as_ref()
                .map(|p| (&p.scene_id, &p.last_lines)),
        ]);
        map.insert(s1_key(&sc.id), blake3_hex(&s1_data.to_string()));

        // 2. Per-language Step 2/3 fingerprint (changing PT-BR variants/slop/gold/pronouns never discards EN or Step 1!).
        for &lang in &meta.target_langs {
            let lang_variants: Vec<_> = ctx.variants.iter().filter(|v| v.lang == lang).collect();
            let lang_golds: Vec<_> = ctx
                .matched_gold_samples
                .iter()
                .map(|g| match lang {
                    TargetLang::En => (&g.id, &g.mood_tag, &g.source_excerpt, &g.en_gold, &g.why_it_works),
                    TargetLang::PtBr => (&g.id, &g.mood_tag, &g.source_excerpt, &g.pt_br_gold, &g.why_it_works),
                })
                .collect();
            let lang_voice_ext: Vec<_> = ctx
                .active_voices
                .iter()
                .map(|v| match lang {
                    TargetLang::En => json!([
                        &v.speaker_id,
                        &v.vocabulary,
                        &v.verbal_tics,
                        &v.signature_lines_en,
                        &v.uses_en_contractions,
                        &v.grammatical_gender,
                    ]),
                    TargetLang::PtBr => json!([
                        &v.speaker_id,
                        &v.vocabulary,
                        &v.verbal_tics,
                        &v.signature_lines_pt,
                        &v.uses_pt_oral_reductions,
                        &v.grammatical_gender,
                    ]),
                })
                .collect();
            let lang_rel_ext: Vec<_> = ctx
                .active_relations
                .iter()
                .map(|r| match lang {
                    TargetLang::En => (&r.from_speaker, &r.to_speaker, None::<&String>),
                    TargetLang::PtBr => (&r.from_speaker, &r.to_speaker, r.pt_address_pronoun.as_ref()),
                })
                .collect();
            let (anach, slop) = match lang {
                TargetLang::En => (&b.forbidden_anachronisms_en, &b.custom_slop_blacklist_en),
                TargetLang::PtBr => (&b.forbidden_anachronisms_pt, &b.custom_slop_blacklist_pt),
            };
            let l_data = json!([
                lang_variants,
                lang_golds,
                lang_voice_ext,
                lang_rel_ext,
                anach,
                slop,
            ]);
            map.insert(lang_fp_key(&sc.id, lang), blake3_hex(&l_data.to_string()));
        }
    }
    Ok(map)
}

pub fn track(db: &ProjectDb) -> Result<Vec<String>> {
    let old: Fingerprints = db.editorial("impact")?.unwrap_or_default();
    let meta = db.get_meta()?;
    let all = db.list_scenes()?;
    let mut current = snapshot(db)?;

    let mut full_reopen: Vec<String> = Vec::new();
    let mut lang_reopen: Vec<(String, TargetLang)> = Vec::new();
    let mut affected_set: BTreeSet<String> = BTreeSet::new();

    for sc in &all {
        let sk = s1_key(&sc.id);
        let Some(cur_s1) = current.get(&sk) else {
            continue;
        };
        if old.get(&sk).is_some_and(|prev| prev != cur_s1) {
            full_reopen.push(sc.id.clone());
            affected_set.insert(sc.id.clone());
            continue;
        }
        for &lang in &meta.target_langs {
            let lk = lang_fp_key(&sc.id, lang);
            if let Some(cur_l) = current.get(&lk)
                && old.get(&lk).is_some_and(|prev| prev != cur_l)
            {
                lang_reopen.push((sc.id.clone(), lang));
                affected_set.insert(sc.id.clone());
            }
        }
    }

    let affected: Vec<String> = affected_set.into_iter().collect();
    if !full_reopen.is_empty() || !lang_reopen.is_empty() {
        db.reopen_editorial_selective(&full_reopen, &lang_reopen)?;
        for id in &full_reopen {
            current.remove(&s1_key(id));
            for &lang in &meta.target_langs {
                current.remove(&lang_fp_key(id, lang));
            }
        }
        for (id, lang) in &lang_reopen {
            current.remove(&lang_fp_key(id, *lang));
        }
        db.save_editorial("last_impact", &affected)?;
    }
    if current != old {
        db.save_editorial("impact", &current)?;
    }
    Ok(affected)
}

#[derive(Serialize, Deserialize)]
struct Comparison {
    scene: String,
    source_hash: String,
    lang: TargetLang,
    candidates: [BTreeMap<String, String>; 2],
    swapped: bool,
    ballot: String,
    result: Option<String>,
}

fn required<'a>(v: &'a Value, k: &str) -> Result<&'a str> {
    v[k].as_str()
        .filter(|s| !s.trim().is_empty())
        .with_context(|| format!("missing {k}"))
}

pub fn run(dir: &Path, args: Value) -> Result<Value> {
    let action = required(&args, "action")?;
    if action == "import_tsv" {
        let tsv = Path::new(required(&args, "tsv_path")?);
        let lang = args
            .get("target_lang")
            .and_then(Value::as_str)
            .and_then(TargetLang::parse);
        return crate::ops::op_review_editorial_import_tsv(dir, tsv, lang);
    }
    let db = ProjectDb::open(crate::ops::project_db_path(dir))?;
    let mut cfg: EditorialSettings = db.editorial("settings")?.unwrap_or_default();
    if action == "settings" {
        return Ok(json!(cfg));
    }
    if action == "impact" {
        let reopened = track(&db)?;
        return Ok(
            json!({"reopened":reopened,"last_affected":db.editorial::<Vec<String>>("last_impact")?}),
        );
    }
    if action == "configure" {
        let all = db.list_scenes()?;
        if let Some(v) = args.get("parents") {
            cfg.parents = serde_json::from_value(v.clone())?;
        }
        if let Some(v) = args.get("variants") {
            cfg.variants = serde_json::from_value(v.clone())?;
        }
        if let Some(v) = args.get("blind_review") {
            cfg.blind_review = serde_json::from_value(v.clone())?;
        }
        for (id, parent) in &cfg.parents {
            let i = all
                .iter()
                .position(|s| &s.id == id)
                .context("unknown route scene")?;
            if let Some(p) = parent {
                ensure!(
                    all[..i].iter().any(|s| &s.id == p),
                    "parent must precede {id}"
                );
            }
        }
        let k = db.merged_knowledge()?;
        for v in &cfg.variants {
            ensure!(
                k.glossary.iter().any(|g| g.source == v.source),
                "unknown glossary source"
            );
            ensure!(
                !v.forms.is_empty() && v.forms.iter().all(|s| !s.trim().is_empty()),
                "empty forms"
            );
            if let Some(id) = &v.scene_id {
                db.get_scene(id)?;
            }
        }
        let mut reopened = track(&db)?;
        db.save_editorial("settings", &cfg)?;
        reopened.extend(track(&db)?);
        reopened.sort();
        reopened.dedup();
        return Ok(json!({"settings":cfg,"reopened":reopened}));
    }
    if matches!(action, "ballot" | "score" | "result") {
        let key = format!("comparison/{}", required(&args, "id")?);
        let mut c: Comparison = db.editorial(&key)?.context("unknown comparison")?;
        let ballot: Value = serde_json::from_str(&c.ballot)?;
        if action == "ballot" {
            return Ok(ballot);
        }
        if action == "result" {
            return Ok(serde_json::from_str(
                c.result.as_deref().context("not scored yet")?,
            )?);
        }
        ensure!(c.result.is_none(), "already scored");
        let evidence = required(&args, "evidence")?;
        let line = required(&args, "line_id")?;
        ensure!(c.candidates[0].contains_key(line), "unknown line");
        let mut totals = [0u64; 2];
        for (i, label) in ["A", "B"].iter().enumerate() {
            for criterion in ["voice", "naturalness", "timing", "clarity"] {
                let n = args["scores"][*label][criterion]
                    .as_u64()
                    .context("missing score")?;
                ensure!((1..=5).contains(&n), "scores must be 1..5");
                totals[i] += n;
            }
        }
        let original = if c.swapped {
            ["second", "first"]
        } else {
            ["first", "second"]
        };
        let winner = if totals[0] == totals[1] {
            "tie"
        } else {
            original[usize::from(totals[1] > totals[0])]
        };
        let sc = db.get_scene(&c.scene)?;
        ensure!(
            sc.source_blake3 == c.source_hash,
            "source changed; create a new comparison"
        );
        let k = db.merged_knowledge()?;
        let checks = c
            .candidates
            .iter()
            .map(|lines| {
                gt_context::lint_scene(
                    &sc,
                    c.lang,
                    lines,
                    &k,
                    &Default::default(),
                    &crate::ops::load_lint_config(dir, false),
                )
                .0
                .hard_errors
            })
            .collect::<Vec<_>>();
        let result = json!({"style_winner":winner,"order":original,"totals":totals,"scores":args["scores"],
            "line_id":line,"evidence":evidence,"hard_errors_in_ballot_order":checks,"source":sc.lines,"ballot":ballot});
        c.result = Some(result.to_string());
        db.save_editorial(&key, &c)?;
        return Ok(result);
    }
    let sc = db.get_scene(required(&args, "scene_id")?)?;
    let lang: TargetLang = serde_json::from_value(args["target_lang"].clone())?;
    let draft = db.get_step2(&sc.id, lang)?;
    match action {
        "previous" => Ok(json!(db.editorial::<Step2Localization>(&format!(
            "previous/{}|{}",
            sc.id,
            lang.as_str()
        ))?)),
        "blind" | "feedback" => {
            let d = draft.context("no draft")?;
            let key = blind_key(&d);
            if action == "blind" {
                return Ok(
                    json!({"draft_id":key,"task":gt_context::BLIND_TASK,"reading":blind_lines(&sc,&d)}),
                );
            }
            ensure!(required(&args, "draft_id")? == key, "stale draft");
            db.save_editorial(&key, &required(&args, "feedback")?.to_owned())?;
            Ok(json!({"saved":true}))
        }
        "compare" => {
            let id = required(&args, "id")?;
            let key = format!("comparison/{id}");
            ensure!(
                db.editorial::<Comparison>(&key)?.is_none(),
                "id already used"
            );
            let first = match args.get("first") {
                Some(v) => serde_json::from_value(v.clone())?,
                None => draft.context("missing first draft")?.lines,
            };
            let mut candidates = [first, serde_json::from_value(args["second"].clone())?];
            for lines in &candidates {
                ensure!(
                    lines.len() == sc.lines.len()
                        && sc.lines.iter().all(|l| lines.contains_key(&l.line_id)),
                    "candidate IDs differ from scene"
                );
            }
            ensure!(candidates[0] != candidates[1], "identical candidates");
            let swapped = RandomState::new().hash_one(id) % 2 == 1;
            if swapped {
                candidates.swap(0, 1);
            }
            let view = |lines: &BTreeMap<String, String>| {
                blind_lines(
                    &sc,
                    &Step2Localization {
                        scene_id: sc.id.clone(),
                        target_lang: lang,
                        lines: lines.clone(),
                        translator_notes: None,
                        model_used: String::new(),
                        attempt: 1,
                        created_at: chrono::Utc::now(),
                    },
                )
            };
            let ballot = json!({"id":id,"A":view(&candidates[0]),"B":view(&candidates[1]),"criteria":["voice","naturalness","timing","clarity"],"scale":"1-5"});
            db.save_editorial(
                &key,
                &Comparison {
                    scene: sc.id,
                    source_hash: sc.source_blake3,
                    lang,
                    candidates,
                    swapped,
                    ballot: ballot.to_string(),
                    result: None,
                },
            )?;
            Ok(ballot)
        }
        _ => anyhow::bail!("unknown editorial action"),
    }
}
