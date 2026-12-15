use anyhow::{Context, Result, ensure};
#[cfg(test)]
mod tests;
use gt_context::{blind_key, blind_lines, route_context};
use gt_core::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    hash::{BuildHasher, RandomState},
    path::Path,
};

type Fingerprints = BTreeMap<String, String>;

fn snapshot(db: &ProjectDb) -> Result<Fingerprints> {
    let all = db.list_scenes()?;
    let k = db.merged_knowledge()?;
    let mut map = Fingerprints::default();
    for sc in &all {
        let Some(s1) = db.get_step1(&sc.id)? else {
            continue;
        };
        let ctx = route_context(db, &all, sc, &k, Some(&s1))?;
        let b = &k.bible;
        let data = json!([
            sc.lines,
            sc.arc_id,
            sc.category,
            ctx.cacheable_bible_core,
            ctx.arc_tone,
            ctx.matched_glossary,
            ctx.variants,
            ctx.active_voices,
            ctx.active_relations,
            ctx.active_callbacks,
            ctx.matched_gold_samples,
            ctx.prev_scene_tail
                .as_ref()
                .map(|p| (&p.scene_id, &p.last_lines)),
            b.forbidden_anachronisms_en,
            b.forbidden_anachronisms_pt,
            b.custom_slop_blacklist_en,
            b.custom_slop_blacklist_pt
        ]);
        map.insert(sc.id.clone(), blake3_hex(&data.to_string()));
    }
    Ok(map)
}

pub fn track(db: &ProjectDb) -> Result<Vec<String>> {
    let old: Fingerprints = db.editorial("impact")?.unwrap_or_default();
    let mut current = snapshot(db)?;
    let affected: Vec<_> = current
        .iter()
        .filter(|(id, hash)| old.get(*id).is_some_and(|v| v != *hash))
        .map(|(id, _)| id.clone())
        .collect();
    if !affected.is_empty() {
        db.reopen_editorial(&affected)?;
        for id in &affected {
            current.remove(id);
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
    let db = ProjectDb::open(crate::ops::project_db_path(dir))?;
    let action = required(&args, "action")?;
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
