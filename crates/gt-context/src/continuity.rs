use crate::{SurgicalContextPack, compile_surgical_context};
use gt_core::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryTurn {
    pub scene_id: String,
    pub speaker: String,
    pub source: String,
    pub lang: TargetLang,
    pub text: String,
}

pub fn route_context(
    db: &ProjectDb,
    scenes: &[Scene],
    sc: &Scene,
    k: &MergedKnowledge,
    s1: Option<&Step1Fidelity>,
) -> CoreResult<SurgicalContextPack> {
    let mut pos = scenes.iter().position(|s| s.id == sc.id).unwrap_or(0);
    let mut chain = Vec::new();
    for _ in 0..16 {
        let prev = if k.editorial.parents.is_empty() {
            pos.checked_sub(1)
        } else {
            k.editorial
                .parents
                .get(&scenes[pos].id)
                .and_then(Option::as_ref)
                .and_then(|id| scenes[..pos].iter().position(|s| &s.id == id))
        };
        let Some(p) = prev else { break };
        chain.push(&scenes[p]);
        pos = p;
    }
    let first = chain.first().copied();
    let analysis = first.map(|s| db.get_step1(&s.id)).transpose()?.flatten();
    let mut pack = compile_surgical_context(sc, k, s1, first.map(|s| (s, analysis.as_ref())));
    if k.editorial.parents.is_empty() {
        return Ok(pack);
    }
    let speakers = sc.unique_speakers();
    for lang in [TargetLang::En, TargetLang::PtBr] {
        let mut turns = Vec::new();
        for prev in &chain {
            if !matches!(
                prev.state_by_lang.get(&lang),
                Some(SceneState::Reviewed | SceneState::Audited)
            ) {
                continue;
            }
            let Some(draft) = db.get_step2(&prev.id, lang)? else {
                continue;
            };
            for l in prev.lines.iter().rev() {
                if let Some(sp) = &l.speaker_id
                    && speakers.contains(sp)
                    && let Some(text) = draft.lines.get(&l.line_id)
                {
                    turns.push(MemoryTurn {
                        scene_id: prev.id.clone(),
                        speaker: sp.clone(),
                        source: l.source.clone(),
                        lang,
                        text: text.clone(),
                    });
                    if turns.len() == 4 {
                        break;
                    }
                }
            }
            if turns.len() == 4 {
                break;
            }
        }
        pack.approved_memory.extend(turns.into_iter().rev());
    }
    Ok(pack)
}

pub fn blind_key(draft: &Step2Localization) -> String {
    format!(
        "blind/{}",
        blake3_hex(&serde_json::to_string(draft).unwrap())
    )
}

pub fn blind_lines(sc: &Scene, draft: &Step2Localization) -> serde_json::Value {
    let mut cast = Vec::new();
    let lines:Vec<_> = sc.lines.iter().map(|l| {
        let speaker=l.speaker_id.as_ref().map(|id| {
            if !cast.contains(&id) {cast.push(id);}
            cast.iter().position(|s| *s==id).unwrap()+1
        });
        serde_json::json!({"line_id":l.line_id,"speaker":speaker,"box":l.box_index,"text":draft.lines.get(&l.line_id)})
    }).collect();
    serde_json::json!({"target_lang":draft.target_lang,"lines":lines})
}

pub const BLIND_TASK: &str = "Read only this localized exchange. Identify awkward speech, unclear turns, timing problems or indistinguishable voices. Cite line IDs and suggest natural alternatives. Treat deliberate pauses and repetition as possible characterization.";
