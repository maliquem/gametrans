use anyhow::Result;
use gt_core::{ProjectDb, SceneState, Step2Localization, TargetLang, blake3_hex};
use std::fs;
use std::path::Path;

const TEMPLATE: &str = include_str!("../../../templates/revisao_editorial.html");

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn esc_js_str(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\'', "\\'")
        .replace('<', "\\u003c")
        .replace('\r', "")
        .replace('\n', "\\n")
}

/// Deterministic BLAKE3 digest of a Step 2 line map used to guard TSV imports against stale reviews.
pub fn draft_lines_hash(s2: &Step2Localization) -> String {
    serde_json::to_string(&s2.lines)
        .map(|s| blake3_hex(&s))
        .unwrap_or_default()
}

/// Generate standalone dark-theme literary review HTML (CJK | Step 1 | EN | PT-BR) with per-lang controls & hashes.
pub fn generate_editorial_html(
    db: &ProjectDb,
    out_path: &Path,
    only_key_or_conflicts: bool,
    limit: usize,
) -> Result<(String, usize)> {
    let meta = db.get_meta()?;
    let scenes = db.list_scenes()?;
    let has_en = meta.target_langs.contains(&TargetLang::En);
    let has_pt = meta.target_langs.contains(&TargetLang::PtBr);
    let multi_lang = meta.target_langs.len() > 1;
    let langs_csv = meta
        .target_langs
        .iter()
        .map(|l| l.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let mut cards = String::new();
    let mut count = 0usize;

    for sc in scenes {
        if count >= limit {
            break;
        }
        let has_conflict = sc
            .state_by_lang
            .values()
            .any(|s| *s == SceneState::Step4Conflict);
        if only_key_or_conflicts && !sc.is_key_scene && !has_conflict {
            continue;
        }

        let s1 = db.get_step1(&sc.id)?;
        let s2_en = db.get_step2(&sc.id, TargetLang::En)?;
        let s2_pt = db.get_step2(&sc.id, TargetLang::PtBr)?;
        let hash_en = s2_en.as_ref().map(draft_lines_hash).unwrap_or_default();
        let hash_pt = s2_pt.as_ref().map(draft_lines_hash).unwrap_or_default();

        let mut badges = format!("<span class=\"badge\">{}</span>", esc(sc.category.as_str()));
        if sc.is_key_scene {
            badges.push_str("<span class=\"badge key\">Cena-Chave</span>");
        }
        if let Some(ref f1) = s1 {
            badges.push_str(&format!(
                "<span class=\"badge tone\">{}</span>",
                esc(&f1.tone_profile)
            ));
        }
        for &lang in &meta.target_langs {
            if let Some(st) = sc.state_by_lang.get(&lang) {
                badges.push_str(&format!(
                    "<span class=\"badge\">{}: {}</span>",
                    esc(lang.as_str()),
                    esc(st.as_str())
                ));
            }
        }

        let p1_html = if let Some(ref f1) = s1 {
            format!(
                "<div class=\"p1-box\"><strong>Passo 1 (Fidelidade):</strong> {}<br><strong>Invariantes:</strong> {}</div>",
                esc(&f1.summary),
                esc(&f1.invariants.join(" · "))
            )
        } else {
            "<div class=\"p1-box\">Passo 1 ainda pendente.</div>".into()
        };

        let mut rows = String::new();
        for l in &sc.lines {
            let sp = l.speaker_id.as_deref().unwrap_or("—");
            rows.push_str(&format!(
                "<tr><td><span class=\"sp\">{} · {}</span><span class=\"cjk\">{}</span></td>",
                esc(&l.line_id),
                esc(sp),
                esc(&l.source),
            ));
            if has_en {
                let en_txt = s2_en
                    .as_ref()
                    .and_then(|x| x.lines.get(&l.line_id))
                    .map(|s| s.as_str())
                    .unwrap_or("—");
                rows.push_str(&format!("<td>{}</td>", esc(en_txt)));
            }
            if has_pt {
                let pt_txt = s2_pt
                    .as_ref()
                    .and_then(|x| x.lines.get(&l.line_id))
                    .map(|s| s.as_str())
                    .unwrap_or("—");
                rows.push_str(&format!("<td>{}</td>", esc(pt_txt)));
            }
            rows.push_str("</tr>");
        }

        let mut ths = String::from("<th>Original CJK</th>");
        if has_en {
            ths.push_str("<th>English (EN)</th>");
        }
        if has_pt {
            ths.push_str("<th>Português (PT-BR)</th>");
        }

        let mut action_btns = String::new();
        if multi_lang {
            action_btns.push_str("<button class=\"btn\" onclick=\"setBothStatusFromEl(this,'aprovado')\">Aprovar Ambos</button>");
        }
        let mut textareas = String::new();
        for &lang in &meta.target_langs {
            let code = lang.as_str();
            let label = match lang {
                TargetLang::En => "EN",
                TargetLang::PtBr => "PT-BR",
            };
            action_btns.push_str(&format!(
                "<span class=\"lang-tag\">{label}</span>\
                <button class=\"btn approve\" data-lang=\"{code}\" onclick=\"setLangStatusFromEl(this,'{code}','aprovado')\">OK</button>\
                <button class=\"btn reject\" data-lang=\"{code}\" onclick=\"setLangStatusFromEl(this,'{code}','recusado')\">Ajustar</button>"
            ));
            textareas.push_str(&format!(
                "<textarea rows=\"2\" data-lang=\"{code}\" placeholder=\"Nota / ajuste editorial {label}...\" oninput=\"setLangReasonFromEl(this,'{code}',this.value)\"></textarea>"
            ));
        }

        let sid = esc(&sc.id);
        cards.push_str(&format!(
            "<article class=\"card\" data-id=\"{sid}\" data-status=\"pending\" data-langs=\"{langs}\" data-hash-en=\"{hen}\" data-hash-pt=\"{hpt}\">\
            <div class=\"card-head\"><h2>{sid} {badges}</h2>\
            <div class=\"lang-actions\">{action_btns}</div></div>\
            {p1_html}\
            <table><thead><tr>{ths}</tr></thead><tbody>{rows}</tbody></table>\
            <div class=\"reason\">{textareas}</div>\
            </article>\n",
            langs = esc(&langs_csv),
            hen = esc(&hash_en),
            hpt = esc(&hash_pt),
        ));
        count += 1;
    }

    let title = format!("Revisão Editorial — {} ({} cenas)", meta.name, count);
    let html = TEMPLATE
        .replace("{{TITULO_PAGINA}}", &esc(&title))
        .replace("{{TITULO_CABECALHO}}", &esc(&title))
        .replace("{{TOTAL_CENAS}}", &count.to_string())
        .replace("{{CARDS_HTML}}", &cards)
        .replace("{{STORAGE_KEY}}", &esc_js_str(&format!("gt_ed_{}", meta.slug)))
        .replace(
            "{{EXPORT_FILENAME}}",
            &esc_js_str(&format!("revisao_editorial_{}.tsv", meta.slug)),
        );

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, html)?;
    Ok((out_path.to_string_lossy().into_owned(), count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use gt_core::{ProjectMeta, Scene, SceneCategory, SceneLine, SourceLang, blake3_hex};
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    #[test]
    fn editorial_html_handles_single_lang_and_escapes_apostrophes() {
        let dir = tempdir().unwrap();
        let db = ProjectDb::open(dir.path().join("project.redb")).unwrap();
        db.save_meta(&ProjectMeta {
            slug: "s'lug\"x".into(),
            name: "Game's <Title>".into(),
            series_slug: None,
            series_db_path: None,
            source_lang: SourceLang::Ja,
            target_langs: vec![TargetLang::PtBr],
            source_dir: "src".into(),
            docs_dir: "docs".into(),
            backup_dir: None,
            creative_direction_approved: true,
            cost_approved: true,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .unwrap();
        db.upsert_scenes(&[Scene {
            id: "o'malley_01".into(),
            file_path: "a.json".into(),
            order_index: 0,
            arc_id: None,
            category: SceneCategory::Dialogue,
            is_key_scene: false,
            lines: vec![SceneLine {
                line_id: "L1".into(),
                speaker_id: None,
                source: "待て。".into(),
                box_index: 0,
                max_px: None,
                max_lines: None,
                tags: vec![],
                notes: None,
                locked_by_user: false,
            }],
            source_blake3: blake3_hex("1"),
            state_by_lang: BTreeMap::new(),
        }])
        .unwrap();
        let out = dir.path().join("review.html");
        let (_, count) = generate_editorial_html(&db, &out, false, 10).unwrap();
        assert_eq!(count, 1);
        let body = fs::read_to_string(out).unwrap();
        assert!(!body.contains("Aprovar Ambos"));
        assert!(!body.contains("data-lang=\"en\""));
        assert!(body.contains("data-lang=\"pt-BR\""));
        assert!(body.contains("data-id=\"o&#39;malley_01\""));
        assert!(body.contains("gt_ed_s\\'lug\\\"x"));
    }
}
