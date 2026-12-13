use anyhow::Result;
use gt_core::{ProjectDb, SceneState, TargetLang};
use std::fs;
use std::path::Path;

const TEMPLATE: &str = include_str!("../../../templates/revisao_editorial.html");

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Generate standalone dark-theme literary review HTML (CJK | Step 1 | EN | PT-BR).
pub fn generate_editorial_html(
    db: &ProjectDb,
    out_path: &Path,
    only_key_or_conflicts: bool,
    limit: usize,
) -> Result<(String, usize)> {
    let meta = db.get_meta()?;
    let scenes = db.list_scenes()?;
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
            let en_txt = s2_en
                .as_ref()
                .and_then(|x| x.lines.get(&l.line_id))
                .map(|s| s.as_str())
                .unwrap_or("—");
            let pt_txt = s2_pt
                .as_ref()
                .and_then(|x| x.lines.get(&l.line_id))
                .map(|s| s.as_str())
                .unwrap_or("—");
            rows.push_str(&format!(
                "<tr><td><span class=\"sp\">{} · {}</span><span class=\"cjk\">{}</span></td><td>{}</td><td>{}</td></tr>",
                esc(&l.line_id),
                esc(sp),
                esc(&l.source),
                esc(en_txt),
                esc(pt_txt)
            ));
        }

        let sid = esc(&sc.id);
        cards.push_str(&format!(
            "<article class=\"card\" data-id=\"{sid}\" data-status=\"pending\">\
            <div class=\"card-head\"><h2>{sid} {badges}</h2>\
            <div><button class=\"btn approve\" onclick=\"setStatus('{sid}','aprovado')\">Aprovar</button> \
            <button class=\"btn reject\" onclick=\"setStatus('{sid}','recusado')\">Ajustar</button></div></div>\
            {p1_html}\
            <table><thead><tr><th>Original CJK</th><th>English (EN)</th><th>Português (PT-BR)</th></tr></thead><tbody>{rows}</tbody></table>\
            <div class=\"reason\"><textarea rows=\"2\" placeholder=\"Ajuste editorial, voz ou termo desejado...\" oninput=\"setReason('{sid}',this.value)\"></textarea></div>\
            </article>\n"
        ));
        count += 1;
    }

    let title = format!("Revisão Editorial — {} ({} cenas)", meta.name, count);
    let html = TEMPLATE
        .replace("{{TITULO_PAGINA}}", &esc(&title))
        .replace("{{TITULO_CABECALHO}}", &esc(&title))
        .replace("{{TOTAL_CENAS}}", &count.to_string())
        .replace("{{CARDS_HTML}}", &cards)
        .replace("{{STORAGE_KEY}}", &format!("gt_ed_{}", meta.slug))
        .replace("{{EXPORT_FILENAME}}", &format!("revisao_editorial_{}.tsv", meta.slug));

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, html)?;
    Ok((out_path.to_string_lossy().into_owned(), count))
}
