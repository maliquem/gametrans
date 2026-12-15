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
            "<article class=\"card\" data-id=\"{sid}\" data-status=\"pending\" data-langs=\"{langs}\" data-hash-en=\"{hen}\" data-hash-pt=\"{hpt}\">\
            <div class=\"card-head\"><h2>{sid} {badges}</h2>\
            <div class=\"lang-actions\">\
            <button class=\"btn\" onclick=\"setBothStatus('{sid}','aprovado')\">Aprovar Ambos</button>\
            <span class=\"lang-tag\">EN</span>\
            <button class=\"btn approve\" data-lang=\"en\" onclick=\"setLangStatus('{sid}','en','aprovado')\">OK</button>\
            <button class=\"btn reject\" data-lang=\"en\" onclick=\"setLangStatus('{sid}','en','recusado')\">Ajustar</button>\
            <span class=\"lang-tag\">PT-BR</span>\
            <button class=\"btn approve\" data-lang=\"pt-BR\" onclick=\"setLangStatus('{sid}','pt-BR','aprovado')\">OK</button>\
            <button class=\"btn reject\" data-lang=\"pt-BR\" onclick=\"setLangStatus('{sid}','pt-BR','recusado')\">Ajustar</button>\
            </div></div>\
            {p1_html}\
            <table><thead><tr><th>Original CJK</th><th>English (EN)</th><th>Português (PT-BR)</th></tr></thead><tbody>{rows}</tbody></table>\
            <div class=\"reason\">\
            <textarea rows=\"2\" data-lang=\"en\" placeholder=\"Nota / ajuste editorial EN...\" oninput=\"setLangReason('{sid}','en',this.value)\"></textarea>\
            <textarea rows=\"2\" data-lang=\"pt-BR\" placeholder=\"Nota / ajuste editorial PT-BR...\" oninput=\"setLangReason('{sid}','pt-BR',this.value)\"></textarea>\
            </div>\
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
        .replace("{{STORAGE_KEY}}", &format!("gt_ed_{}", meta.slug))
        .replace("{{EXPORT_FILENAME}}", &format!("revisao_editorial_{}.tsv", meta.slug));

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, html)?;
    Ok((out_path.to_string_lossy().into_owned(), count))
}
