use anyhow::Result;
use gt_core::{
    BibleData, GlossaryEntry, GraphicAsset, KnowledgeScope, ProjectDb, Scene, SceneState,
    SeriesDb, TargetLang, VoiceProfile,
};
use std::fs;
use std::path::Path;

/// Sync human-readable Markdown mirrors (`inventario.md`, `biblia.md`, `glossario.md`) from `redb`.
pub fn sync_project_markdown(db: &ProjectDb, docs_dir: &Path) -> Result<Vec<String>> {
    fs::create_dir_all(docs_dir)?;
    let meta = db.get_meta()?;
    let scenes = db.list_scenes()?;
    let graphics = db.list_graphic_assets()?;
    let merged = db.merged_knowledge()?;
    let mut written = Vec::new();

    // 1. inventario.md
    let inv_path = docs_dir.join("inventario.md");
    fs::write(
        &inv_path,
        render_inventory_md(&meta.name, &scenes, &graphics, &meta.target_langs),
    )?;
    written.push(inv_path.to_string_lossy().into_owned());

    // 2. biblia.md
    let bib_path = docs_dir.join("biblia.md");
    let voices: Vec<VoiceProfile> = merged.voices.values().cloned().collect();
    fs::write(
        &bib_path,
        render_bible_md(&meta.name, merged.series_name.as_deref(), &merged.bible, &voices),
    )?;
    written.push(bib_path.to_string_lossy().into_owned());

    // 3. glossario.md
    let glo_path = docs_dir.join("glossario.md");
    fs::write(&glo_path, render_glossary_md(&meta.name, &merged.glossary))?;
    written.push(glo_path.to_string_lossy().into_owned());

    Ok(written)
}

/// Lightweight sync updating ONLY `inventario.md` (avoids rewriting Bible & Glossary on every step submission).
pub fn sync_inventory_markdown_only(db: &ProjectDb, docs_dir: &Path) -> Result<String> {
    fs::create_dir_all(docs_dir)?;
    let meta = db.get_meta()?;
    let scenes = db.list_scenes()?;
    let graphics = db.list_graphic_assets()?;
    let inv_path = docs_dir.join("inventario.md");
    fs::write(
        &inv_path,
        render_inventory_md(&meta.name, &scenes, &graphics, &meta.target_langs),
    )?;
    Ok(inv_path.to_string_lossy().into_owned())
}

/// Sync shared series Markdown mirrors (`biblia_serie.md`, `glossario_serie.md`).
pub fn sync_series_markdown(sdb: &SeriesDb, docs_dir: &Path) -> Result<Vec<String>> {
    fs::create_dir_all(docs_dir)?;
    let name = sdb
        .get_meta()?
        .map(|m| m.name)
        .unwrap_or_else(|| "Series".into());
    let bible = sdb.get_bible()?;
    let voices = sdb.list_voices()?;
    let glossary = sdb.list_glossary()?;
    let mut written = Vec::new();

    let bib_path = docs_dir.join("biblia_serie.md");
    fs::write(&bib_path, render_bible_md(&name, Some(&name), &bible, &voices))?;
    written.push(bib_path.to_string_lossy().into_owned());

    let glo_path = docs_dir.join("glossario_serie.md");
    fs::write(&glo_path, render_glossary_md(&name, &glossary))?;
    written.push(glo_path.to_string_lossy().into_owned());

    Ok(written)
}

fn render_inventory_md(
    name: &str,
    scenes: &[Scene],
    graphics: &[GraphicAsset],
    langs: &[TargetLang],
) -> String {
    let mut out = format!("# Inventário de Cobertura — {name}\n\n");
    let lang_cols: String = langs
        .iter()
        .map(|l| format!(" {} |", l.as_str()))
        .collect();
    let sep_cols: String = langs.iter().map(|_| " :--- |").collect();

    out.push_str(&format!(
        "| Cena | Arquivo | Categoria | Chave | Linhas | Chars |{lang_cols}\n"
    ));
    out.push_str(&format!(
        "| :--- | :--- | :--- | :---: | ---: | ---: |{sep_cols}\n"
    ));

    for sc in scenes {
        let mut st_str = String::new();
        for l in langs {
            let st = sc
                .state_by_lang
                .get(l)
                .copied()
                .unwrap_or(SceneState::Pending);
            st_str.push_str(&format!(" {} |", st.as_str()));
        }
        out.push_str(&format!(
            "| `{}` | `{}` | {} | {} | {} | {} |{st_str}\n",
            sc.id,
            sc.file_path,
            sc.category.as_str(),
            if sc.is_key_scene { "sim" } else { "-" },
            sc.lines.len(),
            sc.char_count()
        ));
    }

    if !graphics.is_empty() {
        out.push_str(&format!(
            "\n## Texturas / Assets Gráficos ({} arquivos)\n\n",
            graphics.len()
        ));
        out.push_str("| Arquivo | Formato | Bytes | Texto (OCR) | Status |\n| :--- | :--- | ---: | :---: | :--- |\n");
        for g in graphics {
            let has_txt = match g.has_text {
                Some(true) => "sim",
                Some(false) => "não",
                None => "pendente",
            };
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} |\n",
                g.path, g.format, g.size_bytes, has_txt, g.status
            ));
        }
    }
    out
}

fn render_bible_md(
    title: &str,
    series: Option<&str>,
    b: &BibleData,
    voices: &[VoiceProfile],
) -> String {
    let mut out = format!("# Bíblia de Localização — {title}\n\n");
    if let Some(s) = series {
        out.push_str(&format!("- **Série/Universo:** {s}\n"));
    }
    out.push_str(&format!("- **Tom geral:** {}\n", b.tone_overview));
    out.push_str(&format!("- **Época/Ambientação:** {}\n", b.era_setting));
    out.push_str(&format!("- **Temas centrais:** {}\n", b.core_themes.join(", ")));
    out.push_str(&format!("- **Âncoras estilísticas:** {}\n", b.style_anchors.join("; ")));
    out.push_str(&format!("- **Leitmotifs:** {}\n", b.leitmotifs.join("; ")));
    out.push_str(&format!("- **Contrações (EN):** {}\n", b.en_contractions_policy));
    if !b.pt_register_policy.is_empty() {
        out.push_str(&format!("- **Registro / Tratamento (PT-BR):** {}\n", b.pt_register_policy));
    }
    out.push_str(&format!("- **Honoríficos CJK:** {}\n", b.cjk_honorifics_policy));
    out.push_str(&format!("\n## Guia de Prosa\n\n{}\n", b.prose_guidelines));
    out.push_str(&format!("\n## Regras Técnicas\n\n{}\n", b.technical_rules));

    if !b.arc_tones.is_empty() {
        out.push_str("\n## Variações de Tom por Arco\n\n");
        for (arc, tone) in &b.arc_tones {
            out.push_str(&format!("- `{arc}`: {tone}\n"));
        }
    }
    if !voices.is_empty() {
        out.push_str("\n## Perfis de Voz por Personagem\n\n");
        out.push_str("| Speaker ID | EN | PT-BR | Gênero | Escopo | Formalidade | Pronomes CJK | Vocabulário & Cadência |\n");
        out.push_str("| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |\n");
        for v in voices {
            let scope = if v.scope == KnowledgeScope::Series {
                "série"
            } else {
                "jogo"
            };
            let gender = v.grammatical_gender.as_deref().unwrap_or("-");
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} | {} | {} / {} |\n",
                v.speaker_id,
                v.display_name_en,
                v.display_name_pt,
                gender,
                scope,
                v.formality,
                v.pronouns_cjk,
                v.vocabulary,
                v.cadence
            ));
        }
    }
    out
}

fn render_glossary_md(title: &str, entries: &[GlossaryEntry]) -> String {
    let mut out = format!("# Glossário Multi-Idioma — {title}\n\n");
    out.push_str("| Original | EN | PT-BR | Categoria | Escopo | Travado | Notas |\n");
    out.push_str("| :--- | :--- | :--- | :--- | :---: | :---: | :--- |\n");
    for g in entries {
        let scope = if g.scope == KnowledgeScope::Series {
            "série"
        } else {
            "jogo"
        };
        let lock = if g.locked_by_user { "sim" } else { "-" };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            escape_md(&g.source),
            escape_md(&g.en),
            escape_md(&g.pt_br),
            escape_md(&g.category),
            scope,
            lock,
            escape_md(&g.notes),
        ));
    }
    out
}

fn escape_md(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

/// Import glossary rows from a Markdown table (`| Original | EN | PT-BR | ... |`).
pub fn parse_glossary_md(md: &str, default_scope: KnowledgeScope) -> Vec<GlossaryEntry> {
    let mut out = Vec::new();
    for line in md.lines() {
        let t = line.trim();
        if !t.starts_with('|') || t.contains(":---") {
            continue;
        }
        let cols: Vec<String> = t
            .trim_matches('|')
            .split('|')
            .map(|c| c.trim().replace("\\|", "|"))
            .collect();
        if cols.len() < 3 || cols[0].eq_ignore_ascii_case("Original") || cols[0].is_empty() {
            continue;
        }
        let category = cols.get(3).cloned().unwrap_or_default();
        let scope = cols
            .get(4)
            .map(|s| {
                if s.eq_ignore_ascii_case("série") || s.eq_ignore_ascii_case("series") {
                    KnowledgeScope::Series
                } else {
                    default_scope
                }
            })
            .unwrap_or(default_scope);
        let locked = cols
            .get(5)
            .map(|s| s.eq_ignore_ascii_case("sim") || s.eq_ignore_ascii_case("yes") || s == "true")
            .unwrap_or(false);
        let notes = cols.get(6).cloned().unwrap_or_default();
        out.push(GlossaryEntry {
            source: cols[0].clone(),
            aliases: vec![],
            en: cols[1].clone(),
            pt_br: cols[2].clone(),
            category,
            notes,
            locked_by_user: locked,
            scope,
        });
    }
    out
}
