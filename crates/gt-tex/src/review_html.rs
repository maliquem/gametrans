use anyhow::{Context, Result};
use gt_core::{LayoutReviewStatus, TargetLang, TextureLayout};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

const TEMPLATE_CONFERENCIA: &str = include_str!("../../../templates/conferencia.html");

/// Generate the standalone dark-theme side-by-side texture conference HTML following `/ocr` skill rules:
/// - Per-language isolation (`en` vs `pt-BR` never overwrite each other)
/// - Always displays assembled full-screen images for tiled screens (never loose tiles)
/// - Checkerboard frames exposing RGBA transparency + `abrir 1:1` links
/// - Round 2+ shows `Pedido anterior: <justificativa>`
/// - Exports TSV with columns `id\tlayout\tarquivo_rep\tvariantes\tstatus\tjustificativa\timagem`,
///   where `imagem` identifies the exact image that was judged
pub fn generate_texture_conference_html(
    game_name: &str,
    game_slug: &str,
    target_lang: TargetLang,
    round: u32,
    layouts: &[TextureLayout],
    only_pending_or_rejected: bool,
    out_path: &Path,
) -> Result<(String, usize)> {
    let lang_label = target_lang.as_str();
    let mut selected: Vec<&TextureLayout> = layouts
        .iter()
        .filter(|l| {
            if only_pending_or_rejected {
                l.review_status_for(target_lang) != LayoutReviewStatus::Approved
            } else {
                true
            }
        })
        .collect();
    selected.sort_by_key(|l| l.id);

    let total_textures: usize = selected.iter().map(|l| l.variantes.len().max(1)).sum();
    let mut fonts: Vec<String> = Vec::new();
    for l in &selected {
        if !l.font_used.is_empty() && !fonts.contains(&l.font_used) {
            fonts.push(l.font_used.clone());
        }
    }
    let fonts_label = if fonts.is_empty() {
        "Tipografia Nativa".into()
    } else {
        fonts.join(", ")
    };

    let mut cards = String::new();
    for l in &selected {
        // Mandatory rule from `/ocr`: for tiled screens, always display assembled original vs. assembled translated.
        let orig_path = l
            .tile_assembly
            .as_ref()
            .map(|t| t.assembled_orig_path.as_str())
            .unwrap_or(l.arquivo_rep.as_str());
        let trans_path = shown_image_path(l, target_lang);

        let orig_uri = to_file_uri(orig_path);
        let trans_uri = to_file_uri(trans_path);
        let var_count = l.variantes.len().max(1);
        let alpha_badge = if l.has_alpha {
            if l.ps2_alpha {
                "RGBA Transparente (PS2 0..128)"
            } else {
                "RGBA Transparente"
            }
        } else {
            "RGBA Opaco"
        };
        let tile_badge = if let Some(ref ts) = l.tile_assembly {
            format!(
                r#"<span class="badge">Montada ({} peças)</span>"#,
                ts.slices.len()
            )
        } else {
            String::new()
        };
        let type_badge = format!(
            r#"<span class="badge type">{}</span>"#,
            esc_html(l.texture_type.as_code())
        );

        let series_badge = if let Some(ref sid) = l.series_id {
            format!(r#"<span class="badge series">Série: {}</span>"#, esc_html(sid))
        } else {
            String::new()
        };

        let qa_badge = if let Some(qa) = l.uv_qa_for(target_lang) {
            let cls = match qa.status.as_str() {
                "ok" => "qa-ok",
                "inspect" => "qa-inspect",
                _ => "qa-alert",
            };
            let mut parts = Vec::new();
            if let Some(mad) = qa.center_mad_169 {
                parts.push(format!("16:9 Centro MAD {:.1}", mad));
            } else {
                parts.push(format!("UV IoU {:.2} · shift {:.1}%", qa.uv_iou, qa.bbox_shift_pct));
            }
            if let Some(de) = qa.color_delta_e {
                parts.push(format!("ΔE {:.1}", de));
            }
            if let Some(lb) = qa.luma_bias
                && lb.abs() >= 2.0
            {
                parts.push(format!("ΔL {:+.1}", lb));
            }
            if let Some(sj) = qa.seam_jump
                && sj >= 1.8
            {
                parts.push(format!("seam {:.2}", sj));
            }
            if qa.mask_residue_px > 0 {
                parts.push(format!("mask {}px!", qa.mask_residue_px));
            }
            if qa.atst_noise_pixels > 0 {
                parts.push(format!("ATST {}px!", qa.atst_noise_pixels));
            }
            if qa.aligned_dx != 0 || qa.aligned_dy != 0 {
                parts.push(format!("align ({:+},{:+})", qa.aligned_dx, qa.aligned_dy));
            }
            format!(r#"<span class="badge {cls}">{}</span>"#, parts.join(" · "))
        } else {
            String::new()
        };

        let mut extra_figures = String::new();
        if let Some(qa) = l.uv_qa_for(target_lang)
            && let Some(ref diff_p) = qa.uv_diff_path
            && Path::new(diff_p).exists()
        {
            let diff_uri = to_file_uri(diff_p);
            extra_figures.push_str(&format!(
                r#"<figure>
      <figcaption><span>Mapa UV Diff (Branco=OK · Vermelho=Vazou · Ciano=Faltou)</span><a href="{du}" target="_blank">abrir 1:1</a></figcaption>
      <div class="frame" onclick="openZoom('{du_js}','Mapa UV Diff',false)"><img src="{du}" alt="UV Diff" loading="lazy"></div>
    </figure>"#,
                du = esc_attr(&diff_uri),
                du_js = esc_js_attr(&diff_uri)
            ));
        }
        let prop_list = l
            .propagated_variants_by_lang
            .get(&target_lang)
            .unwrap_or(&l.propagated_variants);
        for (p_idx, p_path) in prop_list.iter().take(2).enumerate() {
            if Path::new(p_path).exists() {
                let p_uri = to_file_uri(p_path);
                extra_figures.push_str(&format!(
                    r#"<figure>
      <figcaption><span>Variante CLUT propagada #{idx}</span><a href="{pu}" target="_blank">abrir 1:1</a></figcaption>
      <div class="frame" onclick="openZoom('{pu_js}','Variante CLUT #{idx}',false)"><img src="{pu}" alt="Variante CLUT #{idx}" loading="lazy"></div>
    </figure>"#,
                    idx = p_idx + 1,
                    pu = esc_attr(&p_uri),
                    pu_js = esc_js_attr(&p_uri)
                ));
            }
        }
        let extra_details = if extra_figures.is_empty() {
            String::new()
        } else {
            format!(
                r#"  <details class="extra-details">
    <summary>Inspeção técnica extra (Mapa UV Diff / Variantes CLUT propagadas)</summary>
    <div class="extra-grid">{extra_figures}</div>
  </details>"#
            )
        };

        let prev_note = if round >= 2
            && let Some(fb) = l.previous_feedback_for(target_lang)
            && !fb.trim().is_empty()
        {
            format!(" · <strong>Pedido anterior:</strong> {}", esc_html(fb))
        } else {
            String::new()
        };

        let rep_name = Path::new(orig_path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| l.key.clone());

        let out_dims_note = if let Ok((tw, th)) = image::image_dimensions(trans_path) {
            if tw != l.width || th != l.height {
                format!(" → {tw}×{th}px")
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        cards.push_str(&format!(
            r#"<article class="card" data-id="{id}" data-key="{key}" data-rep="{rep}" data-count="{cnt}" data-img="{img}" data-status="pending">
  <div class="card-head">
    <div>
      <h2>#{id:03} {rep}
        {type_badge}
        {series_badge}
        <span class="badge">{cnt} variantes de cor</span>
        <span class="badge font">{font}</span>
        <span class="badge alpha">{alpha}</span>
        {qa_badge}
        {tile_badge}
      </h2>
      <p class="sub">{desc} · {w}×{h}px{out_dims}{prev}</p>
    </div>
    <div class="actions">
      <button type="button" class="btn blink-btn" onclick="toggleBlink('{id}')">Blink Orig (B)</button>
      <button type="button" class="btn approve" onclick="setStatus('{id}', 'aprovado')">✓ Aprovar</button>
      <button type="button" class="btn reject" onclick="setStatus('{id}', 'recusado')">✕ Recusar</button>
    </div>
  </div>
  <div class="pair">
    <figure>
      <figcaption><span>Original 1×</span><a href="{orig_uri}" target="_blank">abrir 1:1</a></figcaption>
      <div class="frame" onclick="openZoom('{orig_js}','Original 1× — {rep_js}',true)"><img class="pixelated" src="{orig_uri}" alt="Original {rep}" loading="lazy"></div>
    </figure>
    <figure>
      <figcaption><span class="hd-cap" data-base="Melhorada / Traduzida ({lang})">Melhorada / Traduzida ({lang})</span><a href="{trans_uri}" target="_blank">abrir 1:1</a></figcaption>
      <div class="frame" onclick="openZoom('{trans_js}','Melhorada ({lang}) — {rep_js}',false)"><img class="hd-img" data-orig="{orig_uri}" data-trans="{trans_uri}" src="{trans_uri}" alt="Traduzida {rep}" loading="lazy"></div>
    </figure>
  </div>
{extra_details}
  <div class="reason-wrap">
    <label for="reason-{id}">Justificativa / ajuste desejado (obrigatório ao recusar)</label>
    <textarea id="reason-{id}" rows="2" placeholder="Ex.: aumentar fonte, centralizar melhor, preservar transparência..." oninput="saveReason('{id}', this.value)"></textarea>
  </div>
</article>
"#,
            id = l.id,
            img = shown_image_hash(l, target_lang).unwrap_or_default(),
            key = esc_attr(&l.key),
            rep = esc_html(&rep_name),
            rep_js = esc_js_attr(&rep_name),
            orig_js = esc_js_attr(&orig_uri),
            trans_js = esc_js_attr(&trans_uri),
            cnt = var_count,
            type_badge = type_badge,
            series_badge = series_badge,
            font = esc_html(&l.font_used),
            alpha = alpha_badge,
            qa_badge = qa_badge,
            tile_badge = tile_badge,
            desc = esc_html(&l.description),
            w = l.width,
            h = l.height,
            out_dims = out_dims_note,
            prev = prev_note,
            orig_uri = esc_attr(&orig_uri),
            trans_uri = esc_attr(&trans_uri),
            lang = esc_html(lang_label),
            extra_details = extra_details,
        ));
    }

    let title = format!(
        "Conferência Rodada {round} — {game_name} {lang_label} ({} layouts · {total_textures} texturas · {fonts_label} + RGBA)",
        selected.len()
    );
    let storage_key = format!("gt_conf_{game_slug}_{lang_label}_r{round}");
    let export_filename = format!("conferencia_traducao_{game_slug}_rodada{round}.tsv");

    let html = TEMPLATE_CONFERENCIA
        .replace("{{TITULO_PAGINA}}", &esc_html(&title))
        .replace("{{TITULO_CABECALHO}}", &esc_html(&title))
        .replace("{{TOTAL_LAYOUTS}}", &selected.len().to_string())
        .replace("{{CARDS_HTML}}", &cards)
        .replace("{{STORAGE_KEY}}", &esc_attr(&storage_key))
        .replace("{{EXPORT_FILENAME}}", &esc_attr(&export_filename));

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, html).with_context(|| format!("writing {}", out_path.display()))?;
    Ok((out_path.to_string_lossy().into_owned(), selected.len()))
}

/// The image the conference page shows as "translated": assembled screens first, the original when
/// nothing was translated yet.
fn shown_image_path(l: &TextureLayout, lang: TargetLang) -> &str {
    l.translated_path_for(lang)
        .or_else(|| l.tile_assembly.as_ref().and_then(|t| t.assembled_trans_path.as_deref()))
        .or_else(|| l.tile_assembly.as_ref().map(|t| t.assembled_orig_path.as_str()))
        .unwrap_or(l.arquivo_rep.as_str())
}

/// Identifies the exact image under review. `None` when the file cannot be read.
pub fn shown_image_hash(l: &TextureLayout, lang: TargetLang) -> Option<String> {
    let bytes = fs::read(shown_image_path(l, lang)).ok()?;
    Some(blake3::hash(&bytes).to_hex()[..16].to_string())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TsvImportSummary {
    pub total_rows: usize,
    pub approved_count: usize,
    pub rejected_count: usize,
    pub pending_count: usize,
    pub next_round: u32,
    pub rejected_keys: Vec<(String, String)>,
    /// Rows that changed nothing, with the reason.
    pub ignored_rows: Vec<String>,
}

/// Import user-exported TSV (`id\tlayout\tarquivo_rep\tvariantes\tstatus\tjustificativa\timagem`) for `target_lang`:
/// freezes `aprovado` layouts and re-queues ONLY `recusado` layouts with `previous_feedback = justificativa`.
/// A row only counts when `imagem` is the image the project has now for that layout and language.
pub fn import_review_tsv(
    tsv_path: &Path,
    target_lang: TargetLang,
    layouts: &mut [TextureLayout],
) -> Result<TsvImportSummary> {
    let raw = fs::read_to_string(tsv_path)
        .with_context(|| format!("reading TSV {}", tsv_path.display()))?;

    let by_key: BTreeMap<String, usize> =
        layouts.iter().enumerate().map(|(idx, l)| (l.key.clone(), idx)).collect();

    let mut total_rows = 0usize;
    let mut approved = 0usize;
    let mut rejected = 0usize;
    let mut pending = 0usize;
    let mut max_round = 1u32;
    let mut rejected_keys = Vec::new();
    let mut ignored_rows = Vec::new();

    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if line_idx == 0 && trimmed.to_ascii_lowercase().starts_with("id\t") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 5 {
            continue;
        }
        total_rows += 1;
        let layout_key = cols[1].trim();
        let status = LayoutReviewStatus::parse_tsv(cols[4]);
        let justificativa = cols.get(5).map(|s| s.trim()).unwrap_or("").to_string();

        let reviewed_image = cols.get(6).map_or("", |s| s.trim());
        let problem = match by_key.get(layout_key) {
            None => Some("this layout is not in the project"),
            Some(_) if reviewed_image.is_empty() => {
                Some("the row does not say which image was reviewed; generate the page again and review there")
            }
            Some(&idx) if shown_image_hash(&layouts[idx], target_lang).as_deref() != Some(reviewed_image) => {
                Some("the image changed after it was reviewed, or the file is for another language")
            }
            Some(_) => None,
        };
        if let Some(reason) = problem {
            ignored_rows.push(format!("{layout_key}: {reason}"));
        } else {
            let lyt = &mut layouts[by_key[layout_key]];
            lyt.review_status = status;
            lyt.review_status_by_lang.insert(target_lang, status);
            match status {
                LayoutReviewStatus::Approved => {
                    approved += 1;
                    lyt.latest_feedback = None;
                }
                LayoutReviewStatus::Rejected => {
                    rejected += 1;
                    let next_r = lyt.round_for(target_lang) + 1;
                    lyt.round = next_r;
                    lyt.round_by_lang.insert(target_lang, next_r);
                    max_round = max_round.max(next_r);
                    lyt.previous_feedback = Some(justificativa.clone());
                    lyt.previous_feedback_by_lang
                        .insert(target_lang, justificativa.clone());
                    lyt.latest_feedback = Some(justificativa.clone());
                    rejected_keys.push((lyt.key.clone(), justificativa));
                }
                LayoutReviewStatus::Pending => {
                    pending += 1;
                }
            }
        }
    }

    Ok(TsvImportSummary {
        total_rows,
        approved_count: approved,
        rejected_count: rejected,
        pending_count: pending,
        next_round: max_round,
        rejected_keys,
        ignored_rows,
    })
}

fn to_file_uri(path: &str) -> String {
    let abs = fs::canonicalize(path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| path.to_string());
    let clean = abs.strip_prefix(r"\\?\").unwrap_or(&abs).replace('\\', "/");
    if clean.starts_with('/') {
        format!("file://{clean}")
    } else {
        format!("file:///{clean}")
    }
}

fn esc_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn esc_attr(s: &str) -> String {
    esc_html(s).replace('\'', "&#39;")
}

/// Escape a string placed inside a single-quoted JS literal within a double-quoted HTML attribute.
fn esc_js_attr(s: &str) -> String {
    let js = s
        .replace('\\', "\\\\")
        .replace('\'', "\\'")
        .replace('\r', "")
        .replace('\n', "\\n");
    esc_html(&js)
}
