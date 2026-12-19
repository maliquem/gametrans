use crate::types::{Scene, SceneState, SourceLang, TargetLang};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoleExecutionMode {
    ApiCredit,
    CliSubscription,
    LocalFree,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelPrice {
    pub model_name: String,
    pub mode: RoleExecutionMode,
    /// USD per 1M input tokens (standard mode).
    pub input_per_1m_usd: f64,
    /// USD per 1M output tokens (standard mode).
    pub output_per_1m_usd: f64,
    /// Batch / Flex discount multiplier (e.g. 0.50 = 50% cheaper).
    pub batch_multiplier: f64,
    /// Context cache discount multiplier on cached prefix (e.g. 0.25 = 75% cheaper).
    pub cache_multiplier: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PricingTable {
    pub usd_to_brl: f64,
    pub fast: ModelPrice,
    pub writer: ModelPrice,
    #[serde(default = "default_key_writer_price")]
    pub key_writer: ModelPrice,
    pub master: ModelPrice,
    /// Estimated fraction of Step 3 scenes that trigger Step 4 blind conflict tie-break (default 3%).
    pub conflict_rate: f64,
    /// Estimated surgical context overhead tokens per scene (compact vs. full Bible).
    pub surgical_context_tokens: u64,
    /// Cached Bible core tokens per call (eligible for context caching).
    pub cached_core_tokens: u64,
}

fn default_key_writer_price() -> ModelPrice {
    ModelPrice {
        model_name: "gemini-4-neon-high".into(),
        mode: RoleExecutionMode::ApiCredit,
        input_per_1m_usd: 3.00,
        output_per_1m_usd: 15.00,
        batch_multiplier: 0.50,
        cache_multiplier: 0.10,
    }
}

impl Default for PricingTable {
    fn default() -> Self {
        Self {
            usd_to_brl: 5.50,
            fast: ModelPrice {
                model_name: "gemini-helium-medium".into(),
                mode: RoleExecutionMode::ApiCredit,
                input_per_1m_usd: 1.50,
                output_per_1m_usd: 7.50,
                batch_multiplier: 0.50,
                cache_multiplier: 0.10,
            },
            writer: ModelPrice {
                model_name: "gemini-helium-high".into(),
                mode: RoleExecutionMode::ApiCredit,
                input_per_1m_usd: 1.50,
                output_per_1m_usd: 7.50,
                batch_multiplier: 0.50,
                cache_multiplier: 0.10,
            },
            key_writer: default_key_writer_price(),
            master: ModelPrice {
                model_name: "gemini-4-carbon-high".into(),
                mode: RoleExecutionMode::ApiCredit,
                input_per_1m_usd: 4.00,
                output_per_1m_usd: 20.00,
                batch_multiplier: 0.50,
                cache_multiplier: 0.10,
            },
            conflict_rate: 0.03,
            surgical_context_tokens: 450,
            cached_core_tokens: 900,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StageCostLine {
    pub stage: String,
    pub role: String,
    pub model: String,
    pub mode: RoleExecutionMode,
    pub calls: usize,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub standard_usd: f64,
    pub batch_usd: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CostEstimateReport {
    pub source_lang: SourceLang,
    pub target_langs: Vec<TargetLang>,
    pub pending_scenes: usize,
    pub key_scenes: usize,
    pub pending_source_chars: usize,
    pub usd_to_brl: f64,
    pub stages: Vec<StageCostLine>,
    pub total_standard_usd: f64,
    pub total_standard_brl: f64,
    pub total_batch_usd: f64,
    pub total_batch_brl: f64,
    pub cli_or_local_calls: usize,
    pub note: String,
}

/// Estimate CJK source tokens from character count (empirical JA/ZH/KO tokenizer averages).
pub fn estimate_source_tokens(chars: usize, lang: SourceLang) -> u64 {
    let factor = match lang {
        SourceLang::Ja => 0.75,
        SourceLang::Zh => 0.85,
        SourceLang::Ko => 0.80,
    };
    ((chars as f64) * factor).ceil() as u64
}

fn calc_cost(price: &ModelPrice, input: u64, cached: u64, output: u64) -> (f64, f64) {
    if price.mode != RoleExecutionMode::ApiCredit {
        return (0.0, 0.0);
    }
    let in_cost = (input as f64 / 1_000_000.0) * price.input_per_1m_usd;
    let cache_cost =
        (cached as f64 / 1_000_000.0) * price.input_per_1m_usd * price.cache_multiplier;
    let out_cost = (output as f64 / 1_000_000.0) * price.output_per_1m_usd;
    let standard = in_cost + cache_cost + out_cost;
    let batch = standard * price.batch_multiplier;
    (standard, batch)
}

/// Estimate remaining pipeline cost across all non-audited scenes.
pub fn estimate_project_cost(
    scenes: &[Scene],
    source_lang: SourceLang,
    target_langs: &[TargetLang],
    pricing: &PricingTable,
) -> CostEstimateReport {
    let num_langs = target_langs.len().max(1) as u64;
    let mut pending_scenes = 0usize;
    let mut key_scenes = 0usize;
    let mut pending_chars = 0usize;
    let mut key_chars = 0usize;
    let mut general_chars = 0usize;

    for sc in scenes {
        let needs_work = target_langs.iter().any(|l| {
            let st = sc.state_by_lang.get(l).copied().unwrap_or(SceneState::Pending);
            st != SceneState::Reviewed && st != SceneState::Audited
        });
        if !needs_work {
            continue;
        }
        let ch = sc.char_count();
        pending_scenes += 1;
        pending_chars += ch;
        if sc.is_key_scene {
            key_scenes += 1;
            key_chars += ch;
        } else {
            general_chars += ch;
        }
    }

    let general_scenes = pending_scenes.saturating_sub(key_scenes);
    let total_src_tok = estimate_source_tokens(pending_chars, source_lang);
    let key_src_tok = estimate_source_tokens(key_chars, source_lang);
    let gen_src_tok = estimate_source_tokens(general_chars, source_lang);

    let mut stages = Vec::new();

    // Step 1 — Fidelity & CJK Analysis (runs ONCE per scene, shared across EN + PT-BR)
    let s1_calls = pending_scenes;
    let s1_in = total_src_tok + (s1_calls as u64) * pricing.surgical_context_tokens;
    let s1_cached = (s1_calls as u64) * pricing.cached_core_tokens;
    let s1_out = (total_src_tok as f64 * 1.15).ceil() as u64;
    let (s1_std, s1_batch) = calc_cost(&pricing.writer, s1_in, s1_cached, s1_out);
    stages.push(StageCostLine {
        stage: "Passo 1 — Fidelidade & Análise CJK (compartilhado entre idiomas)".into(),
        role: "writer".into(),
        model: pricing.writer.model_name.clone(),
        mode: pricing.writer.mode,
        calls: s1_calls,
        input_tokens: s1_in,
        cached_tokens: s1_cached,
        output_tokens: s1_out,
        standard_usd: s1_std,
        batch_usd: s1_batch,
    });

    // Step 2a — General scenes (writer) per target language
    let s2g_calls = general_scenes * (num_langs as usize);
    let s2g_in = (gen_src_tok * 2) * num_langs + (s2g_calls as u64) * pricing.surgical_context_tokens;
    let s2g_cached = (s2g_calls as u64) * pricing.cached_core_tokens;
    let s2g_out = ((gen_src_tok as f64 * 1.35) * num_langs as f64).ceil() as u64;
    let (s2g_std, s2g_batch) = calc_cost(&pricing.writer, s2g_in, s2g_cached, s2g_out);
    stages.push(StageCostLine {
        stage: "Passo 2 — Localizador Literário (cenas gerais)".into(),
        role: "writer".into(),
        model: pricing.writer.model_name.clone(),
        mode: pricing.writer.mode,
        calls: s2g_calls,
        input_tokens: s2g_in,
        cached_tokens: s2g_cached,
        output_tokens: s2g_out,
        standard_usd: s2g_std,
        batch_usd: s2g_batch,
    });

    // Step 2b — Key scenes, poetry & wordplay (key_writer) per target language
    let s2k_calls = key_scenes * (num_langs as usize);
    let s2k_in = (key_src_tok * 2) * num_langs + (s2k_calls as u64) * pricing.surgical_context_tokens;
    let s2k_cached = (s2k_calls as u64) * pricing.cached_core_tokens;
    let s2k_out = ((key_src_tok as f64 * 1.45) * num_langs as f64).ceil() as u64;
    let (s2k_std, s2k_batch) = calc_cost(&pricing.key_writer, s2k_in, s2k_cached, s2k_out);
    stages.push(StageCostLine {
        stage: "Passo 2 — Localizador Literário (cenas-chave, poemas e trocadilhos)".into(),
        role: "key_writer".into(),
        model: pricing.key_writer.model_name.clone(),
        mode: pricing.key_writer.mode,
        calls: s2k_calls,
        input_tokens: s2k_in,
        cached_tokens: s2k_cached,
        output_tokens: s2k_out,
        standard_usd: s2k_std,
        batch_usd: s2k_batch,
    });

    // Step 3 — Technical & Fidelity Auditor per target language (after 0-token Rust lint)
    // General scenes use `fast`; key scenes escalate to `key_writer` for EN/PT-BR parity auditing.
    let s3_calls = pending_scenes * (num_langs as usize);
    let s3g_calls = general_scenes * (num_langs as usize);
    let s3g_in = (gen_src_tok * 3) * num_langs + (s3g_calls as u64) * 300;
    let s3g_cached = (s3g_calls as u64) * 400;
    let s3g_out = (s3g_calls as u64) * 220;
    let (s3g_std, s3g_batch) = calc_cost(&pricing.fast, s3g_in, s3g_cached, s3g_out);
    stages.push(StageCostLine {
        stage: "Passo 3 — Auditor Técnico & Fidelidade (cenas gerais, pós-Lint Rust 0-token)".into(),
        role: "fast".into(),
        model: pricing.fast.model_name.clone(),
        mode: pricing.fast.mode,
        calls: s3g_calls,
        input_tokens: s3g_in,
        cached_tokens: s3g_cached,
        output_tokens: s3g_out,
        standard_usd: s3g_std,
        batch_usd: s3g_batch,
    });
    if key_scenes > 0 {
        let s3k_calls = key_scenes * (num_langs as usize);
        let s3k_in = (key_src_tok * 3) * num_langs + (s3k_calls as u64) * 300;
        let s3k_cached = (s3k_calls as u64) * 400;
        let s3k_out = (s3k_calls as u64) * 220;
        let (s3k_std, s3k_batch) = calc_cost(&pricing.key_writer, s3k_in, s3k_cached, s3k_out);
        stages.push(StageCostLine {
            stage: "Passo 3 — Auditor Técnico & Fidelidade (cenas-chave, paridade EN/PT-BR)".into(),
            role: "key_writer".into(),
            model: pricing.key_writer.model_name.clone(),
            mode: pricing.key_writer.mode,
            calls: s3k_calls,
            input_tokens: s3k_in,
            cached_tokens: s3k_cached,
            output_tokens: s3k_out,
            standard_usd: s3k_std,
            batch_usd: s3k_batch,
        });
    }

    // Step 4 — Blind 3-vote tie-breaker (on demand, ~conflict_rate of scenes)
    let conflict_scenes = ((s3_calls as f64) * pricing.conflict_rate).ceil() as usize;
    let s4_w_calls = conflict_scenes * 2;
    let s4_m_calls = conflict_scenes;
    let avg_scene_tok = if pending_scenes > 0 {
        total_src_tok / pending_scenes as u64
    } else {
        0
    };
    let s4_w_in = (s4_w_calls as u64) * (avg_scene_tok * 3 + 350);
    let s4_w_out = (s4_w_calls as u64) * (avg_scene_tok + 200);
    let (s4w_std, s4w_batch) = calc_cost(&pricing.key_writer, s4_w_in, 0, s4_w_out);
    stages.push(StageCostLine {
        stage: "Passo 4 — Desempate Cego (2x key_writer, estimado sob conflito)".into(),
        role: "key_writer".into(),
        model: pricing.key_writer.model_name.clone(),
        mode: pricing.key_writer.mode,
        calls: s4_w_calls,
        input_tokens: s4_w_in,
        cached_tokens: 0,
        output_tokens: s4_w_out,
        standard_usd: s4w_std,
        batch_usd: s4w_batch,
    });
    let s4_m_in = (s4_m_calls as u64) * (avg_scene_tok * 3 + 350);
    let s4_m_out = (s4_m_calls as u64) * (avg_scene_tok + 200);
    let (s4m_std, s4m_batch) = calc_cost(&pricing.master, s4_m_in, 0, s4_m_out);
    stages.push(StageCostLine {
        stage: "Passo 4 — Desempate Cego (1x master, estimado sob conflito)".into(),
        role: "master".into(),
        model: pricing.master.model_name.clone(),
        mode: pricing.master.mode,
        calls: s4_m_calls,
        input_tokens: s4_m_in,
        cached_tokens: 0,
        output_tokens: s4_m_out,
        standard_usd: s4m_std,
        batch_usd: s4m_batch,
    });

    // Global cross-scene voice & leitmotif coherence pass (condensed by Rust -> ~15% of total volume)
    let g_calls = (num_langs as usize) * 2;
    let g_in = ((total_src_tok as f64) * 0.18 * num_langs as f64).ceil() as u64;
    let g_out = (g_calls as u64) * 1200;
    let (g_std, g_batch) = calc_cost(&pricing.key_writer, g_in, 0, g_out);
    stages.push(StageCostLine {
        stage: "Passada Global — Coerência Cross-Scene & Vozes (amostra condensada)".into(),
        role: "key_writer".into(),
        model: pricing.key_writer.model_name.clone(),
        mode: pricing.key_writer.mode,
        calls: g_calls,
        input_tokens: g_in,
        cached_tokens: 0,
        output_tokens: g_out,
        standard_usd: g_std,
        batch_usd: g_batch,
    });

    let total_standard_usd: f64 = stages.iter().map(|s| s.standard_usd).sum();
    let total_batch_usd: f64 = stages.iter().map(|s| s.batch_usd).sum();
    let cli_or_local_calls: usize = stages
        .iter()
        .filter(|s| s.mode != RoleExecutionMode::ApiCredit)
        .map(|s| s.calls)
        .sum();

    CostEstimateReport {
        source_lang,
        target_langs: target_langs.to_vec(),
        pending_scenes,
        key_scenes,
        pending_source_chars: pending_chars,
        usd_to_brl: pricing.usd_to_brl,
        stages,
        total_standard_usd,
        total_standard_brl: total_standard_usd * pricing.usd_to_brl,
        total_batch_usd,
        total_batch_brl: total_batch_usd * pricing.usd_to_brl,
        cli_or_local_calls,
        note: "Papéis em CLI/Local aparecem com US$ 0,00 de crédito extra de API. Confirme aprovação antes de disparar o lote.".into(),
    }
}
