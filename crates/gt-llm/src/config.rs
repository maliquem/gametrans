use anyhow::{Context, Result};
use gt_core::{ModelPrice, PricingTable, RoleExecutionMode};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiProvider {
    Gemini,
    Anthropic,
    OpenAi,
    OpenAiCompat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CliTool {
    Claude,
    Codex,
    Gemini,
    Agy,
    Custom,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RoleTarget {
    Api {
        provider: ApiProvider,
        model: String,
        api_key_env: String,
        #[serde(default)]
        base_url: Option<String>,
        #[serde(default)]
        use_batch: bool,
        #[serde(default = "default_true")]
        use_context_cache: bool,
        #[serde(default)]
        temperature: Option<f32>,
        #[serde(default)]
        is_local: bool,
    },
    Cli {
        tool: CliTool,
        #[serde(default)]
        model: Option<String>,
        #[serde(default)]
        command: Option<String>,
        #[serde(default)]
        extra_args: Vec<String>,
        #[serde(default = "default_timeout")]
        timeout_secs: u64,
    },
}

fn default_true() -> bool {
    true
}

fn default_timeout() -> u64 {
    240
}

impl RoleTarget {
    pub fn display_model(&self) -> String {
        match self {
            Self::Api { model, .. } => model.clone(),
            Self::Cli { tool, model, .. } => match model {
                Some(m) => format!("cli:{tool:?}({m})"),
                None => format!("cli:{tool:?}"),
            },
        }
    }

    pub fn execution_mode(&self) -> RoleExecutionMode {
        match self {
            Self::Api { is_local: true, .. } => RoleExecutionMode::LocalFree,
            Self::Api { is_local: false, .. } => RoleExecutionMode::ApiCredit,
            Self::Cli { .. } => RoleExecutionMode::CliSubscription,
        }
    }
}

/// Multi-provider configuration (`gametrans.toml`) mapping logical roles to APIs or CLIs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProvidersConfig {
    /// Mechanical / high-volume / Step 3 Auditor / global checks (default: gemini-4-hydrogen).
    pub fast: RoleTarget,
    /// Step 1 Fidelity CJK + Step 2 General Literary + cross-scene voices (default: gemini-4-neon).
    pub writer: RoleTarget,
    /// Bible/Glossary + Step 2 Key Scenes + Step 4 master vote (default: gemini-4-carbon).
    pub master: RoleTarget,
    /// Stage 2 difficult OCR (default: Qwen VL local or Gemini Vision).
    pub vision_ocr: RoleTarget,
    /// Artistic texture recreation (default: Gemini / AI Studio Nano Banana API).
    pub image_edit: RoleTarget,
    #[serde(default = "default_usd_brl")]
    pub usd_to_brl: f64,
    #[serde(default = "default_concurrency")]
    pub max_concurrency: usize,
}

fn default_usd_brl() -> f64 {
    5.50
}

fn default_concurrency() -> usize {
    4
}

impl Default for ProvidersConfig {
    fn default() -> Self {
        Self {
            fast: RoleTarget::Api {
                provider: ApiProvider::Gemini,
                model: "gemini-4-hydrogen".into(),
                api_key_env: "GEMINI_API_KEY".into(),
                base_url: None,
                use_batch: true,
                use_context_cache: true,
                temperature: Some(0.1),
                is_local: false,
            },
            writer: RoleTarget::Api {
                provider: ApiProvider::Gemini,
                model: "gemini-4-neon".into(),
                api_key_env: "GEMINI_API_KEY".into(),
                base_url: None,
                use_batch: true,
                use_context_cache: true,
                temperature: Some(0.65),
                is_local: false,
            },
            master: RoleTarget::Api {
                provider: ApiProvider::Gemini,
                model: "gemini-4-carbon".into(),
                api_key_env: "GEMINI_API_KEY".into(),
                base_url: None,
                use_batch: false,
                use_context_cache: true,
                temperature: Some(0.75),
                is_local: false,
            },
            vision_ocr: RoleTarget::Api {
                provider: ApiProvider::OpenAiCompat,
                model: "qwen2.5-vl:7b".into(),
                api_key_env: "QWEN_VL_API_KEY".into(),
                base_url: Some("http://127.0.0.1:11434/v1".into()),
                use_batch: false,
                use_context_cache: false,
                temperature: Some(0.0),
                is_local: true,
            },
            image_edit: RoleTarget::Api {
                provider: ApiProvider::Gemini,
                model: "gemini-2.5-flash-image-preview".into(),
                api_key_env: "GEMINI_API_KEY".into(),
                base_url: None,
                use_batch: false,
                use_context_cache: false,
                temperature: None,
                is_local: false,
            },
            usd_to_brl: 5.50,
            max_concurrency: 4,
        }
    }
}

impl ProvidersConfig {
    pub fn load_or_default(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading providers config {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("parsing TOML {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let raw = toml::to_string_pretty(self)?;
        fs::write(path, raw)?;
        Ok(())
    }

    pub fn to_pricing_table(&self) -> PricingTable {
        let mut p = PricingTable::default();
        p.usd_to_brl = self.usd_to_brl;
        p.fast = price_for_target(&self.fast, p.fast);
        p.writer = price_for_target(&self.writer, p.writer);
        p.master = price_for_target(&self.master, p.master);
        p
    }
}

fn price_for_target(target: &RoleTarget, mut base: ModelPrice) -> ModelPrice {
    base.model_name = target.display_model();
    base.mode = target.execution_mode();
    if let RoleTarget::Api {
        provider, model, ..
    } = target
    {
        let low = model.to_ascii_lowercase();
        match provider {
            ApiProvider::Anthropic => {
                if low.contains("opus") {
                    base.input_per_1m_usd = 15.0;
                    base.output_per_1m_usd = 75.0;
                } else if low.contains("haiku") {
                    base.input_per_1m_usd = 0.80;
                    base.output_per_1m_usd = 4.0;
                } else {
                    base.input_per_1m_usd = 3.0;
                    base.output_per_1m_usd = 15.0;
                }
                base.cache_multiplier = 0.10;
            }
            ApiProvider::OpenAi => {
                if low.contains("mini") || low.contains("nano") {
                    base.input_per_1m_usd = 0.25;
                    base.output_per_1m_usd = 2.0;
                } else {
                    base.input_per_1m_usd = 2.50;
                    base.output_per_1m_usd = 10.0;
                }
                base.cache_multiplier = 0.50;
            }
            _ => {}
        }
    }
    base
}
