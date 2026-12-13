mod editorial_html;
mod mcp;
mod ops;

use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};
use gt_core::{BackupKind, SourceLang, TargetLang};
use serde_json::json;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "gametrans",
    version,
    about = "Lightweight pure-Rust game localization companion (MCP + CLI, CJK->EN/PT-BR, Prisma Drive backup)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start MCP stdio JSON-RPC 2.0 server (for Antigravity, Claude Code, Codex, Gemini CLI).
    Mcp,
    /// Print ready-to-paste MCP server configuration for supported AI agents.
    SetupMcp {
        #[arg(long, default_value = "all")]
        target: String,
    },
    /// Initialize a shared Series/Universe database (for trilogies/sequels).
    SeriesInit {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        slug: String,
        #[arg(long)]
        name: String,
        #[arg(long, default_value = "ja")]
        source_lang: String,
        #[arg(long, default_value = "")]
        description: String,
    },
    /// Initialize a game translation project.
    Init {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        slug: String,
        #[arg(long)]
        name: String,
        #[arg(long, default_value = "ja")]
        source_lang: String,
        #[arg(long)]
        source_dir: PathBuf,
        #[arg(long)]
        series_db: Option<PathBuf>,
        #[arg(long)]
        backup_dir: Option<PathBuf>,
    },
    /// Exhaustive parallel scan of game text scripts and graphic assets.
    Scan {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        source_dir: Option<PathBuf>,
    },
    /// Extract compact (<3K token) editorial sample pack for franchise lookup & creative alignment.
    Sample {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value_t = 5)]
        max_excerpts: usize,
    },
    /// Show compact project progress summary.
    Status {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
    },
    /// Compute Standard vs. Batch US$/R$ cost estimate (API vs. CLI/Local).
    Estimate {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
    },
    /// Compile surgical context pack for one scene and print token savings.
    Context {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        scene_id: String,
    },
    /// Run 0-token deterministic Rust lint (tags, VWF px, CJK leak, glossary, AI slop, crutches).
    Lint {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        scene_id: Option<String>,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long)]
        strict_slop: bool,
    },
    /// Generate 0-token global anti-monotony & vitality report + Blinded Voice Test.
    Vitality {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "en")]
        lang: String,
    },
    /// Run locked pipeline via configured APIs or CLIs, or export 50%-off Batch JSONL.
    Batch {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "run")]
        mode: String,
        #[arg(long)]
        stage: Option<String>,
        #[arg(long, default_value_t = 5)]
        limit_scenes: usize,
    },
    /// Generate standalone dark-theme editorial review HTML (CJK | Step 1 | EN | PT-BR).
    ReviewHtml {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        only_key_or_conflicts: bool,
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Export finalized EN + PT-BR translation packs and trigger automatic Prisma Drive backup.
    Export {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, default_value_t = true)]
        auto_backup: bool,
    },
    /// Manually trigger deduplicated BLAKE3 backup pack to Prisma -> Google Drive.
    Backup {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "translation")]
        kind: String,
        #[arg(long)]
        dest_dir: Option<PathBuf>,
        #[arg(long)]
        force: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let out = match cli.cmd {
        Cmd::Mcp => {
            mcp::serve_stdio().await?;
            return Ok(());
        }
        Cmd::SetupMcp { target } => {
            let exe = std::env::current_exe()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "gametrans.exe".into());
            let entry = json!({
                "command": exe,
                "args": ["mcp"]
            });
            json!({
                "target": target,
                "mcpServers": { "gametrans": entry },
                "claude_cli_cmd": format!("claude mcp add gametrans -- \"{exe}\" mcp"),
                "codex_toml_hint": format!("[mcp_servers.gametrans]\ncommand = \"{}\"\nargs = [\"mcp\"]", exe.replace('\\', "\\\\"))
            })
        }
        Cmd::SeriesInit {
            dir,
            slug,
            name,
            source_lang,
            description,
        } => {
            let src = SourceLang::parse(&source_lang)
                .ok_or_else(|| anyhow!("invalid source_lang (use ja|zh|ko)"))?;
            ops::op_series_init(
                &dir,
                &slug,
                &name,
                src,
                vec![TargetLang::En, TargetLang::PtBr],
                &description,
            )?
        }
        Cmd::Init {
            project_dir,
            slug,
            name,
            source_lang,
            source_dir,
            series_db,
            backup_dir,
        } => {
            let src = SourceLang::parse(&source_lang)
                .ok_or_else(|| anyhow!("invalid source_lang (use ja|zh|ko)"))?;
            ops::op_project_init(
                &project_dir,
                &slug,
                &name,
                src,
                vec![TargetLang::En, TargetLang::PtBr],
                &source_dir,
                series_db.as_deref(),
                backup_dir.as_deref(),
            )?
        }
        Cmd::Scan {
            project_dir,
            source_dir,
        } => ops::op_project_scan(&project_dir, source_dir.as_deref())?,
        Cmd::Sample {
            project_dir,
            max_excerpts,
        } => serde_json::to_value(ops::op_project_sample(&project_dir, max_excerpts)?)?,
        Cmd::Status { project_dir } => ops::op_project_status(&project_dir)?,
        Cmd::Estimate { project_dir } => ops::op_cost_estimate(&project_dir)?,
        Cmd::Context {
            project_dir,
            scene_id,
        } => ops::op_scene_context(&project_dir, &scene_id)?,
        Cmd::Lint {
            project_dir,
            scene_id,
            lang,
            strict_slop,
        } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid target lang (use en|pt-BR)"))?;
            ops::op_text_lint(&project_dir, scene_id.as_deref(), tl, strict_slop)?
        }
        Cmd::Vitality { project_dir, lang } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid target lang (use en|pt-BR)"))?;
            ops::op_vitality_report(&project_dir, tl)?
        }
        Cmd::Batch {
            project_dir,
            mode,
            stage,
            limit_scenes,
        } => ops::op_batch_run(&project_dir, &mode, stage.as_deref(), limit_scenes).await?,
        Cmd::ReviewHtml {
            project_dir,
            only_key_or_conflicts,
            limit,
        } => ops::op_review_editorial_html(&project_dir, only_key_or_conflicts, limit)?,
        Cmd::Export {
            project_dir,
            out_dir,
            auto_backup,
        } => ops::op_export_translation_pack(&project_dir, out_dir.as_deref(), auto_backup)?,
        Cmd::Backup {
            project_dir,
            kind,
            dest_dir,
            force,
        } => {
            let k = match kind.as_str() {
                "textures" => BackupKind::Textures,
                "series" => BackupKind::Series,
                "full" => BackupKind::Full,
                _ => BackupKind::Translation,
            };
            ops::op_backup_sync(&project_dir, k, &[], dest_dir.as_deref(), force)?
        }
    };

    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
