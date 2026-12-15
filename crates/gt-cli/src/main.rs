#![recursion_limit = "256"]

mod editorial_html;
mod fmv_ops;
mod mcp;
mod ops;
mod tex_ops;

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
    /// Native pure-Rust texture extraction (ISO, BIN+CUE, TIM, TM2, DDS, carver, CLUT dedup, tiles).
    TexExtract {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        source: Option<PathBuf>,
        #[arg(long, default_value_t = true)]
        carve: bool,
        #[arg(long)]
        container_profile: Option<PathBuf>,
        #[arg(long)]
        tiles_config: Option<PathBuf>,
        #[arg(long)]
        legacy_ete_manifest: Option<PathBuf>,
    },
    /// Run 2-stage CJK OCR (0-token pre-filter -> PaddleOCR -> Qwen VL / Gemini Vision crops) and ingest to redb.
    TexOcr {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value_t = true)]
        stage2_vision: bool,
        #[arg(long, default_value_t = 0.82)]
        min_confidence: f32,
        #[arg(long, default_value_t = 200)]
        max_stage2: usize,
        #[arg(long, default_value_t = true)]
        ingest_scenes: bool,
    },
    /// Recreate texture layouts via 3-tier hybrid engine (tier1_rust | tier2_aistudio | tier3_next_job | tier3_submit).
    TexRecreate {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "tier1_rust")]
        mode: String,
        #[arg(long)]
        layout_key: Option<String>,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        style_hint: Option<String>,
        #[arg(long)]
        submitted_png: Option<PathBuf>,
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        font_presets_path: Option<PathBuf>,
        #[arg(long)]
        series_id: Option<String>,
        #[arg(long, default_value_t = 0)]
        scale: u32,
        #[arg(long)]
        charset: Option<String>,
        #[arg(long, default_value_t = 0)]
        grid_cols: u32,
        #[arg(long, default_value_t = 0)]
        grid_rows: u32,
        #[arg(long, default_value_t = 0)]
        cell_w: u32,
        #[arg(long, default_value_t = 0)]
        cell_h: u32,
        #[arg(long)]
        out_png: Option<PathBuf>,
    },
    /// Generate standalone dark-theme texture conference HTML (/ocr checkerboard, assembled tiles, TSV export).
    TexReviewHtml {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long, default_value_t = 1)]
        round: u32,
        #[arg(long)]
        only_pending_or_rejected: bool,
    },
    /// Import conference TSV: freeze approved layouts, re-queue only rejected ones with feedback.
    TexImportTsv {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long)]
        tsv: PathBuf,
    },
    /// Export lightweight Colab upload zip OR run 0-token post-Colab HD/16:9 audit.
    TexColab {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "export_upload")]
        action: String,
        #[arg(long)]
        hd_path: Option<PathBuf>,
    },
    /// Export Dual-Track (/inserir-iso Trilha A 1x native TIM/TM2 + Trilha B 4x HD) and auto-backup via Prisma!
    TexExport {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        lang: Option<String>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, default_value_t = true)]
        require_approved: bool,
        #[arg(long, default_value_t = true)]
        auto_backup: bool,
        #[arg(long, default_value = "emulator")]
        target_runtime: String,
        #[arg(long, default_value_t = 0)]
        scale: u32,
        #[arg(long, default_value = "warn_first")]
        reuse_policy: String,
        #[arg(long)]
        preserve_tree: bool,
    },
    /// Assemble fragmented scenario tiles (`config` | `probe_grid` | `vram_auto`) with grid previews.
    TexAssemble {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "config")]
        mode: String,
        #[arg(long)]
        tiles_config: Option<PathBuf>,
        #[arg(long)]
        folder_prefix: Option<String>,
        #[arg(long)]
        group_id: Option<String>,
        #[arg(long)]
        cols: Option<u32>,
    },
    /// Disassemble one assembled layout back into individual tiles with roundtrip verification.
    TexDisassemble {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        layout_key: String,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long)]
        image_path: Option<PathBuf>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        scale: u32,
        #[arg(long, default_value = "warn_first")]
        reuse_policy: String,
        #[arg(long)]
        preserve_tree: bool,
    },
    /// /inserir-iso VWF overflow auto-shortening loop (rewrites ONLY overflowing lines via role.writer).
    VwfShorten {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long, default_value_t = 3)]
        max_rounds: u32,
    },
    /// Economical Nano Banana 3 upscale planner: T1..T8 dedup, 1024x1024 grid packing, BLAKE3 cache & wave scripts.
    TexUpscalePlan {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long, default_value_t = 4)]
        scale: u32,
        #[arg(long, default_value_t = 10)]
        wave_size: usize,
        #[arg(long, default_value_t = 10)]
        chunk_size: usize,
        #[arg(long)]
        pilot_only: bool,
        #[arg(long)]
        only_rejected: bool,
        #[arg(long)]
        include_3d: bool,
        #[arg(long)]
        include_sprites: bool,
        #[arg(long, default_value = "emulator")]
        target_runtime: String,
        #[arg(long, default_value = "auto")]
        color_lock: String,
        #[arg(long, default_value_t = 512)]
        max_single_shot_1x: u32,
        #[arg(long, default_value_t = 64)]
        macro_overlap_1x: u32,
    },
    /// Classify extracted/assembled textures into T1..T8, Sprite, Skip3D and separate into category folders.
    TexClassify {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
    },
    /// Execute a planned Nano Banana 3 wave (`antigravity_workflow` or `aistudio_api`).
    TexUpscaleRunWave {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value_t = 1)]
        wave_index: u32,
        #[arg(long, default_value = "antigravity_workflow")]
        provider: String,
        #[arg(long, default_value_t = true)]
        auto_ingest: bool,
        #[arg(long, default_value_t = 800)]
        delay_ms: u64,
    },
    /// Ingest raw NB3 atlas outputs: despill/ATST, grid unpacking, CLUT propagation, UV IoU & qa_report.json.
    TexUpscaleIngest {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        /// Repeatable `atlas_id=path/to/raw.png` pairs
        #[arg(long = "result")]
        results: Vec<String>,
        #[arg(long)]
        ingest_cached: bool,
        #[arg(long)]
        force_reingest: bool,
        #[arg(long)]
        color_lock: Option<String>,
        #[arg(long)]
        model_used: Option<String>,
    },
    /// Register an FMV/Undub manifest (.gametrans/fmv/manifest.json) and extract the alignment worker.
    FmvInit {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        /// Path to JSON file containing an array of FMV entries (or `{ "fmvs": [...] }`).
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "fmv_")]
        scene_prefix: String,
        #[arg(long, default_value = "ja")]
        source_lang: String,
    },
    /// Run Demucs + Whisper (fp16) + Silero VAD block-windowed forced alignment on registered FMVs.
    FmvAlign {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "all")]
        mode: String,
        #[arg(long, default_value = "large-v3")]
        model: String,
        #[arg(long)]
        slugs: Option<String>,
        #[arg(long)]
        blocks: Option<PathBuf>,
        #[arg(long)]
        python: Option<PathBuf>,
        #[arg(long)]
        no_demucs: bool,
        #[arg(long, default_value_t = 0.08)]
        pad_before: f64,
        #[arg(long, default_value_t = 0.18)]
        pad_after: f64,
        #[arg(long, default_value_t = 1)]
        min_gap_frames: u32,
        #[arg(long)]
        no_slice_suspects: bool,
        #[arg(long)]
        setup_venv: bool,
    },
    /// Generate standalone HTML audio+subtitle preview & micro-timing editor for FMV approval.
    FmvReviewHtml {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Apply timing/skip edits, validate frame-level non-overlap, and export scenes/index/SRT (gated on approve).
    FmvApplyEdits {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        edits: Option<PathBuf>,
        #[arg(long)]
        approve: bool,
        #[arg(long)]
        allow_unapproved: bool,
    },
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .name("gametrans-main".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_stack_size(8 * 1024 * 1024)
                .build()?
                .block_on(Box::pin(run_main()))
        })?
        .join()
        .map_err(|_| anyhow!("gametrans main thread panicked"))?
}

async fn run_main() -> Result<()> {
    let cli = Cli::parse();
    let out = match cli.cmd {
        Cmd::Mcp => {
            Box::pin(mcp::serve_stdio()).await?;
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
        Cmd::TexExtract {
            project_dir,
            source,
            carve,
            container_profile,
            tiles_config,
            legacy_ete_manifest,
        } => tex_ops::op_tex_extract(
            &project_dir,
            source.as_deref(),
            carve,
            container_profile.as_deref(),
            tiles_config.as_deref(),
            legacy_ete_manifest.as_deref(),
        )?,
        Cmd::TexOcr {
            project_dir,
            stage2_vision,
            min_confidence,
            max_stage2,
            ingest_scenes,
        } => {
            tex_ops::op_tex_ocr_run(
                &project_dir,
                stage2_vision,
                min_confidence,
                max_stage2,
                ingest_scenes,
            )
            .await?
        }
        Cmd::TexRecreate {
            project_dir,
            mode,
            layout_key,
            lang,
            text,
            style_hint,
            submitted_png,
            preset,
            font_presets_path,
            series_id,
            scale,
            charset,
            grid_cols,
            grid_rows,
            cell_w,
            cell_h,
            out_png,
        } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid target lang (use en|pt-BR)"))?;
            Box::pin(tex_ops::op_tex_recreate_ext(
                &project_dir,
                &mode,
                layout_key.as_deref(),
                tl,
                text.as_deref(),
                None,
                style_hint.as_deref(),
                submitted_png.as_deref(),
                tex_ops::RecreateExtraOpts {
                    preset: preset.as_deref(),
                    font_presets_path: font_presets_path.as_deref(),
                    series_id: series_id.as_deref(),
                    scale,
                    charset: charset.as_deref(),
                    grid_cols,
                    grid_rows,
                    cell_w,
                    cell_h,
                    out_png: out_png.as_deref(),
                },
            ))
            .await?
        }
        Cmd::TexReviewHtml {
            project_dir,
            lang,
            round,
            only_pending_or_rejected,
        } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid target lang (use en|pt-BR)"))?;
            tex_ops::op_tex_review_html(&project_dir, tl, round, only_pending_or_rejected)?
        }
        Cmd::TexImportTsv {
            project_dir,
            lang,
            tsv,
        } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid target lang (use en|pt-BR)"))?;
            tex_ops::op_tex_review_import_tsv(&project_dir, tl, &tsv)?
        }
        Cmd::TexColab {
            project_dir,
            action,
            hd_path,
        } => tex_ops::op_tex_colab_pack(&project_dir, &action, hd_path.as_deref())?,
        Cmd::TexExport {
            project_dir,
            lang,
            out_dir,
            require_approved,
            auto_backup,
            target_runtime,
            scale,
            reuse_policy,
            preserve_tree,
        } => {
            let tl = lang.as_deref().and_then(TargetLang::parse);
            let tr = gt_core::TargetRuntime::parse(&target_runtime)
                .ok_or_else(|| anyhow!("invalid target_runtime (use iso|emulator|recomp)"))?;
            let rp = gt_core::TileReusePolicy::parse(&reuse_policy)
                .ok_or_else(|| anyhow!("invalid reuse_policy (use warn_first|warn_last|average|error)"))?;
            tex_ops::op_tex_export_pack(
                &project_dir,
                tl,
                out_dir.as_deref(),
                require_approved,
                auto_backup,
                gt_tex::ExportOptions {
                    target_runtime: tr,
                    scale,
                    reuse_policy: rp,
                    preserve_tree,
                },
            )?
        }
        Cmd::TexAssemble {
            project_dir,
            mode,
            tiles_config,
            folder_prefix,
            group_id,
            cols,
        } => tex_ops::op_tex_assemble(
            &project_dir,
            &mode,
            tiles_config.as_deref(),
            folder_prefix.as_deref(),
            group_id.as_deref(),
            cols,
            true,
        )?,
        Cmd::TexDisassemble {
            project_dir,
            layout_key,
            lang,
            image_path,
            out_dir,
            scale,
            reuse_policy,
            preserve_tree,
        } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid target lang (use en|pt-BR)"))?;
            let rp = gt_core::TileReusePolicy::parse(&reuse_policy)
                .ok_or_else(|| anyhow!("invalid reuse_policy (use warn_first|warn_last|average|error)"))?;
            tex_ops::op_tex_disassemble(
                &project_dir,
                &layout_key,
                tl,
                image_path.as_deref(),
                out_dir.as_deref(),
                scale,
                rp,
                preserve_tree,
            )?
        }
        Cmd::VwfShorten {
            project_dir,
            lang,
            max_rounds,
        } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid target lang (use en|pt-BR)"))?;
            tex_ops::op_vwf_shorten(&project_dir, tl, max_rounds).await?
        }
        Cmd::TexUpscalePlan {
            project_dir,
            lang,
            scale,
            wave_size,
            chunk_size,
            pilot_only,
            only_rejected,
            include_3d,
            include_sprites,
            target_runtime,
            color_lock,
            max_single_shot_1x,
            macro_overlap_1x,
        } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid target lang (use en|pt-BR)"))?;
            let tr = gt_core::TargetRuntime::parse(&target_runtime)
                .ok_or_else(|| anyhow!("invalid target_runtime (use iso|emulator|recomp)"))?;
            let cl = gt_core::ColorLockMode::parse(&color_lock)
                .ok_or_else(|| anyhow!("invalid color_lock (use auto|off|global|wavelet|strict)"))?;
            tex_ops::op_tex_upscale_plan(
                &project_dir,
                gt_tex::UpscalePlanOptions {
                    target_lang: tl,
                    scale,
                    wave_size,
                    chunk_size,
                    pilot_only,
                    only_rejected,
                    include_3d,
                    include_sprites,
                    target_runtime: tr,
                    color_lock: cl,
                    max_single_shot_1x,
                    macro_overlap_1x,
                    ..Default::default()
                },
            )?
        }
        Cmd::TexClassify { project_dir } => tex_ops::op_tex_classify(
            &project_dir,
            std::collections::BTreeMap::new(),
            std::collections::BTreeMap::new(),
        )?,
        Cmd::TexUpscaleRunWave {
            project_dir,
            wave_index,
            provider,
            auto_ingest,
            delay_ms,
        } => {
            tex_ops::op_tex_upscale_run_wave(
                &project_dir,
                wave_index,
                &provider,
                auto_ingest,
                delay_ms,
            )
            .await?
        }
        Cmd::TexUpscaleIngest {
            project_dir,
            results,
            ingest_cached,
            force_reingest,
            color_lock,
            model_used,
        } => {
            let mut pairs = Vec::new();
            for item in results {
                if let Some((aid, path)) = item.split_once('=') {
                    pairs.push((aid.trim().to_string(), path.trim().to_string()));
                }
            }
            let cl = color_lock
                .as_deref()
                .map(|s| {
                    gt_core::ColorLockMode::parse(s)
                        .ok_or_else(|| anyhow!("invalid color_lock (use auto|off|global|wavelet|strict)"))
                })
                .transpose()?;
            tex_ops::op_tex_upscale_ingest(
                &project_dir,
                &pairs,
                ingest_cached,
                force_reingest,
                cl,
                model_used.as_deref(),
            )?
        }
        Cmd::FmvInit {
            project_dir,
            input,
            scene_prefix,
            source_lang,
        } => {
            let raw: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&input)?)?;
            let arr = raw.get("fmvs").unwrap_or(&raw).clone();
            let fmvs: Vec<fmv_ops::FmvEntry> = serde_json::from_value(arr)?;
            fmv_ops::op_fmv_init(&project_dir, fmvs, Some(&scene_prefix), Some(&source_lang))?
        }
        Cmd::FmvAlign {
            project_dir,
            mode,
            model,
            slugs,
            blocks,
            python,
            no_demucs,
            pad_before,
            pad_after,
            min_gap_frames,
            no_slice_suspects,
            setup_venv,
        } => fmv_ops::op_fmv_align(
            &project_dir,
            &fmv_ops::FmvAlignOptions {
                mode,
                model,
                slugs,
                blocks_path: blocks,
                python_bin: python,
                use_demucs: !no_demucs,
                pad_before,
                pad_after,
                min_gap_frames,
                slice_suspects: !no_slice_suspects,
                setup_venv,
            },
        )?,
        Cmd::FmvReviewHtml { project_dir, out } => {
            fmv_ops::op_fmv_review_html(&project_dir, out.as_deref())?
        }
        Cmd::FmvApplyEdits {
            project_dir,
            edits,
            approve,
            allow_unapproved,
        } => fmv_ops::op_fmv_apply_edits(
            &project_dir,
            std::collections::BTreeMap::new(),
            edits.as_deref(),
            if approve { Some(true) } else { None },
            allow_unapproved,
        )?,
    };

    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
