#![recursion_limit = "256"]

mod editorial_html;
mod editorial;
mod fmv_ops;
mod insert_ops;
mod mcp;
mod ops;
mod tex_ops;
mod vision_ops;

use anyhow::{Result, anyhow};
use clap::{ArgAction, Parser, Subcommand};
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
    /// Route memory, glossary forms, blind readings, impact and A/B evaluations.
    Editorial {
        #[arg(long,default_value=".")]
        project_dir: PathBuf,
        #[arg(long)]
        request: PathBuf,
    },
    /// Start MCP stdio JSON-RPC 2.0 server (for Antigravity, Claude Code, Codex, Gemini CLI).
    Mcp {
        /// Optional tool surface filter for specialized subagents (`full` | `editorial` | `textures` | `fmv` | `insert`).
        #[arg(long, default_value = "full")]
        profile: String,
    },
    /// Print ready-to-paste MCP server configuration for supported AI agents.
    SetupMcp {
        #[arg(long, default_value = "all")]
        target: String,
        #[arg(long, default_value = "full")]
        profile: String,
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
        /// Approve spending API credit on this project with the models configured now. Paid commands
        /// refuse to run without it, and again after a change to a model not approved yet.
        #[arg(long)]
        approve: bool,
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
    /// Run locked pipeline via configured APIs or CLIs, export 50%-off Batch JSONL, or import Batch response JSONL.
    Batch {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "run")]
        mode: String,
        #[arg(long)]
        stage: Option<String>,
        #[arg(long, default_value_t = 5)]
        limit_scenes: usize,
        #[arg(long)]
        jsonl: Option<PathBuf>,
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
    /// Import editorial review TSV (approving scenes to Audited or re-queuing rejected drafts with feedback).
    ReviewImportTsv {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        tsv: PathBuf,
        #[arg(long)]
        lang: Option<String>,
    },
    /// Export finalized EN + PT-BR translation packs and trigger automatic Prisma Drive backup.
    Export {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, default_value_t = true, action = ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        auto_backup: bool,
        /// Also export drafts and rejected scenes (by default only reviewed ones go out).
        #[arg(long)]
        include_drafts: bool,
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
    /// Verify a backup pack and unpack it into a new or empty folder.
    Restore {
        #[arg(long)]
        pack: PathBuf,
        /// Use the project's original path to keep working on it.
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Native pure-Rust texture extraction (ISO, BIN+CUE, TIM, TM2, DDS, carver, CLUT dedup, tiles).
    TexExtract {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        source: Option<PathBuf>,
        #[arg(long, default_value_t = true, action = ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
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
        #[arg(long, default_value_t = true, action = ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        stage2_vision: bool,
        #[arg(long, default_value_t = 0.82)]
        min_confidence: f32,
        #[arg(long, default_value_t = 200)]
        max_stage2: usize,
        #[arg(long, default_value_t = true, action = ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        ingest_scenes: bool,
        /// Read again what was already read (pays for Stage 2 again).
        #[arg(long)]
        force: bool,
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
        #[arg(long, default_value_t = true, action = ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        require_approved: bool,
        #[arg(long, default_value_t = true, action = ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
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
        #[arg(long, default_value_t = true, action = ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        auto_ingest: bool,
        #[arg(long, default_value_t = 800)]
        delay_ms: u64,
    },
    /// Ingest raw NB3 atlas outputs (or direct whole-layout upscaled PNGs): despill/ATST, CLUT propagation, UV IoU & qa_report.json.
    TexUpscaleIngest {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        /// Repeatable `atlas_id=path/to/raw.png` pairs
        #[arg(long = "result")]
        results: Vec<String>,
        /// Repeatable `layout_key=path/to/upscaled.png` pairs (direct whole-layout ingestion)
        #[arg(long = "layout-result")]
        layout_results: Vec<String>,
        /// Directory of `<layout_key>.png` whole-layout upscaled outputs
        #[arg(long)]
        layout_dir: Option<PathBuf>,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long, default_value_t = 4)]
        scale: u32,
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
    /// Initialize or validate `.gametrans/insertion_profile.toml` for Western-into-Eastern insertion.
    InsertInit {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "custom")]
        preset: String,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long)]
        series_profile: Option<PathBuf>,
        #[arg(long)]
        overwrite: bool,
        #[arg(long)]
        validate_only: bool,
        #[arg(long)]
        no_guide: bool,
    },
    /// Inspect Western-into-Eastern insertion rules, per-game quirks, and auto-detected project risks.
    InsertRules {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long)]
        include_guide: bool,
    },
    /// Audit glyph coverage, suggest DTE/MTE pairs, remap spare .tbl slots, and pack bitmap font atlas.
    InsertFontPlan {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "en,pt-BR")]
        langs: String,
        #[arg(long)]
        include_es_fr: bool,
        #[arg(long, default_value_t = 32)]
        dte_max: usize,
        #[arg(long)]
        generate_remap: bool,
        #[arg(long)]
        start_hex: Option<String>,
        #[arg(long)]
        end_hex: Option<String>,
        #[arg(long)]
        hex_little_endian: bool,
        #[arg(long)]
        render_atlas: bool,
        #[arg(long)]
        font_path: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        cell_w: u32,
        #[arg(long, default_value_t = 0)]
        cell_h: u32,
        #[arg(long, default_value_t = 16)]
        cols: u32,
        #[arg(long, default_value_t = 0)]
        bpp: u8,
        #[arg(long)]
        lsb_first: bool,
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Normalize, validate, wrap, encode, and round-trip verify translations into `prepared_<lang>.json`.
    InsertPrepare {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long)]
        slot_map: Option<PathBuf>,
        #[arg(long)]
        translations: Option<PathBuf>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        allow_draft: bool,
        #[arg(long, default_value_t = 500)]
        max_issues: usize,
    },
    /// Apply `prepared_<lang>.json` to declarative `[[targets]]` (fixed slots, pointers, length-prefixed, JSON).
    InsertApply {
        #[arg(long, default_value = ".")]
        project_dir: PathBuf,
        #[arg(long, default_value = "en")]
        lang: String,
        #[arg(long)]
        prepared: Option<PathBuf>,
        #[arg(long)]
        targets: Option<String>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        allow_draft: bool,
    },
    /// Inspect, raw-aware rebuild, EDC/ECC verify (ISO9660 / PS1 MODE2/2352), or xdelta3-patch disc images.
    DiscPack {
        #[arg(long)]
        action: String,
        #[arg(long)]
        project_dir: Option<PathBuf>,
        #[arg(long)]
        source: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        reference: Option<PathBuf>,
        #[arg(long)]
        modified: Option<PathBuf>,
        #[arg(long)]
        patch: Option<PathBuf>,
        /// Repeatable `ISO_PATH=local_file` Form 1 (2048B) replacement.
        #[arg(long = "form1")]
        form1: Vec<String>,
        /// Repeatable `ISO_PATH=local_raw_file` raw 2352B sector replacement (XA/STR/IKI).
        #[arg(long = "raw")]
        raw: Vec<String>,
        #[arg(long = "fixed-lba")]
        fixed_lba: Vec<String>,
        #[arg(long = "raw-unchanged")]
        raw_unchanged: Vec<String>,
        /// Follows the insertion profile when not given; `=false` turns it off.
        #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        preserve_sector_count: Option<bool>,
        /// Follows the insertion profile when not given; `=false` turns it off.
        #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        generate_cue: Option<bool>,
        #[arg(long)]
        expected_sectors: Option<u32>,
        #[arg(long)]
        max_ecc_sectors: Option<u32>,
        #[arg(long)]
        xdelta3_bin: Option<PathBuf>,
        #[arg(long)]
        skip_vision_gate: bool,
        #[arg(long)]
        agy_vision_bin: Option<PathBuf>,
    },
    /// Run agy-vision (av-l10n) localization visual/audio QA, anti-shortcut ledger, and gallery builder.
    InsertQaVision(Box<vision_ops::InsertQaVisionCliArgs>),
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

fn parse_kv_pairs(raw: Vec<String>, flag: &str) -> Result<Vec<(String, String)>> {
    raw.into_iter()
        .map(|item| {
            let (k, v) = item
                .split_once('=')
                .ok_or_else(|| anyhow!("{flag} expects `KEY=PATH`, got `{item}`"))?;
            let (k, v) = (k.trim(), v.trim());
            if k.is_empty() || v.is_empty() {
                anyhow::bail!("{flag} requires non-empty `KEY=PATH`, got `{item}`");
            }
            Ok((k.to_string(), v.to_string()))
        })
        .collect()
}

fn dispatch_tex_upscale_ingest(
    project_dir: PathBuf,
    results: Vec<String>,
    layout_results: Vec<String>,
    layout_dir: Option<PathBuf>,
    lang: String,
    scale: u32,
    ingest_cached: bool,
    force_reingest: bool,
    color_lock: Option<String>,
    model_used: Option<String>,
) -> Result<serde_json::Value> {
    let pairs = parse_kv_pairs(results, "--result")?;
    let layout_pairs = parse_kv_pairs(layout_results, "--layout-result")?;
    let cl = color_lock
        .as_deref()
        .map(|s| {
            gt_core::ColorLockMode::parse(s)
                .ok_or_else(|| anyhow!("invalid color_lock (use auto|off|global|wavelet|strict)"))
        })
        .transpose()?;
    if !layout_pairs.is_empty() || layout_dir.is_some() {
        if !pairs.is_empty() || ingest_cached {
            anyhow::bail!("cannot combine `--layout-dir`/`--layout-result` with `--result`/`--ingest-cached` in one call");
        }
        let tgt_lang = gt_core::TargetLang::parse(&lang)
            .ok_or_else(|| anyhow!("invalid lang '{lang}'"))?;
        tex_ops::op_tex_ingest_layouts(
            &project_dir,
            &layout_pairs,
            layout_dir.as_deref(),
            tgt_lang,
            scale,
            force_reingest,
            cl,
            model_used.as_deref(),
        )
    } else {
        tex_ops::op_tex_upscale_ingest(
            &project_dir,
            &pairs,
            ingest_cached,
            force_reingest,
            cl,
            model_used.as_deref(),
        )
    }
}

async fn run_main() -> Result<()> {
    let cli = Cli::parse();
    let out = match cli.cmd {
        Cmd::Editorial {project_dir,request} => editorial::run(&project_dir, serde_json::from_slice(&std::fs::read(request)?)?)?,
        Cmd::Mcp { profile } => {
            let parsed = mcp::McpProfile::parse(&profile)?;
            Box::pin(mcp::serve_stdio(parsed)).await?;
            return Ok(());
        }
        Cmd::SetupMcp { target, profile } => {
            let parsed = mcp::McpProfile::parse(&profile)?;
            let exe = std::env::current_exe()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "gametrans.exe".into());
            let args = if parsed == mcp::McpProfile::Full {
                json!(["mcp"])
            } else {
                json!(["mcp", "--profile", profile])
            };
            let entry = json!({
                "command": exe,
                "args": args
            });
            json!({
                "target": target,
                "profile": profile,
                "mcpServers": { "gametrans": entry },
                "claude_cli_cmd": format!("claude mcp add gametrans -- \"{exe}\" mcp --profile {profile}"),
                "codex_toml_hint": format!("[mcp_servers.gametrans]\ncommand = \"{}\"\nargs = [\"mcp\", \"--profile\", \"{}\"]", exe.replace('\\', "\\\\"), profile)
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
        Cmd::Estimate { project_dir, approve } => ops::op_cost_estimate(&project_dir, approve)?,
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
            jsonl,
        } => {
            ops::op_batch_run_ext(
                &project_dir,
                &mode,
                stage.as_deref(),
                limit_scenes,
                jsonl.as_deref(),
            )
            .await?
        }
        Cmd::ReviewHtml {
            project_dir,
            only_key_or_conflicts,
            limit,
        } => ops::op_review_editorial_html(&project_dir, only_key_or_conflicts, limit)?,
        Cmd::ReviewImportTsv {
            project_dir,
            tsv,
            lang,
        } => {
            let tl = ops::parse_opt_target_lang(lang.as_deref())?;
            ops::op_review_editorial_import_tsv(&project_dir, &tsv, tl)?
        }
        Cmd::Export {
            project_dir,
            out_dir,
            auto_backup,
            include_drafts,
        } => ops::op_export_translation_pack(&project_dir, out_dir.as_deref(), auto_backup, include_drafts)?,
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
        Cmd::Restore { pack, out_dir } => ops::op_backup_restore(&pack, &out_dir)?,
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
            force,
        } => {
            tex_ops::op_tex_ocr_run(
                &project_dir,
                stage2_vision,
                min_confidence,
                max_stage2,
                ingest_scenes,
                force,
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
            layout_results,
            layout_dir,
            lang,
            scale,
            ingest_cached,
            force_reingest,
            color_lock,
            model_used,
        } => dispatch_tex_upscale_ingest(
            project_dir,
            results,
            layout_results,
            layout_dir,
            lang,
            scale,
            ingest_cached,
            force_reingest,
            color_lock,
            model_used,
        )?,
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
        Cmd::InsertInit {
            project_dir,
            preset,
            input,
            series_profile,
            overwrite,
            validate_only,
            no_guide,
        } => insert_ops::op_insert_init(
            &project_dir,
            &preset,
            input.as_deref(),
            None,
            series_profile.as_deref(),
            overwrite,
            validate_only,
            !no_guide,
        )?,
        Cmd::InsertRules {
            project_dir,
            include_guide,
        } => insert_ops::op_insert_rules(&project_dir, include_guide)?,
        Cmd::InsertFontPlan {
            project_dir,
            langs,
            include_es_fr,
            dte_max,
            generate_remap,
            start_hex,
            end_hex,
            hex_little_endian,
            render_atlas,
            font_path,
            cell_w,
            cell_h,
            cols,
            bpp,
            lsb_first,
            out_dir,
        } => {
            let parsed_langs: Vec<TargetLang> = langs
                .split(',')
                .filter_map(|s| TargetLang::parse(s.trim()))
                .collect();
            insert_ops::op_insert_font_plan(
                &project_dir,
                parsed_langs,
                include_es_fr,
                dte_max,
                generate_remap,
                start_hex.as_deref(),
                end_hex.as_deref(),
                hex_little_endian,
                render_atlas,
                font_path.as_deref(),
                cell_w,
                cell_h,
                cols,
                bpp,
                !lsb_first,
                out_dir.as_deref(),
            )?
        }
        Cmd::InsertPrepare {
            project_dir,
            lang,
            profile,
            slot_map,
            translations,
            out_dir,
            allow_draft,
            max_issues,
        } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid lang (use en|pt-BR)"))?;
            insert_ops::op_insert_prepare(
                &project_dir,
                tl,
                profile.as_deref(),
                slot_map.as_deref(),
                translations.as_deref(),
                out_dir.as_deref(),
                allow_draft,
                max_issues,
            )?
        }
        Cmd::InsertApply {
            project_dir,
            lang,
            prepared,
            targets,
            dry_run,
            allow_draft,
        } => {
            let tl = TargetLang::parse(&lang)
                .ok_or_else(|| anyhow!("invalid lang (use en|pt-BR)"))?;
            insert_ops::op_insert_apply(
                &project_dir,
                tl,
                prepared.as_deref(),
                targets.as_deref(),
                dry_run,
                allow_draft,
            )?
        }
        Cmd::DiscPack {
            action,
            project_dir,
            source,
            output,
            reference,
            modified,
            patch,
            form1,
            raw,
            fixed_lba,
            raw_unchanged,
            preserve_sector_count,
            generate_cue,
            expected_sectors,
            max_ecc_sectors,
            xdelta3_bin,
            skip_vision_gate,
            agy_vision_bin,
        } => {
            let parse_kv = |items: Vec<String>| -> Result<std::collections::BTreeMap<String, PathBuf>> {
                let mut m = std::collections::BTreeMap::new();
                for it in items {
                    let (k, v) = it
                        .split_once('=')
                        .ok_or_else(|| anyhow!("expected ISO_PATH=LOCAL_FILE, got '{it}'"))?;
                    m.insert(k.trim().to_string(), PathBuf::from(v.trim()));
                }
                Ok(m)
            };
            insert_ops::op_disc_pack(insert_ops::DiscPackArgs {
                action,
                project_dir,
                source_image: source,
                output_image: output,
                reference_image: reference,
                modified_image: modified,
                patch_path: patch,
                form1: parse_kv(form1)?,
                raw: parse_kv(raw)?,
                fixed_lba_files: fixed_lba,
                raw_unchanged_files: raw_unchanged,
                preserve_sector_count,
                generate_cue,
                expected_sectors,
                max_ecc_sectors,
                xdelta3_bin,
                skip_vision_gate,
                agy_vision_bin,
            })?
        }
        Cmd::InsertQaVision(cli_args) => {
            vision_ops::op_insert_qa_vision((*cli_args).try_into()?)?
        }
    };

    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_that_start_on_can_be_turned_off() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                for (cmd, flag) in [
                    ("export", "--auto-backup"),
                    ("tex-extract", "--carve"),
                    ("tex-ocr", "--stage2-vision"),
                    ("tex-ocr", "--ingest-scenes"),
                    ("tex-export", "--require-approved"),
                    ("tex-export", "--auto-backup"),
                    ("tex-upscale-run-wave", "--auto-ingest"),
                    ("insert-qa-vision", "--register-in-ledger"),
                    ("insert-qa-vision", "--enable-paddle-ocr"),
                ] {
                    let off = format!("{flag}=false");
                    let matches = <Cli as clap::CommandFactory>::command()
                        .try_get_matches_from(["gametrans", cmd, off.as_str()])
                        .unwrap_or_else(|e| panic!("{cmd} {off}: {e}"));
                    let id = flag.trim_start_matches('-').replace('-', "_");
                    assert!(!matches.subcommand().unwrap().1.get_one::<bool>(&id).unwrap());
                    Cli::try_parse_from(["gametrans", cmd, flag])
                        .unwrap_or_else(|e| panic!("{cmd} {flag}: {e}"));
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn parse_kv_pairs_rejects_malformed_and_dispatch_checks_mutual_exclusion() {
        assert!(parse_kv_pairs(vec!["missing_eq".into()], "--layout-result").is_err());
        assert!(parse_kv_pairs(vec!["=empty_key.png".into()], "--result").is_err());
        assert!(parse_kv_pairs(vec!["key=".into()], "--result").is_err());
        assert_eq!(
            parse_kv_pairs(vec![" lyt_1 = a.png ".into()], "--layout-result").unwrap(),
            vec![("lyt_1".to_string(), "a.png".to_string())]
        );
        let conflict = dispatch_tex_upscale_ingest(
            PathBuf::from("."),
            vec!["atlas_1=a.png".into()],
            vec![],
            Some(PathBuf::from("outs")),
            "en".into(),
            4,
            false,
            false,
            None,
            None,
        );
        assert!(conflict.is_err());
    }
}
