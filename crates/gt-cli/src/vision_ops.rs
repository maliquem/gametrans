use crate::fmv_ops::atomic_write;
use crate::ops::{font_metrics_path, project_db_path};
use anyhow::{Context, Result, anyhow, bail};
use clap::Args;
use gt_context::insert::{
    DiscProfile, InsertionProfile, insertion_dir, insertion_profile_path, is_safe_id,
    load_profile_merged, resolve_rel_path,
};
use gt_core::ProjectDb;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const AGY_VISION_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_STDOUT_BYTES: usize = 16 * 1024 * 1024;
const MAX_STDERR_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug, Default)]
pub struct InsertQaVisionArgs {
    pub action: String,
    pub project_dir: Option<PathBuf>,
    pub project_id: Option<String>,
    pub target_lang: Option<String>,
    pub source_lang: Option<String>,
    pub prepared_json_path: Option<PathBuf>,
    pub binary_path: Option<PathBuf>,
    pub binary_blake3: Option<String>,
    pub ledger_path: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub gallery_path: Option<PathBuf>,
    pub max_samples: Option<usize>,
    pub register_in_ledger: bool,
    pub manifest_path: Option<PathBuf>,
    pub manifests: Vec<PathBuf>,
    pub image_path: Option<PathBuf>,
    pub qa_scene_id: Option<String>,
    pub scene_id: Option<String>,
    pub line_id: Option<String>,
    pub page_index: Option<u32>,
    pub expected_text: Option<String>,
    pub source_text: Option<String>,
    pub roi: Option<[u32; 4]>,
    pub border_inset_px: Option<u32>,
    pub role: Option<String>,
    pub platform_alpha_mode: Option<String>,
    pub reference_untranslated_path: Option<PathBuf>,
    pub font_atlas_path: Option<PathBuf>,
    pub font_widths_path: Option<PathBuf>,
    pub source_glyph_sheets: Vec<PathBuf>,
    pub fmv_manifest_path: Option<PathBuf>,
    pub audio_wav_path: Option<PathBuf>,
    pub audio_time_ms: Option<u64>,
    pub allow_eastern_chars: Option<String>,
    pub enable_paddle_ocr: bool,
    pub ocr_models_dir: Option<PathBuf>,
    pub profile: Option<String>,
    pub exec_command: Vec<String>,
    pub reason: Option<String>,
    pub waived_by: Option<String>,
    pub agy_vision_bin: Option<PathBuf>,
}

#[derive(Clone, Debug, Args)]
pub struct InsertQaVisionCliArgs {
    #[arg(long, default_value = "status")]
    pub action: String,
    #[arg(long, default_value = ".")]
    pub project_dir: PathBuf,
    #[arg(long)]
    pub project_id: Option<String>,
    #[arg(long)]
    pub target_lang: Option<String>,
    #[arg(long)]
    pub source_lang: Option<String>,
    #[arg(long)]
    pub prepared_json: Option<PathBuf>,
    #[arg(long)]
    pub binary_path: Option<PathBuf>,
    #[arg(long)]
    pub binary_blake3: Option<String>,
    #[arg(long)]
    pub ledger: Option<PathBuf>,
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
    #[arg(long)]
    pub gallery_path: Option<PathBuf>,
    #[arg(long)]
    pub max_samples: Option<usize>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    pub register_in_ledger: bool,
    #[arg(long)]
    pub manifest_path: Option<PathBuf>,
    #[arg(long = "manifest")]
    pub manifests: Vec<PathBuf>,
    #[arg(long)]
    pub image: Option<PathBuf>,
    #[arg(long)]
    pub qa_scene_id: Option<String>,
    #[arg(long)]
    pub scene_id: Option<String>,
    #[arg(long)]
    pub line_id: Option<String>,
    #[arg(long)]
    pub page_index: Option<u32>,
    #[arg(long)]
    pub expected_text: Option<String>,
    #[arg(long)]
    pub source_text: Option<String>,
    #[arg(long, value_delimiter = ',', num_args = 1..=4)]
    pub roi: Option<Vec<u32>>,
    #[arg(long)]
    pub border_inset_px: Option<u32>,
    #[arg(long)]
    pub role: Option<String>,
    #[arg(long)]
    pub alpha_mode: Option<String>,
    #[arg(long)]
    pub reference_untranslated: Option<PathBuf>,
    #[arg(long)]
    pub font_atlas: Option<PathBuf>,
    #[arg(long)]
    pub font_widths: Option<PathBuf>,
    #[arg(long = "source-glyph-sheet")]
    pub source_glyph_sheets: Vec<PathBuf>,
    #[arg(long)]
    pub fmv_manifest: Option<PathBuf>,
    #[arg(long)]
    pub audio_wav: Option<PathBuf>,
    #[arg(long)]
    pub audio_time_ms: Option<u64>,
    #[arg(long)]
    pub allow_eastern: Option<String>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    pub enable_paddle_ocr: bool,
    #[arg(long)]
    pub ocr_models_dir: Option<PathBuf>,
    #[arg(long)]
    pub profile: Option<String>,
    #[arg(long = "exec")]
    pub exec_command: Vec<String>,
    #[arg(long)]
    pub reason: Option<String>,
    #[arg(long)]
    pub waived_by: Option<String>,
    #[arg(long)]
    pub agy_vision_bin: Option<PathBuf>,
}

impl TryFrom<InsertQaVisionCliArgs> for InsertQaVisionArgs {
    type Error = anyhow::Error;

    fn try_from(cli: InsertQaVisionCliArgs) -> Result<Self> {
        let roi = match cli.roi {
            Some(v) if v.len() == 4 => Some([v[0], v[1], v[2], v[3]]),
            Some(v) => bail!("--roi expects 4 comma-separated integers (x,y,w,h), got {}", v.len()),
            None => None,
        };
        let mut manifest_path = cli.manifest_path;
        let mut manifests = cli.manifests;
        if manifest_path.is_none()
            && manifests.len() == 1
            && matches!(cli.action.as_str(), "check" | "run_scene")
        {
            manifest_path = manifests.pop();
        }
        Ok(Self {
            action: cli.action,
            project_dir: Some(cli.project_dir),
            project_id: cli.project_id,
            target_lang: cli.target_lang,
            source_lang: cli.source_lang,
            prepared_json_path: cli.prepared_json,
            binary_path: cli.binary_path,
            binary_blake3: cli.binary_blake3,
            ledger_path: cli.ledger,
            out_dir: cli.out_dir,
            gallery_path: cli.gallery_path,
            max_samples: cli.max_samples,
            register_in_ledger: cli.register_in_ledger,
            manifest_path,
            manifests,
            image_path: cli.image,
            qa_scene_id: cli.qa_scene_id,
            scene_id: cli.scene_id,
            line_id: cli.line_id,
            page_index: cli.page_index,
            expected_text: cli.expected_text,
            source_text: cli.source_text,
            roi,
            border_inset_px: cli.border_inset_px,
            role: cli.role,
            platform_alpha_mode: cli.alpha_mode,
            reference_untranslated_path: cli.reference_untranslated,
            font_atlas_path: cli.font_atlas,
            font_widths_path: cli.font_widths,
            source_glyph_sheets: cli.source_glyph_sheets,
            fmv_manifest_path: cli.fmv_manifest,
            audio_wav_path: cli.audio_wav,
            audio_time_ms: cli.audio_time_ms,
            allow_eastern_chars: cli.allow_eastern,
            enable_paddle_ocr: cli.enable_paddle_ocr,
            ocr_models_dir: cli.ocr_models_dir,
            profile: cli.profile,
            exec_command: cli.exec_command,
            reason: cli.reason,
            waived_by: cli.waived_by,
            agy_vision_bin: cli.agy_vision_bin,
        })
    }
}

pub fn default_vision_dir(project_dir: &Path) -> PathBuf {
    project_dir.join(".gametrans").join("vision")
}

pub fn default_vision_ledger_path(project_dir: &Path) -> PathBuf {
    default_vision_dir(project_dir).join("qa_ledger.redb")
}

fn exe_filename() -> &'static str {
    if cfg!(windows) {
        "agy-vision.exe"
    } else {
        "agy-vision"
    }
}

fn find_in_path(cmd: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let has_ext = Path::new(cmd).extension().is_some();
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(cmd);
        if cand.is_file() {
            return Some(cand);
        }
        if cfg!(windows) && !has_ext {
            let exe_cand = dir.join(format!("{cmd}.exe"));
            if exe_cand.is_file() {
                return Some(exe_cand);
            }
        }
    }
    None
}

fn pick_newest_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    let mut best: Option<(SystemTime, PathBuf)> = None;
    for cand in candidates {
        if !cand.is_file() {
            continue;
        }
        let mtime = fs::metadata(cand)
            .and_then(|m| m.modified())
            .unwrap_or(UNIX_EPOCH);
        match &best {
            Some((best_mtime, _)) if mtime <= *best_mtime => {}
            _ => best = Some((mtime, cand.clone())),
        }
    }
    best.map(|(_, p)| p)
}

fn collect_agy_vision_candidates() -> Vec<PathBuf> {
    let bin_name = exe_filename();
    let mut candidates = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    };

    for anchor in [
        std::env::current_exe().ok(),
        std::env::current_dir().ok(),
    ]
    .into_iter()
    .flatten()
    {
        for anc in anchor.ancestors() {
            let sibling = anc
                .join("agy-vision")
                .join("target")
                .join("release")
                .join(bin_name);
            push_unique(sibling);
        }
    }

    if cfg!(windows) {
        push_unique(PathBuf::from(r"C:\src\agy-vision\target\release\agy-vision.exe"));
        if let Ok(local) = std::env::var("LOCALAPPDATA")
            && !local.trim().is_empty()
        {
            let local_p = PathBuf::from(local.trim());
            push_unique(local_p.join("Programs").join("agy-vision").join(bin_name));
            push_unique(
                local_p
                    .join("Microsoft")
                    .join("WinGet")
                    .join("Links")
                    .join(bin_name),
            );
        }
    }

    if let Ok(cargo_home) = std::env::var("CARGO_HOME")
        && !cargo_home.trim().is_empty()
    {
        push_unique(PathBuf::from(cargo_home.trim()).join("bin").join(bin_name));
    }
    for home_var in ["USERPROFILE", "HOME"] {
        if let Ok(home) = std::env::var(home_var)
            && !home.trim().is_empty()
        {
            push_unique(
                PathBuf::from(home.trim())
                    .join(".cargo")
                    .join("bin")
                    .join(bin_name),
            );
        }
    }

    candidates
}

pub fn resolve_agy_vision_bin(
    explicit: Option<&Path>,
    disc_prof: Option<&DiscProfile>,
) -> PathBuf {
    if let Some(p) = explicit
        && !p.as_os_str().is_empty()
    {
        return p.to_path_buf();
    }

    if let Ok(env_p) = std::env::var("AGY_VISION_BIN") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return p;
            }
            if p.components().count() == 1 && find_in_path(trimmed).is_some() {
                return p;
            }
        }
    }

    if let Some(p) = disc_prof.and_then(|d| d.agy_vision_bin.as_deref()) {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }

    if let Some(best) = pick_newest_existing(&collect_agy_vision_candidates()) {
        return best;
    }

    PathBuf::from("agy-vision")
}

fn drain_bounded<R: Read>(mut reader: R, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    while let Ok(n) = reader.read(&mut buf) {
        if n == 0 {
            break;
        }
        if out.len() < cap {
            let take = (cap - out.len()).min(n);
            out.extend_from_slice(&buf[..take]);
        }
    }
    out
}

fn kill_process_tree(child: &mut Child) {
    #[cfg(windows)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub fn run_agy_vision_json(bin: &Path, args: &[String]) -> Result<(bool, Value)> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| {
            format!(
                "failed to launch {} (pass agy_vision_bin, set AGY_VISION_BIN, or configure [disc].agy_vision_bin)",
                bin.display()
            )
        })?;

    let stdout_handle = child
        .stdout
        .take()
        .map(|s| std::thread::spawn(move || drain_bounded(s, MAX_STDOUT_BYTES)));
    let stderr_handle = child
        .stderr
        .take()
        .map(|s| std::thread::spawn(move || drain_bounded(s, MAX_STDERR_BYTES)));

    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if start.elapsed() >= AGY_VISION_TIMEOUT {
            kill_process_tree(&mut child);
            let _ = stdout_handle.and_then(|h| h.join().ok());
            let _ = stderr_handle.and_then(|h| h.join().ok());
            bail!(
                "{} timed out after {}s",
                bin.display(),
                AGY_VISION_TIMEOUT.as_secs()
            );
        }
        std::thread::sleep(Duration::from_millis(25));
    };

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    let code = status.code();
    let stdout_str = String::from_utf8_lossy(&stdout_bytes);
    let stderr_str = String::from_utf8_lossy(&stderr_bytes);

    if matches!(code, Some(0) | Some(2)) {
        let trimmed = stdout_str.trim().trim_start_matches('\u{feff}');
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            return Ok((code == Some(0), val));
        }
    }

    let err_snip: String = stderr_str.trim().chars().take(1024).collect();
    let out_snip: String = stdout_str.trim().chars().take(512).collect();
    bail!(
        "{} ({}) exited with {:?}: stderr={}; stdout={}",
        bin.display(),
        args.first().map(String::as_str).unwrap_or(""),
        code,
        err_snip,
        out_snip
    )
}

fn abs_clean(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        let s = canon.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
        return canon;
    }
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut out = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn load_optional_profile(project_dir: &Path) -> Option<InsertionProfile> {
    let p = insertion_profile_path(project_dir);
    if p.is_file() {
        load_profile_merged(&p).ok()
    } else {
        None
    }
}

pub fn resolve_project_id(project_dir: &Path, explicit: Option<&str>) -> String {
    if let Some(s) = explicit
        && !s.trim().is_empty()
    {
        return s.trim().to_string();
    }
    let db_p = project_db_path(project_dir);
    if db_p.is_file()
        && let Ok(db) = ProjectDb::open(&db_p)
        && let Ok(meta) = db.get_meta()
        && !meta.slug.trim().is_empty()
    {
        return meta.slug;
    }
    abs_clean(project_dir)
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("gametrans_project")
        .to_string()
}

struct ProjectArtifacts {
    profile: Option<InsertionProfile>,
    prepared_json_path: Option<PathBuf>,
    font_atlas_path: Option<PathBuf>,
    font_widths_path: Option<PathBuf>,
    allow_eastern_chars: Vec<char>,
    platform_alpha_mode: Option<String>,
    source_glyph_sheets: Vec<PathBuf>,
    fmv_manifest_path: Option<PathBuf>,
    ocr_models_dir: Option<PathBuf>,
}

fn first_existing_file(candidates: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    candidates.into_iter().find(|p| p.is_file())
}

fn discover_project_artifacts(project_dir: &Path, target_lang: &str) -> ProjectArtifacts {
    let profile = load_optional_profile(project_dir);

    let ins_insert = insertion_dir(project_dir);
    let ins_legacy = project_dir.join(".gametrans").join("insertion");

    let prepared_json_path = first_existing_file([
        ins_insert.join(format!("prepared_{target_lang}.json")),
        ins_legacy.join(format!("prepared_{target_lang}.json")),
    ]);

    let font_atlas_path = first_existing_file([
        ins_insert.join("font_plan").join("font_atlas.png"),
        ins_insert.join("font_plan").join("atlas.png"),
        ins_insert.join("font_atlas.png"),
        ins_legacy.join("font_plan").join("atlas.png"),
        ins_legacy.join("font_plan").join("font_atlas.png"),
        ins_legacy.join("font_atlas.png"),
    ]);

    let mut width_candidates = Vec::new();
    if let Some(ref prof) = profile
        && let Some(ref rel) = prof.font.metrics_path
    {
        width_candidates.push(resolve_rel_path(project_dir, rel));
    }
    width_candidates.push(font_metrics_path(project_dir));
    width_candidates.push(project_dir.join(".gametrans").join("font_metrics.json"));
    width_candidates.push(ins_insert.join("font_plan").join("font_widths.json"));
    width_candidates.push(ins_legacy.join("font_plan").join("font_widths.json"));
    let font_widths_path = first_existing_file(width_candidates);

    let allow_eastern_chars: Vec<char> = profile
        .as_ref()
        .map(|p| p.normalization.allowed_eastern_set().into_iter().collect())
        .unwrap_or_default();

    let platform_alpha_mode = profile.as_ref().and_then(|p| {
        let plat = p.game.platform.trim().to_ascii_lowercase();
        if plat.contains("ps1") {
            Some("ps1_tim".to_string())
        } else if plat.contains("ps2") {
            Some("ps2_tm2".to_string())
        } else {
            None
        }
    });

    let mut source_glyph_sheets = Vec::new();
    let sheets_dir = project_dir.join("extracted").join("jp_font_sheets");
    if sheets_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&sheets_dir)
    {
        let mut pngs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
            })
            .collect();
        pngs.sort();
        pngs.truncate(16);
        source_glyph_sheets = pngs;
    }

    let fmv_manifest = project_dir.join(".gametrans").join("fmv").join("manifest.json");
    let fmv_manifest_path = fmv_manifest.is_file().then_some(fmv_manifest);

    let default_ocr = gt_ocr::default_ocr_models_dir();
    let ocr_models_dir = default_ocr.is_dir().then_some(default_ocr);

    ProjectArtifacts {
        profile,
        prepared_json_path,
        font_atlas_path,
        font_widths_path,
        allow_eastern_chars,
        platform_alpha_mode,
        source_glyph_sheets,
        fmv_manifest_path,
        ocr_models_dir,
    }
}

fn require_project_dir(args: &InsertQaVisionArgs) -> Result<&Path> {
    args.project_dir
        .as_deref()
        .ok_or_else(|| anyhow!("insert_qa_vision '{}' requires project_dir", args.action))
}

fn validate_target_lang(raw: &str) -> Result<&str> {
    let trimmed = raw.trim();
    if !is_safe_id(trimmed) {
        bail!("unsafe target_lang '{trimmed}' (expected ASCII alphanumeric, '_' or '-')");
    }
    Ok(trimmed)
}

fn resolve_target_lang(args: &InsertQaVisionArgs) -> Result<&str> {
    match args
        .target_lang
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(lang) => validate_target_lang(lang),
        None => Ok("pt-BR"),
    }
}

fn resolve_optional_input_file(
    explicit: Option<&Path>,
    discovered: Option<&Path>,
    label: &str,
) -> Result<Option<PathBuf>> {
    if let Some(p) = explicit {
        if !p.is_file() {
            bail!("{label} not found: {}", p.display());
        }
        return Ok(Some(p.to_path_buf()));
    }
    Ok(discovered.filter(|p| p.is_file()).map(Path::to_path_buf))
}

fn resolve_optional_input_dir(
    explicit: Option<&Path>,
    discovered: Option<&Path>,
    label: &str,
) -> Result<Option<PathBuf>> {
    if let Some(p) = explicit {
        if !p.is_dir() {
            bail!("{label} not found: {}", p.display());
        }
        return Ok(Some(p.to_path_buf()));
    }
    Ok(discovered.filter(|p| p.is_dir()).map(Path::to_path_buf))
}

fn resolve_source_glyph_sheets(explicit: &[PathBuf], discovered: &[PathBuf]) -> Result<Vec<PathBuf>> {
    if !explicit.is_empty() {
        for p in explicit {
            if !p.is_file() {
                bail!("source_glyph_sheet not found: {}", p.display());
            }
        }
        return Ok(explicit.to_vec());
    }
    Ok(discovered.to_vec())
}

fn manifest_prefers_l10n_profile(manifest: &Value) -> bool {
    if manifest.get("backend").and_then(Value::as_str) == Some("l10n") {
        return true;
    }
    if let Some(frames) = manifest.get("frames").and_then(Value::as_array) {
        for frame in frames {
            if let Some(bufs) = frame.get("buffers") {
                if let Some(obj) = bufs.as_object() {
                    if obj.values().filter_map(Value::as_str).any(|s| !s.to_ascii_lowercase().ends_with(".rqabuf")) {
                        return true;
                    }
                } else if let Some(arr) = bufs.as_array()
                    && arr
                        .iter()
                        .filter_map(|item| item.get("path").and_then(Value::as_str))
                        .any(|s| !s.to_ascii_lowercase().ends_with(".rqabuf"))
                {
                    return true;
                }
            }
        }
    }
    false
}

fn resolve_run_profile(explicit: Option<&str>, manifests: &[PathBuf]) -> String {
    if let Some(p) = explicit
        && !p.trim().is_empty()
    {
        return p.trim().to_string();
    }
    for mp in manifests {
        if let Ok(raw) = fs::read_to_string(mp)
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
            && manifest_prefers_l10n_profile(&val)
        {
            return "l10n".to_string();
        }
    }
    "full".to_string()
}

fn postprocess_plan_manifests(
    plan_val: &mut Value,
    plan_out_dir: &Path,
    artifacts: &ProjectArtifacts,
    args: &InsertQaVisionArgs,
) -> Result<()> {
    let font_atlas = resolve_optional_input_file(
        args.font_atlas_path.as_deref(),
        artifacts.font_atlas_path.as_deref(),
        "font_atlas_path",
    )?
    .map(|p| abs_clean(&p));
    let font_widths = resolve_optional_input_file(
        args.font_widths_path.as_deref(),
        artifacts.font_widths_path.as_deref(),
        "font_widths_path",
    )?
    .map(|p| abs_clean(&p));
    let glyph_sheets: Vec<String> =
        resolve_source_glyph_sheets(&args.source_glyph_sheets, &artifacts.source_glyph_sheets)?
            .iter()
            .map(|p| abs_clean(p).to_string_lossy().into_owned())
            .collect();
    let fmv_manifest = resolve_optional_input_file(
        args.fmv_manifest_path.as_deref(),
        artifacts.fmv_manifest_path.as_deref(),
        "fmv_manifest_path",
    )?
    .map(|p| abs_clean(&p));
    let ocr_models = resolve_optional_input_dir(
        args.ocr_models_dir.as_deref(),
        artifacts.ocr_models_dir.as_deref(),
        "ocr_models_dir",
    )?
    .map(|p| abs_clean(&p));
    let allow_eastern: Vec<char> = if let Some(ref s) = args.allow_eastern_chars {
        let set: BTreeSet<char> = s.chars().collect();
        set.into_iter().collect()
    } else {
        artifacts.allow_eastern_chars.clone()
    };
    let alpha_mode = args
        .platform_alpha_mode
        .clone()
        .or_else(|| artifacts.platform_alpha_mode.clone());

    let Some(checkpoints) = plan_val.get_mut("checkpoints").and_then(Value::as_array_mut) else {
        return Ok(());
    };

    for cp in checkpoints {
        let qa_id = cp
            .get("qa_scene_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mp = cp
            .get("manifest_path")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .unwrap_or_else(|| plan_out_dir.join(&qa_id).join("manifest.json"));
        if !mp.is_file() {
            continue;
        }
        let raw = fs::read_to_string(&mp)
            .with_context(|| format!("reading planned manifest {}", mp.display()))?;
        let mut manifest: Value = serde_json::from_str(&raw)?;

        if let Some(bp) = manifest.get("binary_path").and_then(Value::as_str).map(PathBuf::from) {
            manifest["binary_path"] = json!(abs_clean(&bp).to_string_lossy().into_owned());
        }
        if let Some(l10n) = manifest.get_mut("l10n").and_then(Value::as_object_mut) {
            if let Some(pp) = l10n
                .get("prepared_json_path")
                .and_then(Value::as_str)
                .map(PathBuf::from)
            {
                l10n.insert(
                    "prepared_json_path".into(),
                    json!(abs_clean(&pp).to_string_lossy().into_owned()),
                );
            }
            if let Some(ref p) = font_atlas {
                l10n.insert(
                    "font_atlas_path".into(),
                    json!(p.to_string_lossy().into_owned()),
                );
            }
            if let Some(ref p) = font_widths {
                l10n.insert(
                    "font_widths_path".into(),
                    json!(p.to_string_lossy().into_owned()),
                );
            }
            if !glyph_sheets.is_empty() {
                l10n.insert("source_glyph_sheets".into(), json!(glyph_sheets));
            }
            if let Some(ref p) = fmv_manifest {
                l10n.insert(
                    "fmv_manifest_path".into(),
                    json!(p.to_string_lossy().into_owned()),
                );
            }
            if !allow_eastern.is_empty() {
                l10n.insert("allow_eastern_chars".into(), json!(allow_eastern));
            }
            if let Some(ref p) = ocr_models {
                l10n.insert(
                    "ocr_models_dir".into(),
                    json!(p.to_string_lossy().into_owned()),
                );
            }
            if !args.enable_paddle_ocr {
                l10n.insert("enable_paddle_ocr".into(), json!(false));
            }
            if let Some(ref mode) = alpha_mode
                && let Some(boxes) = l10n.get_mut("expected_boxes").and_then(Value::as_array_mut)
            {
                for b in boxes {
                    if let Some(obj) = b.as_object_mut() {
                        obj.insert("platform_alpha_mode".into(), json!(mode));
                    }
                }
            }
        }

        let formatted = serde_json::to_string_pretty(&manifest)? + "\n";
        atomic_write(&mp, formatted.as_bytes())?;
        if let Some(obj) = cp.as_object_mut() {
            obj.insert("manifest".into(), manifest);
        }
    }
    Ok(())
}

fn find_scaffold_manifest(
    project_dir: &Path,
    qa_scene_id: &str,
    explicit_target_lang: Option<&str>,
) -> Result<PathBuf> {
    if !is_safe_id(qa_scene_id) {
        bail!("unsafe qa_scene_id '{qa_scene_id}'");
    }
    let vision_dir = default_vision_dir(project_dir);
    let explicit_trimmed = explicit_target_lang
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let lang = match explicit_trimmed {
        Some(l) => validate_target_lang(l)?,
        None => "pt-BR",
    };
    let primary = vision_dir
        .join(format!("plan_{lang}"))
        .join(qa_scene_id)
        .join("manifest.json");
    if primary.is_file() {
        return Ok(primary);
    }
    if explicit_trimmed.is_none() && vision_dir.is_dir() {
        let mut dirs: Vec<PathBuf> = fs::read_dir(&vision_dir)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("plan_"))
            })
            .collect();
        dirs.sort();
        for d in dirs {
            let cand = d.join(qa_scene_id).join("manifest.json");
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    bail!(
        "planned manifest for qa_scene_id '{}' not found (expected {}; run insert_qa_vision action=\"plan\" first)",
        qa_scene_id,
        primary.display()
    )
}

fn discover_ready_batch_manifests(
    project_dir: &Path,
    explicit_target_lang: Option<&str>,
) -> Result<Vec<PathBuf>> {
    let vision_dir = default_vision_dir(project_dir);
    let explicit_trimmed = explicit_target_lang
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let lang = match explicit_trimmed {
        Some(l) => validate_target_lang(l)?,
        None => "pt-BR",
    };
    let mut plan_dirs = Vec::new();
    let primary = vision_dir.join(format!("plan_{lang}"));
    if primary.is_dir() {
        plan_dirs.push(primary);
    } else if explicit_trimmed.is_none() && vision_dir.is_dir() {
        for entry in fs::read_dir(&vision_dir)? {
            let p = entry?.path();
            if p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("plan_"))
            {
                plan_dirs.push(p);
            }
        }
        plan_dirs.sort();
    }

    let mut manifests = Vec::new();
    for pdir in plan_dirs {
        let mut scene_dirs: Vec<PathBuf> = fs::read_dir(&pdir)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        scene_dirs.sort();
        for sdir in scene_dirs {
            let mp = sdir.join("manifest.json");
            if !mp.is_file() {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&mp)
                && let Ok(val) = serde_json::from_str::<Value>(&raw)
                && val
                    .get("frames")
                    .and_then(Value::as_array)
                    .is_some_and(|f| !f.is_empty())
            {
                manifests.push(mp);
            }
        }
    }
    Ok(manifests)
}

pub fn verify_disc_vision_gate(
    project_dir: &Path,
    modified_image: &Path,
    explicit_bin: Option<&Path>,
    disc_prof: Option<&DiscProfile>,
) -> Result<Value> {
    let ledger_path = default_vision_ledger_path(project_dir);
    if !ledger_path.is_file() {
        bail!(
            "vision ledger not found at {} (run insert_qa_vision plan + run_scene/run_batch first)",
            ledger_path.display()
        );
    }
    let project_id = resolve_project_id(project_dir, None);
    let bin = resolve_agy_vision_bin(explicit_bin, disc_prof);
    let cmd_args = vec![
        "suite-status".to_string(),
        "--ledger".to_string(),
        abs_clean(&ledger_path).to_string_lossy().into_owned(),
        "--project".to_string(),
        project_id.clone(),
        "--binary-path".to_string(),
        abs_clean(modified_image).to_string_lossy().into_owned(),
    ];
    let (_ok, status_val) = run_agy_vision_json(&bin, &cmd_args)?;
    let ready = status_val
        .get("ready_for_gallery")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let scene_count = status_val
        .get("scenes")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let binary_blake3 = status_val
        .get("binary_blake3")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    if !ready || scene_count == 0 {
        let blocking: Vec<String> = status_val
            .get("blocking_scenes")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        let detail = if blocking.is_empty() {
            "no QA scenes recorded in vision ledger".to_string()
        } else {
            blocking.join(", ")
        };
        bail!(
            "disc_pack xdelta blocked by agy-vision anti-shortcut gate (project '{project_id}', binary {binary_blake3}): {detail}. Resolve Pending, Stale (rebuilt image), or Failed scenes via insert_qa_vision (or waive failed scenes); pass skip_vision_gate=true / --skip-vision-gate only for intermediate test patches."
        );
    }

    Ok(json!({
        "checked": true,
        "ready_for_gallery": true,
        "project_id": project_id,
        "binary_blake3": binary_blake3,
        "scene_count": scene_count,
        "agy_vision_bin": bin.to_string_lossy(),
    }))
}

fn build_run_scene_cmd_args(
    ledger: &Path,
    manifest_abs: &Path,
    diag_dir: &Path,
    run_profile: &str,
    exec_command: &[String],
) -> Vec<String> {
    let mut cmd_args = vec![
        "run-scene".to_string(),
        "--ledger".into(),
        abs_clean(ledger).to_string_lossy().into_owned(),
        "--manifest".into(),
        manifest_abs.to_string_lossy().into_owned(),
        "--out-dir".into(),
        abs_clean(diag_dir).to_string_lossy().into_owned(),
        "--profile".into(),
        run_profile.to_string(),
    ];
    if !exec_command.is_empty() {
        cmd_args.push("--exec".into());
        cmd_args.extend(exec_command.iter().cloned());
    }
    cmd_args
}

pub fn op_insert_qa_vision(args: InsertQaVisionArgs) -> Result<Value> {
    let profile_opt = args.project_dir.as_deref().and_then(load_optional_profile);
    let disc_prof = profile_opt.as_ref().and_then(|p| p.disc.as_ref());
    let bin = resolve_agy_vision_bin(args.agy_vision_bin.as_deref(), disc_prof);

    match args.action.as_str() {
        "ocr_status" => {
            let mut cmd_args = vec!["ocr-status".to_string()];
            let default_ocr = gt_ocr::default_ocr_models_dir();
            let models_dir = resolve_optional_input_dir(
                args.ocr_models_dir.as_deref(),
                Some(default_ocr.as_path()),
                "ocr_models_dir",
            )?;
            if let Some(dir) = models_dir {
                cmd_args.push("--ocr-models-dir".into());
                cmd_args.push(abs_clean(&dir).to_string_lossy().into_owned());
            }
            let (_ok, val) = run_agy_vision_json(&bin, &cmd_args)?;
            Ok(val)
        }
        "plan" => {
            let pdir = require_project_dir(&args)?;
            let lang = resolve_target_lang(&args)?;
            let artifacts = discover_project_artifacts(pdir, lang);
            // Validate explicit optional inputs before invoking plan-l10n (which writes to ledger).
            let _ = resolve_optional_input_file(
                args.font_atlas_path.as_deref(),
                artifacts.font_atlas_path.as_deref(),
                "font_atlas_path",
            )?;
            let _ = resolve_optional_input_file(
                args.font_widths_path.as_deref(),
                artifacts.font_widths_path.as_deref(),
                "font_widths_path",
            )?;
            let _ = resolve_source_glyph_sheets(
                &args.source_glyph_sheets,
                &artifacts.source_glyph_sheets,
            )?;
            let _ = resolve_optional_input_file(
                args.fmv_manifest_path.as_deref(),
                artifacts.fmv_manifest_path.as_deref(),
                "fmv_manifest_path",
            )?;
            let _ = resolve_optional_input_dir(
                args.ocr_models_dir.as_deref(),
                artifacts.ocr_models_dir.as_deref(),
                "ocr_models_dir",
            )?;
            let prepared = args
                .prepared_json_path
                .clone()
                .or_else(|| artifacts.prepared_json_path.clone())
                .ok_or_else(|| {
                    anyhow!(
                        "prepared_{lang}.json not found in {} (run insert_prepare for '{lang}' first)",
                        insertion_dir(pdir).display()
                    )
                })?;
            if !prepared.is_file() {
                bail!(
                    "prepared JSON not found at {} (run insert_prepare first)",
                    prepared.display()
                );
            }
            if args.binary_path.is_none()
                && args
                    .binary_blake3
                    .as_deref()
                    .map(str::trim)
                    .is_none_or(str::is_empty)
            {
                bail!(
                    "insert_qa_vision plan requires binary_path (rebuilt ISO/BIN or game executable) or binary_blake3"
                );
            }
            if let Some(ref bp) = args.binary_path
                && !bp.is_file()
            {
                bail!("binary_path not found: {}", bp.display());
            }

            let project_id = resolve_project_id(pdir, args.project_id.as_deref());
            let ledger = args
                .ledger_path
                .clone()
                .unwrap_or_else(|| default_vision_ledger_path(pdir));
            if let Some(parent) = ledger.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let out_dir = args
                .out_dir
                .clone()
                .unwrap_or_else(|| default_vision_dir(pdir).join(format!("plan_{lang}")));
            fs::create_dir_all(&out_dir)?;

            let max_samples = args.max_samples.unwrap_or(24).max(1);
            let mut cmd_args = vec![
                "plan-l10n".to_string(),
                "--ledger".into(),
                abs_clean(&ledger).to_string_lossy().into_owned(),
                "--project".into(),
                project_id,
                "--prepared-json".into(),
                abs_clean(&prepared).to_string_lossy().into_owned(),
                "--target-lang".into(),
                lang.to_string(),
                "--out-dir".into(),
                abs_clean(&out_dir).to_string_lossy().into_owned(),
                "--max-samples".into(),
                max_samples.to_string(),
            ];
            if let Some(ref bp) = args.binary_path {
                cmd_args.push("--binary-path".into());
                cmd_args.push(abs_clean(bp).to_string_lossy().into_owned());
            }
            if let Some(ref hash) = args.binary_blake3
                && !hash.trim().is_empty()
            {
                cmd_args.push("--binary-blake3".into());
                cmd_args.push(hash.trim().to_string());
            }
            if !args.register_in_ledger {
                cmd_args.push("--no-register".into());
            }

            let (_ok, mut plan_val) = run_agy_vision_json(&bin, &cmd_args)?;
            postprocess_plan_manifests(&mut plan_val, &out_dir, &artifacts, &args)?;
            Ok(plan_val)
        }
        "check" => {
            if args.manifest_path.is_none() && args.image_path.is_none() {
                bail!("insert_qa_vision check requires manifest_path or image_path");
            }
            let mut cmd_args = vec!["check-l10n".to_string()];
            let pdir_opt = args.project_dir.as_deref();
            let lang = resolve_target_lang(&args)?;
            let artifacts = pdir_opt.map(|p| discover_project_artifacts(p, lang));

            if let Some(ref mp) = args.manifest_path {
                if !mp.is_file() {
                    bail!("manifest_path not found: {}", mp.display());
                }
                cmd_args.push("--manifest".into());
                cmd_args.push(abs_clean(mp).to_string_lossy().into_owned());
                let out_dir = args
                    .out_dir
                    .clone()
                    .or_else(|| pdir_opt.map(|p| default_vision_dir(p).join("diag")));
                if let Some(od) = out_dir {
                    fs::create_dir_all(&od)?;
                    cmd_args.push("--out-dir".into());
                    cmd_args.push(abs_clean(&od).to_string_lossy().into_owned());
                }
            } else if let Some(ref img) = args.image_path {
                if !img.is_file() {
                    bail!("image_path not found: {}", img.display());
                }
                cmd_args.push("--image".into());
                cmd_args.push(abs_clean(img).to_string_lossy().into_owned());

                let prepared = resolve_optional_input_file(
                    args.prepared_json_path.as_deref(),
                    artifacts
                        .as_ref()
                        .and_then(|a| a.prepared_json_path.as_deref()),
                    "prepared_json_path",
                )?;
                let explicit_lang = args
                    .target_lang
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if explicit_lang.is_some() || prepared.is_some() {
                    cmd_args.push("--target-lang".into());
                    cmd_args.push(lang.to_string());
                }
                if let Some(ref sl) = args.source_lang {
                    cmd_args.push("--source-lang".into());
                    cmd_args.push(sl.clone());
                } else if let Some(sl) = artifacts
                    .as_ref()
                    .and_then(|a| a.profile.as_ref())
                    .map(|p| p.game.source_lang.as_str())
                    .filter(|s| !s.is_empty())
                {
                    cmd_args.push("--source-lang".into());
                    cmd_args.push(sl.to_string());
                }
                if let Some(ref pp) = prepared {
                    cmd_args.push("--prepared-json".into());
                    cmd_args.push(abs_clean(pp).to_string_lossy().into_owned());
                }
                if let Some(ref sid) = args.scene_id {
                    cmd_args.push("--scene-id".into());
                    cmd_args.push(sid.clone());
                }
                if let Some(ref lid) = args.line_id {
                    cmd_args.push("--line-id".into());
                    cmd_args.push(lid.clone());
                }
                if let Some(pi) = args.page_index {
                    cmd_args.push("--page-index".into());
                    cmd_args.push(pi.to_string());
                }
                if let Some(ref exp) = args.expected_text {
                    cmd_args.push("--expected-text".into());
                    cmd_args.push(exp.clone());
                }
                if let Some(ref src) = args.source_text {
                    cmd_args.push("--source-text".into());
                    cmd_args.push(src.clone());
                }
                if let Some([x, y, w, h]) = args.roi {
                    cmd_args.push("--roi".into());
                    cmd_args.push(format!("{x},{y},{w},{h}"));
                }
                if let Some(inset) = args.border_inset_px {
                    cmd_args.push("--border-inset-px".into());
                    cmd_args.push(inset.to_string());
                }
                if let Some(ref role) = args.role {
                    cmd_args.push("--role".into());
                    cmd_args.push(role.clone());
                }
                if let Some(ref mode) = args
                    .platform_alpha_mode
                    .clone()
                    .or_else(|| artifacts.as_ref().and_then(|a| a.platform_alpha_mode.clone()))
                {
                    cmd_args.push("--alpha-mode".into());
                    cmd_args.push(mode.clone());
                }
                if let Some(ref ref_u) = args.reference_untranslated_path {
                    if !ref_u.is_file() {
                        bail!("reference_untranslated_path not found: {}", ref_u.display());
                    }
                    cmd_args.push("--reference-untranslated".into());
                    cmd_args.push(abs_clean(ref_u).to_string_lossy().into_owned());
                }
                if let Some(ref fa) = resolve_optional_input_file(
                    args.font_atlas_path.as_deref(),
                    artifacts.as_ref().and_then(|a| a.font_atlas_path.as_deref()),
                    "font_atlas_path",
                )? {
                    cmd_args.push("--font-atlas".into());
                    cmd_args.push(abs_clean(fa).to_string_lossy().into_owned());
                }
                if let Some(ref fw) = resolve_optional_input_file(
                    args.font_widths_path.as_deref(),
                    artifacts
                        .as_ref()
                        .and_then(|a| a.font_widths_path.as_deref()),
                    "font_widths_path",
                )? {
                    cmd_args.push("--font-widths".into());
                    cmd_args.push(abs_clean(fw).to_string_lossy().into_owned());
                }
                let discovered_sheets = artifacts
                    .as_ref()
                    .map(|a| a.source_glyph_sheets.as_slice())
                    .unwrap_or(&[]);
                for sh in resolve_source_glyph_sheets(&args.source_glyph_sheets, discovered_sheets)?
                {
                    cmd_args.push("--source-glyph-sheet".into());
                    cmd_args.push(abs_clean(&sh).to_string_lossy().into_owned());
                }
                if let Some(ref fmv) = resolve_optional_input_file(
                    args.fmv_manifest_path.as_deref(),
                    artifacts
                        .as_ref()
                        .and_then(|a| a.fmv_manifest_path.as_deref()),
                    "fmv_manifest_path",
                )? {
                    cmd_args.push("--fmv-manifest".into());
                    cmd_args.push(abs_clean(fmv).to_string_lossy().into_owned());
                }
                if let Some(ref wav) = args.audio_wav_path {
                    if !wav.is_file() {
                        bail!("audio_wav_path not found: {}", wav.display());
                    }
                    cmd_args.push("--audio-wav".into());
                    cmd_args.push(abs_clean(wav).to_string_lossy().into_owned());
                }
                if let Some(ms) = args.audio_time_ms {
                    cmd_args.push("--audio-time-ms".into());
                    cmd_args.push(ms.to_string());
                }
                let allow_e = args.allow_eastern_chars.clone().or_else(|| {
                    artifacts
                        .as_ref()
                        .filter(|a| !a.allow_eastern_chars.is_empty())
                        .map(|a| a.allow_eastern_chars.iter().collect())
                });
                if let Some(ae) = allow_e
                    && !ae.is_empty()
                {
                    cmd_args.push("--allow-eastern".into());
                    cmd_args.push(ae);
                }
                if !args.enable_paddle_ocr {
                    cmd_args.push("--no-paddle-ocr".into());
                }
                if let Some(ref odir) = resolve_optional_input_dir(
                    args.ocr_models_dir.as_deref(),
                    artifacts.as_ref().and_then(|a| a.ocr_models_dir.as_deref()),
                    "ocr_models_dir",
                )? {
                    cmd_args.push("--ocr-models-dir".into());
                    cmd_args.push(abs_clean(odir).to_string_lossy().into_owned());
                }
                let out_dir = args
                    .out_dir
                    .clone()
                    .or_else(|| pdir_opt.map(|p| default_vision_dir(p).join("diag")));
                if let Some(od) = out_dir {
                    fs::create_dir_all(&od)?;
                    cmd_args.push("--out-dir".into());
                    cmd_args.push(abs_clean(&od).to_string_lossy().into_owned());
                }
            }

            let (_passed, val) = run_agy_vision_json(&bin, &cmd_args)?;
            Ok(val)
        }
        "run_scene" => {
            let pdir = require_project_dir(&args)?;
            let manifest = match args.manifest_path {
                Some(ref mp) => mp.clone(),
                None => {
                    let qa_id = args.qa_scene_id.as_deref().ok_or_else(|| {
                        anyhow!("insert_qa_vision run_scene requires manifest_path or qa_scene_id")
                    })?;
                    find_scaffold_manifest(pdir, qa_id, args.target_lang.as_deref())?
                }
            };
            if !manifest.is_file() {
                bail!("manifest not found: {}", manifest.display());
            }

            if let Some(ref img) = args.image_path
                && !img.is_file()
            {
                bail!("image_path not found: {}", img.display());
            }
            if let Some(ref rpath) = args.reference_untranslated_path
                && !rpath.is_file()
            {
                bail!("reference_untranslated_path not found: {}", rpath.display());
            }

            if args.image_path.is_some()
                || args.roi.is_some()
                || args.reference_untranslated_path.is_some()
                || !args.enable_paddle_ocr
            {
                let raw = fs::read_to_string(&manifest)?;
                let mut mval: Value = serde_json::from_str(&raw)?;
                if let Some(ref img) = args.image_path {
                    mval["frames"] = json!([{
                        "frame_index": 0,
                        "buffers": {
                            "final": abs_clean(img).to_string_lossy().into_owned()
                        }
                    }]);
                }
                if let Some(roi) = args.roi
                    && let Some(boxes) = mval
                        .pointer_mut("/l10n/expected_boxes")
                        .and_then(Value::as_array_mut)
                    && let Some(first) = boxes.first_mut()
                    && let Some(obj) = first.as_object_mut()
                {
                    obj.insert("roi".into(), json!(roi));
                }
                if let Some(ref rpath) = args.reference_untranslated_path
                    && let Some(l10n) = mval.get_mut("l10n").and_then(Value::as_object_mut)
                {
                    l10n.insert(
                        "reference_untranslated_path".into(),
                        json!(abs_clean(rpath).to_string_lossy().into_owned()),
                    );
                }
                if !args.enable_paddle_ocr
                    && let Some(l10n) = mval.get_mut("l10n").and_then(Value::as_object_mut)
                {
                    l10n.insert("enable_paddle_ocr".into(), json!(false));
                }
                let formatted = serde_json::to_string_pretty(&mval)? + "\n";
                atomic_write(&manifest, formatted.as_bytes())?;
            }

            let ledger = args
                .ledger_path
                .clone()
                .unwrap_or_else(|| default_vision_ledger_path(pdir));
            if let Some(parent) = ledger.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let diag_dir = args
                .out_dir
                .clone()
                .unwrap_or_else(|| default_vision_dir(pdir).join("diag"));
            fs::create_dir_all(&diag_dir)?;
            let manifest_abs = abs_clean(&manifest);
            let run_profile =
                resolve_run_profile(args.profile.as_deref(), std::slice::from_ref(&manifest_abs));

            let cmd_args = build_run_scene_cmd_args(
                &ledger,
                &manifest_abs,
                &diag_dir,
                &run_profile,
                &args.exec_command,
            );

            let (_passed, val) = run_agy_vision_json(&bin, &cmd_args)?;
            Ok(val)
        }
        "run_batch" => {
            let pdir = require_project_dir(&args)?;
            let manifests: Vec<PathBuf> = if !args.manifests.is_empty() {
                args.manifests.clone()
            } else {
                let found = discover_ready_batch_manifests(pdir, args.target_lang.as_deref())?;
                if found.is_empty() {
                    bail!(
                        "no planned manifest with linked frames found in {} (link a capture first via run_scene with image_path, or pass manifests=[...])",
                        default_vision_dir(pdir).display()
                    );
                }
                found
            };
            for m in &manifests {
                if !m.is_file() {
                    bail!("manifest not found: {}", m.display());
                }
            }
            let ledger = args
                .ledger_path
                .clone()
                .unwrap_or_else(|| default_vision_ledger_path(pdir));
            if let Some(parent) = ledger.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let diag_dir = args
                .out_dir
                .clone()
                .unwrap_or_else(|| default_vision_dir(pdir).join("diag"));
            fs::create_dir_all(&diag_dir)?;
            let manifests_abs: Vec<PathBuf> = manifests.iter().map(|m| abs_clean(m)).collect();
            let run_profile = resolve_run_profile(args.profile.as_deref(), &manifests_abs);

            let mut cmd_args = vec![
                "run-batch".to_string(),
                "--ledger".into(),
                abs_clean(&ledger).to_string_lossy().into_owned(),
            ];
            for mp in &manifests_abs {
                cmd_args.push("--manifest".into());
                cmd_args.push(mp.to_string_lossy().into_owned());
            }
            cmd_args.push("--out-dir".into());
            cmd_args.push(abs_clean(&diag_dir).to_string_lossy().into_owned());
            cmd_args.push("--profile".into());
            cmd_args.push(run_profile);

            let (_passed, val) = run_agy_vision_json(&bin, &cmd_args)?;
            Ok(val)
        }
        "status" => {
            let pdir = require_project_dir(&args)?;
            let ledger = args
                .ledger_path
                .clone()
                .unwrap_or_else(|| default_vision_ledger_path(pdir));
            if !ledger.is_file() {
                bail!(
                    "vision ledger not found at {} (run insert_qa_vision action=\"plan\" first)",
                    ledger.display()
                );
            }
            let project_id = resolve_project_id(pdir, args.project_id.as_deref());
            let mut cmd_args = vec![
                "suite-status".to_string(),
                "--ledger".into(),
                abs_clean(&ledger).to_string_lossy().into_owned(),
                "--project".into(),
                project_id,
            ];
            if let Some(ref bp) = args.binary_path {
                cmd_args.push("--binary-path".into());
                cmd_args.push(abs_clean(bp).to_string_lossy().into_owned());
            }
            let (_ready, val) = run_agy_vision_json(&bin, &cmd_args)?;
            Ok(val)
        }
        "waive" => {
            let pdir = require_project_dir(&args)?;
            let qa_id = args
                .qa_scene_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow!("insert_qa_vision waive requires qa_scene_id"))?;
            let reason = args
                .reason
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow!("insert_qa_vision waive requires reason"))?;
            let waived_by = args
                .waived_by
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("user");
            let ledger = args
                .ledger_path
                .clone()
                .unwrap_or_else(|| default_vision_ledger_path(pdir));
            if !ledger.is_file() {
                bail!(
                    "vision ledger not found at {} (run insert_qa_vision action=\"plan\" first)",
                    ledger.display()
                );
            }
            let project_id = resolve_project_id(pdir, args.project_id.as_deref());
            let cmd_args = vec![
                "waive-scene".to_string(),
                "--ledger".into(),
                abs_clean(&ledger).to_string_lossy().into_owned(),
                "--project".into(),
                project_id,
                "--scene".into(),
                qa_id.to_string(),
                "--reason".into(),
                reason.to_string(),
                "--waived-by".into(),
                waived_by.to_string(),
            ];
            let (_ok, val) = run_agy_vision_json(&bin, &cmd_args)?;
            Ok(val)
        }
        "gallery" => {
            let pdir = require_project_dir(&args)?;
            let ledger = args
                .ledger_path
                .clone()
                .unwrap_or_else(|| default_vision_ledger_path(pdir));
            if !ledger.is_file() {
                bail!(
                    "vision ledger not found at {} (run insert_qa_vision action=\"plan\" first)",
                    ledger.display()
                );
            }
            let project_id = resolve_project_id(pdir, args.project_id.as_deref());
            let gallery_html = if let Some(ref gp) = args.gallery_path {
                gp.clone()
            } else if let Some(ref od) = args.out_dir {
                if od
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("html"))
                {
                    od.clone()
                } else {
                    od.join("gallery.html")
                }
            } else {
                default_vision_dir(pdir).join("gallery.html")
            };
            if let Some(parent) = gallery_html.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let mut cmd_args = vec![
                "build-gallery".to_string(),
                "--ledger".into(),
                abs_clean(&ledger).to_string_lossy().into_owned(),
                "--project".into(),
                project_id,
                "--output".into(),
                abs_clean(&gallery_html).to_string_lossy().into_owned(),
            ];
            if let Some(ref bp) = args.binary_path {
                cmd_args.push("--binary-path".into());
                cmd_args.push(abs_clean(bp).to_string_lossy().into_owned());
            }
            let (_ok, val) = run_agy_vision_json(&bin, &cmd_args)?;
            Ok(val)
        }
        other => bail!(
            "unknown insert_qa_vision action '{other}'; expected plan|check|run_scene|run_batch|status|waive|gallery|ocr_status"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::FileTimes;
    use tempfile::tempdir;

    #[test]
    fn pick_newest_existing_prefers_freshest_mtime() {
        let tmp = tempdir().unwrap();
        let old_p = tmp.path().join("old.exe");
        let new_p = tmp.path().join("new.exe");
        fs::write(&old_p, b"old").unwrap();
        fs::write(&new_p, b"new").unwrap();

        let t_old = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let t_new = UNIX_EPOCH + Duration::from_secs(1_800_000_000);
        fs::File::options()
            .write(true)
            .open(&old_p)
            .unwrap()
            .set_times(FileTimes::new().set_modified(t_old))
            .unwrap();
        fs::File::options()
            .write(true)
            .open(&new_p)
            .unwrap()
            .set_times(FileTimes::new().set_modified(t_new))
            .unwrap();

        let missing = tmp.path().join("missing.exe");
        let chosen = pick_newest_existing(&[old_p.clone(), missing, new_p.clone()]).unwrap();
        assert_eq!(chosen, new_p);
    }

    #[test]
    fn resolve_agy_vision_bin_respects_priority_and_disc_profile() {
        let explicit = PathBuf::from("C:/custom/agy-vision.exe");
        let dp = DiscProfile {
            agy_vision_bin: Some("C:/profile/agy-vision.exe".into()),
            ..Default::default()
        };
        assert_eq!(
            resolve_agy_vision_bin(Some(&explicit), Some(&dp)),
            explicit
        );
        // Only fall back to DiscProfile when AGY_VISION_BIN is absent/invalid.
        if std::env::var_os("AGY_VISION_BIN").is_none() {
            assert_eq!(
                resolve_agy_vision_bin(None, Some(&dp)),
                PathBuf::from("C:/profile/agy-vision.exe")
            );
        }
    }

    #[test]
    fn run_scene_exec_emits_single_flag_for_multiple_args() {
        let cmd = build_run_scene_cmd_args(
            Path::new("qa_ledger.redb"),
            Path::new("manifest.json"),
            Path::new("diag"),
            "l10n",
            &["python".into(), "script.py".into(), "--fast".into()],
        );
        let exec_positions: Vec<usize> = cmd
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (a == "--exec").then_some(i))
            .collect();
        assert_eq!(exec_positions.len(), 1, "{cmd:?}");
        let idx = exec_positions[0];
        assert_eq!(&cmd[idx + 1..], ["python", "script.py", "--fast"]);
    }

    #[test]
    fn check_rejects_missing_explicit_paths_instead_of_dropping() {
        let tmp = tempdir().unwrap();
        let img = tmp.path().join("shot.png");
        fs::write(&img, b"fake").unwrap();

        let cases: Vec<(&str, InsertQaVisionArgs)> = vec![
            (
                "prepared_json_path",
                InsertQaVisionArgs {
                    action: "check".into(),
                    image_path: Some(img.clone()),
                    prepared_json_path: Some(tmp.path().join("missing_prepared.json")),
                    ..Default::default()
                },
            ),
            (
                "font_atlas_path",
                InsertQaVisionArgs {
                    action: "check".into(),
                    image_path: Some(img.clone()),
                    font_atlas_path: Some(tmp.path().join("missing_atlas.png")),
                    ..Default::default()
                },
            ),
            (
                "font_widths_path",
                InsertQaVisionArgs {
                    action: "check".into(),
                    image_path: Some(img.clone()),
                    font_widths_path: Some(tmp.path().join("missing_widths.json")),
                    ..Default::default()
                },
            ),
            (
                "fmv_manifest_path",
                InsertQaVisionArgs {
                    action: "check".into(),
                    image_path: Some(img.clone()),
                    fmv_manifest_path: Some(tmp.path().join("missing_fmv.json")),
                    ..Default::default()
                },
            ),
            (
                "ocr_models_dir",
                InsertQaVisionArgs {
                    action: "check".into(),
                    image_path: Some(img.clone()),
                    ocr_models_dir: Some(tmp.path().join("missing_ocr_dir")),
                    ..Default::default()
                },
            ),
        ];
        for (label, args) in cases {
            let err = op_insert_qa_vision(args).expect_err(label);
            assert!(
                err.to_string().contains("not found"),
                "{label}: unexpected error {err}"
            );
        }
    }

    #[test]
    fn target_lang_rejects_path_traversal() {
        let tmp = tempdir().unwrap();
        let img = tmp.path().join("shot.png");
        fs::write(&img, b"fake").unwrap();

        for bad in ["../escape", "pt/BR", r"pt\BR", ".."] {
            let err_check = op_insert_qa_vision(InsertQaVisionArgs {
                action: "check".into(),
                project_dir: Some(tmp.path().to_path_buf()),
                target_lang: Some(bad.into()),
                image_path: Some(img.clone()),
                ..Default::default()
            })
            .unwrap_err();
            assert!(err_check.to_string().contains("unsafe target_lang"), "{bad}: {err_check}");

            let err_find = find_scaffold_manifest(tmp.path(), "s1", Some(bad)).unwrap_err();
            assert!(err_find.to_string().contains("unsafe target_lang"), "{bad}: {err_find}");

            let err_batch = discover_ready_batch_manifests(tmp.path(), Some(bad)).unwrap_err();
            assert!(err_batch.to_string().contains("unsafe target_lang"), "{bad}: {err_batch}");
        }
    }

    #[test]
    fn run_scene_rejects_missing_reference_untranslated_before_writing_manifest() {
        let tmp = tempdir().unwrap();
        let manifest = tmp.path().join("manifest.json");
        let original = "{\n  \"l10n\": { \"expected_boxes\": [] }\n}\n";
        fs::write(&manifest, original).unwrap();

        let err = op_insert_qa_vision(InsertQaVisionArgs {
            action: "run_scene".into(),
            project_dir: Some(tmp.path().to_path_buf()),
            manifest_path: Some(manifest.clone()),
            reference_untranslated_path: Some(tmp.path().join("does_not_exist.png")),
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.to_string().contains("reference_untranslated_path not found"));
        assert_eq!(fs::read_to_string(&manifest).unwrap(), original);
    }

    #[test]
    fn resolve_project_id_uses_real_folder_name_for_dot_path() {
        let tmp = tempdir().unwrap();
        let dot_path = tmp.path().join("my_game_proj").join(".");
        fs::create_dir_all(tmp.path().join("my_game_proj")).unwrap();
        assert_eq!(resolve_project_id(&dot_path, None), "my_game_proj");
        assert_ne!(resolve_project_id(Path::new("."), None), "gametrans_project");
    }
}
