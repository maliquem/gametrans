use crate::ops::project_db_path;
use anyhow::{Context, Result, anyhow};
use gt_core::{ProjectDb, TargetLang};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

const WORKER_PY: &str = include_str!("../../../templates/fmv_align_worker.py");
const REVIEW_HTML: &str = include_str!("../../../templates/fmv_review.html");

fn default_fps() -> f64 {
    15.0
}
fn default_width() -> u32 {
    320
}
fn default_height() -> u32 {
    192
}
fn default_scene_prefix() -> String {
    "fmv_".into()
}
fn default_sync_status() -> String {
    "unaligned".into()
}
fn default_lang() -> String {
    "ja".into()
}
fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FmvCue {
    #[serde(default)]
    pub line_id: String,
    #[serde(default)]
    pub speaker: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ref_text: String,
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub end: f64,
    #[serde(default)]
    pub old_start: f64,
    #[serde(default)]
    pub old_end: f64,
    #[serde(default, skip_serializing_if = "is_false")]
    pub skip: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pk_vad: Option<f64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub src: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FmvEntry {
    pub slug: String,
    #[serde(default)]
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disc: Option<u32>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub media_path: String,
    pub audio_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_audio_path: Option<String>,
    #[serde(default = "default_fps")]
    pub fps: f64,
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default)]
    pub total_frames: u32,
    pub duration_sec: f64,
    #[serde(default)]
    pub cues: Vec<FmvCue>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FmvManifest {
    #[serde(default = "default_scene_prefix")]
    pub scene_prefix: String,
    #[serde(default = "default_lang")]
    pub source_lang: String,
    #[serde(default = "default_sync_status")]
    pub sync_status: String,
    #[serde(default)]
    pub approved: bool,
    pub fmvs: Vec<FmvEntry>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FmvCueEdit {
    pub start: Option<f64>,
    pub end: Option<f64>,
    pub skip: Option<bool>,
    pub note: Option<String>,
}

pub struct FmvAlignOptions {
    pub mode: String,
    pub model: String,
    pub slugs: Option<String>,
    pub blocks_path: Option<PathBuf>,
    pub python_bin: Option<PathBuf>,
    pub use_demucs: bool,
    pub pad_before: f64,
    pub pad_after: f64,
    pub min_gap_frames: u32,
    pub slice_suspects: bool,
    pub setup_venv: bool,
}

fn fmv_dir(project_dir: &Path) -> PathBuf {
    project_dir.join(".gametrans").join("fmv")
}

fn manifest_path(project_dir: &Path) -> PathBuf {
    fmv_dir(project_dir).join("manifest.json")
}

pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        "{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("out")
    ));
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn default_venv_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(base) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(base).join("gametrans").join("audio_venv");
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("gametrans")
            .join("audio_venv");
    }
    PathBuf::from(".gametrans_audio_venv")
}

fn venv_python(venv_dir: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        venv_dir.join("Scripts").join("python.exe")
    }
    #[cfg(not(windows))]
    {
        venv_dir.join("bin").join("python")
    }
}

pub fn resolve_audio_python(explicit: Option<&Path>) -> (PathBuf, bool, String) {
    let default_v = default_venv_dir();
    let default_py = venv_python(&default_v);
    let setup_cmd = format!(
        "python -m venv \"{}\" && \"{}\" -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 && \"{}\" -m pip install stable-ts demucs soundfile",
        default_v.display(),
        default_py.display(),
        default_py.display(),
    );
    if let Some(p) = explicit {
        return (p.to_path_buf(), p.is_file(), setup_cmd);
    }
    if let Ok(env_p) = std::env::var("GAMETRANS_AUDIO_PYTHON")
        && !env_p.trim().is_empty()
    {
        let pb = PathBuf::from(env_p.trim());
        return (pb.clone(), pb.is_file(), setup_cmd);
    }
    let exists = default_py.is_file();
    (default_py, exists, setup_cmd)
}

fn ensure_worker_script(dir: &Path) -> Result<PathBuf> {
    let wp = dir.join("fmv_align_worker.py");
    atomic_write(&wp, WORKER_PY.as_bytes())?;
    Ok(wp)
}

fn load_manifest(project_dir: &Path) -> Result<FmvManifest> {
    let p = manifest_path(project_dir);
    let raw = fs::read_to_string(&p)
        .with_context(|| format!("missing FMV manifest at {} (run fmv_init first)", p.display()))?;
    serde_json::from_str(&raw).context("failed to parse .gametrans/fmv/manifest.json")
}

fn save_manifest(project_dir: &Path, m: &FmvManifest, backup_prev: bool) -> Result<PathBuf> {
    let p = manifest_path(project_dir);
    if backup_prev && p.exists() {
        let _ = fs::copy(&p, fmv_dir(project_dir).join("manifest.prev.json"));
    }
    let body = serde_json::to_string_pretty(m)? + "\n";
    atomic_write(&p, body.as_bytes())?;
    Ok(p)
}

fn is_safe_id(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

fn max_frame(f: &FmvEntry) -> u32 {
    if f.total_frames > 0 {
        f.total_frames - 1
    } else {
        ((f.duration_sec * f.fps).round().max(1.0) as u32) - 1
    }
}

fn stderr_tail(bytes: &[u8], lines: usize) -> String {
    let s = String::from_utf8_lossy(bytes);
    s.lines()
        .rev()
        .take(lines)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n")
}

fn frame_of(sec: f64, fps: f64, max_frame: u32) -> u32 {
    let f = (sec * fps).round();
    if f <= 0.0 {
        0
    } else {
        (f as u32).min(max_frame)
    }
}

fn format_srt_time(sec: f64) -> String {
    let total_ms = (sec.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let s = (total_ms / 1000) % 60;
    let m = (total_ms / 60_000) % 60;
    let h = total_ms / 3_600_000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn is_lossless_audio(path: &str) -> bool {
    matches!(
        Path::new(path)
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("wav" | "flac" | "aif" | "aiff")
    )
}

fn audio_url_for_html(html_dir: &Path, audio_path: &str) -> String {
    let target = Path::new(audio_path);
    let abs_dir = fs::canonicalize(html_dir).unwrap_or_else(|_| html_dir.to_path_buf());
    let abs_tgt = fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
    // Strip Windows extended-length prefix \\?\ before building browser relative/file URLs.
    let strip_unc = |p: PathBuf| -> PathBuf {
        let s = p.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            PathBuf::from(rest)
        } else {
            p
        }
    };
    let a = strip_unc(abs_dir);
    let b = strip_unc(abs_tgt);
    let ac: Vec<Component<'_>> = a.components().collect();
    let bc: Vec<Component<'_>> = b.components().collect();
    let encode_seg = |s: &str| {
        s.replace('%', "%25")
            .replace(' ', "%20")
            .replace('#', "%23")
            .replace('?', "%3F")
    };
    if ac.first() == bc.first() && !ac.is_empty() {
        let mut common = 0;
        while common < ac.len() && common < bc.len() && ac[common] == bc[common] {
            common += 1;
        }
        let mut parts = Vec::new();
        for _ in common..ac.len() {
            parts.push("..".to_string());
        }
        for comp in &bc[common..] {
            parts.push(encode_seg(&comp.as_os_str().to_string_lossy()));
        }
        if !parts.is_empty() {
            return parts.join("/");
        }
    }
    let raw = b.to_string_lossy().replace('\\', "/");
    let encoded: String = raw
        .split('/')
        .enumerate()
        .map(|(i, seg)| {
            if i == 0 && seg.ends_with(':') {
                seg.to_string()
            } else {
                encode_seg(seg)
            }
        })
        .collect::<Vec<_>>()
        .join("/");
    if encoded.starts_with('/') {
        format!("file://{encoded}")
    } else {
        format!("file:///{encoded}")
    }
}

type DbTranslations = (
    String,
    String,
    Vec<TargetLang>,
    BTreeMap<(String, String, String), String>,
);

fn load_db_translations(project_dir: &Path) -> Result<DbTranslations> {
    let db_p = project_db_path(project_dir);
    if !db_p.exists() {
        return Ok(("fmv".into(), "gametrans".into(), vec![], BTreeMap::new()));
    }
    let db = ProjectDb::open(&db_p)
        .with_context(|| format!("failed to open {} for FMV translations", db_p.display()))?;
    let meta = db.get_meta().context("failed to read project metadata")?;
    let mut map = BTreeMap::new();
    for &lang in &meta.target_langs {
        for sc in db.list_scenes()? {
            if let Some(s2) = db.get_step2(&sc.id, lang)? {
                for (lid, txt) in s2.lines {
                    map.insert((sc.id.clone(), lang.as_str().to_string(), lid), txt);
                }
            }
        }
    }
    Ok((meta.slug, meta.name, meta.target_langs, map))
}

fn validate_active_cues(m: &FmvManifest, require_non_empty_span: bool) -> (usize, usize, Vec<String>) {
    let mut active = 0usize;
    let mut skipped = 0usize;
    let mut errors = Vec::new();
    for f in &m.fmvs {
        let max_f = max_frame(f);
        let mut prev_end = -1.0_f64;
        let mut prev_ef: Option<u32> = None;
        for c in &f.cues {
            if c.skip {
                skipped += 1;
                continue;
            }
            active += 1;
            if !require_non_empty_span && c.start == 0.0 && c.end == 0.0 {
                continue;
            }
            if !c.start.is_finite()
                || !c.end.is_finite()
                || c.start < 0.0
                || c.end <= c.start
                || c.end > f.duration_sec + 0.05
            {
                errors.push(format!(
                    "{}: invalid span {:.2}..{:.2} (dur {:.2}s)",
                    c.line_id, c.start, c.end, f.duration_sec
                ));
                continue;
            }
            if c.start <= prev_end {
                errors.push(format!(
                    "{}: seconds overlap ({:.2} <= prev {:.2})",
                    c.line_id, c.start, prev_end
                ));
            }
            let sf = frame_of(c.start, f.fps, max_f);
            let ef = frame_of(c.end.min(f.duration_sec), f.fps, max_f);
            if ef < sf {
                errors.push(format!("{}: frame span inverted ({sf}..{ef})", c.line_id));
            }
            if let Some(pef) = prev_ef
                && sf <= pef
            {
                errors.push(format!(
                    "{}: frame overlap at {:.3} fps (start_frame {sf} <= prev end_frame {pef})",
                    c.line_id, f.fps
                ));
            }
            prev_end = c.end;
            prev_ef = Some(ef);
        }
    }
    (active, skipped, errors)
}

/// Register an FMV/Undub manifest under `<project_dir>/.gametrans/fmv/manifest.json`.
pub fn op_fmv_init(
    project_dir: &Path,
    mut fmvs: Vec<FmvEntry>,
    scene_prefix: Option<&str>,
    source_lang: Option<&str>,
) -> Result<Value> {
    if fmvs.is_empty() {
        return Err(anyhow!("fmvs list cannot be empty"));
    }
    let dir = fmv_dir(project_dir);
    fs::create_dir_all(&dir)?;

    let mut seen = BTreeSet::new();
    let mut seen_lids = BTreeSet::new();
    let mut warnings = Vec::new();
    let mut total_cues = 0usize;
    for f in &mut fmvs {
        if !is_safe_id(&f.slug) {
            return Err(anyhow!(
                "invalid FMV slug '{}' (use ASCII letters, digits, '_' or '-')",
                f.slug
            ));
        }
        if !seen.insert(f.slug.clone()) {
            return Err(anyhow!("duplicate FMV slug '{}'", f.slug));
        }
        if f.fps <= 0.0 || !f.fps.is_finite() {
            return Err(anyhow!("{}: fps must be > 0", f.slug));
        }
        if f.duration_sec <= 0.0 || !f.duration_sec.is_finite() {
            return Err(anyhow!("{}: duration_sec must be > 0", f.slug));
        }
        if !Path::new(&f.audio_path).is_file() {
            return Err(anyhow!("{}: audio_path not found: {}", f.slug, f.audio_path));
        }
        if !is_lossless_audio(&f.audio_path) {
            warnings.push(format!(
                "{}: '{}' não é WAV/FLAC; MP3 adiciona ~26 ms de atraso no preview HTML",
                f.slug, f.audio_path
            ));
        }
        if f.title.trim().is_empty() {
            f.title = f.slug.clone();
        }
        if f.total_frames == 0 {
            f.total_frames = (f.duration_sec * f.fps).round().max(1.0) as u32;
        }
        for (i, c) in f.cues.iter_mut().enumerate() {
            if c.line_id.trim().is_empty() {
                c.line_id = format!("FMV_{}_{:03}", f.slug.to_ascii_uppercase(), i + 1);
            } else if !is_safe_id(&c.line_id) {
                return Err(anyhow!(
                    "invalid line_id '{}' in '{}' (use ASCII letters, digits, '_' or '-')",
                    c.line_id,
                    f.slug
                ));
            }
            if !seen_lids.insert(c.line_id.clone()) {
                return Err(anyhow!("duplicate line_id '{}' across FMV manifest", c.line_id));
            }
            c.old_start = c.start;
            c.old_end = c.end;
            total_cues += 1;
        }
    }

    let manifest = FmvManifest {
        scene_prefix: scene_prefix.unwrap_or("fmv_").to_string(),
        source_lang: source_lang.unwrap_or("ja").to_string(),
        sync_status: "unaligned".into(),
        approved: false,
        fmvs,
    };
    let mp = save_manifest(project_dir, &manifest, true)?;
    let wp = ensure_worker_script(&dir)?;
    let (py_path, py_ok, setup_cmd) = resolve_audio_python(None);

    Ok(json!({
        "manifest_path": mp.to_string_lossy(),
        "worker_path": wp.to_string_lossy(),
        "fmv_count": manifest.fmvs.len(),
        "total_cues": total_cues,
        "warnings": warnings,
        "audio_python": py_path.to_string_lossy(),
        "audio_python_ready": py_ok,
        "setup_cmd": if py_ok { Value::Null } else { Value::String(setup_cmd) },
        "next_step": "Run fmv_align (never guess FMV timestamps directly with an LLM on full audio)."
    }))
}

fn run_quiet_cmd(prog: &Path, args: &[&str], label: &str) -> Result<()> {
    // Capture stdout/stderr and detach stdin so pip/venv output never corrupts MCP stdio JSON-RPC.
    let out = Command::new(prog)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("failed to run `{label}`"))?;
    if !out.status.success() {
        return Err(anyhow!(
            "`{label}` exited with {}:\n{}",
            out.status,
            stderr_tail(&out.stderr, 25)
        ));
    }
    Ok(())
}

fn setup_default_audio_venv() -> Result<PathBuf> {
    let vdir = default_venv_dir();
    if let Some(parent) = vdir.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let py = venv_python(&vdir);
    let vdir_s = vdir.to_string_lossy().into_owned();
    if !py.is_file() {
        run_quiet_cmd(Path::new("python"), &["-m", "venv", &vdir_s], "python -m venv")?;
    }
    run_quiet_cmd(
        &py,
        &[
            "-m", "pip", "install",
            "torch==2.6.0", "torchaudio==2.6.0",
            "--index-url", "https://download.pytorch.org/whl/cu124",
        ],
        "pip install torch",
    )?;
    run_quiet_cmd(
        &py,
        &["-m", "pip", "install", "stable-ts", "demucs", "soundfile"],
        "pip install stable-ts demucs soundfile",
    )?;
    Ok(py)
}

/// Run Demucs + Whisper + Silero VAD windowed forced alignment and merge timings into manifest.json.
pub fn op_fmv_align(project_dir: &Path, opts: &FmvAlignOptions) -> Result<Value> {
    if !matches!(opts.mode.as_str(), "separate" | "scan" | "align" | "all") {
        return Err(anyhow!("invalid mode '{}' (use separate|scan|align|all)", opts.mode));
    }
    let dir = fmv_dir(project_dir);
    let mut manifest = load_manifest(project_dir)?;
    let wp = ensure_worker_script(&dir)?;
    let mp = manifest_path(project_dir);

    let (mut py_path, mut py_ok, setup_cmd) = resolve_audio_python(opts.python_bin.as_deref());
    if !py_ok && opts.setup_venv {
        py_path = setup_default_audio_venv()?;
        py_ok = py_path.is_file();
    }
    if !py_ok {
        return Err(anyhow!(
            "audio venv Python not found at {} (set GAMETRANS_AUDIO_PYTHON, pass setup_venv=true, or run: {})",
            py_path.display(),
            setup_cmd
        ));
    }

    let work_dir = dir.join("work");
    let mut cmd = Command::new(&py_path);
    cmd.args([
        "-u",
        &wp.to_string_lossy(),
        "--manifest",
        &mp.to_string_lossy(),
        "--work-dir",
        &work_dir.to_string_lossy(),
        "--mode",
        &opts.mode,
        "--model",
        &opts.model,
        "--lang",
        &manifest.source_lang,
        "--pad-before",
        &opts.pad_before.to_string(),
        "--pad-after",
        &opts.pad_after.to_string(),
        "--min-gap-frames",
        &opts.min_gap_frames.to_string(),
    ]);
    if let Some(ref slugs) = opts.slugs
        && !slugs.trim().is_empty()
    {
        cmd.args(["--slugs", slugs]);
    }
    if let Some(ref bp) = opts.blocks_path {
        cmd.args(["--blocks", &bp.to_string_lossy()]);
    }
    if !opts.use_demucs {
        cmd.arg("--no-demucs");
    }
    if opts.slice_suspects {
        cmd.arg("--slice-suspects");
    }

    let out = cmd
        .stdin(Stdio::null())
        .output()
        .context("failed to spawn fmv_align_worker.py")?;
    if !out.status.success() {
        return Err(anyhow!(
            "fmv_align_worker failed ({}):\n{}",
            out.status,
            stderr_tail(&out.stderr, 25)
        ));
    }

    let worker_json: Value = serde_json::from_slice(&out.stdout).with_context(|| {
        format!(
            "worker returned invalid JSON: {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })?;

    if matches!(opts.mode.as_str(), "align" | "all") {
        let res_p = work_dir.join("align_result.json");
        let res_val: Value = serde_json::from_str(&fs::read_to_string(&res_p)?)?;
        let wanted: BTreeSet<String> = opts
            .slugs
            .as_deref()
            .unwrap_or("")
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        if let Some(fmv_map) = res_val.get("fmvs").and_then(|v| v.as_object()) {
            for f in &mut manifest.fmvs {
                if !wanted.is_empty() && !wanted.contains(&f.slug) {
                    continue;
                }
                let Some(al_entry) = fmv_map.get(&f.slug) else {
                    continue;
                };
                let Some(al_cues) = al_entry.get("cues").and_then(|v| v.as_array()) else {
                    continue;
                };
                if f.cues.is_empty() {
                    for ac in al_cues {
                        f.cues.push(serde_json::from_value(ac.clone())?);
                    }
                    continue;
                }
                let by_lid: BTreeMap<String, &Value> = al_cues
                    .iter()
                    .filter_map(|c| c.get("line_id").and_then(|v| v.as_str()).map(|k| (k.to_string(), c)))
                    .collect();
                for c in &mut f.cues {
                    if let Some(ac) = by_lid.get(&c.line_id) {
                        if let Some(v) = ac.get("old_start").and_then(|v| v.as_f64()) {
                            c.old_start = v;
                        }
                        if let Some(v) = ac.get("old_end").and_then(|v| v.as_f64()) {
                            c.old_end = v;
                        }
                        if let Some(v) = ac.get("start").and_then(|v| v.as_f64()) {
                            c.start = v;
                        }
                        if let Some(v) = ac.get("end").and_then(|v| v.as_f64()) {
                            c.end = v;
                        }
                        c.flags = ac
                            .get("flags")
                            .and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                            .unwrap_or_default();
                        c.prob = ac.get("prob").and_then(|v| v.as_f64());
                        c.pk_vad = ac.get("pk_vad").and_then(|v| v.as_f64());
                        c.src = ac.get("src").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    }
                }
            }
        }
        manifest.sync_status = "aligned_unapproved".into();
        manifest.approved = false;
        save_manifest(project_dir, &manifest, true)?;
    }

    Ok(json!({
        "worker": worker_json,
        "sync_status": manifest.sync_status,
        "approved": manifest.approved,
        "next_step": "Audit suspect_clips (if any) with a flash subagent, run fmv_review_html for user preview, then call fmv_apply_edits(approve=true)."
    }))
}

/// Generate standalone HTML audio+subtitle preview & micro-timing editor.
pub fn op_fmv_review_html(project_dir: &Path, out_path: Option<&Path>) -> Result<Value> {
    let dir = fmv_dir(project_dir);
    let manifest = load_manifest(project_dir)?;
    let html_p = out_path
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("fmv_review.html"));
    let html_dir = html_p
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(html_dir)?;

    let (slug, name, langs, tr_map) = load_db_translations(project_dir)?;
    let (active, skipped, errors) = validate_active_cues(&manifest, false);
    let mut warnings = errors.clone();

    let mut fmv_rows = Vec::new();
    let mut lang_set: Vec<String> = langs.iter().map(|l| l.as_str().to_string()).collect();
    if manifest.fmvs.iter().any(|f| f.cues.iter().any(|c| !c.ref_text.is_empty())) {
        lang_set.push("ref".into());
    }
    lang_set.push("source".into());

    for f in &manifest.fmvs {
        if !is_lossless_audio(&f.audio_path) {
            warnings.push(format!("{}: áudio MP3/lossy pode ter ~26 ms de atraso no seek", f.slug));
        }
        let sc_id = format!("{}{}", manifest.scene_prefix, f.slug);
        let mut cues_json = Vec::new();
        let mut max_d = 0.0_f64;
        for c in &f.cues {
            if c.old_end > c.old_start {
                max_d = max_d.max((c.start - c.old_start).abs()).max((c.end - c.old_end).abs());
            }
            let mut texts = BTreeMap::new();
            for &l in &langs {
                let ls = l.as_str();
                if let Some(txt) = tr_map.get(&(sc_id.clone(), ls.to_string(), c.line_id.clone())) {
                    texts.insert(ls.to_string(), txt.clone());
                }
            }
            if !c.ref_text.is_empty() {
                texts.insert("ref".into(), c.ref_text.clone());
            }
            cues_json.push(json!({
                "line_id": c.line_id,
                "speaker": c.speaker,
                "source": c.source,
                "ref_text": c.ref_text,
                "texts": texts,
                "start": c.start,
                "end": c.end,
                "old_start": c.old_start,
                "old_end": c.old_end,
                "skip": c.skip,
                "note": c.note,
                "flags": c.flags,
            }));
        }
        fmv_rows.push(json!({
            "slug": f.slug,
            "title": f.title,
            "disc": f.disc,
            "media_path": f.media_path,
            "audio": audio_url_for_html(html_dir, &f.audio_path),
            "fps": f.fps,
            "width": f.width,
            "height": f.height,
            "duration": f.duration_sec,
            "max_delta": (max_d * 10.0).round() / 10.0,
            "cues": cues_json,
        }));
    }

    let payload = json!({
        "slug": slug,
        "title": format!("{name} — FMV"),
        "langs": lang_set,
        "warnings": warnings,
        "fmvs": fmv_rows,
    });
    let safe_json = serde_json::to_string(&payload)?
        .replace("</", r"<\/")
        .replace('\u{2028}', r"\u2028")
        .replace('\u{2029}', r"\u2029");
    let html = REVIEW_HTML.replace("__DATA_JSON__", &safe_json);
    atomic_write(&html_p, html.as_bytes())?;

    Ok(json!({
        "html_path": html_p.to_string_lossy(),
        "fmv_count": manifest.fmvs.len(),
        "active_cues": active,
        "skipped_cues": skipped,
        "overlap_or_span_errors": errors.len(),
        "warnings": warnings
    }))
}

fn export_fmv_scenes(manifest: &FmvManifest, export_dir: &Path) -> Result<PathBuf> {
    let scenes: Vec<Value> = manifest
        .fmvs
        .iter()
        .filter(|f| !f.cues.is_empty())
        .map(|f| {
            let sc_id = format!("{}{}", manifest.scene_prefix, f.slug);
            let lines: Vec<Value> = f
                .cues
                .iter()
                .map(|c| {
                    let mut notes = format!(
                        "[FMV {} {:.2}s-{:.2}s] [{}] [SUBTITLE_MAX_2_LINES]",
                        f.media_path, c.start, c.end, f.title
                    );
                    if !c.ref_text.is_empty() {
                        notes.push_str(&format!(" [REF] {}", c.ref_text));
                    }
                    if c.skip {
                        notes.push_str(" [SKIPPED]");
                    }
                    json!({
                        "line_id": c.line_id,
                        "speaker_id": if c.speaker.is_empty() { "Narrator" } else { &c.speaker },
                        "source": c.source,
                        "max_lines": 2,
                        "notes": notes
                    })
                })
                .collect();
            json!({
                "id": sc_id,
                "arc_id": format!("fmv_{}", f.slug),
                "is_key_scene": true,
                "lines": lines
            })
        })
        .collect();
    let scenes_p = export_dir.join("fmv_scenes.json");
    atomic_write(
        &scenes_p,
        (serde_json::to_string_pretty(&json!({ "scenes": scenes }))? + "\n").as_bytes(),
    )?;
    Ok(scenes_p)
}

fn export_fmv_index_and_srts(
    manifest: &FmvManifest,
    export_dir: &Path,
    langs: &[TargetLang],
    tr_map: &BTreeMap<(String, String, String), String>,
) -> Result<(PathBuf, Vec<String>)> {
    let srt_dir = export_dir.join("srt");
    fs::create_dir_all(&srt_dir)?;
    let srt_langs: Vec<String> = if langs.is_empty() {
        vec![manifest.source_lang.clone()]
    } else {
        langs.iter().map(|l| l.as_str().to_string()).collect()
    };

    let mut index_rows = Vec::new();
    let mut srt_files = Vec::new();
    for f in &manifest.fmvs {
        let sc_id = format!("{}{}", manifest.scene_prefix, f.slug);
        let max_f = max_frame(f);
        let cue_rows: Vec<Value> = f
            .cues
            .iter()
            .map(|c| {
                let mut texts = BTreeMap::new();
                for &l in langs {
                    if let Some(t) = tr_map.get(&(sc_id.clone(), l.as_str().to_string(), c.line_id.clone())) {
                        texts.insert(l.as_str().to_string(), t.clone());
                    }
                }
                json!({
                    "line_id": c.line_id,
                    "scene_id": sc_id,
                    "speaker": c.speaker,
                    "start_sec": c.start,
                    "end_sec": c.end,
                    "start_frame": frame_of(c.start, f.fps, max_f),
                    "end_frame": frame_of(c.end.min(f.duration_sec), f.fps, max_f),
                    "skip": c.skip,
                    "source": c.source,
                    "ref_text": c.ref_text,
                    "texts": texts,
                })
            })
            .collect();
        index_rows.push(json!({
            "slug": f.slug,
            "title": f.title,
            "disc": f.disc,
            "media_path": f.media_path,
            "fps": f.fps,
            "total_frames": f.total_frames,
            "duration_sec": f.duration_sec,
            "cues": cue_rows,
        }));

        for ls in &srt_langs {
            let mut buf = String::new();
            for (seq, c) in f.cues.iter().filter(|c| !c.skip).enumerate() {
                let txt = tr_map
                    .get(&(sc_id.clone(), ls.clone(), c.line_id.clone()))
                    .map(String::as_str)
                    .unwrap_or_else(|| if c.ref_text.is_empty() { &c.source } else { &c.ref_text });
                buf.push_str(&format!(
                    "{}\n{} --> {}\n{txt}\n\n",
                    seq + 1,
                    format_srt_time(c.start),
                    format_srt_time(c.end)
                ));
            }
            let sp = srt_dir.join(format!("{}_{}.srt", f.slug, ls));
            atomic_write(&sp, buf.as_bytes())?;
            srt_files.push(sp.to_string_lossy().into_owned());
        }
    }

    let index_p = export_dir.join("fmv_index.json");
    atomic_write(
        &index_p,
        (serde_json::to_string_pretty(&index_rows)? + "\n").as_bytes(),
    )?;
    Ok((index_p, srt_files))
}

/// Apply user timing/skip edits, enforce frame-level non-overlap, and export scenes/index/SRT.
pub fn op_fmv_apply_edits(
    project_dir: &Path,
    inline_edits: BTreeMap<String, FmvCueEdit>,
    edits_path: Option<&Path>,
    approve: Option<bool>,
    allow_unapproved: bool,
) -> Result<Value> {
    let mut manifest = load_manifest(project_dir)?;
    let mut edits = inline_edits;
    if let Some(ep) = edits_path {
        let raw = fs::read_to_string(ep)
            .with_context(|| format!("failed to read edits file {}", ep.display()))?;
        let file_edits: BTreeMap<String, FmvCueEdit> =
            serde_json::from_str(&raw).context("failed to parse edits JSON")?;
        for (k, v) in file_edits {
            edits.entry(k).or_insert(v);
        }
    }

    // Fail loudly on unknown line_ids so typos never vanish silently.
    let known: BTreeSet<String> = manifest
        .fmvs
        .iter()
        .flat_map(|f| f.cues.iter().map(|c| c.line_id.clone()))
        .collect();
    let unknown: Vec<String> = edits.keys().filter(|k| !known.contains(*k)).cloned().collect();
    if !unknown.is_empty() {
        return Err(anyhow!("unknown line_id(s) in edits: {}", unknown.join(", ")));
    }

    let mut applied = 0usize;
    for f in &mut manifest.fmvs {
        for c in &mut f.cues {
            if let Some(ed) = edits.get(&c.line_id) {
                if let Some(s) = ed.start {
                    c.start = (s * 100.0).round() / 100.0;
                }
                if let Some(e) = ed.end {
                    c.end = (e.min(f.duration_sec) * 100.0).round() / 100.0;
                }
                if let Some(sk) = ed.skip {
                    c.skip = sk;
                }
                if let Some(ref note) = ed.note {
                    c.note = note.clone();
                }
                applied += 1;
            }
        }
    }

    let (active, skipped, errors) = validate_active_cues(&manifest, true);
    if !errors.is_empty() {
        return Err(anyhow!(
            "FMV validation failed ({} error(s)):\n{}",
            errors.len(),
            errors.join("\n")
        ));
    }

    match approve {
        Some(true) => {
            manifest.approved = true;
            manifest.sync_status = "approved".into();
        }
        Some(false) => {
            manifest.approved = false;
            manifest.sync_status = "aligned_unapproved".into();
        }
        None if applied > 0 => {
            manifest.approved = false;
            manifest.sync_status = "edited_unapproved".into();
        }
        None => {}
    }
    save_manifest(project_dir, &manifest, true)?;

    let export_dir = fmv_dir(project_dir).join("export");
    fs::create_dir_all(&export_dir)?;
    // Always emit project_scan-compatible scene JSON (preserving skipped line_ids so DB IDs never shift).
    let scenes_p = export_fmv_scenes(&manifest, &export_dir)?;

    if !manifest.approved && !allow_unapproved {
        return Ok(json!({
            "applied_edits": applied,
            "active_cues": active,
            "skipped_cues": skipped,
            "approved": false,
            "export_blocked": true,
            "scenes_path": scenes_p.to_string_lossy(),
            "reason": "Open fmv_review.html for user approval, then re-run fmv_apply_edits with approve=true before exporting fmv_index.json / SRTs or patching ISOs."
        }));
    }

    let (_slug, _name, langs, tr_map) = load_db_translations(project_dir)?;
    let (index_p, srt_files) = export_fmv_index_and_srts(&manifest, &export_dir, &langs, &tr_map)?;

    Ok(json!({
        "applied_edits": applied,
        "active_cues": active,
        "skipped_cues": skipped,
        "approved": manifest.approved,
        "export_blocked": false,
        "scenes_path": scenes_p.to_string_lossy(),
        "index_path": index_p.to_string_lossy(),
        "srt_files": srt_files,
        "post_patch_reminder": "After burning subtitles into FMVs, verify 100% of raw original audio sectors bit-for-bit and confirm patched video frames equal start_frame..end_frame with extra=0/missing=0 (never rely on muted emulator smoke tests)."
    }))
}
