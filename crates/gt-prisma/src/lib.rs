use anyhow::{Context, Result, bail};
use chrono::Utc;
use gt_core::{BackupChannel, BackupKind, BackupReceipt};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;
use zip::CompressionMethod;
use zip::write::SimpleFileOptions;

/// Metadata sidecar written beside every pack for Prisma / Drive verification.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackManifest {
    pub project_slug: String,
    pub kind: BackupKind,
    pub digest_blake3: String,
    pub file_count: usize,
    pub size_bytes: u64,
    pub created_at: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrismaPipeProbe {
    pub connected: bool,
    pub pipe_name: Option<String>,
    pub has_saves_cap: bool,
    pub has_backup_pack_cap: bool,
    pub prisma_version: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackupSyncResult {
    pub skipped_unchanged: bool,
    pub prisma_pipe_detected: bool,
    pub prisma_backup_pack_cap: bool,
    pub prisma_saves_cap: bool,
    pub prisma_job_id: Option<u64>,
    pub receipt: BackupReceipt,
}

/// Default Prisma watched backup directory on Windows (`%APPDATA%\Prisma\backup\GameTranslation` fallback).
pub fn default_prisma_backup_root() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        PathBuf::from(appdata)
            .join("Prisma")
            .join("backup")
            .join("GameTranslation")
    } else {
        PathBuf::from("backups").join("GameTranslation")
    }
}

/// Detect whether Prisma is currently running on `\\.\pipe\prisma-link-{SID}` using the EXACT
/// internally-tagged JSON protocol of `maliquem/Prisma/crates/prisma-link`:
/// `u32 LE length` + `{"type":"hello","protocol":1,"app_version":"..."}` ->
/// `{"type":"capabilities","protocol":1,"app_version":"...","caps":[...]}`.
pub fn probe_prisma_link_pipe() -> PrismaPipeProbe {
    if pipe_disabled_by_env() {
        return PrismaPipeProbe {
            connected: false,
            pipe_name: None,
            has_saves_cap: false,
            has_backup_pack_cap: false,
            prisma_version: None,
        };
    }
    #[cfg(windows)]
    {
        for pipe_name in prisma_pipe_candidates() {
            let Ok(mut pipe) = open_prisma_pipe(&pipe_name) else {
                continue;
            };
            if let Ok(val) = prisma_handshake(&mut pipe) {
                let caps: Vec<&str> = val
                    .get("caps")
                    .and_then(|c| c.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_str()).collect())
                    .unwrap_or_default();
                let ver = val
                    .get("app_version")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                return PrismaPipeProbe {
                    connected: true,
                    pipe_name: Some(pipe_name),
                    has_saves_cap: caps.contains(&"saves"),
                    has_backup_pack_cap: caps.contains(&"backup.pack"),
                    prisma_version: ver,
                };
            }
        }
        PrismaPipeProbe {
            connected: false,
            pipe_name: None,
            has_saves_cap: false,
            has_backup_pack_cap: false,
            prisma_version: None,
        }
    }
    #[cfg(not(windows))]
    {
        PrismaPipeProbe {
            connected: false,
            pipe_name: None,
            has_saves_cap: false,
            has_backup_pack_cap: false,
            prisma_version: None,
        }
    }
}

#[cfg(windows)]
fn open_prisma_pipe(pipe_name: &str) -> std::io::Result<File> {
    std::fs::OpenOptions::new().read(true).write(true).open(pipe_name)
}

fn write_prisma_frame(pipe: &mut impl std::io::Write, value: &serde_json::Value) -> Result<()> {
    let payload = serde_json::to_vec(value)?;
    let len = (payload.len() as u32).to_le_bytes();
    pipe.write_all(&len)?;
    pipe.write_all(&payload)?;
    pipe.flush()?;
    Ok(())
}

fn read_prisma_frame(pipe: &mut impl Read) -> Result<serde_json::Value> {
    let mut hdr = [0u8; 4];
    pipe.read_exact(&mut hdr)?;
    let rlen = u32::from_le_bytes(hdr) as usize;
    if rlen == 0 || rlen > 65_536 {
        anyhow::bail!("invalid prisma-link frame length {rlen}");
    }
    let mut buf = vec![0u8; rlen];
    pipe.read_exact(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

#[cfg(windows)]
fn prisma_handshake(pipe: &mut (impl Read + std::io::Write)) -> Result<serde_json::Value> {
    let hello = serde_json::json!({
        "type": "hello",
        "protocol": 1,
        "app_version": format!("gametrans-{}", env!("CARGO_PKG_VERSION"))
    });
    write_prisma_frame(pipe, &hello)?;
    read_prisma_frame(pipe)
}

/// Resolve current Windows user SID (`S-1-5-21-...`) matching `prisma-link/src/pipe.rs::pipe_name`.
#[cfg(windows)]
fn current_windows_sid() -> Option<String> {
    let out = std::process::Command::new("whoami")
        .args(["/user", "/fo", "csv", "/nh"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // CSV line format: "HOST\user","S-1-5-21-..."
    for part in text.split(',') {
        let clean = part.trim().trim_matches('"');
        if clean.starts_with("S-1-") {
            return Some(clean.to_string());
        }
    }
    None
}

#[cfg(windows)]
fn prisma_pipe_candidates() -> Vec<String> {
    let mut out = Vec::new();
    if let Some(sid) = current_windows_sid() {
        out.push(format!(r"\\.\pipe\prisma-link-{sid}"));
    }
    out.push(r"\\.\pipe\prisma-link".to_string());
    if let Ok(user) = std::env::var("USERNAME") {
        out.push(format!(r"\\.\pipe\prisma-link-{user}"));
    }
    out
}

/// Check whether live Prisma pipe calls are explicitly disabled (e.g. automated tests).
fn pipe_disabled_by_env() -> bool {
    cfg!(test)
        || std::env::var("GAMETRANS_DISABLE_PRISMA_PIPE")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
            .unwrap_or(false)
}

/// Guard against ever sending ephemeral OS temp directories to the user's live Prisma backup config.
#[cfg_attr(not(windows), allow(dead_code))]
fn is_ephemeral_temp_dir(path: &Path) -> bool {
    let tmp = std::env::temp_dir();
    if path.starts_with(&tmp) {
        return true;
    }
    if let (Ok(cp), Ok(ct)) = (fs::canonicalize(path), fs::canonicalize(&tmp))
        && cp.starts_with(&ct)
    {
        return true;
    }
    false
}

/// Strictly validate a `prisma-link` job reply JSON (`save_job` or `backup_job`/`done`).
fn validate_job_reply(
    reply: &serde_json::Value,
    expected_types: &[&str],
) -> Result<(Option<u64>, String), String> {
    let rtype = reply.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if !expected_types.contains(&rtype) {
        return Err(format!("unexpected prisma-link reply type '{rtype}': {reply}"));
    }
    if rtype == "done" {
        return Ok((reply.get("job").and_then(|v| v.as_u64()), "done".to_string()));
    }
    let state = reply
        .get("state")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing 'state' in {rtype} reply: {reply}"))?;
    match state {
        "done" | "busy" => Ok((reply.get("job").and_then(|v| v.as_u64()), state.to_string())),
        other => Err(format!("prisma {rtype} failed/rejected (state='{other}'): {reply}")),
    }
}

/// Strictly validate a `save_job` reply JSON before claiming pipe delivery succeeded.
pub fn validate_save_job_reply(reply: &serde_json::Value) -> Result<(Option<u64>, String), String> {
    validate_job_reply(reply, &["save_job"])
}

/// Strictly validate a `backup.pack` reply JSON.
pub fn validate_backup_pack_reply(reply: &serde_json::Value) -> Result<Option<u64>, String> {
    validate_job_reply(reply, &["done", "backup_job", "save_job"]).map(|(job, _)| job)
}

fn poll_prisma_job<S: Read + std::io::Write>(
    pipe: &mut S,
    job_id: Option<u64>,
    mut st: String,
    expected_types: &[&str],
) -> Option<String> {
    let Some(jid) = job_id else {
        return Some(st);
    };
    for _ in 0..20 {
        if st != "busy" {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
        let poll = serde_json::json!({ "type": "save_status", "job": jid });
        if write_prisma_frame(pipe, &poll).is_err() {
            break;
        }
        match read_prisma_frame(pipe) {
            Ok(next) => match validate_job_reply(&next, expected_types) {
                Ok((_, next_st)) => st = next_st,
                Err(_) => return None,
            },
            Err(_) => break,
        }
    }
    Some(st)
}

struct PipeDelivery {
    job: Option<u64>,
    /// `false` while Prisma is still uploading: the upload may yet fail.
    finished: bool,
    note: String,
}

/// Trigger a live Google Drive upload over `prisma-link` using either `cap::BACKUP_PACK` (future Prisma)
/// or Prisma's ALREADY-SHIPPED `cap::SAVES` (`Request::SaveBackup` + `Request::SaveStatus` poll)!
#[cfg(windows)]
fn upload_via_prisma_pipe(
    probe: &PrismaPipeProbe,
    slug: &str,
    kind_str: &str,
    target_dir: &Path,
    final_zip: &Path,
    digest: &str,
) -> Option<PipeDelivery> {
    if pipe_disabled_by_env() || is_ephemeral_temp_dir(target_dir) {
        return None;
    }
    let pipe_name = probe.pipe_name.as_deref()?;
    let mut pipe = open_prisma_pipe(pipe_name).ok()?;
    let _caps = prisma_handshake(&mut pipe).ok()?;
    deliver_over_pipe(probe, &mut pipe, slug, kind_str, target_dir, final_zip, digest)
}

fn deliver_over_pipe<S: Read + std::io::Write>(
    probe: &PrismaPipeProbe,
    pipe: &mut S,
    slug: &str,
    kind_str: &str,
    target_dir: &Path,
    final_zip: &Path,
    digest: &str,
) -> Option<PipeDelivery> {
    if probe.has_backup_pack_cap {
        let req = serde_json::json!({
            "type": "backup_upload_pack",
            "slug": slug,
            "kind": kind_str,
            "pack_path": final_zip.to_string_lossy(),
            "digest_blake3": digest,
        });
        if write_prisma_frame(pipe, &req).is_ok()
            && let Ok(reply) = read_prisma_frame(pipe)
            && let Ok((job_id, init_st)) = validate_job_reply(&reply, &["done", "backup_job", "save_job"])
            && let Some(st) = poll_prisma_job(pipe, job_id, init_st, &["done", "backup_job", "save_job"])
        {
            return Some(PipeDelivery {
                job: job_id,
                finished: st == "done",
                note: format!("Enviado via pipe prisma-link (cap backup.pack, job={job_id:?}, estado={st}) -> Google Drive."),
            });
        }
        // Do not fall back to SaveBackup (re-zip with 4 GB limit) when Prisma already advertises backup.pack.
        return None;
    }

    if probe.has_saves_cap {
        // Use Prisma's existing `Request::SaveBackup` (uploads folder to Drive under `Game Saves/Jogos de PC/...`).
        let req = serde_json::json!({
            "type": "save_backup",
            "target": {
                "kind": "game",
                "name": format!("GameTranslation - {slug} ({kind_str})"),
                "paths": [target_dir.to_string_lossy()],
                "install_dir": "",
                "steam_appid": 0
            }
        });
        if write_prisma_frame(pipe, &req).is_ok()
            && let Ok(reply) = read_prisma_frame(pipe)
            && let Ok((job_id, init_st)) = validate_save_job_reply(&reply)
            && let Some(st) = poll_prisma_job(pipe, job_id, init_st, &["save_job"])
        {
            return Some(PipeDelivery {
                job: job_id,
                finished: st == "done",
                note: format!(
                    "Upload disparado no Prisma via prisma-link (cap saves, job={job_id:?}, estado={st}) -> Google Drive."
                ),
            });
        }
    }
    None
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RestoreReport {
    pub out_dir: String,
    pub files_restored: usize,
    pub digest_blake3: String,
    /// `false` when the `.meta.json` sidecar is missing: only the zip's own checksums were verified.
    pub digest_matches_manifest: bool,
}

fn hash_entry(hasher: &mut blake3::Hasher, name: &str, mut data: impl Read) -> Result<()> {
    hasher.update(name.as_bytes());
    hasher.update(&[0u8]);
    let mut buf = [0u8; 32_768];
    loop {
        let n = data.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        hasher.update(&buf[..n]);
    }
}

/// Content digest of a written pack, comparable with the one computed from the source files.
fn digest_of_pack(pack: &Path) -> Result<(String, usize)> {
    let mut zip = zip::ZipArchive::new(File::open(pack)?)?;
    let mut hasher = blake3::Hasher::new();
    for i in 0..zip.len() {
        let entry = zip.by_index(i)?;
        let name = entry.name().to_string();
        hash_entry(&mut hasher, &name, entry)?;
    }
    Ok((hasher.finalize().to_hex().to_string(), zip.len()))
}

/// Verify a pack and unpack it into a new or empty folder. Existing files are never overwritten.
pub fn restore_backup_pack(pack: &Path, out_dir: &Path) -> Result<RestoreReport> {
    if out_dir.exists() && fs::read_dir(out_dir)?.next().is_some() {
        bail!("{} is not empty; restore into a new folder", out_dir.display());
    }
    let (digest, files_restored) =
        digest_of_pack(pack).with_context(|| format!("reading backup {}", pack.display()))?;
    let sidecar = pack.with_extension("meta.json");
    let digest_matches_manifest = sidecar.is_file();
    if digest_matches_manifest {
        let manifest: PackManifest = serde_json::from_slice(&fs::read(&sidecar)?)?;
        if manifest.digest_blake3 != digest {
            bail!("backup {} is damaged: its content does not match {}", pack.display(), sidecar.display());
        }
    }
    zip::ZipArchive::new(File::open(pack)?)?.extract(out_dir)?;
    Ok(RestoreReport {
        out_dir: out_dir.to_string_lossy().into_owned(),
        files_restored,
        digest_blake3: digest,
        digest_matches_manifest,
    })
}

/// Name of an included path inside the pack: where it sits in the project, so a restore rebuilds the
/// project folder. Paths outside the project (the shared series database) go under `_externo/`.
fn archive_name(src: &Path, project_dir: &Path) -> String {
    if let (Ok(s), Ok(base)) = (fs::canonicalize(src), fs::canonicalize(project_dir))
        && let Ok(rel) = s.strip_prefix(&base)
        && !rel.as_os_str().is_empty()
    {
        return rel.to_string_lossy().replace('\\', "/");
    }
    let name = src.file_name().map(|n| n.to_string_lossy().into_owned());
    format!("_externo/{}", name.unwrap_or_else(|| "dir".into()))
}

/// Remove prior snapshots for the same `(slug, kind)` so neither local disk nor Prisma `SaveBackup`
/// re-zips accumulated multi-GB archives.
fn prune_older_packs(
    target_dir: &Path,
    slug: &str,
    kind_str: &str,
    keep_zip: &Path,
    keep_meta: &Path,
    skip_recent: bool,
) {
    let prefix = format!("{slug}_{kind_str}_");
    let tmp_prefix = format!(".{prefix}");
    let Ok(entries) = fs::read_dir(target_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p == keep_zip || p == keep_meta || !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if skip_recent
            && fs::metadata(&p)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|d| d.as_secs() < 600)
        {
            continue;
        }
        if (name.starts_with(&prefix) && (name.ends_with(".zip") || name.ends_with(".meta.json")))
            || (name.starts_with(&tmp_prefix) && name.ends_with(".zip.tmp"))
        {
            let _ = fs::remove_file(&p);
        }
    }
}

/// Package files deterministically into a `.zip` and deliver to Prisma (safe when DB handles are closed).
pub fn create_and_deliver_backup_pack(
    slug: &str,
    kind: BackupKind,
    project_dir: &Path,
    include_paths: &[PathBuf],
    dest_root: &Path,
    prev_same_kind: Option<BackupReceipt>,
    force: bool,
) -> Result<BackupSyncResult> {
    let kind_str = match kind {
        BackupKind::Translation => "traducao",
        BackupKind::Textures => "texturas",
        BackupKind::Series => "serie",
        BackupKind::Full => "completo",
    };

    let target_dir = dest_root.join(slug).join(kind_str);
    fs::create_dir_all(&target_dir)
        .with_context(|| format!("creating Prisma backup folder {}", target_dir.display()))?;

    // Collect files deterministically and compute combined BLAKE3 content digest before zipping.
    let mut files: Vec<(PathBuf, String)> = Vec::new();
    for src in include_paths {
        if !src.exists() {
            continue;
        }
        let base_name = archive_name(src, project_dir);
        if src.is_file() {
            files.push((src.clone(), base_name));
        } else if src.is_dir() {
            for entry in WalkDir::new(src) {
                let entry = entry.with_context(|| format!("listing {} for backup", src.display()))?;
                if entry.file_type().is_file() {
                    let rel = entry
                        .path()
                        .strip_prefix(src)
                        .unwrap_or(entry.path())
                        .to_string_lossy()
                        .replace('\\', "/");
                    files.push((entry.into_path(), format!("{base_name}/{rel}")));
                }
            }
        }
    }
    files.sort_by(|a, b| a.1.cmp(&b.1));
    files.dedup_by(|a, b| a.1 == b.1);

    let mut hasher = blake3::Hasher::new();
    for (path, rel) in &files {
        hash_entry(&mut hasher, rel, File::open(path)?)?;
    }
    let digest = hasher.finalize().to_hex().to_string();

    let probe = probe_prisma_link_pipe();

    if !force
        && let Some(prev) = prev_same_kind
        && prev.digest_blake3 == digest
    {
        return Ok(BackupSyncResult {
            skipped_unchanged: true,
            prisma_pipe_detected: probe.connected,
            prisma_backup_pack_cap: probe.has_backup_pack_cap,
            prisma_saves_cap: probe.has_saves_cap,
            prisma_job_id: None,
            receipt: prev,
        });
    }

    let now = Utc::now();
    let stamp = now.format("%Y-%m-%d_%H-%M-%S").to_string();
    let final_zip = target_dir.join(format!("{slug}_{kind_str}_{stamp}.zip"));
    let tmp_zip = target_dir.join(format!(".{slug}_{kind_str}_{stamp}.zip.tmp"));

    {
        let out_file = File::create(&tmp_zip)?;
        let mut zip = zip::ZipWriter::new(out_file);
        for (path, rel) in &files {
            let method = if rel.ends_with(".png") { CompressionMethod::Stored } else { CompressionMethod::Deflated };
            zip.start_file(rel, SimpleFileOptions::default().compression_method(method))?;
            let mut f = File::open(path)?;
            std::io::copy(&mut f, &mut zip)?;
        }
        zip.finish()?.sync_all()?;
    }
    if digest_of_pack(&tmp_zip)?.0 != digest {
        fs::remove_file(&tmp_zip)?;
        bail!("a project file changed while the backup was being written; run it again");
    }
    fs::rename(&tmp_zip, &final_zip)?;
    let size_bytes = fs::metadata(&final_zip)?.len();

    let manifest = PackManifest {
        project_slug: slug.to_string(),
        kind,
        digest_blake3: digest.clone(),
        file_count: files.len(),
        size_bytes,
        created_at: now.to_rfc3339(),
    };
    let meta_path = final_zip.with_extension("meta.json");
    fs::write(&meta_path, serde_json::to_string_pretty(&manifest)?)?;

    #[cfg(windows)]
    let pipe_delivery = if probe.connected && (probe.has_backup_pack_cap || probe.has_saves_cap) {
        upload_via_prisma_pipe(&probe, slug, kind_str, &target_dir, &final_zip, &digest)
    } else {
        None
    };
    #[cfg(not(windows))]
    let pipe_delivery: Option<PipeDelivery> = None;

    // Only delete prior packs once pipe upload finished (or wasn't queued), or if older than 10 min,
    // so an in-flight queued job never loses its file.
    let skip_recent = pipe_delivery.as_ref().is_some_and(|p| !p.finished);
    prune_older_packs(&target_dir, slug, kind_str, &final_zip, &meta_path, skip_recent);

    let (channel, status, prisma_job_id, note) = if let Some(sent) = pipe_delivery {
        (
            BackupChannel::PrismaPipe,
            if sent.finished { "enviado_prisma_pipe" } else { "envio_em_andamento" }.into(),
            sent.job,
            Some(sent.note),
        )
    } else {
        (
            BackupChannel::PrismaWatchedFolder,
            "gravado_pasta_prisma".into(),
            None,
            Some(format!(
                "Pack gravado atomicamente em {} para subida automática no Google Drive pelo Backup do Prisma (modo 'sempre que tiver algo novo').",
                target_dir.display()
            )),
        )
    };

    let receipt = BackupReceipt {
        id: format!("bk_{stamp}_{}", &digest[..8]),
        kind,
        pack_path: final_zip.to_string_lossy().into_owned(),
        digest_blake3: digest,
        size_bytes,
        channel,
        status,
        note,
        created_at: now,
    };

    Ok(BackupSyncResult {
        skipped_unchanged: false,
        prisma_pipe_detected: probe.connected,
        prisma_backup_pack_cap: probe.has_backup_pack_cap,
        prisma_saves_cap: probe.has_saves_cap,
        prisma_job_id,
        receipt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn backup_pack_writes_atomic_zip_and_skips_unchanged() {
        let dir = tempdir().unwrap();
        let src_doc = dir.path().join("biblia.md");
        fs::write(&src_doc, "# Biblia teste\n").unwrap();

        let sync = |prev| {
            let dest = dir.path().join("prisma_bk");
            create_and_deliver_backup_pack(
                "jh1",
                BackupKind::Translation,
                dir.path(),
                std::slice::from_ref(&src_doc),
                &dest,
                prev,
                false,
            )
            .unwrap()
        };
        let r1 = sync(None);
        assert!(!r1.skipped_unchanged);
        let pack = Path::new(&r1.receipt.pack_path);

        // The pack restores into an empty folder, and only there.
        let out = dir.path().join("restored");
        let rep = restore_backup_pack(pack, &out).unwrap();
        assert!(rep.digest_matches_manifest);
        assert_eq!(fs::read_to_string(out.join("biblia.md")).unwrap(), "# Biblia teste\n");
        assert!(restore_backup_pack(pack, &out).is_err(), "must not write over existing files");
        // A pack whose content differs from its manifest is refused.
        let mut manifest: PackManifest =
            serde_json::from_slice(&fs::read(pack.with_extension("meta.json")).unwrap()).unwrap();
        manifest.digest_blake3 = "0".into();
        let copy = dir.path().join("copy.zip");
        fs::copy(pack, &copy).unwrap();
        fs::write(copy.with_extension("meta.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(restore_backup_pack(&copy, &dir.path().join("other")).is_err());

        // Second run with unchanged content must deduplicate cleanly!
        let r2 = sync(Some(r1.receipt.clone()));
        assert!(r2.skipped_unchanged);
        assert_eq!(r1.receipt.digest_blake3, r2.receipt.digest_blake3);

        // Forced re-sync prunes older snapshots in the watched folder and keeps only the newest pair.
        let stale_zip = dir.path().join("prisma_bk/jh1/traducao/jh1_traducao_2020-01-01_00-00-00.zip");
        let stale_meta = stale_zip.with_extension("meta.json");
        fs::write(&stale_zip, b"stale").unwrap();
        fs::write(&stale_meta, b"{}").unwrap();
        fs::write(&src_doc, "# Biblia teste v2\n").unwrap();
        let r3 = create_and_deliver_backup_pack(
            "jh1",
            BackupKind::Translation,
            dir.path(),
            std::slice::from_ref(&src_doc),
            &dir.path().join("prisma_bk"),
            Some(r1.receipt.clone()),
            true,
        )
        .unwrap();
        assert!(!stale_zip.exists());
        assert!(!stale_meta.exists());
        assert!(Path::new(&r3.receipt.pack_path).exists());
    }

    #[test]
    fn prisma_pipe_reply_validator_rejects_errors_and_accepts_valid_jobs() {
        assert!(validate_save_job_reply(&serde_json::json!({"type": "error", "reason": "bad"})).is_err());
        assert!(validate_save_job_reply(&serde_json::json!({"type": "failed", "code": "no_login"})).is_err());
        assert!(validate_save_job_reply(&serde_json::json!({"type": "save_job", "job": 7, "state": "failed"})).is_err());
        assert!(validate_save_job_reply(&serde_json::json!({"type": "save_job", "job": 7})).is_err());
        let ok = validate_save_job_reply(&serde_json::json!({"type": "save_job", "job": 7, "state": "done"})).unwrap();
        assert_eq!(ok, (Some(7), "done".to_string()));

        assert!(validate_backup_pack_reply(&serde_json::json!({"type": "failed", "code": "invalid"})).is_err());
        assert!(validate_backup_pack_reply(&serde_json::json!({"type": "backup_job", "job": 9})).is_err());
        assert!(validate_backup_pack_reply(&serde_json::json!({"type": "backup_job", "job": 9, "state": "unknown"})).is_err());
        assert_eq!(
            validate_backup_pack_reply(&serde_json::json!({"type": "backup_job", "job": 9, "state": "busy"})).unwrap(),
            Some(9)
        );
        assert_eq!(
            validate_backup_pack_reply(&serde_json::json!({"type": "save_job", "job": 10, "state": "done"})).unwrap(),
            Some(10)
        );
    }

    #[test]
    fn backup_pack_pipe_polls_save_status_and_never_falls_back_to_rezip_on_error() {
        use std::collections::VecDeque;
        use std::io::Cursor;

        struct MockPipe {
            sent: Vec<serde_json::Value>,
            wbuf: Vec<u8>,
            replies: VecDeque<serde_json::Value>,
            rbuf: Cursor<Vec<u8>>,
        }
        impl MockPipe {
            fn new(replies: Vec<serde_json::Value>) -> Self {
                Self { sent: Vec::new(), wbuf: Vec::new(), replies: replies.into(), rbuf: Cursor::new(Vec::new()) }
            }
        }
        impl std::io::Write for MockPipe {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.wbuf.extend_from_slice(buf);
                while self.wbuf.len() >= 4 {
                    let len = u32::from_le_bytes(self.wbuf[..4].try_into().unwrap()) as usize;
                    if self.wbuf.len() < 4 + len {
                        break;
                    }
                    let msg: serde_json::Value = serde_json::from_slice(&self.wbuf[4..4 + len]).unwrap();
                    self.wbuf.drain(..4 + len);
                    self.sent.push(msg);
                    if let Some(rep) = self.replies.pop_front() {
                        let p = serde_json::to_vec(&rep).unwrap();
                        let mut framed = (p.len() as u32).to_le_bytes().to_vec();
                        framed.extend_from_slice(&p);
                        self.rbuf = Cursor::new(framed);
                    }
                }
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        impl Read for MockPipe {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> { self.rbuf.read(buf) }
        }

        let probe = PrismaPipeProbe {
            connected: true,
            pipe_name: Some("mock".into()),
            has_saves_cap: true,
            has_backup_pack_cap: true,
            prisma_version: Some("3.1.1".into()),
        };
        let mut pipe_ok = MockPipe::new(vec![
            serde_json::json!({"type": "backup_job", "job": 5, "state": "busy"}),
            serde_json::json!({"type": "save_job", "job": 5, "state": "done"}),
        ]);
        let res = deliver_over_pipe(&probe, &mut pipe_ok, "vp", "texturas", Path::new("dir"), Path::new("dir/p.zip"), "d1").unwrap();
        assert!(res.finished);
        assert_eq!(res.job, Some(5));
        assert_eq!(pipe_ok.sent[0]["type"], "backup_upload_pack");
        assert_eq!(pipe_ok.sent[1]["type"], "save_status");

        let mut pipe_err = MockPipe::new(vec![
            serde_json::json!({"type": "failed", "code": "no_login", "reason": "off"}),
        ]);
        assert!(deliver_over_pipe(&probe, &mut pipe_err, "vp", "texturas", Path::new("dir"), Path::new("dir/p.zip"), "d1").is_none());
        assert_eq!(pipe_err.sent.len(), 1, "error on backup.pack must not fall back to SaveBackup re-zip");
    }
}
