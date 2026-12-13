use anyhow::{Context, Result};
use chrono::Utc;
use gt_core::{BackupChannel, BackupKind, BackupReceipt, ProjectDb};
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

#[cfg(windows)]
fn write_prisma_frame(pipe: &mut File, value: &serde_json::Value) -> Result<()> {
    use std::io::Write;
    let payload = serde_json::to_vec(value)?;
    let len = (payload.len() as u32).to_le_bytes();
    pipe.write_all(&len)?;
    pipe.write_all(&payload)?;
    pipe.flush()?;
    Ok(())
}

#[cfg(windows)]
fn read_prisma_frame(pipe: &mut File) -> Result<serde_json::Value> {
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
fn prisma_handshake(pipe: &mut File) -> Result<serde_json::Value> {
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

/// Strictly validate a `prisma-link` reply JSON before claiming pipe delivery succeeded.
pub fn validate_save_job_reply(reply: &serde_json::Value) -> Result<(Option<u64>, String), String> {
    let rtype = reply.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if rtype != "save_job" {
        return Err(format!("unexpected prisma-link reply type '{rtype}': {reply}"));
    }
    let state = reply
        .get("state")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing 'state' in save_job reply: {reply}"))?;
    match state {
        "done" | "busy" => Ok((reply.get("job").and_then(|v| v.as_u64()), state.to_string())),
        other => Err(format!("prisma save_job failed/rejected (state='{other}'): {reply}")),
    }
}

/// Strictly validate a `backup.pack` reply JSON.
pub fn validate_backup_pack_reply(reply: &serde_json::Value) -> Result<Option<u64>, String> {
    let rtype = reply.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match rtype {
        "done" | "backup_job" => {
            if reply.get("state").and_then(|v| v.as_str()) == Some("failed") {
                return Err(format!("prisma backup_job failed: {reply}"));
            }
            Ok(reply.get("job").and_then(|v| v.as_u64()))
        }
        other => Err(format!("unexpected backup.pack reply type '{other}': {reply}")),
    }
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
) -> Option<(Option<u64>, String)> {
    if pipe_disabled_by_env() || is_ephemeral_temp_dir(target_dir) {
        return None;
    }
    let pipe_name = probe.pipe_name.as_deref()?;
    let mut pipe = open_prisma_pipe(pipe_name).ok()?;
    let _caps = prisma_handshake(&mut pipe).ok()?;

    if probe.has_backup_pack_cap {
        let req = serde_json::json!({
            "type": "backup_upload_pack",
            "slug": slug,
            "kind": kind_str,
            "pack_path": final_zip.to_string_lossy(),
            "digest_blake3": digest,
        });
        if write_prisma_frame(&mut pipe, &req).is_ok()
            && let Ok(reply) = read_prisma_frame(&mut pipe)
            && let Ok(job) = validate_backup_pack_reply(&reply)
        {
            return Some((
                job,
                format!("Enviado via pipe prisma-link (cap backup.pack) -> Google Drive: {reply}"),
            ));
        }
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
        if write_prisma_frame(&mut pipe, &req).is_ok()
            && let Ok(mut reply) = read_prisma_frame(&mut pipe)
        {
            let Ok((job_id, mut st)) = validate_save_job_reply(&reply) else {
                return None;
            };
            // Poll briefly up to 10s so fast uploads confirm immediately without blocking forever.
            if let Some(jid) = job_id {
                for _ in 0..20 {
                    if st != "busy" {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let poll = serde_json::json!({ "type": "save_status", "job": jid });
                    if write_prisma_frame(&mut pipe, &poll).is_err() {
                        break;
                    }
                    match read_prisma_frame(&mut pipe) {
                        Ok(next) => {
                            reply = next;
                            match validate_save_job_reply(&reply) {
                                Ok((_, next_st)) => st = next_st,
                                Err(_) => return None,
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
            if st == "done" || st == "busy" {
                return Some((
                    job_id,
                    format!(
                        "Upload disparado no Prisma via prisma-link (cap saves, job={job_id:?}, estado={st}) -> Google Drive."
                    ),
                ));
            }
        }
    }
    None
}

/// Package files deterministically into a `.zip` and deliver to Prisma (safe when DB handles are closed).
pub fn create_and_deliver_backup_pack(
    slug: &str,
    kind: BackupKind,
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
        if src.is_file() {
            let name = src
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "file".into());
            files.push((src.clone(), name));
        } else if src.is_dir() {
            let base_name = src
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "dir".into());
            for entry in WalkDir::new(src).into_iter().filter_map(|e| e.ok()) {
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

    let mut hasher = blake3::Hasher::new();
    for (path, rel) in &files {
        hasher.update(rel.as_bytes());
        hasher.update(&[0u8]);
        let mut f = File::open(path)?;
        let mut buf = [0u8; 32_768];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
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
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (path, rel) in &files {
            zip.start_file(rel, opts)?;
            let mut f = File::open(path)?;
            std::io::copy(&mut f, &mut zip)?;
        }
        zip.finish()?;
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
    let pipe_delivery: Option<(Option<u64>, String)> = None;

    let (channel, status, prisma_job_id, note) = if let Some((jid, msg)) = pipe_delivery {
        (
            BackupChannel::PrismaPipe,
            "enviado_prisma_pipe".into(),
            jid,
            Some(msg),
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

/// Convenience wrapper when caller does not include the open `project.redb` file itself.
pub fn backup_pack_to_prisma(
    db: &ProjectDb,
    kind: BackupKind,
    include_paths: &[PathBuf],
    dest_root_override: Option<&Path>,
    force: bool,
) -> Result<BackupSyncResult> {
    let meta = db.get_meta()?;
    let dest_root = dest_root_override
        .map(PathBuf::from)
        .or_else(|| meta.backup_dir.as_ref().map(PathBuf::from))
        .unwrap_or_else(default_prisma_backup_root);
    let prev = db
        .list_backups()?
        .into_iter()
        .rev()
        .find(|r| r.kind == kind);
    let res = create_and_deliver_backup_pack(
        &meta.slug,
        kind,
        include_paths,
        &dest_root,
        prev,
        force,
    )?;
    if !res.skipped_unchanged {
        db.record_backup(&res.receipt)?;
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gt_core::{ProjectMeta, SourceLang, TargetLang};
    use tempfile::tempdir;

    #[test]
    fn backup_pack_writes_atomic_zip_and_skips_unchanged() {
        let dir = tempdir().unwrap();
        let db = ProjectDb::open(dir.path().join("project.redb")).unwrap();
        let src_doc = dir.path().join("biblia.md");
        fs::write(&src_doc, "# Biblia teste\n").unwrap();

        db.save_meta(&ProjectMeta {
            slug: "jh1".into(),
            name: "Jack Hunter 1".into(),
            series_slug: None,
            series_db_path: None,
            source_lang: SourceLang::Ja,
            target_langs: vec![TargetLang::En, TargetLang::PtBr],
            source_dir: "src".into(),
            docs_dir: dir.path().to_string_lossy().into_owned(),
            backup_dir: Some(dir.path().join("prisma_bk").to_string_lossy().into_owned()),
            creative_direction_approved: true,
            cost_approved: true,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })
        .unwrap();

        let r1 = backup_pack_to_prisma(
            &db,
            BackupKind::Translation,
            &[src_doc.clone()],
            None,
            false,
        )
        .unwrap();
        assert!(!r1.skipped_unchanged);
        assert!(Path::new(&r1.receipt.pack_path).exists());

        // Second run with unchanged content must deduplicate cleanly!
        let r2 = backup_pack_to_prisma(
            &db,
            BackupKind::Translation,
            &[src_doc],
            None,
            false,
        )
        .unwrap();
        assert!(r2.skipped_unchanged);
        assert_eq!(r1.receipt.digest_blake3, r2.receipt.digest_blake3);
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
        assert_eq!(
            validate_backup_pack_reply(&serde_json::json!({"type": "backup_job", "job": 9, "state": "busy"})).unwrap(),
            Some(9)
        );
    }
}
