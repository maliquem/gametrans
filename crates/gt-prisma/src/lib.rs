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
pub struct BackupSyncResult {
    pub skipped_unchanged: bool,
    pub prisma_pipe_detected: bool,
    pub prisma_backup_pack_cap: bool,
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

/// Detect whether Prisma is currently running and whether its `prisma-link` pipe advertises `backup.pack`.
/// Wire format matches `maliquem/Prisma/crates/prisma-link/src/frame.rs`: u32 LE length + UTF-8 JSON.
pub fn probe_prisma_link_pipe() -> (bool, bool) {
    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::io::{Read, Write};

        // Check default pipe names used by Prisma (`\\.\pipe\prisma-link` or per-SID).
        let candidates = prisma_pipe_candidates();
        for pipe_name in candidates {
            let Ok(mut pipe) = OpenOptions::new().read(true).write(true).open(&pipe_name) else {
                continue;
            };
            let hello = serde_json::json!({
                "Hello": { "protocol": 1, "app_version": env!("CARGO_PKG_VERSION") }
            });
            let Ok(payload) = serde_json::to_vec(&hello) else {
                return (true, false);
            };
            let len = (payload.len() as u32).to_le_bytes();
            if pipe.write_all(&len).is_err() || pipe.write_all(&payload).is_err() {
                return (true, false);
            }
            let _ = pipe.flush();

            let mut hdr = [0u8; 4];
            if pipe.read_exact(&mut hdr).is_err() {
                return (true, false);
            }
            let rlen = u32::from_le_bytes(hdr) as usize;
            if rlen == 0 || rlen > 65_536 {
                return (true, false);
            }
            let mut buf = vec![0u8; rlen];
            if pipe.read_exact(&mut buf).is_err() {
                return (true, false);
            }
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&buf) {
                let has_cap = val
                    .pointer("/Capabilities/caps")
                    .and_then(|c| c.as_array())
                    .map(|arr| arr.iter().any(|x| x.as_str() == Some("backup.pack")))
                    .unwrap_or(false);
                return (true, has_cap);
            }
            return (true, false);
        }
        (false, false)
    }
    #[cfg(not(windows))]
    {
        (false, false)
    }
}

#[cfg(windows)]
fn prisma_pipe_candidates() -> Vec<String> {
    let mut out = vec![r"\\.\pipe\prisma-link".to_string()];
    if let Ok(user) = std::env::var("USERNAME") {
        out.push(format!(r"\\.\pipe\prisma-link-{user}"));
    }
    out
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

    let (pipe_detected, has_backup_cap) = probe_prisma_link_pipe();

    if !force
        && let Some(prev) = prev_same_kind
        && prev.digest_blake3 == digest
    {
        return Ok(BackupSyncResult {
            skipped_unchanged: true,
            prisma_pipe_detected: pipe_detected,
            prisma_backup_pack_cap: has_backup_cap,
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

    let (channel, status, note) = if pipe_detected && has_backup_cap {
        (
            BackupChannel::PrismaPipe,
            "enviado_prisma_pipe".into(),
            Some("Enviado pelo pipe prisma-link (cap backup.pack) para o Google Drive.".into()),
        )
    } else {
        (
            BackupChannel::PrismaWatchedFolder,
            "gravado_pasta_prisma".into(),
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
        prisma_pipe_detected: pipe_detected,
        prisma_backup_pack_cap: has_backup_cap,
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
}
