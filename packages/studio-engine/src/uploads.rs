//! Temporary on-disk storage for large client uploads (source videos for dubbing).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use axum::body::Bytes;
use futures_util::{Stream, StreamExt};
use tokio::io::AsyncWriteExt;
use tracing::warn;
use uuid::Uuid;

use crate::error::AppError;
use crate::media_production::{VIDEO_MEDIA_EXTENSIONS, resolve_output_child};

/// Maximum accepted source video size (2 GiB).
pub const MAX_VIDEO_UPLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Uploaded videos untouched for this long are deleted.
pub const UPLOAD_MAX_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// Deletes a partially written file unless the upload completed, including when the client
/// disconnects and the request future is dropped.
struct PartialFile(Option<PathBuf>);

impl Drop for PartialFile {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Return the lowercase extension of `name` when it is a supported video container.
#[must_use]
pub fn video_extension(name: &str) -> Option<String> {
    let ext = Path::new(name).extension()?.to_str()?.to_ascii_lowercase();
    VIDEO_MEDIA_EXTENSIONS
        .contains(&ext.as_str())
        .then_some(ext)
}

/// Stream chunks to a new `<uuid>.<ext>` file in `dir`, returning its name and size.
pub async fn save_upload<S, E>(
    dir: &Path,
    ext: &str,
    mut chunks: S,
    max_bytes: u64,
) -> Result<(String, u64), AppError>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
    E: Into<AppError>,
{
    tokio::fs::create_dir_all(dir).await?;
    let filename = format!("{}.{ext}", Uuid::new_v4().simple());
    let part_path = dir.join(format!("{filename}.part"));
    let mut file = tokio::fs::File::create(&part_path).await?;
    let mut partial = PartialFile(Some(part_path.clone()));

    let mut size = 0_u64;
    while let Some(chunk) = chunks.next().await {
        let chunk = chunk.map_err(Into::into)?;
        size += chunk.len() as u64;
        if size > max_bytes {
            return Err(AppError::PayloadTooLarge(format!(
                "Video exceeds the {} MB upload limit",
                max_bytes / (1024 * 1024)
            )));
        }
        file.write_all(&chunk).await?;
    }
    if size == 0 {
        return Err(AppError::BadRequest("Uploaded video is empty".into()));
    }
    file.flush().await?;
    drop(file);
    tokio::fs::rename(&part_path, dir.join(&filename)).await?;
    partial.0 = None;
    Ok((filename, size))
}

/// Resolve an upload id to its file and restart its expiry clock so a long job keeps its source.
pub fn resolve_video_upload(dir: &Path, upload_id: &str) -> Result<PathBuf, AppError> {
    let missing =
        || AppError::NotFound("Uploaded video not found or expired. Upload it again.".into());
    let root = dir.canonicalize().map_err(|_| missing())?;
    let path = resolve_output_child(&root, upload_id).map_err(|_| missing())?;
    if video_extension(upload_id).is_none() {
        return Err(missing());
    }
    let touched = fs::File::options()
        .write(true)
        .open(&path)
        .and_then(|f| f.set_modified(SystemTime::now()));
    if let Err(err) = touched {
        warn!("Could not refresh upload expiry: {err}");
    }
    Ok(path)
}

/// Delete files in `dir` last modified more than `max_age` ago. A missing directory is fine.
pub fn prune_stale_uploads(dir: &Path, max_age: Duration) -> io::Result<usize> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(err),
    };
    let mut removed = 0;
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else { continue };
        let expired = meta
            .modified()
            .ok()
            .and_then(|at| at.elapsed().ok())
            .is_some_and(|age| age > max_age);
        if meta.is_file() && expired && fs::remove_file(entry.path()).is_ok() {
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream;

    fn chunks(parts: &[&'static str]) -> impl Stream<Item = Result<Bytes, AppError>> + Unpin {
        let items: Vec<_> = parts
            .iter()
            .map(|p| Ok(Bytes::from_static(p.as_bytes())))
            .collect();
        stream::iter(items)
    }

    fn file_count(dir: &Path) -> usize {
        fs::read_dir(dir).unwrap().count()
    }

    #[tokio::test]
    async fn save_upload_enforces_limit_and_cleans_partial_files() {
        let tmp = tempfile::tempdir().unwrap();
        let (name, size) = save_upload(tmp.path(), "mp4", chunks(&["abc", "de"]), 5)
            .await
            .unwrap();
        assert_eq!(size, 5);
        assert_eq!(fs::read(tmp.path().join(&name)).unwrap(), b"abcde");

        let too_big = save_upload(tmp.path(), "mp4", chunks(&["abc", "def"]), 5).await;
        assert!(matches!(too_big, Err(AppError::PayloadTooLarge(_))));
        let empty = save_upload(tmp.path(), "mp4", chunks(&[]), 5).await;
        assert!(matches!(empty, Err(AppError::BadRequest(_))));
        let broken = stream::iter(vec![
            Ok(Bytes::from_static(b"a")),
            Err(AppError::BadRequest("connection lost".into())),
        ]);
        assert!(save_upload(tmp.path(), "mp4", broken, 5).await.is_err());
        assert_eq!(file_count(tmp.path()), 1);
    }

    #[tokio::test]
    async fn save_upload_removes_partial_file_when_cancelled() {
        let tmp = tempfile::tempdir().unwrap();
        let stalled = Box::pin(chunks(&["abc"]).chain(stream::pending()));
        let upload = save_upload(tmp.path(), "mp4", stalled, 5);
        assert!(
            tokio::time::timeout(Duration::from_millis(100), upload)
                .await
                .is_err()
        );
        assert_eq!(file_count(tmp.path()), 0);
    }

    #[test]
    fn resolve_video_upload_rejects_escapes_and_unfinished_files() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("uploads");
        fs::create_dir(&dir).unwrap();
        fs::write(tmp.path().join("secret.mp4"), b"x").unwrap();
        fs::write(dir.join("ok.mp4"), b"x").unwrap();
        fs::write(dir.join("half.mp4.part"), b"x").unwrap();

        assert!(resolve_video_upload(&dir, "ok.mp4").is_ok());
        for bad in [
            "../secret.mp4",
            "/etc/passwd",
            "half.mp4.part",
            "gone.mp4",
            "",
        ] {
            assert!(
                matches!(resolve_video_upload(&dir, bad), Err(AppError::NotFound(_))),
                "{bad} must be rejected"
            );
        }
    }

    #[test]
    fn prune_removes_only_expired_files_and_use_extends_expiry() {
        let tmp = tempfile::tempdir().unwrap();
        let old = SystemTime::now() - Duration::from_secs(3600);
        for name in ["old.mp4", "used.mp4", "new.mp4"] {
            fs::write(tmp.path().join(name), b"x").unwrap();
        }
        for name in ["old.mp4", "used.mp4"] {
            let file = fs::File::options()
                .write(true)
                .open(tmp.path().join(name))
                .unwrap();
            file.set_modified(old).unwrap();
        }
        resolve_video_upload(tmp.path(), "used.mp4").unwrap();

        let limit = Duration::from_secs(60);
        assert_eq!(prune_stale_uploads(tmp.path(), limit).unwrap(), 1);
        assert!(!tmp.path().join("old.mp4").exists());
        assert!(tmp.path().join("used.mp4").exists());
        assert_eq!(
            prune_stale_uploads(&tmp.path().join("none"), limit).unwrap(),
            0
        );
    }
}
