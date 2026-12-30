//! Multi-track Timeline project CRUD, audio upload, and offline FFmpeg export routes.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use axum::extract::{Multipart, Path as AxumPath, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::db::{NewTimelineClip, NewTimelineTrack, ProjectRow};
use crate::error::AppError;
use crate::media_production::{
    TimelineClipSpec, TimelineTrackSpec, probe_audio_duration, render_timeline_mix,
};
use crate::state::AppState;

/// Register `/api/v1/projects/*` routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/projects", get(list_projects).post(create_project))
        .route(
            "/api/v1/projects/{project_id}",
            get(get_project).put(save_project).delete(delete_project),
        )
        .route(
            "/api/v1/projects/{project_id}/upload-audio",
            post(upload_project_audio),
        )
        .route(
            "/api/v1/projects/{project_id}/export",
            post(export_project),
        )
}

#[derive(Debug, Deserialize)]
struct ProjectCreateRequest {
    name: String,
    #[serde(default = "default_project_type")]
    project_type: String,
}

fn default_project_type() -> String {
    "timeline".to_string()
}

#[derive(Debug, Deserialize, Default)]
struct ProjectSaveRequest {
    name: Option<String>,
    #[serde(default)]
    tracks: Vec<TimelineTrackSpec>,
}

#[derive(Debug, Deserialize)]
struct TimelineExportRequest {
    #[serde(default = "default_export_format")]
    output_format: String,
    #[serde(default = "default_lufs")]
    normalize_lufs: Option<f64>,
    #[serde(default = "default_true")]
    bgm_ducking: bool,
    tracks: Option<Vec<TimelineTrackSpec>>,
}

fn default_export_format() -> String {
    "wav".to_string()
}

fn default_lufs() -> Option<f64> {
    Some(-16.0)
}

const fn default_true() -> bool {
    true
}

async fn load_project_payload(state: &AppState, project: ProjectRow) -> Result<Value, AppError> {
    let tracks = state.db.list_project_tracks(&project.id).await?;
    let mut track_values = Vec::with_capacity(tracks.len());
    for tr in tracks {
        let clips = state.db.list_clips_for_track(&tr.id).await?;
        let clip_values: Vec<Value> = clips
            .into_iter()
            .map(|c| {
                let name = Path::new(&c.audio_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string();
                json!({
                    "id": c.id,
                    "generation_id": c.generation_id,
                    "label": c.label,
                    "audio_path": c.audio_path,
                    "audio_url": format!("/api/v1/outputs/{name}"),
                    "start_sec": c.start_sec,
                    "offset_sec": c.offset_sec,
                    "duration_sec": c.duration_sec,
                    "fade_in_sec": c.fade_in_sec,
                    "fade_out_sec": c.fade_out_sec,
                    "gain_db": c.gain_db,
                })
            })
            .collect();
        track_values.push(json!({
            "id": tr.id,
            "name": tr.name,
            "track_type": tr.track_type,
            "order_index": tr.order_index,
            "gain_db": tr.gain_db,
            "pan": tr.pan,
            "muted": tr.muted,
            "solo": tr.solo,
            "clips": clip_values,
        }));
    }
    let metadata: Value = serde_json::from_str(&project.metadata_json).unwrap_or_else(|_| json!({}));
    Ok(json!({
        "id": project.id,
        "name": project.name,
        "project_type": project.project_type,
        "metadata": metadata,
        "created_at": project.created_at,
        "updated_at": project.updated_at,
        "tracks": track_values,
    }))
}

async fn list_projects(State(state): State<Arc<AppState>>) -> Result<Json<Value>, AppError> {
    let rows = state.db.list_projects().await?;
    let mut projects = Vec::with_capacity(rows.len());
    for row in rows {
        projects.push(load_project_payload(&state, row).await?);
    }
    Ok(Json(json!({ "projects": projects })))
}

async fn create_project(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<ProjectCreateRequest>,
) -> Result<Json<Value>, AppError> {
    let name = payload.name.trim();
    if name.is_empty() || name.chars().count() > 128 {
        return Err(AppError::BadRequest(
            "project name must be between 1 and 128 characters".into(),
        ));
    }
    let project = state.db.create_project(name, payload.project_type.trim()).await?;
    Ok(Json(load_project_payload(&state, project).await?))
}

async fn get_project(
    AxumPath(project_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let project = state
        .db
        .get_project(&project_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Project not found".into()))?;
    Ok(Json(load_project_payload(&state, project).await?))
}

async fn save_project(
    AxumPath(project_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<ProjectSaveRequest>,
) -> Result<Json<Value>, AppError> {
    let new_tracks: Vec<NewTimelineTrack> = payload
        .tracks
        .into_iter()
        .map(|tr| NewTimelineTrack {
            id: tr.id,
            name: tr.name,
            track_type: tr.track_type,
            gain_db: tr.gain_db.clamp(-48.0, 24.0),
            pan: tr.pan.clamp(-1.0, 1.0),
            muted: tr.muted,
            solo: tr.solo,
            clips: tr
                .clips
                .into_iter()
                .map(|c| NewTimelineClip {
                    id: c.id,
                    generation_id: c.generation_id,
                    label: c.label,
                    audio_path: c.audio_path,
                    start_sec: c.start_sec.max(0.0),
                    offset_sec: c.offset_sec.max(0.0),
                    duration_sec: c.duration_sec.max(0.0),
                    fade_in_sec: c.fade_in_sec.max(0.0),
                    fade_out_sec: c.fade_out_sec.max(0.0),
                    gain_db: c.gain_db.clamp(-48.0, 24.0),
                })
                .collect(),
        })
        .collect();

    let updated = state
        .db
        .replace_project_tracks(&project_id, payload.name.as_deref(), &new_tracks)
        .await?
        .ok_or_else(|| AppError::NotFound("Project not found".into()))?;
    Ok(Json(load_project_payload(&state, updated).await?))
}

async fn delete_project(
    AxumPath(project_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    if !state.db.delete_project(&project_id).await? {
        return Err(AppError::NotFound("Project not found".into()));
    }
    Ok(Json(json!({ "deleted": true, "id": project_id })))
}

async fn upload_project_audio(
    AxumPath(project_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<Value>, AppError> {
    if state.db.get_project(&project_id).await?.is_none() {
        return Err(AppError::NotFound("Project not found".into()));
    }

    let mut file_bytes: Option<Vec<u8>> = None;
    let mut orig_name = "asset.wav".to_string();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("invalid multipart form: {e}")))?
    {
        if field.name() == Some("file") {
            if let Some(name) = field.file_name() {
                orig_name = Path::new(name)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("asset.wav")
                    .to_string();
            }
            let data = field
                .bytes()
                .await
                .map_err(|e| AppError::BadRequest(format!("failed to read upload: {e}")))?;
            file_bytes = Some(data.to_vec());
        }
    }

    let bytes = file_bytes.ok_or_else(|| AppError::BadRequest("missing 'file' field".into()))?;
    let ext = Path::new(&orig_name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_ascii_lowercase()))
        .unwrap_or_else(|| ".wav".to_string());
    let label = Path::new(&orig_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("asset")
        .to_string();
    let filename = format!("asset_{}{ext}", &Uuid::new_v4().simple().to_string()[..12]);
    let outputs_dir = state.settings.read().await.outputs_dir();
    fs::create_dir_all(&outputs_dir)?;
    let dst_path = outputs_dir.join(&filename);
    fs::write(&dst_path, &bytes)?;

    let duration_sec = probe_audio_duration(&dst_path).await;
    Ok(Json(json!({
        "filename": filename,
        "label": label,
        "audio_path": dst_path.to_string_lossy(),
        "audio_url": format!("/api/v1/outputs/{filename}"),
        "duration_sec": duration_sec,
    })))
}

fn resolve_clip_audio_path(outputs_root: &Path, raw: &str) -> Result<PathBuf, AppError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(AppError::BadRequest("Invalid clip audio path".into()));
    }
    let raw_path = Path::new(trimmed);
    let candidate = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        if raw_path
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err(AppError::BadRequest("Invalid clip audio path".into()));
        }
        outputs_root.join(raw_path)
    };
    let Ok(canon) = fs::canonicalize(&candidate) else {
        return Err(AppError::BadRequest("Invalid clip audio path".into()));
    };
    if canon == outputs_root || !canon.starts_with(outputs_root) || !canon.is_file() {
        return Err(AppError::BadRequest("Invalid clip audio path".into()));
    }
    Ok(canon)
}

async fn export_project(
    AxumPath(project_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TimelineExportRequest>,
) -> Result<Json<Value>, AppError> {
    let project = state
        .db
        .get_project(&project_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Project not found".into()))?;
    let fmt = payload.output_format.to_ascii_lowercase();
    if !matches!(fmt.as_str(), "wav" | "mp3" | "flac" | "m4b") {
        return Err(AppError::BadRequest(
            "output_format must be wav, mp3, flac, or m4b".into(),
        ));
    }
    let lufs = payload.normalize_lufs.map(|v| v.clamp(-30.0, -6.0));
    let mut track_specs = if let Some(explicit) = payload.tracks {
        explicit
    } else {
        let rows = state.db.list_project_tracks(&project.id).await?;
        let mut specs = Vec::with_capacity(rows.len());
        for tr in rows {
            let clips = state.db.list_clips_for_track(&tr.id).await?;
            specs.push(TimelineTrackSpec {
                id: Some(tr.id),
                name: tr.name,
                track_type: tr.track_type,
                order_index: tr.order_index,
                gain_db: tr.gain_db,
                pan: tr.pan,
                muted: tr.muted,
                solo: tr.solo,
                clips: clips
                    .into_iter()
                    .map(|c| TimelineClipSpec {
                        id: Some(c.id),
                        generation_id: c.generation_id,
                        label: c.label,
                        audio_path: c.audio_path,
                        start_sec: c.start_sec,
                        offset_sec: c.offset_sec,
                        duration_sec: c.duration_sec,
                        fade_in_sec: c.fade_in_sec,
                        fade_out_sec: c.fade_out_sec,
                        gain_db: c.gain_db,
                    })
                    .collect(),
            });
        }
        specs
    };

    let outputs_dir = state.settings.read().await.outputs_dir();
    fs::create_dir_all(&outputs_dir)?;
    let outputs_root = fs::canonicalize(&outputs_dir)
        .map_err(|e| AppError::Internal(format!("outputs_dir unavailable: {e}")))?;
    for tr in &mut track_specs {
        for clip in &mut tr.clips {
            let resolved = resolve_clip_audio_path(&outputs_root, &clip.audio_path)?;
            clip.audio_path = resolved.to_string_lossy().into_owned();
        }
    }

    let filename = format!(
        "timeline_{}.{fmt}",
        &Uuid::new_v4().simple().to_string()[..10]
    );
    let out_path = outputs_dir.join(&filename);
    let out_path_job = out_path.clone();
    let filename_job = filename.clone();
    let bgm_ducking = payload.bgm_ducking;

    let (job_state, rx) = state
        .queue
        .submit("timeline_export", 2, json!({ "project_id": project_id }), move || async move {
            let duration_sec = render_timeline_mix(&track_specs, &out_path_job, &fmt, lufs, bgm_ducking)
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({
                "filename": filename_job,
                "audio_path": out_path_job.to_string_lossy(),
                "audio_url": format!("/api/v1/outputs/{filename_job}"),
                "duration_sec": duration_sec,
                "format": fmt,
            }))
        })
        .await;

    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("Timeline export channel dropped".into()))?
        .map_err(AppError::Internal)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(Json(result))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_invalid_clip_path(err: AppError) {
        assert!(matches!(err, AppError::BadRequest(ref msg) if msg == "Invalid clip audio path"));
    }

    #[test]
    fn resolve_clip_audio_path_allows_files_inside_outputs_root() {
        let tmp = tempfile::tempdir().unwrap();
        let outputs_dir = tmp.path().join("outputs");
        let nested_dir = outputs_dir.join("stems_sub");
        fs::create_dir_all(&nested_dir).unwrap();
        let root_file = outputs_dir.join("clip.wav");
        let nested_file = nested_dir.join("vocals.wav");
        fs::write(&root_file, b"wav").unwrap();
        fs::write(&nested_file, b"wav").unwrap();

        let outputs_root = fs::canonicalize(&outputs_dir).unwrap();
        let expected_root = fs::canonicalize(&root_file).unwrap();
        let expected_nested = fs::canonicalize(&nested_file).unwrap();

        assert_eq!(
            resolve_clip_audio_path(&outputs_root, "clip.wav").unwrap(),
            expected_root
        );
        assert_eq!(
            resolve_clip_audio_path(&outputs_root, "stems_sub/vocals.wav").unwrap(),
            expected_nested
        );
        assert_eq!(
            resolve_clip_audio_path(&outputs_root, &nested_file.to_string_lossy()).unwrap(),
            expected_nested
        );
    }

    #[test]
    fn resolve_clip_audio_path_rejects_escapes_and_non_files_uniformly() {
        let tmp = tempfile::tempdir().unwrap();
        let outputs_dir = tmp.path().join("outputs");
        let sibling_dir = tmp.path().join("outputs_evil");
        fs::create_dir_all(&outputs_dir).unwrap();
        fs::create_dir_all(&sibling_dir).unwrap();

        let outside_file = tmp.path().join("outside.wav");
        let sibling_file = sibling_dir.join("x.wav");
        let missing_outside = tmp.path().join("does_not_exist.wav");
        fs::write(&outside_file, b"secret").unwrap();
        fs::write(&sibling_file, b"secret").unwrap();

        let outputs_root = fs::canonicalize(&outputs_dir).unwrap();

        assert_invalid_clip_path(
            resolve_clip_audio_path(&outputs_root, &outside_file.to_string_lossy()).unwrap_err(),
        );
        assert_invalid_clip_path(
            resolve_clip_audio_path(&outputs_root, &missing_outside.to_string_lossy()).unwrap_err(),
        );
        assert_invalid_clip_path(
            resolve_clip_audio_path(&outputs_root, "../outside.wav").unwrap_err(),
        );
        assert_invalid_clip_path(
            resolve_clip_audio_path(&outputs_root, &sibling_file.to_string_lossy()).unwrap_err(),
        );
        assert_invalid_clip_path(
            resolve_clip_audio_path(&outputs_root, &outputs_root.to_string_lossy()).unwrap_err(),
        );

        #[cfg(unix)]
        {
            let link_path = outputs_dir.join("escape_link.wav");
            std::os::unix::fs::symlink(&outside_file, &link_path).unwrap();
            assert_invalid_clip_path(
                resolve_clip_audio_path(&outputs_root, "escape_link.wav").unwrap_err(),
            );
            assert_invalid_clip_path(
                resolve_clip_audio_path(&outputs_root, &link_path.to_string_lossy()).unwrap_err(),
            );
        }
    }
}
