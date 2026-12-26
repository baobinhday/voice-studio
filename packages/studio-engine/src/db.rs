// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! SQLite persistence layer (`sqlx`) matching the 12-table `studio.db` schema.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::Utc;
use serde_json::Value;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};
use sqlx::{Row, SqlitePool};
use tracing::warn;
use uuid::Uuid;

use crate::error::AppError;

/// Scope of stored absolute path columns to rewrite during directory relocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathRewriteScope {
    HfHome,
    DataDir,
}

fn rewrite_path_prefix_str(
    stored: &str,
    old_root: &Path,
    new_root: &Path,
    case_insensitive: bool,
) -> Option<String> {
    let clean_stored = crate::config::strip_windows_verbatim_prefix(PathBuf::from(stored));
    let clean_old = crate::config::strip_windows_verbatim_prefix(old_root.to_path_buf());
    let clean_new = crate::config::strip_windows_verbatim_prefix(new_root.to_path_buf());

    let s_str = clean_stored.to_string_lossy();
    let old_str = clean_old.to_string_lossy();
    let s_uni = s_str.replace('\\', "/");
    let old_uni_raw = old_str.replace('\\', "/");
    let old_uni = old_uni_raw.trim_end_matches('/');
    if old_uni.is_empty() {
        return None;
    }

    let s_cmp = if case_insensitive {
        s_uni.to_ascii_lowercase()
    } else {
        s_uni.clone()
    };
    let old_cmp = if case_insensitive {
        old_uni.to_ascii_lowercase()
    } else {
        old_uni.to_string()
    };

    let rel_suffix = if s_cmp == old_cmp {
        ""
    } else if s_cmp.starts_with(&old_cmp)
        && s_uni.as_bytes().get(old_uni.len()) == Some(&b'/')
    {
        &s_uni[old_uni.len() + 1..]
    } else {
        return None;
    };

    let joined = if rel_suffix.is_empty() {
        clean_new
    } else {
        let mut buf = clean_new;
        for part in rel_suffix.split('/').filter(|p| !p.is_empty()) {
            buf.push(part);
        }
        buf
    };
    Some(joined.to_string_lossy().to_string())
}

/// Monotonic schema version stored in SQLite `PRAGMA user_version`.
pub const CURRENT_SCHEMA_VERSION: i64 = 3;

/// Aggregate usage counters shown in the desktop tray popover.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct UsageSummary {
    pub installed_models_count: i64,
    pub total_generations: i64,
    pub total_audio_seconds: f64,
    pub total_music_tracks: i64,
    pub total_voices: i64,
    pub stt_jobs_completed: i64,
}

/// Active API key row returned by [`Database::list_active_api_keys`].
#[derive(Debug, Clone)]
pub struct ApiKeyRow {
    pub id: String,
    pub name: String,
    pub key_prefix: String,
    pub key_hash: String,
    pub secret_key: Option<String>,
    pub created_at: String,
}

/// Row from `models` table.
#[derive(Debug, Clone)]
pub struct ModelRow {
    pub id: String,
    pub hf_repo_id: String,
    pub revision_sha: String,
    pub task_type: String,
    pub driver_id: String,
    pub local_path: String,
    pub size_bytes: i64,
    pub trust_remote_code_approved: bool,
    pub status: String,
    pub metadata_json: String,
    pub created_at: String,
    /// Voice chosen by the user for requests without one: `preset:<vid>` or a saved voice ID.
    pub default_voice: Option<String>,
}

/// Input parameters for upserting a `models` row.
#[derive(Debug, Clone)]
pub struct NewModel<'a> {
    pub hf_repo_id: &'a str,
    pub revision_sha: &'a str,
    pub task_type: &'a str,
    pub driver_id: &'a str,
    pub local_path: &'a str,
    pub size_bytes: i64,
    pub trust_remote_code_approved: bool,
    pub status: &'a str,
    pub metadata_json: &'a str,
}

/// Row from `voice_profiles` table.
#[derive(Debug, Clone)]
pub struct VoiceProfileRow {
    pub id: String,
    pub voice_type: String,
    pub source_model_id: Option<String>,
    pub preset_voice_id: Option<String>,
    pub name: String,
    pub language: String,
    pub description: String,
    pub default_model_id: Option<String>,
    pub design_prompt: Option<String>,
    pub tags_json: String,
    pub gender: String,
    pub age: String,
    pub accent: String,
    pub style: String,
    pub favorite: bool,
    pub is_default: bool,
    pub is_customized: bool,
    pub pitch_semitones: f32,
    pub warmth_db: f32,
    pub brightness_db: f32,
    pub created_at: String,
}

/// Row from `voice_samples` table.
#[derive(Debug, Clone)]
pub struct VoiceSampleRow {
    pub id: String,
    pub voice_id: String,
    pub audio_path: String,
    pub transcript: String,
    pub duration_sec: f64,
}

/// Row from `generations` table.
#[derive(Debug, Clone)]
pub struct GenerationRow {
    pub id: String,
    pub model_id: Option<String>,
    pub voice_id: Option<String>,
    pub text_input: String,
    pub audio_path: String,
    pub sample_rate: i64,
    pub duration_sec: f64,
    pub params_json: String,
    pub created_at: String,
}

/// Input parameters for creating a `voice_profiles` row.
#[derive(Debug, Clone)]
pub struct NewVoiceProfile<'a> {
    pub voice_type: &'a str,
    pub source_model_id: Option<&'a str>,
    pub preset_voice_id: Option<&'a str>,
    pub name: &'a str,
    pub language: &'a str,
    pub description: &'a str,
    pub default_model_id: Option<&'a str>,
    pub design_prompt: Option<&'a str>,
    pub tags_json: &'a str,
    pub gender: &'a str,
    pub age: &'a str,
    pub accent: &'a str,
    pub style: &'a str,
    pub favorite: bool,
    pub is_default: bool,
}

/// Optional fields updated on a `voice_profiles` row.
#[derive(Debug, Clone, Default)]
pub struct VoiceProfilePatch {
    pub name: Option<String>,
    pub language: Option<String>,
    pub description: Option<String>,
    pub default_model_id: Option<String>,
    pub design_prompt: Option<String>,
    pub tags_json: Option<String>,
    pub gender: Option<String>,
    pub age: Option<String>,
    pub accent: Option<String>,
    pub style: Option<String>,
    pub favorite: Option<bool>,
    pub is_default: Option<bool>,
    pub is_customized: Option<bool>,
    pub pitch_semitones: Option<f32>,
    pub warmth_db: Option<f32>,
    pub brightness_db: Option<f32>,
}

/// Row from `projects` table.
#[derive(Debug, Clone)]
pub struct ProjectRow {
    pub id: String,
    pub name: String,
    pub project_type: String,
    pub metadata_json: String,
    pub created_at: String,
    pub updated_at: String,
}

/// Row from `timeline_tracks` table.
#[derive(Debug, Clone)]
pub struct TimelineTrackRow {
    pub id: String,
    pub project_id: String,
    pub name: String,
    pub track_type: String,
    pub order_index: i64,
    pub gain_db: f64,
    pub pan: f64,
    pub muted: bool,
    pub solo: bool,
}

/// Row from `timeline_clips` table.
#[derive(Debug, Clone)]
pub struct TimelineClipRow {
    pub id: String,
    pub track_id: String,
    pub generation_id: Option<String>,
    pub label: String,
    pub audio_path: String,
    pub start_sec: f64,
    pub offset_sec: f64,
    pub duration_sec: f64,
    pub fade_in_sec: f64,
    pub fade_out_sec: f64,
    pub gain_db: f64,
}

/// Input spec for replacing a track inside `replace_project_tracks`.
#[derive(Debug, Clone)]
pub struct NewTimelineTrack {
    pub id: Option<String>,
    pub name: String,
    pub track_type: String,
    pub gain_db: f64,
    pub pan: f64,
    pub muted: bool,
    pub solo: bool,
    pub clips: Vec<NewTimelineClip>,
}

/// Input spec for replacing a clip inside `replace_project_tracks`.
#[derive(Debug, Clone)]
pub struct NewTimelineClip {
    pub id: Option<String>,
    pub generation_id: Option<String>,
    pub label: String,
    pub audio_path: String,
    pub start_sec: f64,
    pub offset_sec: f64,
    pub duration_sec: f64,
    pub fade_in_sec: f64,
    pub fade_out_sec: f64,
    pub gain_db: f64,
}

/// Row from `music_tracks` table.
#[derive(Debug, Clone)]
pub struct MusicTrackRow {
    pub id: String,
    pub title: String,
    pub mode: String,
    pub parent_track_id: Option<String>,
    pub model_id: Option<String>,
    pub voice_id: Option<String>,
    pub prompt: String,
    pub lyrics: String,
    pub style_tags: String,
    pub instrumental: bool,
    pub language: Option<String>,
    pub bpm: Option<i64>,
    pub musical_key: Option<String>,
    pub duration_sec: f64,
    pub sample_rate: i64,
    pub seed: Option<i64>,
    pub audio_path: String,
    pub stems_json: String,
    pub params_json: String,
    pub created_at: String,
}

/// Input parameters for inserting a `music_tracks` row.
#[derive(Debug, Clone)]
pub struct NewMusicTrack<'a> {
    pub id: Option<&'a str>,
    pub title: &'a str,
    pub mode: &'a str,
    pub parent_track_id: Option<&'a str>,
    pub model_id: Option<&'a str>,
    pub voice_id: Option<&'a str>,
    pub prompt: &'a str,
    pub lyrics: &'a str,
    pub style_tags: &'a str,
    pub instrumental: bool,
    pub language: Option<&'a str>,
    pub bpm: Option<i64>,
    pub musical_key: Option<&'a str>,
    pub duration_sec: f64,
    pub sample_rate: i64,
    pub seed: Option<i64>,
    pub audio_path: &'a str,
    pub stems_json: &'a str,
    pub params_json: &'a str,
}

const TABLE_STATEMENTS: &[&str] = &[
    r#"CREATE TABLE IF NOT EXISTS models (
        id VARCHAR(36) PRIMARY KEY,
        hf_repo_id VARCHAR(255) NOT NULL UNIQUE,
        revision_sha VARCHAR(64) NOT NULL DEFAULT 'main',
        task_type VARCHAR(16) NOT NULL,
        driver_id VARCHAR(64) NOT NULL,
        local_path TEXT NOT NULL DEFAULT '',
        size_bytes INTEGER NOT NULL DEFAULT 0,
        trust_remote_code_approved BOOLEAN NOT NULL DEFAULT 0,
        status VARCHAR(32) NOT NULL DEFAULT 'ready',
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at DATETIME NOT NULL,
        default_voice TEXT
    )"#,
    r#"CREATE TABLE IF NOT EXISTS adapters (
        id VARCHAR(64) PRIMARY KEY,
        name VARCHAR(128) NOT NULL,
        version VARCHAR(32) NOT NULL DEFAULT '1.0.0',
        venv_path TEXT NOT NULL DEFAULT '',
        manifest_json TEXT NOT NULL DEFAULT '{}',
        is_builtin BOOLEAN NOT NULL DEFAULT 1
    )"#,
    r#"CREATE TABLE IF NOT EXISTS voice_profiles (
        id VARCHAR(36) PRIMARY KEY,
        voice_type VARCHAR(16) NOT NULL DEFAULT 'cloned',
        source_model_id VARCHAR(36) REFERENCES models(id) ON DELETE CASCADE,
        preset_voice_id VARCHAR(128),
        name VARCHAR(128) NOT NULL,
        language VARCHAR(32) NOT NULL DEFAULT 'vi',
        description TEXT NOT NULL DEFAULT '',
        default_model_id VARCHAR(36),
        design_prompt TEXT,
        tags_json TEXT NOT NULL DEFAULT '[]',
        gender VARCHAR(16) NOT NULL DEFAULT '',
        age VARCHAR(16) NOT NULL DEFAULT '',
        accent VARCHAR(32) NOT NULL DEFAULT '',
        style VARCHAR(32) NOT NULL DEFAULT '',
        favorite BOOLEAN NOT NULL DEFAULT 0,
        is_default BOOLEAN NOT NULL DEFAULT 0,
        is_customized BOOLEAN NOT NULL DEFAULT 0,
        pitch_semitones REAL NOT NULL DEFAULT 0.0,
        warmth_db REAL NOT NULL DEFAULT 0.0,
        brightness_db REAL NOT NULL DEFAULT 0.0,
        created_at DATETIME NOT NULL
    )"#,
    r#"CREATE TABLE IF NOT EXISTS voice_samples (
        id VARCHAR(36) PRIMARY KEY,
        voice_id VARCHAR(36) NOT NULL REFERENCES voice_profiles(id) ON DELETE CASCADE,
        audio_path TEXT NOT NULL,
        transcript TEXT NOT NULL DEFAULT '',
        duration_sec FLOAT NOT NULL DEFAULT 0.0
    )"#,
    r#"CREATE TABLE IF NOT EXISTS generations (
        id VARCHAR(36) PRIMARY KEY,
        model_id VARCHAR(36) REFERENCES models(id) ON DELETE SET NULL,
        voice_id VARCHAR(36) REFERENCES voice_profiles(id) ON DELETE SET NULL,
        text_input TEXT NOT NULL,
        audio_path TEXT NOT NULL,
        sample_rate INTEGER NOT NULL DEFAULT 24000,
        duration_sec FLOAT NOT NULL DEFAULT 0.0,
        params_json TEXT NOT NULL DEFAULT '{}',
        created_at DATETIME NOT NULL
    )"#,
    r#"CREATE TABLE IF NOT EXISTS jobs (
        id VARCHAR(36) PRIMARY KEY,
        job_type VARCHAR(64) NOT NULL,
        priority INTEGER NOT NULL DEFAULT 1,
        status VARCHAR(32) NOT NULL DEFAULT 'queued',
        progress FLOAT NOT NULL DEFAULT 0.0,
        error_message TEXT,
        result_json TEXT NOT NULL DEFAULT '{}',
        created_at DATETIME NOT NULL
    )"#,
    r#"CREATE TABLE IF NOT EXISTS settings (
        key VARCHAR(128) PRIMARY KEY,
        value_json TEXT NOT NULL DEFAULT 'null'
    )"#,
    r#"CREATE TABLE IF NOT EXISTS api_keys (
        id VARCHAR(36) PRIMARY KEY,
        name VARCHAR(128) NOT NULL,
        key_prefix VARCHAR(16) NOT NULL,
        key_hash VARCHAR(64) NOT NULL UNIQUE,
        secret_key TEXT,
        revoked BOOLEAN NOT NULL DEFAULT 0,
        created_at DATETIME NOT NULL
    )"#,
    r#"CREATE TABLE IF NOT EXISTS projects (
        id VARCHAR(36) PRIMARY KEY,
        name VARCHAR(128) NOT NULL,
        project_type VARCHAR(32) NOT NULL DEFAULT 'timeline',
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at DATETIME NOT NULL,
        updated_at DATETIME NOT NULL
    )"#,
    r#"CREATE TABLE IF NOT EXISTS timeline_tracks (
        id VARCHAR(36) PRIMARY KEY,
        project_id VARCHAR(36) NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        name VARCHAR(128) NOT NULL DEFAULT 'Track',
        track_type VARCHAR(16) NOT NULL DEFAULT 'voice',
        order_index INTEGER NOT NULL DEFAULT 0,
        gain_db FLOAT NOT NULL DEFAULT 0.0,
        pan FLOAT NOT NULL DEFAULT 0.0,
        muted BOOLEAN NOT NULL DEFAULT 0,
        solo BOOLEAN NOT NULL DEFAULT 0
    )"#,
    r#"CREATE TABLE IF NOT EXISTS timeline_clips (
        id VARCHAR(36) PRIMARY KEY,
        track_id VARCHAR(36) NOT NULL REFERENCES timeline_tracks(id) ON DELETE CASCADE,
        generation_id VARCHAR(36) REFERENCES generations(id) ON DELETE SET NULL,
        label VARCHAR(128) NOT NULL DEFAULT 'Clip',
        audio_path TEXT NOT NULL,
        start_sec FLOAT NOT NULL DEFAULT 0.0,
        offset_sec FLOAT NOT NULL DEFAULT 0.0,
        duration_sec FLOAT NOT NULL DEFAULT 0.0,
        fade_in_sec FLOAT NOT NULL DEFAULT 0.0,
        fade_out_sec FLOAT NOT NULL DEFAULT 0.0,
        gain_db FLOAT NOT NULL DEFAULT 0.0
    )"#,
    r#"CREATE TABLE IF NOT EXISTS music_tracks (
        id VARCHAR(36) PRIMARY KEY,
        title VARCHAR(200) NOT NULL DEFAULT 'Untitled Track',
        mode VARCHAR(24) NOT NULL DEFAULT 'create',
        parent_track_id VARCHAR(36) REFERENCES music_tracks(id) ON DELETE SET NULL,
        model_id VARCHAR(36) REFERENCES models(id) ON DELETE SET NULL,
        voice_id VARCHAR(36) REFERENCES voice_profiles(id) ON DELETE SET NULL,
        prompt TEXT NOT NULL DEFAULT '',
        lyrics TEXT NOT NULL DEFAULT '',
        style_tags TEXT NOT NULL DEFAULT '',
        instrumental BOOLEAN NOT NULL DEFAULT 0,
        language VARCHAR(32),
        bpm INTEGER,
        musical_key VARCHAR(32),
        duration_sec FLOAT NOT NULL DEFAULT 0.0,
        sample_rate INTEGER NOT NULL DEFAULT 44100,
        seed INTEGER,
        audio_path TEXT NOT NULL,
        stems_json TEXT NOT NULL DEFAULT '{}',
        params_json TEXT NOT NULL DEFAULT '{}',
        created_at DATETIME NOT NULL
    )"#,
];

/// Additive columns introduced since `v1.0.0`, applied strictly BEFORE `INDEX_STATEMENTS`.
const COLUMN_MIGRATIONS: &[(&str, &str, &str)] = &[
    ("api_keys", "secret_key", "TEXT"),
    ("models", "default_voice", "TEXT"),
    (
        "voice_profiles",
        "voice_type",
        "VARCHAR(16) NOT NULL DEFAULT 'cloned'",
    ),
    ("voice_profiles", "source_model_id", "VARCHAR(36)"),
    ("voice_profiles", "preset_voice_id", "VARCHAR(128)"),
    ("voice_profiles", "default_model_id", "VARCHAR(36)"),
    ("voice_profiles", "design_prompt", "TEXT"),
    ("voice_profiles", "tags_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("voice_profiles", "gender", "VARCHAR(16) NOT NULL DEFAULT ''"),
    ("voice_profiles", "age", "VARCHAR(16) NOT NULL DEFAULT ''"),
    ("voice_profiles", "accent", "VARCHAR(32) NOT NULL DEFAULT ''"),
    ("voice_profiles", "style", "VARCHAR(32) NOT NULL DEFAULT ''"),
    (
        "voice_profiles",
        "favorite",
        "BOOLEAN NOT NULL DEFAULT 0",
    ),
    (
        "voice_profiles",
        "is_default",
        "BOOLEAN NOT NULL DEFAULT 0",
    ),
    (
        "voice_profiles",
        "is_customized",
        "BOOLEAN NOT NULL DEFAULT 0",
    ),
    (
        "voice_profiles",
        "pitch_semitones",
        "REAL NOT NULL DEFAULT 0.0",
    ),
    ("voice_profiles", "warmth_db", "REAL NOT NULL DEFAULT 0.0"),
    (
        "voice_profiles",
        "brightness_db",
        "REAL NOT NULL DEFAULT 0.0",
    ),
    (
        "models",
        "revision_sha",
        "VARCHAR(64) NOT NULL DEFAULT 'main'",
    ),
    (
        "models",
        "trust_remote_code_approved",
        "BOOLEAN NOT NULL DEFAULT 0",
    ),
    ("models", "status", "VARCHAR(32) NOT NULL DEFAULT 'ready'"),
    ("models", "metadata_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("music_tracks", "parent_track_id", "VARCHAR(36)"),
    ("music_tracks", "voice_id", "VARCHAR(36)"),
    ("music_tracks", "style_tags", "TEXT NOT NULL DEFAULT ''"),
    (
        "music_tracks",
        "instrumental",
        "BOOLEAN NOT NULL DEFAULT 0",
    ),
    ("music_tracks", "language", "VARCHAR(32)"),
    ("music_tracks", "bpm", "INTEGER"),
    ("music_tracks", "musical_key", "VARCHAR(32)"),
    ("music_tracks", "seed", "INTEGER"),
    ("music_tracks", "stems_json", "TEXT NOT NULL DEFAULT '{}'"),
    ("music_tracks", "params_json", "TEXT NOT NULL DEFAULT '{}'"),
];

const INDEX_STATEMENTS: &[&str] = &[
    "CREATE INDEX IF NOT EXISTS ix_models_hf_repo_id ON models (hf_repo_id)",
    "CREATE INDEX IF NOT EXISTS ix_models_task_type ON models (task_type)",
    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_voice_type ON voice_profiles (voice_type)",
    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_source_model_id ON voice_profiles (source_model_id)",
    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_preset_voice_id ON voice_profiles (preset_voice_id)",
    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_name ON voice_profiles (name)",
    "CREATE INDEX IF NOT EXISTS ix_voice_samples_voice_id ON voice_samples (voice_id)",
    "CREATE INDEX IF NOT EXISTS ix_jobs_job_type ON jobs (job_type)",
    "CREATE INDEX IF NOT EXISTS ix_jobs_status ON jobs (status)",
    "CREATE INDEX IF NOT EXISTS ix_api_keys_key_hash ON api_keys (key_hash)",
    "CREATE INDEX IF NOT EXISTS ix_timeline_tracks_project_id ON timeline_tracks (project_id)",
    "CREATE INDEX IF NOT EXISTS ix_timeline_clips_track_id ON timeline_clips (track_id)",
];

/// Thin handle over the shared `sqlx::SqlitePool`.
#[derive(Clone)]
pub struct Database {
    pool: SqlitePool,
    db_path: Option<PathBuf>,
}

impl Database {
    /// Open (creating if absent) the SQLite database in WAL mode with foreign keys enabled.
    pub async fn connect(db_path: &Path) -> Result<Self, AppError> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let dsn = format!("sqlite://{}", db_path.display());
        let opts = SqliteConnectOptions::from_str(&dsn)
            .map_err(|e| AppError::Internal(format!("invalid sqlite path: {e}")))?
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .foreign_keys(true);
        let pool = SqlitePoolOptions::new()
            .max_connections(8)
            .connect_with(opts)
            .await?;
        Ok(Self {
            pool,
            db_path: Some(db_path.to_path_buf()),
        })
    }

    #[must_use]
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    async fn backup_before_migration(&self, from_version: i64) {
        let Some(ref db_path) = self.db_path else {
            return;
        };
        let Ok(meta) = fs::metadata(db_path) else {
            return;
        };
        if meta.len() == 0 {
            return;
        }
        let table_count: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
        )
        .fetch_one(&self.pool)
        .await
        .unwrap_or(0);
        if table_count == 0 {
            return;
        }
        let _ = sqlx::query("PRAGMA wal_checkpoint(TRUNCATE)")
            .execute(&self.pool)
            .await;

        let Some(parent) = db_path.parent() else {
            return;
        };
        let backups_dir = parent.join("backups");
        if let Err(err) = fs::create_dir_all(&backups_dir) {
            warn!("Could not create DB backup dir {}: {err}", backups_dir.display());
            return;
        }
        let epoch_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let backup_name = format!("studio.db.bak-v{from_version}-{epoch_ms}");
        let backup_path = backups_dir.join(backup_name);
        if let Err(err) = fs::copy(db_path, &backup_path) {
            warn!("Failed to back up DB to {}: {err}", backup_path.display());
            return;
        }

        if let Ok(entries) = fs::read_dir(&backups_dir) {
            let mut baks: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("studio.db.bak-"))
                })
                .collect();
            baks.sort_by_key(|p| {
                fs::metadata(p)
                    .and_then(|m| m.modified())
                    .ok()
                    .map(|t| (t, p.clone()))
            });
            while baks.len() > 3 {
                let oldest = baks.remove(0);
                let _ = fs::remove_file(oldest);
            }
        }
    }

    /// Initialize all 12 tables, run additive column migrations with backup, and create indexes.
    pub async fn init_schema(&self) -> Result<(), AppError> {
        let current_version: i64 = sqlx::query_scalar("PRAGMA user_version")
            .fetch_one(&self.pool)
            .await
            .unwrap_or(0);

        if current_version < CURRENT_SCHEMA_VERSION {
            self.backup_before_migration(current_version).await;
        }

        for stmt in TABLE_STATEMENTS {
            sqlx::query(stmt).execute(&self.pool).await?;
        }

        let mut table_cols: HashMap<&'static str, HashSet<String>> = HashMap::new();
        for &(table, col, col_def) in COLUMN_MIGRATIONS {
            let cols = match table_cols.get(table) {
                Some(cached) => cached,
                None => {
                    let pragma = format!("PRAGMA table_info({table})");
                    let fetched: HashSet<String> = sqlx::query(&pragma)
                        .fetch_all(&self.pool)
                        .await?
                        .into_iter()
                        .filter_map(|row| row.try_get::<String, _>("name").ok())
                        .collect();
                    table_cols.entry(table).or_insert(fetched)
                }
            };
            if !cols.is_empty() && !cols.contains(col) {
                let ddl = format!("ALTER TABLE {table} ADD COLUMN {col} {col_def}");
                sqlx::query(&ddl).execute(&self.pool).await?;
            }
        }

        for stmt in INDEX_STATEMENTS {
            sqlx::query(stmt).execute(&self.pool).await?;
        }

        if current_version < CURRENT_SCHEMA_VERSION {
            let set_ver = format!("PRAGMA user_version = {CURRENT_SCHEMA_VERSION}");
            sqlx::query(&set_ver).execute(&self.pool).await?;
        }
        Ok(())
    }

    /// Load all key/value settings decoded from JSON.
    pub async fn get_all_settings(&self) -> Result<HashMap<String, Value>, AppError> {
        let rows = sqlx::query("SELECT key, value_json FROM settings")
            .fetch_all(&self.pool)
            .await?;
        let mut out = HashMap::with_capacity(rows.len());
        for row in rows {
            let key: String = row.try_get("key")?;
            let raw: String = row.try_get("value_json")?;
            let val = serde_json::from_str::<Value>(&raw).unwrap_or(Value::Null);
            out.insert(key, val);
        }
        Ok(out)
    }

    /// Insert or update a single JSON-encoded setting.
    pub async fn upsert_setting(&self, key: &str, value: &Value) -> Result<(), AppError> {
        let encoded = serde_json::to_string(value)
            .map_err(|e| AppError::Internal(format!("json encode failed: {e}")))?;
        sqlx::query(
            "INSERT INTO settings (key, value_json) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
        )
        .bind(key)
        .bind(encoded)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Fetch a single JSON-encoded setting by key.
    pub async fn get_setting(&self, key: &str) -> Result<Option<Value>, AppError> {
        let row = sqlx::query("SELECT value_json FROM settings WHERE key = ?1")
            .bind(key)
            .fetch_optional(&self.pool)
            .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let raw: String = row.try_get("value_json")?;
        Ok(Some(serde_json::from_str::<Value>(&raw).unwrap_or(Value::Null)))
    }

    /// Return all non-revoked API keys sorted newest first.
    pub async fn list_active_api_keys(&self) -> Result<Vec<ApiKeyRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, name, key_prefix, key_hash, secret_key, created_at
             FROM api_keys WHERE revoked = 0 ORDER BY created_at DESC",
        )
        .fetch_all(&self.pool)
        .await?;
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(ApiKeyRow {
                id: row.try_get("id")?,
                name: row.try_get("name")?,
                key_prefix: row.try_get("key_prefix")?,
                key_hash: row.try_get("key_hash")?,
                secret_key: row.try_get("secret_key")?,
                created_at: row.try_get("created_at")?,
            });
        }
        Ok(out)
    }

    /// Persist a newly generated API key record.
    pub async fn insert_api_key(
        &self,
        name: &str,
        key_prefix: &str,
        key_hash: &str,
        secret_key: &str,
    ) -> Result<ApiKeyRow, AppError> {
        let id = Uuid::new_v4().to_string();
        let created_at = Utc::now().to_rfc3339();
        sqlx::query(
            "INSERT INTO api_keys (id, name, key_prefix, key_hash, secret_key, revoked, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 0, ?6)",
        )
        .bind(&id)
        .bind(name)
        .bind(key_prefix)
        .bind(key_hash)
        .bind(secret_key)
        .bind(&created_at)
        .execute(&self.pool)
        .await?;
        Ok(ApiKeyRow {
            id,
            name: name.to_string(),
            key_prefix: key_prefix.to_string(),
            key_hash: key_hash.to_string(),
            secret_key: Some(secret_key.to_string()),
            created_at,
        })
    }

    /// Revoke an active API key, returning its `key_hash` if revoked.
    pub async fn revoke_api_key(&self, key_id: &str) -> Result<Option<String>, AppError> {
        let row = sqlx::query("SELECT key_hash, revoked FROM api_keys WHERE id = ?1")
            .bind(key_id)
            .fetch_optional(&self.pool)
            .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let revoked: bool = row.try_get("revoked")?;
        if revoked {
            return Ok(None);
        }
        let key_hash: String = row.try_get("key_hash")?;
        sqlx::query("UPDATE api_keys SET revoked = 1 WHERE id = ?1")
            .bind(key_id)
            .execute(&self.pool)
            .await?;
        Ok(Some(key_hash))
    }

    /// Delete all generation history records.
    pub async fn clear_generations(&self) -> Result<(), AppError> {
        sqlx::query("DELETE FROM generations").execute(&self.pool).await?;
        Ok(())
    }

    fn map_model_row(row: &sqlx::sqlite::SqliteRow) -> Result<ModelRow, AppError> {
        Ok(ModelRow {
            id: row.try_get("id")?,
            hf_repo_id: row.try_get("hf_repo_id")?,
            revision_sha: row.try_get("revision_sha")?,
            task_type: row.try_get("task_type")?,
            driver_id: row.try_get("driver_id")?,
            local_path: row.try_get("local_path")?,
            size_bytes: row.try_get("size_bytes")?,
            trust_remote_code_approved: row.try_get("trust_remote_code_approved")?,
            status: row.try_get("status")?,
            metadata_json: row.try_get("metadata_json")?,
            created_at: row.try_get("created_at")?,
            default_voice: row.try_get("default_voice")?,
        })
    }

    fn map_voice_row(row: &sqlx::sqlite::SqliteRow) -> Result<VoiceProfileRow, AppError> {
        Ok(VoiceProfileRow {
            id: row.try_get("id")?,
            voice_type: row.try_get("voice_type")?,
            source_model_id: row.try_get("source_model_id")?,
            preset_voice_id: row.try_get("preset_voice_id")?,
            name: row.try_get("name")?,
            language: row.try_get("language")?,
            description: row.try_get("description")?,
            default_model_id: row.try_get("default_model_id")?,
            design_prompt: row.try_get("design_prompt")?,
            tags_json: row.try_get("tags_json")?,
            gender: row.try_get("gender")?,
            age: row.try_get("age")?,
            accent: row.try_get("accent")?,
            style: row.try_get("style")?,
            favorite: row.try_get("favorite")?,
            is_default: row.try_get("is_default")?,
            is_customized: row.try_get("is_customized")?,
            pitch_semitones: row
                .try_get::<f64, _>("pitch_semitones")
                .map(|v| v as f32)
                .unwrap_or(0.0),
            warmth_db: row
                .try_get::<f64, _>("warmth_db")
                .map(|v| v as f32)
                .unwrap_or(0.0),
            brightness_db: row
                .try_get::<f64, _>("brightness_db")
                .map(|v| v as f32)
                .unwrap_or(0.0),
            created_at: row.try_get("created_at")?,
        })
    }

    /// List all installed models newest first.
    pub async fn list_models(&self) -> Result<Vec<ModelRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, hf_repo_id, revision_sha, task_type, driver_id, local_path,
                    size_bytes, trust_remote_code_approved, status, metadata_json, created_at,
                    default_voice
             FROM models ORDER BY created_at DESC",
        )
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(Self::map_model_row).collect()
    }

    /// Fetch a model record by primary key ID.
    pub async fn get_model(&self, model_id: &str) -> Result<Option<ModelRow>, AppError> {
        let row = sqlx::query(
            "SELECT id, hf_repo_id, revision_sha, task_type, driver_id, local_path,
                    size_bytes, trust_remote_code_approved, status, metadata_json, created_at,
                    default_voice
             FROM models WHERE id = ?1",
        )
        .bind(model_id)
        .fetch_optional(&self.pool)
        .await?;
        row.as_ref().map(Self::map_model_row).transpose()
    }

    /// Fetch a model record by `hf_repo_id`.
    pub async fn get_model_by_repo(&self, repo_id: &str) -> Result<Option<ModelRow>, AppError> {
        let row = sqlx::query(
            "SELECT id, hf_repo_id, revision_sha, task_type, driver_id, local_path,
                    size_bytes, trust_remote_code_approved, status, metadata_json, created_at,
                    default_voice
             FROM models WHERE hf_repo_id = ?1",
        )
        .bind(repo_id)
        .fetch_optional(&self.pool)
        .await?;
        row.as_ref().map(Self::map_model_row).transpose()
    }

    /// Fetch the most recently created model for `task_type`.
    pub async fn get_latest_model_for_task(&self, task_type: &str) -> Result<Option<ModelRow>, AppError> {
        let row = sqlx::query(
            "SELECT id, hf_repo_id, revision_sha, task_type, driver_id, local_path,
                    size_bytes, trust_remote_code_approved, status, metadata_json, created_at,
                    default_voice
             FROM models WHERE task_type = ?1 ORDER BY created_at DESC LIMIT 1",
        )
        .bind(task_type)
        .fetch_optional(&self.pool)
        .await?;
        row.as_ref().map(Self::map_model_row).transpose()
    }

    /// List all installed models matching `task_type` newest first.
    pub async fn list_models_by_task(&self, task_type: &str) -> Result<Vec<ModelRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, hf_repo_id, revision_sha, task_type, driver_id, local_path,
                    size_bytes, trust_remote_code_approved, status, metadata_json, created_at,
                    default_voice
             FROM models WHERE task_type = ?1 ORDER BY created_at DESC",
        )
        .bind(task_type)
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(Self::map_model_row).collect()
    }

    /// Insert a model record (used by installers and tests).
    #[allow(clippy::too_many_arguments)]
    pub async fn insert_model(
        &self,
        hf_repo_id: &str,
        revision_sha: &str,
        task_type: &str,
        driver_id: &str,
        local_path: &str,
        size_bytes: i64,
        status: &str,
    ) -> Result<ModelRow, AppError> {
        let id = Uuid::new_v4().to_string();
        let created_at = Utc::now().to_rfc3339();
        sqlx::query(
            "INSERT INTO models (id, hf_repo_id, revision_sha, task_type, driver_id, local_path,
                                 size_bytes, trust_remote_code_approved, status, metadata_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, ?8, '{}', ?9)",
        )
        .bind(&id)
        .bind(hf_repo_id)
        .bind(revision_sha)
        .bind(task_type)
        .bind(driver_id)
        .bind(local_path)
        .bind(size_bytes)
        .bind(status)
        .bind(&created_at)
        .execute(&self.pool)
        .await?;
        Ok(ModelRow {
            id,
            hf_repo_id: hf_repo_id.to_string(),
            revision_sha: revision_sha.to_string(),
            task_type: task_type.to_string(),
            driver_id: driver_id.to_string(),
            local_path: local_path.to_string(),
            size_bytes,
            trust_remote_code_approved: false,
            status: status.to_string(),
            metadata_json: "{}".to_string(),
            created_at,
            default_voice: None,
        })
    }

    /// Upsert a model record keyed by `hf_repo_id`.
    pub async fn upsert_model(&self, input: NewModel<'_>) -> Result<ModelRow, AppError> {
        let id = Uuid::new_v4().to_string();
        let created_at = Utc::now().to_rfc3339();
        sqlx::query(
            "INSERT INTO models (id, hf_repo_id, revision_sha, task_type, driver_id, local_path,
                                 size_bytes, trust_remote_code_approved, status, metadata_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT(hf_repo_id) DO UPDATE SET
                 revision_sha = excluded.revision_sha,
                 task_type = excluded.task_type,
                 driver_id = excluded.driver_id,
                 local_path = excluded.local_path,
                 size_bytes = excluded.size_bytes,
                 trust_remote_code_approved = excluded.trust_remote_code_approved,
                 status = excluded.status,
                 metadata_json = excluded.metadata_json",
        )
        .bind(&id)
        .bind(input.hf_repo_id)
        .bind(input.revision_sha)
        .bind(input.task_type)
        .bind(input.driver_id)
        .bind(input.local_path)
        .bind(input.size_bytes)
        .bind(input.trust_remote_code_approved)
        .bind(input.status)
        .bind(input.metadata_json)
        .bind(&created_at)
        .execute(&self.pool)
        .await?;
        self.get_model_by_repo(input.hf_repo_id)
            .await?
            .ok_or_else(|| AppError::Internal("failed to reload upserted model".into()))
    }

    /// Delete a model record by ID, returning `true` when deleted.
    pub async fn delete_model(&self, model_id: &str) -> Result<bool, AppError> {
        let res = sqlx::query("DELETE FROM models WHERE id = ?1")
            .bind(model_id)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected() > 0)
    }

    /// Update a model's `task_type` and `driver_id` (used by startup reconciliation & cache rescan).
    pub async fn update_model_driver_and_task(
        &self,
        model_id: &str,
        task_type: &str,
        driver_id: &str,
    ) -> Result<(), AppError> {
        sqlx::query("UPDATE models SET task_type = ?2, driver_id = ?3 WHERE id = ?1")
            .bind(model_id)
            .bind(task_type)
            .bind(driver_id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    /// Set or clear the voice a model uses when a request names none.
    ///
    /// Returns `false` when the model is gone, or when a saved voice no longer has a sample. The
    /// check is part of the update, so a voice deleted meanwhile cannot become the default.
    pub async fn set_model_default_voice(
        &self,
        model_id: &str,
        default_voice: Option<&str>,
    ) -> Result<bool, AppError> {
        let res = sqlx::query(
            "UPDATE models SET default_voice = ?2 WHERE id = ?1
             AND (?2 IS NULL OR ?2 LIKE 'preset:%'
                  OR EXISTS (SELECT 1 FROM voice_samples WHERE voice_id = ?2))",
        )
        .bind(model_id)
        .bind(default_voice)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() > 0)
    }

    /// Count local generations and music tracks per `model_id`.
    pub async fn get_model_usage_counts(&self) -> Result<HashMap<String, u64>, AppError> {
        let mut counts: HashMap<String, u64> = HashMap::new();
        for sql in [
            "SELECT model_id, COUNT(*) AS cnt FROM generations WHERE model_id IS NOT NULL GROUP BY model_id",
            "SELECT model_id, COUNT(*) AS cnt FROM music_tracks WHERE model_id IS NOT NULL GROUP BY model_id",
        ] {
            let rows = sqlx::query(sql).fetch_all(&self.pool).await?;
            for row in rows {
                let model_id: String = row.try_get("model_id")?;
                let cnt: i64 = row.try_get("cnt")?;
                *counts.entry(model_id).or_insert(0) += cnt.max(0) as u64;
            }
        }
        Ok(counts)
    }

    /// List voice profiles filtered optionally by `voice_type` (`all|cloned|preset`) and `source_model_id`.
    pub async fn list_voice_profiles(
        &self,
        voice_type: Option<&str>,
        source_model_id: Option<&str>,
    ) -> Result<Vec<VoiceProfileRow>, AppError> {
        let vt = voice_type.filter(|t| *t != "all" && !t.is_empty());
        let rows = match (vt, source_model_id) {
            (Some(t), Some(m)) => {
                sqlx::query(
                    "SELECT * FROM voice_profiles WHERE voice_type = ?1 AND source_model_id = ?2
                     ORDER BY favorite DESC, is_default DESC, created_at DESC",
                )
                .bind(t)
                .bind(m)
                .fetch_all(&self.pool)
                .await?
            }
            (Some(t), None) => {
                sqlx::query(
                    "SELECT * FROM voice_profiles WHERE voice_type = ?1
                     ORDER BY favorite DESC, is_default DESC, created_at DESC",
                )
                .bind(t)
                .fetch_all(&self.pool)
                .await?
            }
            (None, Some(m)) => {
                sqlx::query(
                    "SELECT * FROM voice_profiles WHERE source_model_id = ?1
                     ORDER BY favorite DESC, is_default DESC, created_at DESC",
                )
                .bind(m)
                .fetch_all(&self.pool)
                .await?
            }
            (None, None) => {
                sqlx::query(
                    "SELECT * FROM voice_profiles
                     ORDER BY favorite DESC, is_default DESC, created_at DESC",
                )
                .fetch_all(&self.pool)
                .await?
            }
        };
        rows.iter().map(Self::map_voice_row).collect()
    }

    /// Fetch a voice profile by UUID.
    pub async fn get_voice_profile(&self, voice_id: &str) -> Result<Option<VoiceProfileRow>, AppError> {
        let row = sqlx::query("SELECT * FROM voice_profiles WHERE id = ?1")
            .bind(voice_id)
            .fetch_optional(&self.pool)
            .await?;
        row.as_ref().map(Self::map_voice_row).transpose()
    }

    /// Fetch a preset voice profile by owning model ID and model-side `preset_voice_id`.
    pub async fn get_preset_voice_profile(
        &self,
        model_id: &str,
        preset_voice_id: &str,
    ) -> Result<Option<VoiceProfileRow>, AppError> {
        let row = sqlx::query(
            "SELECT * FROM voice_profiles
             WHERE voice_type = 'preset' AND source_model_id = ?1 AND preset_voice_id = ?2
             LIMIT 1",
        )
        .bind(model_id)
        .bind(preset_voice_id)
        .fetch_optional(&self.pool)
        .await?;
        row.as_ref().map(Self::map_voice_row).transpose()
    }

    /// Fetch a cloned voice profile by exact name.
    pub async fn get_cloned_voice_by_name(&self, name: &str) -> Result<Option<VoiceProfileRow>, AppError> {
        let row = sqlx::query(
            "SELECT * FROM voice_profiles WHERE voice_type = 'cloned' AND name = ?1 LIMIT 1",
        )
        .bind(name)
        .fetch_optional(&self.pool)
        .await?;
        row.as_ref().map(Self::map_voice_row).transpose()
    }

    /// Insert a new voice profile row.
    pub async fn create_voice_profile(&self, input: NewVoiceProfile<'_>) -> Result<VoiceProfileRow, AppError> {
        let id = Uuid::new_v4().to_string();
        let created_at = Utc::now().to_rfc3339();
        sqlx::query(
            "INSERT INTO voice_profiles
             (id, voice_type, source_model_id, preset_voice_id, name, language, description,
              default_model_id, design_prompt, tags_json, gender, age, accent, style,
              favorite, is_default, is_customized, created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,0,?17)",
        )
        .bind(&id)
        .bind(input.voice_type)
        .bind(input.source_model_id)
        .bind(input.preset_voice_id)
        .bind(input.name)
        .bind(input.language)
        .bind(input.description)
        .bind(input.default_model_id)
        .bind(input.design_prompt)
        .bind(input.tags_json)
        .bind(input.gender)
        .bind(input.age)
        .bind(input.accent)
        .bind(input.style)
        .bind(input.favorite)
        .bind(input.is_default)
        .bind(&created_at)
        .execute(&self.pool)
        .await?;
        self.get_voice_profile(&id)
            .await?
            .ok_or_else(|| AppError::Internal("failed to reload created voice profile".into()))
    }

    /// Update editable fields on an existing voice profile.
    pub async fn update_voice_profile(
        &self,
        voice_id: &str,
        patch: VoiceProfilePatch,
    ) -> Result<Option<VoiceProfileRow>, AppError> {
        let Some(existing) = self.get_voice_profile(voice_id).await? else {
            return Ok(None);
        };
        let is_customized = patch.is_customized.unwrap_or(existing.is_customized);
        let clamp_opt = |v: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { 0.0 };
        let pitch_semitones = clamp_opt(
            patch.pitch_semitones.unwrap_or(existing.pitch_semitones),
            -4.0,
            4.0,
        );
        let warmth_db = clamp_opt(patch.warmth_db.unwrap_or(existing.warmth_db), -6.0, 6.0);
        let brightness_db =
            clamp_opt(patch.brightness_db.unwrap_or(existing.brightness_db), -6.0, 6.0);
        sqlx::query(
            "UPDATE voice_profiles
             SET name = ?2, language = ?3, description = ?4, default_model_id = ?5,
                 design_prompt = ?6, tags_json = ?7, gender = ?8, age = ?9,
                 accent = ?10, style = ?11, favorite = ?12, is_default = ?13, is_customized = ?14,
                 pitch_semitones = ?15, warmth_db = ?16, brightness_db = ?17
             WHERE id = ?1",
        )
        .bind(voice_id)
        .bind(patch.name.unwrap_or(existing.name))
        .bind(patch.language.unwrap_or(existing.language))
        .bind(patch.description.unwrap_or(existing.description))
        .bind(patch.default_model_id.or(existing.default_model_id))
        .bind(patch.design_prompt.or(existing.design_prompt))
        .bind(patch.tags_json.unwrap_or(existing.tags_json))
        .bind(patch.gender.unwrap_or(existing.gender))
        .bind(patch.age.unwrap_or(existing.age))
        .bind(patch.accent.unwrap_or(existing.accent))
        .bind(patch.style.unwrap_or(existing.style))
        .bind(patch.favorite.unwrap_or(existing.favorite))
        .bind(patch.is_default.unwrap_or(existing.is_default))
        .bind(is_customized)
        .bind(f64::from(pitch_semitones))
        .bind(f64::from(warmth_db))
        .bind(f64::from(brightness_db))
        .execute(&self.pool)
        .await?;
        self.get_voice_profile(voice_id).await
    }

    /// Delete a voice profile by ID (cascades `voice_samples`).
    ///
    /// Models using it as their default voice go back to their built-in default.
    pub async fn delete_voice_profile(&self, voice_id: &str) -> Result<bool, AppError> {
        let mut tx = self.pool.begin().await?;
        sqlx::query("UPDATE models SET default_voice = NULL WHERE default_voice = ?1")
            .bind(voice_id)
            .execute(&mut *tx)
            .await?;
        let res = sqlx::query("DELETE FROM voice_profiles WHERE id = ?1")
            .bind(voice_id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(res.rows_affected() > 0)
    }

    /// List reference audio samples belonging to `voice_id`.
    pub async fn list_voice_samples(&self, voice_id: &str) -> Result<Vec<VoiceSampleRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, voice_id, audio_path, transcript, duration_sec
             FROM voice_samples WHERE voice_id = ?1",
        )
        .bind(voice_id)
        .fetch_all(&self.pool)
        .await?;
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(VoiceSampleRow {
                id: row.try_get("id")?,
                voice_id: row.try_get("voice_id")?,
                audio_path: row.try_get("audio_path")?,
                transcript: row.try_get("transcript")?,
                duration_sec: row.try_get("duration_sec")?,
            });
        }
        Ok(out)
    }

    /// Insert a voice sample record.
    pub async fn insert_voice_sample(
        &self,
        voice_id: &str,
        audio_path: &str,
        transcript: &str,
        duration_sec: f64,
    ) -> Result<VoiceSampleRow, AppError> {
        let id = Uuid::new_v4().to_string();
        sqlx::query(
            "INSERT INTO voice_samples (id, voice_id, audio_path, transcript, duration_sec)
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )
        .bind(&id)
        .bind(voice_id)
        .bind(audio_path)
        .bind(transcript)
        .bind(duration_sec)
        .execute(&self.pool)
        .await?;
        Ok(VoiceSampleRow {
            id,
            voice_id: voice_id.to_string(),
            audio_path: audio_path.to_string(),
            transcript: transcript.to_string(),
            duration_sec,
        })
    }

    /// Update transcript text on a voice sample.
    pub async fn update_voice_sample_transcript(
        &self,
        voice_id: &str,
        sample_id: &str,
        transcript: &str,
    ) -> Result<Option<VoiceSampleRow>, AppError> {
        let res = sqlx::query(
            "UPDATE voice_samples SET transcript = ?3 WHERE id = ?1 AND voice_id = ?2",
        )
        .bind(sample_id)
        .bind(voice_id)
        .bind(transcript)
        .execute(&self.pool)
        .await?;
        if res.rows_affected() == 0 {
            return Ok(None);
        }
        let row = sqlx::query(
            "SELECT id, voice_id, audio_path, transcript, duration_sec
             FROM voice_samples WHERE id = ?1",
        )
        .bind(sample_id)
        .fetch_optional(&self.pool)
        .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        Ok(Some(VoiceSampleRow {
            id: row.try_get("id")?,
            voice_id: row.try_get("voice_id")?,
            audio_path: row.try_get("audio_path")?,
            transcript: row.try_get("transcript")?,
            duration_sec: row.try_get("duration_sec")?,
        }))
    }

    /// Delete a voice sample record, returning its `audio_path` if deleted.
    ///
    /// A voice left without samples cannot speak, so it also stops being a model's default voice.
    pub async fn delete_voice_sample(
        &self,
        voice_id: &str,
        sample_id: &str,
    ) -> Result<Option<String>, AppError> {
        let row = sqlx::query(
            "SELECT audio_path FROM voice_samples WHERE id = ?1 AND voice_id = ?2",
        )
        .bind(sample_id)
        .bind(voice_id)
        .fetch_optional(&self.pool)
        .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let audio_path: String = row.try_get("audio_path")?;
        let mut tx = self.pool.begin().await?;
        sqlx::query("DELETE FROM voice_samples WHERE id = ?1 AND voice_id = ?2")
            .bind(sample_id)
            .bind(voice_id)
            .execute(&mut *tx)
            .await?;
        sqlx::query(
            "UPDATE models SET default_voice = NULL WHERE default_voice = ?1
             AND NOT EXISTS (SELECT 1 FROM voice_samples WHERE voice_id = ?1)",
        )
        .bind(voice_id)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(Some(audio_path))
    }

    /// Record a generated audio output in `generations`.
    #[allow(clippy::too_many_arguments)]
    pub async fn insert_generation(
        &self,
        model_id: Option<&str>,
        voice_id: Option<&str>,
        text_input: &str,
        audio_path: &str,
        sample_rate: u32,
        duration_sec: f64,
        params_json: &str,
    ) -> Result<GenerationRow, AppError> {
        let id = Uuid::new_v4().to_string();
        let created_at = Utc::now().to_rfc3339();
        sqlx::query(
            "INSERT INTO generations
             (id, model_id, voice_id, text_input, audio_path, sample_rate, duration_sec, params_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        )
        .bind(&id)
        .bind(model_id)
        .bind(voice_id)
        .bind(text_input)
        .bind(audio_path)
        .bind(i64::from(sample_rate))
        .bind(duration_sec)
        .bind(params_json)
        .bind(&created_at)
        .execute(&self.pool)
        .await?;
        Ok(GenerationRow {
            id,
            model_id: model_id.map(str::to_string),
            voice_id: voice_id.map(str::to_string),
            text_input: text_input.to_string(),
            audio_path: audio_path.to_string(),
            sample_rate: i64::from(sample_rate),
            duration_sec,
            params_json: params_json.to_string(),
            created_at,
        })
    }

    /// List recent generations newest first.
    pub async fn list_generations(&self, limit: i64) -> Result<Vec<GenerationRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, model_id, voice_id, text_input, audio_path, sample_rate, duration_sec, params_json, created_at
             FROM generations ORDER BY created_at DESC LIMIT ?1",
        )
        .bind(limit.clamp(1, 200))
        .fetch_all(&self.pool)
        .await?;
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(GenerationRow {
                id: row.try_get("id")?,
                model_id: row.try_get("model_id")?,
                voice_id: row.try_get("voice_id")?,
                text_input: row.try_get("text_input")?,
                audio_path: row.try_get("audio_path")?,
                sample_rate: row.try_get("sample_rate")?,
                duration_sec: row.try_get("duration_sec")?,
                params_json: row.try_get("params_json")?,
                created_at: row.try_get("created_at")?,
            });
        }
        Ok(out)
    }

    /// Delete a generation record by ID, returning its `audio_path` if deleted.
    pub async fn delete_generation(&self, gen_id: &str) -> Result<Option<String>, AppError> {
        let row = sqlx::query("SELECT audio_path FROM generations WHERE id = ?1")
            .bind(gen_id)
            .fetch_optional(&self.pool)
            .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let audio_path: String = row.try_get("audio_path")?;
        sqlx::query("DELETE FROM generations WHERE id = ?1")
            .bind(gen_id)
            .execute(&self.pool)
            .await?;
        Ok(Some(audio_path))
    }

    fn map_project_row(row: &sqlx::sqlite::SqliteRow) -> Result<ProjectRow, AppError> {
        Ok(ProjectRow {
            id: row.try_get("id")?,
            name: row.try_get("name")?,
            project_type: row.try_get("project_type")?,
            metadata_json: row.try_get("metadata_json")?,
            created_at: row.try_get("created_at")?,
            updated_at: row.try_get("updated_at")?,
        })
    }

    fn map_track_row(row: &sqlx::sqlite::SqliteRow) -> Result<TimelineTrackRow, AppError> {
        Ok(TimelineTrackRow {
            id: row.try_get("id")?,
            project_id: row.try_get("project_id")?,
            name: row.try_get("name")?,
            track_type: row.try_get("track_type")?,
            order_index: row.try_get("order_index")?,
            gain_db: row.try_get("gain_db")?,
            pan: row.try_get("pan")?,
            muted: row.try_get("muted")?,
            solo: row.try_get("solo")?,
        })
    }

    fn map_clip_row(row: &sqlx::sqlite::SqliteRow) -> Result<TimelineClipRow, AppError> {
        Ok(TimelineClipRow {
            id: row.try_get("id")?,
            track_id: row.try_get("track_id")?,
            generation_id: row.try_get("generation_id")?,
            label: row.try_get("label")?,
            audio_path: row.try_get("audio_path")?,
            start_sec: row.try_get("start_sec")?,
            offset_sec: row.try_get("offset_sec")?,
            duration_sec: row.try_get("duration_sec")?,
            fade_in_sec: row.try_get("fade_in_sec")?,
            fade_out_sec: row.try_get("fade_out_sec")?,
            gain_db: row.try_get("gain_db")?,
        })
    }

    fn map_music_track_row(row: &sqlx::sqlite::SqliteRow) -> Result<MusicTrackRow, AppError> {
        Ok(MusicTrackRow {
            id: row.try_get("id")?,
            title: row.try_get("title")?,
            mode: row.try_get("mode")?,
            parent_track_id: row.try_get("parent_track_id")?,
            model_id: row.try_get("model_id")?,
            voice_id: row.try_get("voice_id")?,
            prompt: row.try_get("prompt")?,
            lyrics: row.try_get("lyrics")?,
            style_tags: row.try_get("style_tags")?,
            instrumental: row.try_get("instrumental")?,
            language: row.try_get("language")?,
            bpm: row.try_get("bpm")?,
            musical_key: row.try_get("musical_key")?,
            duration_sec: row.try_get("duration_sec")?,
            sample_rate: row.try_get("sample_rate")?,
            seed: row.try_get("seed")?,
            audio_path: row.try_get("audio_path")?,
            stems_json: row.try_get("stems_json")?,
            params_json: row.try_get("params_json")?,
            created_at: row.try_get("created_at")?,
        })
    }

    /// List all timeline projects ordered by most recently updated.
    pub async fn list_projects(&self) -> Result<Vec<ProjectRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, name, project_type, metadata_json, created_at, updated_at
             FROM projects ORDER BY updated_at DESC",
        )
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(Self::map_project_row).collect()
    }

    /// Fetch a single timeline project by ID.
    pub async fn get_project(&self, project_id: &str) -> Result<Option<ProjectRow>, AppError> {
        let row = sqlx::query(
            "SELECT id, name, project_type, metadata_json, created_at, updated_at
             FROM projects WHERE id = ?1",
        )
        .bind(project_id)
        .fetch_optional(&self.pool)
        .await?;
        row.as_ref().map(Self::map_project_row).transpose()
    }

    /// Create a timeline project with default Voice 1 and Background Music tracks.
    pub async fn create_project(
        &self,
        name: &str,
        project_type: &str,
    ) -> Result<ProjectRow, AppError> {
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        let voice_track_id = Uuid::new_v4().to_string();
        let bgm_track_id = Uuid::new_v4().to_string();

        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "INSERT INTO projects (id, name, project_type, metadata_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, '{}', ?4, ?4)",
        )
        .bind(&id)
        .bind(name)
        .bind(project_type)
        .bind(&now)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "INSERT INTO timeline_tracks
             (id, project_id, name, track_type, order_index, gain_db, pan, muted, solo)
             VALUES (?1, ?2, 'Voice 1', 'voice', 0, 0.0, 0.0, 0, 0)",
        )
        .bind(&voice_track_id)
        .bind(&id)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "INSERT INTO timeline_tracks
             (id, project_id, name, track_type, order_index, gain_db, pan, muted, solo)
             VALUES (?1, ?2, 'Background Music', 'bgm', 1, -6.0, 0.0, 0, 0)",
        )
        .bind(&bgm_track_id)
        .bind(&id)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(ProjectRow {
            id,
            name: name.to_string(),
            project_type: project_type.to_string(),
            metadata_json: "{}".to_string(),
            created_at: now.clone(),
            updated_at: now,
        })
    }

    /// List ordered tracks for `project_id`.
    pub async fn list_project_tracks(
        &self,
        project_id: &str,
    ) -> Result<Vec<TimelineTrackRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, project_id, name, track_type, order_index, gain_db, pan, muted, solo
             FROM timeline_tracks WHERE project_id = ?1 ORDER BY order_index ASC",
        )
        .bind(project_id)
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(Self::map_track_row).collect()
    }

    /// List clips for `track_id` ordered by `start_sec`.
    pub async fn list_clips_for_track(
        &self,
        track_id: &str,
    ) -> Result<Vec<TimelineClipRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, track_id, generation_id, label, audio_path,
                    start_sec, offset_sec, duration_sec, fade_in_sec, fade_out_sec, gain_db
             FROM timeline_clips WHERE track_id = ?1 ORDER BY start_sec ASC",
        )
        .bind(track_id)
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(Self::map_clip_row).collect()
    }

    /// Atomically replace tracks and clips for a project (optionally renaming it).
    pub async fn replace_project_tracks(
        &self,
        project_id: &str,
        name: Option<&str>,
        tracks: &[NewTimelineTrack],
    ) -> Result<Option<ProjectRow>, AppError> {
        let mut tx = self.pool.begin().await?;
        let existing = sqlx::query(
            "SELECT id, name, project_type, metadata_json, created_at, updated_at
             FROM projects WHERE id = ?1",
        )
        .bind(project_id)
        .fetch_optional(&mut *tx)
        .await?;
        let Some(existing_row) = existing else {
            return Ok(None);
        };
        let mut project = Self::map_project_row(&existing_row)?;
        if let Some(new_name) = name.map(str::trim).filter(|s| !s.is_empty()) {
            project.name = new_name.to_string();
        }
        project.updated_at = Utc::now().to_rfc3339();

        sqlx::query("UPDATE projects SET name = ?2, updated_at = ?3 WHERE id = ?1")
            .bind(&project.id)
            .bind(&project.name)
            .bind(&project.updated_at)
            .execute(&mut *tx)
            .await?;

        sqlx::query("DELETE FROM timeline_tracks WHERE project_id = ?1")
            .bind(&project.id)
            .execute(&mut *tx)
            .await?;

        for (idx, tr) in tracks.iter().enumerate() {
            let tid = tr
                .id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map_or_else(|| Uuid::new_v4().to_string(), str::to_string);
            sqlx::query(
                "INSERT INTO timeline_tracks
                 (id, project_id, name, track_type, order_index, gain_db, pan, muted, solo)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )
            .bind(&tid)
            .bind(&project.id)
            .bind(&tr.name)
            .bind(&tr.track_type)
            .bind(idx as i64)
            .bind(tr.gain_db)
            .bind(tr.pan)
            .bind(tr.muted)
            .bind(tr.solo)
            .execute(&mut *tx)
            .await?;

            for clip in &tr.clips {
                let cid = clip
                    .id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| Uuid::new_v4().to_string(), str::to_string);
                sqlx::query(
                    "INSERT INTO timeline_clips
                     (id, track_id, generation_id, label, audio_path,
                      start_sec, offset_sec, duration_sec, fade_in_sec, fade_out_sec, gain_db)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                )
                .bind(&cid)
                .bind(&tid)
                .bind(&clip.generation_id)
                .bind(&clip.label)
                .bind(&clip.audio_path)
                .bind(clip.start_sec)
                .bind(clip.offset_sec)
                .bind(clip.duration_sec)
                .bind(clip.fade_in_sec)
                .bind(clip.fade_out_sec)
                .bind(clip.gain_db)
                .execute(&mut *tx)
                .await?;
            }
        }

        tx.commit().await?;
        Ok(Some(project))
    }

    /// Delete a timeline project (cascades tracks and clips).
    pub async fn delete_project(&self, project_id: &str) -> Result<bool, AppError> {
        let res = sqlx::query("DELETE FROM projects WHERE id = ?1")
            .bind(project_id)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected() > 0)
    }

    /// List saved Music Studio tracks ordered newest first.
    pub async fn list_music_tracks(&self) -> Result<Vec<MusicTrackRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, title, mode, parent_track_id, model_id, voice_id, prompt, lyrics,
                    style_tags, instrumental, language, bpm, musical_key, duration_sec,
                    sample_rate, seed, audio_path, stems_json, params_json, created_at
             FROM music_tracks ORDER BY created_at DESC",
        )
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(Self::map_music_track_row).collect()
    }

    /// Fetch a single music track by ID.
    pub async fn get_music_track(&self, track_id: &str) -> Result<Option<MusicTrackRow>, AppError> {
        let row = sqlx::query(
            "SELECT id, title, mode, parent_track_id, model_id, voice_id, prompt, lyrics,
                    style_tags, instrumental, language, bpm, musical_key, duration_sec,
                    sample_rate, seed, audio_path, stems_json, params_json, created_at
             FROM music_tracks WHERE id = ?1",
        )
        .bind(track_id)
        .fetch_optional(&self.pool)
        .await?;
        row.as_ref().map(Self::map_music_track_row).transpose()
    }

    /// Insert a new music track record.
    pub async fn insert_music_track(
        &self,
        input: NewMusicTrack<'_>,
    ) -> Result<MusicTrackRow, AppError> {
        let id = input
            .id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| Uuid::new_v4().to_string(), str::to_string);
        let created_at = Utc::now().to_rfc3339();
        sqlx::query(
            "INSERT INTO music_tracks
             (id, title, mode, parent_track_id, model_id, voice_id, prompt, lyrics, style_tags,
              instrumental, language, bpm, musical_key, duration_sec, sample_rate, seed,
              audio_path, stems_json, params_json, created_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)",
        )
        .bind(&id)
        .bind(input.title)
        .bind(input.mode)
        .bind(input.parent_track_id)
        .bind(input.model_id)
        .bind(input.voice_id)
        .bind(input.prompt)
        .bind(input.lyrics)
        .bind(input.style_tags)
        .bind(input.instrumental)
        .bind(input.language)
        .bind(input.bpm)
        .bind(input.musical_key)
        .bind(input.duration_sec)
        .bind(input.sample_rate)
        .bind(input.seed)
        .bind(input.audio_path)
        .bind(input.stems_json)
        .bind(input.params_json)
        .bind(&created_at)
        .execute(&self.pool)
        .await?;
        self.get_music_track(&id)
            .await?
            .ok_or_else(|| AppError::Internal("failed to reload created music track".into()))
    }

    /// Update `stems_json` for an existing music track.
    pub async fn update_music_track_stems(
        &self,
        track_id: &str,
        stems_json: &str,
    ) -> Result<Option<MusicTrackRow>, AppError> {
        let res = sqlx::query("UPDATE music_tracks SET stems_json = ?2 WHERE id = ?1")
            .bind(track_id)
            .bind(stems_json)
            .execute(&self.pool)
            .await?;
        if res.rows_affected() == 0 {
            return Ok(None);
        }
        self.get_music_track(track_id).await
    }

    /// Delete a music track by ID.
    pub async fn delete_music_track(&self, track_id: &str) -> Result<bool, AppError> {
        let res = sqlx::query("DELETE FROM music_tracks WHERE id = ?1")
            .bind(track_id)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected() > 0)
    }

    /// List all user table names in `studio.db`.
    pub async fn list_tables(&self) -> Result<Vec<String>, AppError> {
        let rows = sqlx::query(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
        )
        .fetch_all(&self.pool)
        .await?;
        let mut names = Vec::with_capacity(rows.len());
        for row in rows {
            names.push(row.try_get("name")?);
        }
        Ok(names)
    }

    /// Return lightweight aggregate counts for status displays.
    pub async fn usage_summary(&self) -> Result<UsageSummary, AppError> {
        let row = sqlx::query(
            "SELECT
               (SELECT COUNT(*) FROM models WHERE status = 'ready') AS installed_models_count,
               (SELECT COUNT(*) FROM generations) AS total_generations,
               (SELECT COALESCE(SUM(duration_sec), 0.0) FROM generations) AS total_audio_seconds,
               (SELECT COUNT(*) FROM music_tracks) AS total_music_tracks,
               (SELECT COUNT(*) FROM voice_profiles) AS total_voices,
               (SELECT COUNT(*) FROM jobs WHERE job_type = 'stt_transcribe' AND status = 'completed') AS stt_jobs_completed",
        )
        .fetch_one(&self.pool)
        .await?;
        Ok(UsageSummary {
            installed_models_count: row.try_get("installed_models_count")?,
            total_generations: row.try_get("total_generations")?,
            total_audio_seconds: row.try_get("total_audio_seconds")?,
            total_music_tracks: row.try_get("total_music_tracks")?,
            total_voices: row.try_get("total_voices")?,
            stt_jobs_completed: row.try_get("stt_jobs_completed")?,
        })
    }

    /// Rewrite stored absolute path prefixes across relevant tables after relocating `HF_HOME` or `data_dir`.
    pub async fn rewrite_path_prefixes(
        &self,
        old_root: &Path,
        new_root: &Path,
        scope: PathRewriteScope,
    ) -> Result<u64, AppError> {
        let ci = cfg!(windows);
        let targets: &[(&str, &str)] = match scope {
            PathRewriteScope::HfHome => &[("models", "local_path")],
            PathRewriteScope::DataDir => &[
                ("voice_samples", "audio_path"),
                ("generations", "audio_path"),
                ("timeline_clips", "audio_path"),
                ("music_tracks", "audio_path"),
            ],
        };
        let mut updated = 0_u64;
        for (table, column) in targets {
            let select_sql = format!("SELECT id, {column} FROM {table}");
            let rows = sqlx::query(&select_sql).fetch_all(&self.pool).await?;
            let update_sql = format!("UPDATE {table} SET {column} = ?1 WHERE id = ?2");
            for row in rows {
                let id: String = row.try_get("id")?;
                let val: Option<String> = row.try_get(column)?;
                let Some(stored) = val else {
                    continue;
                };
                if let Some(rewritten) = rewrite_path_prefix_str(&stored, old_root, new_root, ci)
                    && rewritten != stored
                {
                    sqlx::query(&update_sql)
                        .bind(&rewritten)
                        .bind(&id)
                        .execute(&self.pool)
                        .await?;
                    updated += 1;
                }
            }
        }
        Ok(updated)
    }

    /// Close pool connections gracefully.
    pub async fn close(&self) {
        self.pool.close().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn init_schema_upgrades_legacy_voice_profiles_with_tone_columns() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("legacy.db");
        let db = Database::connect(&db_path).await.unwrap();
        sqlx::query(
            r#"CREATE TABLE voice_profiles (
                id VARCHAR(36) PRIMARY KEY,
                voice_type VARCHAR(16) NOT NULL DEFAULT 'cloned',
                source_model_id VARCHAR(36),
                preset_voice_id VARCHAR(128),
                name VARCHAR(128) NOT NULL,
                language VARCHAR(32) NOT NULL DEFAULT 'vi',
                description TEXT NOT NULL DEFAULT '',
                default_model_id VARCHAR(36),
                design_prompt TEXT,
                tags_json TEXT NOT NULL DEFAULT '[]',
                gender VARCHAR(16) NOT NULL DEFAULT '',
                age VARCHAR(16) NOT NULL DEFAULT '',
                accent VARCHAR(32) NOT NULL DEFAULT '',
                style VARCHAR(32) NOT NULL DEFAULT '',
                favorite BOOLEAN NOT NULL DEFAULT 0,
                is_default BOOLEAN NOT NULL DEFAULT 0,
                is_customized BOOLEAN NOT NULL DEFAULT 0,
                created_at DATETIME NOT NULL
            )"#,
        )
        .execute(db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO voice_profiles (id, name, created_at) VALUES ('v1', 'Legacy', '2026-01-01T00:00:00Z')",
        )
        .execute(db.pool())
        .await
        .unwrap();

        db.init_schema().await.unwrap();
        // Idempotent second pass
        db.init_schema().await.unwrap();

        let row = db.get_voice_profile("v1").await.unwrap().unwrap();
        assert_eq!(row.pitch_semitones, 0.0);
        assert_eq!(row.warmth_db, 0.0);
        assert_eq!(row.brightness_db, 0.0);

        let updated = db
            .update_voice_profile(
                "v1",
                VoiceProfilePatch {
                    pitch_semitones: Some(-1.2),
                    warmth_db: Some(2.0),
                    brightness_db: Some(1.0),
                    ..Default::default()
                },
            )
            .await
            .unwrap()
            .unwrap();
        assert!((updated.pitch_semitones + 1.2).abs() < 1e-4);
        assert_eq!(updated.warmth_db, 2.0);
        assert_eq!(updated.brightness_db, 1.0);
        db.close().await;
    }

    #[tokio::test]
    async fn init_schema_upgrades_v1_0_0_legacy_db_with_backup_and_user_version() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("studio.db");
        let db = Database::connect(&db_path).await.unwrap();
        sqlx::query(
            r#"CREATE TABLE voice_profiles (
                id VARCHAR(36) PRIMARY KEY,
                name VARCHAR(128) NOT NULL,
                language VARCHAR(32) NOT NULL DEFAULT 'vi',
                description TEXT NOT NULL DEFAULT '',
                created_at DATETIME NOT NULL
            )"#,
        )
        .execute(db.pool())
        .await
        .unwrap();
        sqlx::query(
            r#"CREATE TABLE api_keys (
                id VARCHAR(36) PRIMARY KEY,
                name VARCHAR(128) NOT NULL,
                key_prefix VARCHAR(16) NOT NULL,
                key_hash VARCHAR(64) NOT NULL UNIQUE,
                revoked BOOLEAN NOT NULL DEFAULT 0,
                created_at DATETIME NOT NULL
            )"#,
        )
        .execute(db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO voice_profiles (id, name, created_at) VALUES ('old_v1', 'Old Voice', '2026-01-01T00:00:00Z')",
        )
        .execute(db.pool())
        .await
        .unwrap();

        db.init_schema().await.unwrap();
        let ver_after_first: i64 = sqlx::query_scalar("PRAGMA user_version")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_eq!(ver_after_first, CURRENT_SCHEMA_VERSION);

        // Second init_schema must be idempotent and NOT create a second backup.
        db.init_schema().await.unwrap();
        let backups_dir = dir.path().join("backups");
        let bak_count = fs::read_dir(&backups_dir)
            .unwrap()
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("studio.db.bak-v0-")
            })
            .count();
        assert_eq!(bak_count, 1);

        let migrated = db.get_voice_profile("old_v1").await.unwrap().unwrap();
        assert_eq!(migrated.voice_type, "cloned");
        assert_eq!(migrated.pitch_semitones, 0.0);
        assert_eq!(migrated.warmth_db, 0.0);
        assert_eq!(migrated.brightness_db, 0.0);
        assert!(!migrated.favorite);
        db.close().await;
    }

    #[test]
    fn rewrite_path_prefix_str_handles_boundaries_and_windows_paths() {
        assert_eq!(
            rewrite_path_prefix_str(
                r"\\?\C:\Users\Alice\.cache\huggingface\hub\models--foo\snapshots\abc",
                Path::new(r"C:\Users\Alice\.cache\huggingface"),
                Path::new(r"D:\AI\Models"),
                true
            ),
            Some(r"D:\AI\Models/hub/models--foo/snapshots/abc".to_string())
                .map(|s| s.replace('/', std::path::MAIN_SEPARATOR_STR))
        );
        assert_eq!(
            rewrite_path_prefix_str(
                "/old/data/outputs/a.wav",
                Path::new("/old/data"),
                Path::new("/new/data"),
                false
            ),
            Some(format!(
                "/new/data{}outputs{}a.wav",
                std::path::MAIN_SEPARATOR,
                std::path::MAIN_SEPARATOR
            ))
        );
        // Must not match sibling prefix `/old/data2`
        assert_eq!(
            rewrite_path_prefix_str(
                "/old/data2/outputs/a.wav",
                Path::new("/old/data"),
                Path::new("/new/data"),
                false
            ),
            None
        );
    }

    #[tokio::test]
    async fn rewrite_path_prefixes_updates_hf_home_and_data_dir_tables() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::connect(&dir.path().join("rewrite.db"))
            .await
            .unwrap();
        db.init_schema().await.unwrap();

        sqlx::query(
            "INSERT INTO models (id, hf_repo_id, revision_sha, task_type, driver_id, local_path, size_bytes, trust_remote_code_approved, status, metadata_json, created_at)
             VALUES ('m1', 'a/b', 'main', 'tts', 'kokoro', '/old/hf/hub/models--a--b/snapshots/1', 100, 0, 'ready', '{}', '2026-01-01T00:00:00Z')",
        )
        .execute(db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO generations (id, text_input, audio_path, sample_rate, duration_sec, params_json, created_at)
             VALUES ('g1', 'hi', '/old/data/outputs/g1.wav', 24000, 1.0, '{}', '2026-01-01T00:00:00Z')",
        )
        .execute(db.pool())
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO music_tracks (id, title, mode, prompt, lyrics, style_tags, instrumental, duration_sec, sample_rate, audio_path, stems_json, params_json, created_at)
             VALUES ('t1', 'Song', 'create', 'p', '', '', 0, 10.0, 44100, '/old/data/outputs/t1.wav', '{}', '{}', '2026-01-01T00:00:00Z')",
        )
        .execute(db.pool())
        .await
        .unwrap();

        let hf_count = db
            .rewrite_path_prefixes(
                Path::new("/old/hf"),
                Path::new("/new/hf"),
                PathRewriteScope::HfHome,
            )
            .await
            .unwrap();
        assert_eq!(hf_count, 1);

        let data_count = db
            .rewrite_path_prefixes(
                Path::new("/old/data"),
                Path::new("/new/data"),
                PathRewriteScope::DataDir,
            )
            .await
            .unwrap();
        assert_eq!(data_count, 2);

        let model_path: String =
            sqlx::query_scalar("SELECT local_path FROM models WHERE id = 'm1'")
                .fetch_one(db.pool())
                .await
                .unwrap();
        assert!(model_path.starts_with("/new/hf"));
        assert!(model_path.ends_with("models--a--b/snapshots/1") || model_path.ends_with("models--a--b\\snapshots\\1"));

        let gen_path: String =
            sqlx::query_scalar("SELECT audio_path FROM generations WHERE id = 'g1'")
                .fetch_one(db.pool())
                .await
                .unwrap();
        assert!(gen_path.starts_with("/new/data"));
        db.close().await;
    }
}
