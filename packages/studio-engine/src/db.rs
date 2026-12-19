//! SQLite persistence layer (`sqlx`) matching the 12-table `studio.db` schema.

use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;

use chrono::Utc;
use serde_json::Value;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};
use sqlx::{Row, SqlitePool};
use uuid::Uuid;

use crate::error::AppError;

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

const SCHEMA_STATEMENTS: &[&str] = &[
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
        created_at DATETIME NOT NULL
    )"#,
    "CREATE INDEX IF NOT EXISTS ix_models_hf_repo_id ON models (hf_repo_id)",
    "CREATE INDEX IF NOT EXISTS ix_models_task_type ON models (task_type)",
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
        created_at DATETIME NOT NULL
    )"#,
    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_voice_type ON voice_profiles (voice_type)",
    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_source_model_id ON voice_profiles (source_model_id)",
    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_preset_voice_id ON voice_profiles (preset_voice_id)",
    "CREATE INDEX IF NOT EXISTS ix_voice_profiles_name ON voice_profiles (name)",
    r#"CREATE TABLE IF NOT EXISTS voice_samples (
        id VARCHAR(36) PRIMARY KEY,
        voice_id VARCHAR(36) NOT NULL REFERENCES voice_profiles(id) ON DELETE CASCADE,
        audio_path TEXT NOT NULL,
        transcript TEXT NOT NULL DEFAULT '',
        duration_sec FLOAT NOT NULL DEFAULT 0.0
    )"#,
    "CREATE INDEX IF NOT EXISTS ix_voice_samples_voice_id ON voice_samples (voice_id)",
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
    "CREATE INDEX IF NOT EXISTS ix_jobs_job_type ON jobs (job_type)",
    "CREATE INDEX IF NOT EXISTS ix_jobs_status ON jobs (status)",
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
    "CREATE INDEX IF NOT EXISTS ix_api_keys_key_hash ON api_keys (key_hash)",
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
    "CREATE INDEX IF NOT EXISTS ix_timeline_tracks_project_id ON timeline_tracks (project_id)",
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
    "CREATE INDEX IF NOT EXISTS ix_timeline_clips_track_id ON timeline_clips (track_id)",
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

/// Thin handle over the shared `sqlx::SqlitePool`.
#[derive(Clone)]
pub struct Database {
    pool: SqlitePool,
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
        Ok(Self { pool })
    }

    #[must_use]
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    /// Initialize all 12 tables and indexes if they do not exist.
    pub async fn init_schema(&self) -> Result<(), AppError> {
        for stmt in SCHEMA_STATEMENTS {
            sqlx::query(stmt).execute(&self.pool).await?;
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

    /// Close pool connections gracefully.
    pub async fn close(&self) {
        self.pool.close().await;
    }
}
