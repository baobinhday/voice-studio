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
            created_at: row.try_get("created_at")?,
        })
    }

    /// List all installed models newest first.
    pub async fn list_models(&self) -> Result<Vec<ModelRow>, AppError> {
        let rows = sqlx::query(
            "SELECT id, hf_repo_id, revision_sha, task_type, driver_id, local_path,
                    size_bytes, trust_remote_code_approved, status, metadata_json, created_at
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
                    size_bytes, trust_remote_code_approved, status, metadata_json, created_at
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
                    size_bytes, trust_remote_code_approved, status, metadata_json, created_at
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
                    size_bytes, trust_remote_code_approved, status, metadata_json, created_at
             FROM models WHERE task_type = ?1 ORDER BY created_at DESC LIMIT 1",
        )
        .bind(task_type)
        .fetch_optional(&self.pool)
        .await?;
        row.as_ref().map(Self::map_model_row).transpose()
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
        })
    }

    /// Delete a model record by ID, returning `true` when deleted.
    pub async fn delete_model(&self, model_id: &str) -> Result<bool, AppError> {
        let res = sqlx::query("DELETE FROM models WHERE id = ?1")
            .bind(model_id)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected() > 0)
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
        let is_customized = if existing.voice_type == "preset" {
            true
        } else {
            existing.is_customized
        };
        sqlx::query(
            "UPDATE voice_profiles
             SET name = ?2, language = ?3, description = ?4, default_model_id = ?5,
                 design_prompt = ?6, tags_json = ?7, gender = ?8, age = ?9,
                 accent = ?10, style = ?11, favorite = ?12, is_default = ?13, is_customized = ?14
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
        .execute(&self.pool)
        .await?;
        self.get_voice_profile(voice_id).await
    }

    /// Delete a voice profile by ID (cascades `voice_samples`).
    pub async fn delete_voice_profile(&self, voice_id: &str) -> Result<bool, AppError> {
        let res = sqlx::query("DELETE FROM voice_profiles WHERE id = ?1")
            .bind(voice_id)
            .execute(&self.pool)
            .await?;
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
        sqlx::query("DELETE FROM voice_samples WHERE id = ?1 AND voice_id = ?2")
            .bind(sample_id)
            .bind(voice_id)
            .execute(&self.pool)
            .await?;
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
