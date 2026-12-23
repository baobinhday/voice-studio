//! Smart Dual/Single-Slot LRU Model Pool with real RSS telemetry and pinned STT survival.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

use crate::error::AppError;
use crate::events::EventBus;
use crate::hardware::memory_snapshot;
use crate::workers::process::WorkerProcess;

const GIB: u64 = 1024 * 1024 * 1024;

/// Parameters for acquiring (or reusing) a warm worker inside [`ModelPool`].
pub struct AcquireRequest {
    pub model_id: String,
    pub hf_repo_id: String,
    pub task_type: String,
    pub driver_id: String,
    pub model_dir: String,
    pub device: String,
    pub python_exe: Option<PathBuf>,
    pub adapter_path: Option<PathBuf>,
    pub native_binary: Option<PathBuf>,
    pub runtime_kind: String,
    pub pinned: bool,
    pub config: Value,
    pub exclusive: bool,
    pub estimated_ram_bytes: u64,
    pub env: HashMap<String, String>,
}

/// Dual slot (`tts` + `stt` simultaneously) or Single slot (`shared` under < 16 GB RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SlotMode {
    Dual,
    Single,
}

impl SlotMode {
    #[must_use]
    pub fn from_label(label: &str) -> Self {
        if label.eq_ignore_ascii_case("single") {
            Self::Single
        } else {
            Self::Dual
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dual => "dual",
            Self::Single => "single",
        }
    }
}

/// Active worker occupying a pool slot.
pub struct LoadedSlot {
    pub model_id: String,
    pub hf_repo_id: String,
    pub task_type: String,
    pub driver_id: String,
    pub worker: Arc<WorkerProcess>,
    pub runtime_kind: String,
    pub pinned: bool,
    pub loaded_at: Instant,
    pub last_used_at: Instant,
    pub chunks_processed: u64,
}

struct PoolInner {
    slot_mode: SlotMode,
    idle_unload_sec: u64,
    slots: HashMap<String, LoadedSlot>,
}

/// Coordinates warm isolated workers across TTS/STT/Music/Stem/SVC slots.
#[derive(Clone)]
pub struct ModelPool {
    event_bus: EventBus,
    inner: Arc<Mutex<PoolInner>>,
    reaper: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl ModelPool {
    #[must_use]
    pub fn new(event_bus: EventBus, slot_mode: SlotMode, idle_unload_sec: u64) -> Self {
        Self {
            event_bus,
            inner: Arc::new(Mutex::new(PoolInner {
                slot_mode,
                idle_unload_sec,
                slots: HashMap::new(),
            })),
            reaper: Arc::new(Mutex::new(None)),
        }
    }

    /// Start the periodic idle & high-RAM pressure reaper task.
    pub async fn start_reaper(&self) {
        let mut guard = self.reaper.lock().await;
        if guard.as_ref().is_some_and(|h| !h.is_finished()) {
            return;
        }
        let pool = self.clone();
        *guard = Some(tokio::spawn(async move {
            pool.reaper_loop().await;
        }));
    }

    /// Stop the reaper task and unload all active workers.
    pub async fn stop(&self) {
        if let Some(handle) = self.reaper.lock().await.take() {
            handle.abort();
            let _ = handle.await;
        }
        let _ = self.unload_all().await;
    }

    pub async fn slot_mode(&self) -> SlotMode {
        self.inner.lock().await.slot_mode
    }

    pub async fn set_idle_unload_sec(&self, seconds: u64) {
        self.inner.lock().await.idle_unload_sec = seconds;
    }

    /// Return live worker handle if `model_id` is currently warm in any slot.
    pub async fn get_loaded_worker(&self, model_id: &str) -> Option<Arc<WorkerProcess>> {
        let worker = {
            let inner = self.inner.lock().await;
            inner
                .slots
                .values()
                .find(|s| s.model_id == model_id)
                .map(|s| s.worker.clone())
        }?;
        worker.is_alive().await.then_some(worker)
    }

    /// Acquire a warm worker for `req`, spawning and loading it on a cache miss.
    pub async fn acquire(&self, req: AcquireRequest) -> Result<Arc<WorkerProcess>, AppError> {
        let evict_others = req.exclusive || req.task_type == "music";
        let slot_key = {
            let mode = self.inner.lock().await.slot_mode;
            if mode == SlotMode::Single {
                "shared".to_string()
            } else {
                req.task_type.clone()
            }
        };

        let existing_match = {
            let mut inner = self.inner.lock().await;
            if let Some(slot) = inner.slots.get_mut(&slot_key)
                && slot.model_id == req.model_id
            {
                slot.last_used_at = Instant::now();
                if req.pinned {
                    slot.pinned = true;
                }
                Some(slot.worker.clone())
            } else {
                None
            }
        };

        if let Some(worker) = existing_match
            && worker.is_alive().await
        {
            if evict_others {
                let others: Vec<LoadedSlot> = {
                    let mut inner = self.inner.lock().await;
                    let drop_keys: Vec<String> = inner
                        .slots
                        .keys()
                        .filter(|k| *k != &slot_key)
                        .cloned()
                        .collect();
                    drop_keys
                        .into_iter()
                        .filter_map(|k| inner.slots.remove(&k))
                        .collect()
                };
                if !others.is_empty() {
                    for s in others {
                        evict_slot(s).await;
                    }
                    self.publish_status().await;
                }
            }
            return Ok(worker);
        }

        // Evict existing slot occupant + pressure victims before spawning.
        let victims = {
            let mut inner = self.inner.lock().await;
            let mut to_evict = Vec::new();
            if let Some(old) = inner.slots.remove(&slot_key) {
                to_evict.push(old);
            }
            if evict_others {
                to_evict.extend(inner.slots.drain().map(|(_, s)| s));
            } else if req.task_type != "music"
                && let Some(music) = inner.slots.remove("music")
            {
                to_evict.push(music);
            }
            to_evict
        };
        let mut evicted_any = !victims.is_empty();
        for victim in victims {
            evict_slot(victim).await;
        }

        if !evict_others && req.estimated_ram_bytes > 0 {
            let required = if matches!(req.task_type.as_str(), "stem" | "svc") {
                (req.estimated_ram_bytes + 2 * GIB).max(8 * GIB)
            } else {
                req.estimated_ram_bytes + GIB
            };
            if self.evict_for_ram_pressure(&slot_key, required, 82.0).await {
                evicted_any = true;
            }
        }

        let effective_runtime = if req.native_binary.is_some() {
            "native".to_string()
        } else {
            req.runtime_kind
        };

        let worker = if let Some(bin) = req.native_binary {
            Arc::new(WorkerProcess::native(bin, req.env))
        } else if let (Some(py), Some(adapter)) = (req.python_exe, req.adapter_path) {
            Arc::new(WorkerProcess::python(py, adapter, req.env))
        } else {
            return Err(AppError::Internal(
                "No native binary or Python adapter available for driver".to_string(),
            ));
        };

        worker.start().await?;
        let load_res = worker
            .call(
                "load",
                json!({
                    "model_dir": req.model_dir,
                    "device": req.device,
                    "config": req.config,
                }),
                Duration::from_secs(300),
                None,
            )
            .await;

        if let Err(err) = load_res {
            tracing::error!(
                "Worker load failed for {} (driver={}, runtime={}): {}",
                req.hf_repo_id,
                req.driver_id,
                effective_runtime,
                err
            );
            worker.terminate().await;
            if evicted_any {
                self.publish_status().await;
            }
            return Err(AppError::Internal(format!(
                "Failed to load '{}' ({}): {}",
                req.hf_repo_id, req.driver_id, err
            )));
        }

        let now = Instant::now();
        let replaced = self.inner.lock().await.slots.insert(
            slot_key,
            LoadedSlot {
                model_id: req.model_id,
                hf_repo_id: req.hf_repo_id,
                task_type: req.task_type,
                driver_id: req.driver_id,
                worker: worker.clone(),
                runtime_kind: effective_runtime,
                pinned: req.pinned,
                loaded_at: now,
                last_used_at: now,
                chunks_processed: 0,
            },
        );
        if let Some(old) = replaced {
            evict_slot(old).await;
        }
        self.publish_status().await;
        Ok(worker)
    }

    async fn evict_for_ram_pressure(
        &self,
        keep_key: &str,
        required_headroom: u64,
        ram_percent_limit: f64,
    ) -> bool {
        let mut evicted_any = false;
        let mut reclaimed = 0_u64;
        loop {
            let mem = memory_snapshot();
            let projected_avail = mem.available_bytes.saturating_add(reclaimed);
            let under_pct = mem.percent >= ram_percent_limit;
            let under_headroom = required_headroom > 0 && projected_avail < required_headroom;
            if !under_pct && !under_headroom {
                break;
            }
            let victim = {
                let mut inner = self.inner.lock().await;
                let pick = inner
                    .slots
                    .iter()
                    .filter(|(k, _)| k.as_str() != keep_key)
                    .min_by_key(|(_, s)| (s.pinned, s.last_used_at))
                    .map(|(k, _)| k.clone());
                pick.and_then(|k| inner.slots.remove(&k))
            };
            let Some(slot) = victim else {
                break;
            };
            let rss = slot.worker.rss_bytes().await.max(1);
            reclaimed = reclaimed.saturating_add(rss);
            evict_slot(slot).await;
            evicted_any = true;
        }
        evicted_any
    }

    /// Track a completed chunk and report whether the worker should be recycled.
    pub async fn record_chunk_and_should_recycle(
        &self,
        model_id: &str,
        max_chunks: u64,
        ram_percent_limit: f64,
        max_worker_rss_bytes: Option<u64>,
    ) -> bool {
        let info = {
            let mut inner = self.inner.lock().await;
            inner.slots.values_mut().find(|s| s.model_id == model_id).map(|s| {
                s.chunks_processed += 1;
                s.last_used_at = Instant::now();
                (s.chunks_processed, s.runtime_kind.clone(), s.worker.clone())
            })
        };
        let Some((chunks, runtime, worker)) = info else {
            return false;
        };
        if let Some(ceiling) = max_worker_rss_bytes
            && worker.rss_bytes().await >= ceiling
        {
            return true;
        }
        if runtime != "native" && chunks >= max_chunks {
            return true;
        }
        if chunks >= 5 {
            return memory_snapshot().percent >= ram_percent_limit;
        }
        false
    }

    /// Return snapshot matching Python `ModelPool.status()`.
    pub async fn status(&self) -> Value {
        let (slot_mode, idle_unload_sec, entries) = {
            let inner = self.inner.lock().await;
            let list: Vec<_> = inner
                .slots
                .iter()
                .map(|(k, s)| {
                    (
                        k.clone(),
                        s.model_id.clone(),
                        s.hf_repo_id.clone(),
                        s.task_type.clone(),
                        s.driver_id.clone(),
                        s.runtime_kind.clone(),
                        s.pinned,
                        s.last_used_at.elapsed().as_secs_f64(),
                        s.worker.clone(),
                    )
                })
                .collect();
            (inner.slot_mode, inner.idle_unload_sec, list)
        };

        let mut total_rss = 0_u64;
        let mut slots_json = serde_json::Map::new();
        for (key, model_id, hf_repo_id, task_type, driver_id, runtime, pinned, idle_sec, worker) in
            entries
        {
            let rss = worker.rss_bytes().await;
            total_rss = total_rss.saturating_add(rss);
            slots_json.insert(
                key,
                json!({
                    "model_id": model_id,
                    "hf_repo_id": hf_repo_id,
                    "task_type": task_type,
                    "driver_id": driver_id,
                    "runtime": runtime,
                    "pinned": pinned,
                    "rss_bytes": rss,
                    "idle_sec": (idle_sec * 10.0).round() / 10.0,
                }),
            );
        }

        json!({
            "slot_mode": slot_mode.as_str(),
            "idle_unload_sec": idle_unload_sec,
            "total_workers_rss_bytes": total_rss,
            "slots": slots_json,
        })
    }

    /// Switch between `dual` and `single` slot mode, evicting LRU if multiple slots are warm.
    pub async fn set_slot_mode(&self, mode: SlotMode) {
        let victims = {
            let mut inner = self.inner.lock().await;
            inner.slot_mode = mode;
            let mut to_evict = Vec::new();
            if mode == SlotMode::Single && inner.slots.len() > 1 {
                if let Some((newest_key, _)) = inner
                    .slots
                    .iter()
                    .max_by_key(|(_, s)| s.last_used_at)
                {
                    let keep = newest_key.clone();
                    let drop_keys: Vec<String> = inner
                        .slots
                        .keys()
                        .filter(|k| *k != &keep)
                        .cloned()
                        .collect();
                    for key in drop_keys {
                        if let Some(slot) = inner.slots.remove(&key) {
                            to_evict.push(slot);
                        }
                    }
                    if let Some(kept) = inner.slots.remove(&keep) {
                        inner.slots.insert("shared".to_string(), kept);
                    }
                }
            } else if mode == SlotMode::Dual
                && let Some(shared) = inner.slots.remove("shared")
            {
                let key = shared.task_type.clone();
                inner.slots.insert(key, shared);
            }
            to_evict
        };
        for victim in victims {
            evict_slot(victim).await;
        }
        self.publish_status().await;
    }

    /// Unload a specific model from its active slot if loaded.
    pub async fn unload_model(&self, model_id: &str) -> bool {
        let removed = {
            let mut inner = self.inner.lock().await;
            let key = inner
                .slots
                .iter()
                .find(|(_, s)| s.model_id == model_id)
                .map(|(k, _)| k.clone());
            key.and_then(|k| inner.slots.remove(&k))
        };
        let Some(slot) = removed else {
            return false;
        };
        evict_slot(slot).await;
        self.publish_status().await;
        true
    }

    /// Unload all active model workers and reclaim memory/VRAM.
    pub async fn unload_all(&self) -> usize {
        let removed: Vec<LoadedSlot> = {
            let mut inner = self.inner.lock().await;
            inner.slots.drain().map(|(_, s)| s).collect()
        };
        let count = removed.len();
        for slot in removed {
            evict_slot(slot).await;
        }
        if count > 0 {
            self.publish_status().await;
        }
        count
    }

    async fn publish_status(&self) {
        let snap = self.status().await;
        self.event_bus.publish("pool.status", snap);
    }

    async fn reaper_loop(&self) {
        loop {
            let idle_sec = self.inner.lock().await.idle_unload_sec;
            if idle_sec == 0 {
                tokio::time::sleep(Duration::from_secs(10)).await;
                continue;
            }
            let interval = (idle_sec / 4).clamp(5, 30);
            tokio::time::sleep(Duration::from_secs(interval)).await;

            let mem = memory_snapshot();
            let victims = {
                let mut inner = self.inner.lock().await;
                let threshold = Duration::from_secs(inner.idle_unload_sec);
                let expired_keys: Vec<String> = inner
                    .slots
                    .iter()
                    .filter(|(_, s)| {
                        s.last_used_at.elapsed() >= threshold && !(s.pinned && mem.percent < 75.0)
                    })
                    .map(|(k, _)| k.clone())
                    .collect();
                let mut evicted = Vec::new();
                for key in expired_keys {
                    if let Some(slot) = inner.slots.remove(&key) {
                        evicted.push(slot);
                    }
                }
                if mem.percent >= 85.0
                    && inner.slots.len() > 1
                    && let Some((victim_key, _)) = inner
                        .slots
                        .iter()
                        .filter(|(_, s)| !s.pinned)
                        .min_by_key(|(_, s)| s.last_used_at)
                {
                    let key = victim_key.clone();
                    if let Some(slot) = inner.slots.remove(&key) {
                        evicted.push(slot);
                    }
                }
                evicted
            };

            if !victims.is_empty() {
                for victim in victims {
                    evict_slot(victim).await;
                }
                self.publish_status().await;
            }
        }
    }
}

async fn evict_slot(slot: LoadedSlot) {
    let _ = slot
        .worker
        .call("unload", json!({}), Duration::from_secs(15), None)
        .await;
    slot.worker.terminate().await;
}
