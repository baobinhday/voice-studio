//! Priority Job Queue (`P0` Dictation > `P1` Interactive > `P2` Batch) with live SSE status.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use chrono::Utc;
use serde::Serialize;
use serde_json::{Map, Value, json};
use tokio::sync::{Mutex, Notify, oneshot};
use tokio::task::{AbortHandle, JoinHandle};
use uuid::Uuid;

use crate::events::EventBus;

/// Boxed async job closure returning JSON metadata or an error message.
pub type JobFuture = Pin<Box<dyn Future<Output = Result<Value, String>> + Send + 'static>>;
pub type JobFactory = Box<dyn FnOnce() -> JobFuture + Send + 'static>;

/// Priority tier (`0` Dictation, `1` Interactive TTS/MCP, `2` Batch/SRT).
pub type JobPriority = u8;

/// Public JSON snapshot of a queued, running, or finished job.
#[derive(Debug, Clone, Serialize)]
pub struct JobState {
    pub id: String,
    pub job_type: String,
    pub priority: JobPriority,
    pub status: String,
    pub progress: f64,
    pub error_message: Option<String>,
    pub result: Value,
    pub meta: Value,
    pub created_at: String,
}

struct QueuedJob {
    priority: JobPriority,
    seq: u64,
    job_id: String,
    factory: JobFactory,
    result_tx: oneshot::Sender<Result<Value, String>>,
}

impl PartialEq for QueuedJob {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}

impl Eq for QueuedJob {}

impl PartialOrd for QueuedJob {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedJob {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap behavior (lower priority number & older seq run first).
        other
            .priority
            .cmp(&self.priority)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

struct QueueInner {
    heap: BinaryHeap<QueuedJob>,
    jobs: HashMap<String, JobState>,
    order: Vec<String>,
    cancelled: HashSet<String>,
    active_job_id: Option<String>,
    active_abort: Option<AbortHandle>,
    bg_aborts: HashMap<String, AbortHandle>,
    dedupe_index: HashMap<String, String>,
    stopped: bool,
}

impl QueueInner {
    fn new() -> Self {
        Self {
            heap: BinaryHeap::new(),
            jobs: HashMap::new(),
            order: Vec::new(),
            cancelled: HashSet::new(),
            active_job_id: None,
            active_abort: None,
            bg_aborts: HashMap::new(),
            dedupe_index: HashMap::new(),
            stopped: false,
        }
    }
}

/// Async priority queue preventing GPU/RAM contention across inference jobs.
#[derive(Clone)]
pub struct PriorityJobQueue {
    event_bus: EventBus,
    inner: Arc<Mutex<QueueInner>>,
    notify: Arc<Notify>,
    seq: Arc<AtomicU64>,
    runner: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl PriorityJobQueue {
    #[must_use]
    pub fn new(event_bus: EventBus) -> Self {
        Self {
            event_bus,
            inner: Arc::new(Mutex::new(QueueInner::new())),
            notify: Arc::new(Notify::new()),
            seq: Arc::new(AtomicU64::new(0)),
            runner: Arc::new(Mutex::new(None)),
        }
    }

    /// Start the single background worker loop executing queued inference jobs.
    pub async fn start(&self) {
        let mut guard = self.runner.lock().await;
        if guard.as_ref().is_some_and(|h| !h.is_finished()) {
            return;
        }
        let queue = self.clone();
        *guard = Some(tokio::spawn(async move {
            queue.worker_loop().await;
        }));
    }

    /// Stop the worker loop and abort any active or background tasks.
    pub async fn stop(&self) {
        let (active_abort, bg_aborts) = {
            let mut inner = self.inner.lock().await;
            inner.stopped = true;
            let active = inner.active_abort.take();
            let bgs: Vec<AbortHandle> = inner.bg_aborts.drain().map(|(_, h)| h).collect();
            (active, bgs)
        };
        if let Some(handle) = active_abort {
            handle.abort();
        }
        for handle in bg_aborts {
            handle.abort();
        }
        self.notify.notify_waiters();
        if let Some(runner_handle) = self.runner.lock().await.take() {
            runner_handle.abort();
            let _ = runner_handle.await;
        }
    }

    /// Return recent jobs sorted newest first.
    pub async fn list_jobs(&self) -> Vec<JobState> {
        let inner = self.inner.lock().await;
        inner
            .order
            .iter()
            .rev()
            .filter_map(|id| inner.jobs.get(id).cloned())
            .collect()
    }

    /// Fetch a single job snapshot by ID.
    pub async fn get_job(&self, job_id: &str) -> Option<JobState> {
        self.inner.lock().await.jobs.get(job_id).cloned()
    }

    /// Enqueue a serialized inference job, passing its assigned `job_id` into `factory` before dispatch.
    pub async fn submit_with_id<F, Fut>(
        &self,
        job_type: impl Into<String>,
        priority: JobPriority,
        meta: Value,
        factory: F,
    ) -> (JobState, oneshot::Receiver<Result<Value, String>>)
    where
        F: FnOnce(String) -> Fut + Send + 'static,
        Fut: Future<Output = Result<Value, String>> + Send + 'static,
    {
        let job_id = Uuid::new_v4().to_string();
        let state = JobState {
            id: job_id.clone(),
            job_type: job_type.into(),
            priority,
            status: "queued".to_string(),
            progress: 0.0,
            error_message: None,
            result: json!({}),
            meta: if meta.is_object() { meta } else { json!({}) },
            created_at: Utc::now().to_rfc3339(),
        };
        let (tx, rx) = oneshot::channel();
        let seq = self.seq.fetch_add(1, AtomicOrdering::Relaxed);
        let job_id_for_factory = job_id.clone();
        let boxed: JobFactory = Box::new(move || Box::pin(factory(job_id_for_factory)));

        {
            let mut inner = self.inner.lock().await;
            inner.jobs.insert(job_id.clone(), state.clone());
            inner.order.push(job_id.clone());
            inner.heap.push(QueuedJob {
                priority,
                seq,
                job_id,
                factory: boxed,
                result_tx: tx,
            });
        }
        self.publish_state(&state);
        self.notify.notify_one();
        (state, rx)
    }

    /// Enqueue a serialized inference job and return its initial state and result receiver.
    pub async fn submit<F, Fut>(
        &self,
        job_type: impl Into<String>,
        priority: JobPriority,
        meta: Value,
        factory: F,
    ) -> (JobState, oneshot::Receiver<Result<Value, String>>)
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<Value, String>> + Send + 'static,
    {
        self.submit_with_id(job_type, priority, meta, move |_| factory())
            .await
    }

    /// Run a background task concurrently outside the single inference worker.
    pub async fn submit_background<F, Fut>(
        &self,
        job_type: impl Into<String>,
        meta: Value,
        dedupe_key: Option<String>,
        factory: F,
    ) -> JobState
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<Value, String>> + Send + 'static,
    {
        if let Some(ref key) = dedupe_key {
            let inner = self.inner.lock().await;
            if let Some(existing_id) = inner.dedupe_index.get(key)
                && let Some(existing) = inner.jobs.get(existing_id)
                && matches!(existing.status.as_str(), "queued" | "running")
            {
                return existing.clone();
            }
        }

        let job_id = Uuid::new_v4().to_string();
        let state = JobState {
            id: job_id.clone(),
            job_type: job_type.into(),
            priority: 2,
            status: "running".to_string(),
            progress: 0.0,
            error_message: None,
            result: json!({}),
            meta: if meta.is_object() { meta } else { json!({}) },
            created_at: Utc::now().to_rfc3339(),
        };

        {
            let mut inner = self.inner.lock().await;
            inner.jobs.insert(job_id.clone(), state.clone());
            inner.order.push(job_id.clone());
            if let Some(ref key) = dedupe_key {
                inner.dedupe_index.insert(key.clone(), job_id.clone());
            }
        }
        self.publish_state(&state);

        let inner_ref = self.inner.clone();
        let bus = self.event_bus.clone();
        let job_id_task = job_id.clone();
        let dedupe_task = dedupe_key;
        let handle = tokio::spawn(async move {
            let outcome = factory().await;
            let snapshot = {
                let mut inner = inner_ref.lock().await;
                inner.bg_aborts.remove(&job_id_task);
                if let Some(ref key) = dedupe_task
                    && inner.dedupe_index.get(key).is_some_and(|id| id == &job_id_task)
                {
                    inner.dedupe_index.remove(key);
                }
                let is_cancelled = inner.cancelled.contains(&job_id_task);
                if let Some(job) = inner.jobs.get_mut(&job_id_task) {
                    if is_cancelled {
                        job.status = "cancelled".to_string();
                    } else {
                        match outcome {
                            Ok(val) => {
                                job.status = "completed".to_string();
                                job.progress = 1.0;
                                job.result = val;
                            }
                            Err(err) => {
                                job.status = "failed".to_string();
                                job.error_message = Some(err);
                            }
                        }
                    }
                    Some(job.clone())
                } else {
                    None
                }
            };
            if let Some(snap) = snapshot
                && let Ok(val) = serde_json::to_value(&snap)
            {
                bus.publish("job.status", val);
            }
        });

        self.inner
            .lock()
            .await
            .bg_aborts
            .insert(job_id, handle.abort_handle());
        state
    }

    /// Update job progress and optional metadata fields, publishing `job.status`.
    pub async fn update_progress(&self, job_id: &str, progress: f64, meta_patch: Option<Value>) {
        let snapshot = {
            let mut inner = self.inner.lock().await;
            let Some(job) = inner.jobs.get_mut(job_id) else {
                return;
            };
            job.progress = progress.clamp(0.0, 1.0);
            if let Some(Value::Object(patch)) = meta_patch {
                let existing = job
                    .meta
                    .as_object_mut();
                if let Some(map) = existing {
                    for (k, v) in patch {
                        map.insert(k, v);
                    }
                } else {
                    let mut map = Map::new();
                    for (k, v) in patch {
                        map.insert(k, v);
                    }
                    job.meta = Value::Object(map);
                }
            }
            job.clone()
        };
        self.publish_state(&snapshot);
    }

    /// Return `true` when `job_id` has been flagged cancelled.
    pub async fn is_cancelled(&self, job_id: &str) -> bool {
        self.inner.lock().await.cancelled.contains(job_id)
    }

    /// Cancel a queued, running, or background job.
    pub async fn cancel(&self, job_id: &str) -> bool {
        let (abort_handle, snapshot) = {
            let mut inner = self.inner.lock().await;
            let snap = {
                let Some(job) = inner.jobs.get_mut(job_id) else {
                    return false;
                };
                if matches!(job.status.as_str(), "completed" | "failed" | "cancelled") {
                    return false;
                }
                job.status = "cancelled".to_string();
                job.clone()
            };
            inner.cancelled.insert(job_id.to_string());

            let abort = if let Some(bg) = inner.bg_aborts.remove(job_id) {
                Some(bg)
            } else if inner.active_job_id.as_deref() == Some(job_id) {
                inner.active_abort.take()
            } else {
                None
            };
            (abort, snap)
        };

        if let Some(handle) = abort_handle {
            handle.abort();
        }
        self.publish_state(&snapshot);
        true
    }

    fn publish_state(&self, state: &JobState) {
        if let Ok(val) = serde_json::to_value(state) {
            self.event_bus.publish("job.status", val);
        }
    }

    async fn worker_loop(&self) {
        loop {
            let next_item = {
                let mut inner = self.inner.lock().await;
                if inner.stopped {
                    return;
                }
                inner.heap.pop()
            };

            let Some(item) = next_item else {
                self.notify.notified().await;
                continue;
            };

            let already_cancelled = {
                let mut inner = self.inner.lock().await;
                if inner.cancelled.contains(&item.job_id) {
                    if let Some(job) = inner.jobs.get_mut(&item.job_id) {
                        job.status = "cancelled".to_string();
                        Some(job.clone())
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some(snap) = already_cancelled {
                let _ = item.result_tx.send(Err("cancelled".to_string()));
                self.publish_state(&snap);
                continue;
            }

            let running_snap = {
                let mut inner = self.inner.lock().await;
                inner.active_job_id = Some(item.job_id.clone());
                if let Some(job) = inner.jobs.get_mut(&item.job_id) {
                    job.status = "running".to_string();
                    Some(job.clone())
                } else {
                    None
                }
            };
            if let Some(snap) = running_snap {
                self.publish_state(&snap);
            }

            let task = tokio::spawn((item.factory)());
            {
                let mut inner = self.inner.lock().await;
                inner.active_abort = Some(task.abort_handle());
            }

            let join_res = task.await;
            let (final_snap, tx_payload) = {
                let mut inner = self.inner.lock().await;
                inner.active_job_id = None;
                inner.active_abort = None;
                let was_cancelled = inner.cancelled.contains(&item.job_id);
                let job = inner.jobs.get_mut(&item.job_id);
                match join_res {
                    Ok(Ok(val)) if !was_cancelled => {
                        if let Some(j) = job {
                            j.status = "completed".to_string();
                            j.progress = 1.0;
                            j.result = val.clone();
                            (Some(j.clone()), Ok(val))
                        } else {
                            (None, Ok(val))
                        }
                    }
                    Ok(Err(err)) if !was_cancelled => {
                        if let Some(j) = job {
                            j.status = "failed".to_string();
                            j.error_message = Some(err.clone());
                            (Some(j.clone()), Err(err))
                        } else {
                            (None, Err(err))
                        }
                    }
                    _ => {
                        if let Some(j) = job {
                            j.status = "cancelled".to_string();
                            (Some(j.clone()), Err("cancelled".to_string()))
                        } else {
                            (None, Err("cancelled".to_string()))
                        }
                    }
                }
            };

            let _ = item.result_tx.send(tx_payload);
            if let Some(snap) = final_snap {
                self.publish_state(&snap);
            }
        }
    }
}
