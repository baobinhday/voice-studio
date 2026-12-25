//! Binary entrypoint for the Voice Studio Pro Max Rust Axum orchestrator (`voice-studio-engine`).

use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::AtomicU16;
use std::time::Duration;

use studio_engine::build_router;
use studio_engine::config::{
    PerformanceMode, Settings, normalize_user_path, write_network_config, write_runtime_file,
};
use studio_engine::db::{Database, PathRewriteScope};
use studio_engine::events::EventBus;
use studio_engine::hardware::{detect_hardware, pid_exists};
use studio_engine::hf::downloader::{
    DownloadRegistry, prewarm_native_runtimes_for_installed_models,
    reconcile_installed_models_on_startup,
};
use studio_engine::queue::PriorityJobQueue;
use studio_engine::security::SecurityState;
use studio_engine::state::AppState;
use studio_engine::workers::{EnvProvisioner, ModelPool, RuntimeProvisioner, SlotMode};
use tokio::net::TcpListener;
use tokio::sync::{Notify, RwLock};
use tracing::{info, warn};

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let mut cfg = Settings::from_env();
    cfg.ensure_dirs()?;

    let hardware = detect_hardware();
    let _ = studio_engine::hardware::cpu_usage_percent();
    let db = Database::connect(&cfg.db_path()).await?;
    db.init_schema().await?;

    let marker_path = cfg.data_dir.join(".migrated-from.json");
    if marker_path.is_file() {
        match std::fs::read_to_string(&marker_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .and_then(|val| val.get("old_data_dir").and_then(|v| v.as_str()).map(str::to_string))
        {
            Some(old_data_dir) if !old_data_dir.trim().is_empty() => {
                match db
                    .rewrite_path_prefixes(
                        std::path::Path::new(&old_data_dir),
                        &cfg.data_dir,
                        PathRewriteScope::DataDir,
                    )
                    .await
                {
                    Ok(count) => info!(
                        "Rewrote {count} DB paths from {old_data_dir} to {}",
                        cfg.data_dir.display()
                    ),
                    Err(err) => warn!("Failed to rewrite migrated DB paths: {err}"),
                }
            }
            _ => {}
        }
        let _ = std::fs::remove_file(&marker_path);
    }

    let mut active_hashes = HashSet::new();
    if let Some(ref hash) = cfg.api_key_hash {
        active_hashes.insert(hash.clone());
    }
    for key_row in db.list_active_api_keys().await? {
        active_hashes.insert(key_row.key_hash);
    }

    let saved = db.get_all_settings().await?;
    let mut saved_slot_mode = hardware.recommended_slot_mode.clone();
    let mut configured_port = cfg.port;
    let mut lan_mode = cfg.lan_mode;

    if let Some(hf_home) = saved.get("hf_home").and_then(|v| v.as_str()) {
        let normalized = normalize_user_path(hf_home);
        if std::fs::create_dir_all(&normalized).is_ok() {
            cfg.hf_home = normalized;
        }
    }
    if let Some(tok) = saved.get("hf_token").and_then(|v| v.as_str())
        && !tok.trim().is_empty()
    {
        cfg.hf_token = Some(tok.to_string());
    }
    if let Some(idle) = saved.get("idle_unload_sec").and_then(|v| v.as_u64()) {
        cfg.idle_unload_sec = idle.clamp(30, 86_400);
    }
    if let Some(mode) = saved
        .get("performance_mode")
        .and_then(|v| v.as_str())
        .and_then(PerformanceMode::parse)
    {
        cfg.performance_mode = mode;
    }
    if let Some(mode) = saved.get("slot_mode").and_then(|v| v.as_str())
        && matches!(mode, "dual" | "single")
    {
        saved_slot_mode = mode.to_string();
    }
    if let Some(flag) = saved.get("lan_mode").and_then(|v| v.as_bool())
        && !active_hashes.is_empty()
    {
        lan_mode = flag;
        cfg.lan_mode = flag;
    }
    if let Some(port) = saved.get("port").and_then(|v| v.as_u64())
        && (1024..=65535).contains(&port)
    {
        configured_port = port as u16;
    }

    let engine_ver = env!("CARGO_PKG_VERSION");
    if saved.get("last_engine_version").and_then(|v| v.as_str()) != Some(engine_ver) {
        let _ = db
            .upsert_setting("last_engine_version", &serde_json::json!(engine_ver))
            .await;
    }
    let _ = reconcile_installed_models_on_startup(&cfg, &db, &hardware).await;

    write_network_config(&cfg.network_file(), lan_mode, configured_port)?;
    let bind_host = if lan_mode {
        "0.0.0.0".to_string()
    } else {
        cfg.host.clone()
    };
    let bind_addr: SocketAddr = format!("{bind_host}:{}", cfg.port).parse()?;

    let security = SecurityState::new(lan_mode, active_hashes);
    let event_bus = EventBus::default();
    let queue = PriorityJobQueue::new(event_bus.clone());
    let pool = ModelPool::new(
        event_bus.clone(),
        SlotMode::from_label(&saved_slot_mode),
        cfg.idle_unload_sec,
    );
    let shutdown = Arc::new(Notify::new());

    queue.start().await;
    pool.start_reaper().await;

    let runtime_file = cfg.runtime_file();
    write_runtime_file(&runtime_file, &bind_host, cfg.port, std::process::id())?;

    let http_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .connect_timeout(Duration::from_secs(20))
        .build()?;
    let parent_pid = cfg.parent_pid;
    let state = Arc::new(AppState {
        settings: RwLock::new(cfg),
        configured_port: AtomicU16::new(configured_port),
        security,
        hardware,
        db,
        event_bus,
        queue,
        pool,
        provisioner: EnvProvisioner::new(),
        runtime_provisioner: RuntimeProvisioner::new(),
        downloads: DownloadRegistry::default(),
        http_client,
        shutdown: shutdown.clone(),
    });

    if let Some(ppid) = parent_pid {
        let notify = shutdown.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(1500)).await;
                if !pid_exists(ppid) {
                    warn!("Parent PID {ppid} exited; shutting down engine");
                    notify.notify_waiters();
                    return;
                }
            }
        });
    }

    let listener = TcpListener::bind(bind_addr).await?;
    info!("Voice Studio Rust engine listening on http://{bind_addr}");

    let prewarm_settings = state.settings.read().await.clone();
    let prewarm_db = state.db.clone();
    let prewarm_rt = state.runtime_provisioner.clone();
    let prewarm_http = state.http_client.clone();
    let prewarm_bus = state.event_bus.clone();
    tokio::spawn(async move {
        prewarm_native_runtimes_for_installed_models(
            prewarm_settings,
            prewarm_db,
            prewarm_rt,
            prewarm_http,
            prewarm_bus,
        )
        .await;
    });

    let app = build_router(state.clone());
    let shutdown_signal = async move {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        tokio::select! {
            () = ctrl_c => {}
            () = shutdown.notified() => {}
        }
    };

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal)
    .await?;

    state.queue.stop().await;
    state.pool.stop().await;
    state.db.close().await;
    let _ = std::fs::remove_file(&runtime_file);
    Ok(())
}

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("voice-studio-engine fatal error: {err}");
        std::process::exit(1);
    }
}
