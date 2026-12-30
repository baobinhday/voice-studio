//! Async JSON-RPC 2.0 subprocess worker client for native Rust and Python workers.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use crate::error::AppError;
use crate::hardware::process_rss_bytes;

const MAX_STDERR_TAIL_BYTES: usize = 4096;

/// One-way JSON-RPC notification callback (`method`, `params`).
pub type NotificationCallback = Box<dyn FnMut(&str, &Value) + Send>;

struct RpcTransport {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<Mutex<Vec<u8>>>,
    stderr_task: Option<tokio::task::JoinHandle<()>>,
    desynced: bool,
}

fn format_exit_status(status: Option<std::process::ExitStatus>) -> String {
    let Some(st) = status else {
        return "exit status unknown".to_string();
    };
    #[cfg(windows)]
    if let Some(code) = st.code() {
        let raw = code as u32;
        if raw >= 0x8000_0000 {
            return format!("exit 0x{raw:08X}");
        }
        return format!("exit {code}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = st.signal() {
            return format!("signal {sig}");
        }
    }
    match st.code() {
        Some(code) => format!("exit {code}"),
        None => "terminated".to_string(),
    }
}

/// Manages one isolated native Rust or Python worker subprocess.
pub struct WorkerProcess {
    native_binary: Option<PathBuf>,
    python_exe: Option<PathBuf>,
    adapter_path: Option<PathBuf>,
    env: HashMap<String, String>,
    runtime_kind: &'static str,
    transport: Mutex<Option<RpcTransport>>,
    next_id: AtomicU64,
}

impl WorkerProcess {
    /// Construct a client targeting a compiled native Rust worker binary.
    #[must_use]
    pub fn native(binary_path: PathBuf, env: HashMap<String, String>) -> Self {
        Self {
            native_binary: Some(binary_path),
            python_exe: None,
            adapter_path: None,
            env,
            runtime_kind: "native",
            transport: Mutex::new(None),
            next_id: AtomicU64::new(1),
        }
    }

    /// Construct a client targeting a Python adapter running inside an isolated `uv` venv.
    #[must_use]
    pub fn python(
        python_exe: PathBuf,
        adapter_path: PathBuf,
        env: HashMap<String, String>,
    ) -> Self {
        Self {
            native_binary: None,
            python_exe: Some(python_exe),
            adapter_path: Some(adapter_path),
            env,
            runtime_kind: "python",
            transport: Mutex::new(None),
            next_id: AtomicU64::new(1),
        }
    }

    #[must_use]
    pub const fn runtime_kind(&self) -> &'static str {
        self.runtime_kind
    }

    fn worker_label(&self) -> String {
        if let Some(ref bin) = self.native_binary
            && let Some(name) = bin.file_name().and_then(|n| n.to_str())
        {
            return format!("native:{name}");
        }
        if let Some(ref adapter) = self.adapter_path
            && let Some(parent) = adapter
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
        {
            return format!("python:{parent}");
        }
        self.runtime_kind.to_string()
    }

    /// Spawn the subprocess and confirm readiness with a JSON-RPC `ping`.
    pub async fn start(&self) -> Result<(), AppError> {
        let mut cmd = if let Some(ref bin) = self.native_binary {
            Command::new(bin)
        } else if let (Some(py), Some(adapter)) = (&self.python_exe, &self.adapter_path) {
            let mut c = Command::new(py);
            c.args(["-m", "voice_studio_sdk.worker_runner", "--adapter"])
                .arg(adapter);
            c
        } else {
            return Err(AppError::Internal(
                "WorkerProcess requires either native_binary or (python_exe, adapter_path)".into(),
            ));
        };

        cmd.envs(&self.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd
            .spawn()
            .map_err(|e| AppError::Internal(format!("failed to spawn worker subprocess: {e}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| AppError::Internal("worker stdin unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AppError::Internal("worker stdout unavailable".into()))?;
        let stderr_tail = Arc::new(Mutex::new(Vec::new()));
        let stderr_task = child.stderr.take().map(|mut stderr| {
            let tail_buf = Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                let mut chunk = [0_u8; 1024];
                while let Ok(n) = stderr.read(&mut chunk).await {
                    if n == 0 {
                        break;
                    }
                    let mut guard = tail_buf.lock().await;
                    guard.extend_from_slice(&chunk[..n]);
                    if guard.len() > MAX_STDERR_TAIL_BYTES {
                        let excess = guard.len() - MAX_STDERR_TAIL_BYTES;
                        guard.drain(..excess);
                    }
                }
            })
        });

        *self.transport.lock().await = Some(RpcTransport {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_tail,
            stderr_task,
            desynced: false,
        });

        let ping_timeout = if self.runtime_kind == "python" {
            Duration::from_secs(120)
        } else {
            Duration::from_secs(30)
        };
        let _ = self.call("ping", json!({}), ping_timeout, None).await?;
        Ok(())
    }

    /// Return `true` if the worker subprocess is currently running and its RPC stream is synced.
    pub async fn is_alive(&self) -> bool {
        let mut guard = self.transport.lock().await;
        let Some(ref mut tr) = *guard else {
            return false;
        };
        if tr.desynced {
            return false;
        }
        matches!(tr.child.try_wait(), Ok(None))
    }

    /// Return OS PID if spawned.
    pub async fn pid(&self) -> Option<u32> {
        self.transport
            .lock()
            .await
            .as_ref()
            .and_then(|tr| tr.child.id())
    }

    /// Return current resident memory (RSS) bytes of this worker process.
    pub async fn rss_bytes(&self) -> u64 {
        let Some(pid) = self.pid().await else {
            return 0;
        };
        process_rss_bytes(pid)
    }

    /// Send a JSON-RPC 2.0 request, dispatching any streaming notifications until response arrives.
    pub async fn call(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        mut on_notification: Option<NotificationCallback>,
    ) -> Result<Value, AppError> {
        let req_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&payload)
            .map_err(|e| AppError::Internal(format!("rpc encode error: {e}")))?;
        line.push('\n');

        let mut guard = self.transport.lock().await;
        let Some(ref mut tr) = *guard else {
            return Err(AppError::Internal("worker subprocess is not running".into()));
        };

        if tr.desynced {
            let _ = tr.child.kill().await;
            return Err(AppError::Internal(format!(
                "worker ({}) RPC stream desynchronized after an earlier cancelled or timed-out call; please retry",
                self.worker_label()
            )));
        }

        // Mark desynced before issuing I/O so aborting/dropping this future poisons the worker
        // instead of letting a later call read a stale response from stdout.
        tr.desynced = true;

        tr.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| AppError::Internal(format!("worker stdin write failed: {e}")))?;
        tr.stdin
            .flush()
            .await
            .map_err(|e| AppError::Internal(format!("worker stdin flush failed: {e}")))?;

        let deadline = tokio::time::Instant::now() + timeout;
        let mut buf = String::new();
        loop {
            buf.clear();
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                let _ = tr.child.kill().await;
                return Err(AppError::Internal(format!(
                    "worker RPC call '{method}' timed out"
                )));
            }
            let read_len = match tokio::time::timeout(remaining, tr.stdout.read_line(&mut buf))
                .await
            {
                Ok(res) => res
                    .map_err(|e| AppError::Internal(format!("worker stdout read failed: {e}")))?,
                Err(_) => {
                    let _ = tr.child.kill().await;
                    return Err(AppError::Internal(format!(
                        "worker RPC call '{method}' timed out"
                    )));
                }
            };
            if read_len == 0 {
                let exit_status = tokio::time::timeout(Duration::from_millis(500), tr.child.wait())
                    .await
                    .ok()
                    .and_then(Result::ok);
                if let Some(handle) = tr.stderr_task.take() {
                    let _ = tokio::time::timeout(Duration::from_millis(300), handle).await;
                }
                let exit_desc = format_exit_status(exit_status);
                let label = self.worker_label();
                let tail_bytes = tr.stderr_tail.lock().await.clone();
                let tail_text = String::from_utf8_lossy(&tail_bytes).trim().to_string();
                let msg = if tail_text.is_empty() {
                    format!("worker ({label}) exited unexpectedly during '{method}' ({exit_desc})")
                } else {
                    format!(
                        "worker ({label}) exited unexpectedly during '{method}' ({exit_desc}): {tail_text}"
                    )
                };
                return Err(AppError::Internal(msg));
            }

            let msg: Value = serde_json::from_str(buf.trim())
                .map_err(|e| AppError::Internal(format!("invalid worker JSON-RPC line: {e}")))?;

            if let Some(notif_method) = msg.get("method").and_then(Value::as_str)
                && matches!(msg.get("id"), None | Some(Value::Null))
            {
                if let Some(ref mut cb) = on_notification {
                    let notif_params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
                    cb(notif_method, &notif_params);
                }
                continue;
            }

            let resp_id = msg.get("id").and_then(Value::as_u64);
            if resp_id != Some(req_id) {
                tracing::warn!(
                    "Discarding stale worker JSON-RPC response (expected id={req_id}, got {:?}) during '{method}'",
                    msg.get("id")
                );
                continue;
            }

            tr.desynced = false;
            if let Some(err) = msg.get("error").filter(|v| !v.is_null()) {
                let err_msg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .map_or_else(|| err.to_string(), str::to_string);
                if err_msg.contains("sys.exit(") {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    let tail_bytes = tr.stderr_tail.lock().await.clone();
                    let tail_text = String::from_utf8_lossy(&tail_bytes).trim().to_string();
                    if !tail_text.is_empty() {
                        let snippet: String = {
                            let chars: Vec<char> = tail_text.chars().collect();
                            if chars.len() > 500 {
                                format!("...{}", chars[chars.len() - 500..].iter().collect::<String>())
                            } else {
                                tail_text
                            }
                        };
                        return Err(AppError::Internal(format!(
                            "Worker RPC error ({method}): {err_msg} | stderr: {snippet}"
                        )));
                    }
                }
                return Err(AppError::Internal(format!(
                    "Worker RPC error ({method}): {err_msg}"
                )));
            }
            return Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})));
        }
    }

    /// Gracefully request `shutdown`, then reap or terminate the worker subprocess.
    pub async fn terminate(&self) {
        let taken = self.transport.lock().await.take();
        let Some(mut tr) = taken else {
            return;
        };
        let msg = "{\"jsonrpc\":\"2.0\",\"id\":0,\"method\":\"shutdown\",\"params\":{}}\n";
        let _ = tr.stdin.write_all(msg.as_bytes()).await;
        let _ = tr.stdin.flush().await;
        if tokio::time::timeout(Duration::from_secs(3), tr.child.wait())
            .await
            .is_err()
        {
            let _ = tr.child.kill().await;
            let _ = tr.child.wait().await;
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn spawn_sh_worker(script: &str) -> Arc<WorkerProcess> {
        let mut child = Command::new("/bin/sh")
            .args(["-c", script])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn /bin/sh test worker");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let wp = WorkerProcess::native(PathBuf::from("test-worker"), HashMap::new());
        *wp.transport.try_lock().unwrap() = Some(RpcTransport {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_tail: Arc::new(Mutex::new(Vec::new())),
            stderr_task: None,
            desynced: false,
        });
        Arc::new(wp)
    }

    #[tokio::test]
    async fn call_discards_stale_response_with_mismatched_id() {
        let script = r#"
read _req
printf '{"jsonrpc":"2.0","id":999,"result":{"stale":true}}\n'
printf '{"jsonrpc":"2.0","id":1,"result":{"matched":true}}\n'
sleep 5
"#;
        let wp = spawn_sh_worker(script);
        let res = wp
            .call("synthesize", json!({}), Duration::from_secs(5), None)
            .await
            .expect("call should skip stale id=999 and return id=1");
        assert_eq!(res["matched"], true);
        assert!(wp.is_alive().await);
        wp.terminate().await;
    }

    #[tokio::test]
    async fn aborted_inflight_call_marks_worker_desynced_and_not_alive() {
        let script = r#"
read _req
sleep 10
"#;
        let wp = spawn_sh_worker(script);
        assert!(wp.is_alive().await);

        let wp_task = Arc::clone(&wp);
        let handle = tokio::spawn(async move {
            let _ = wp_task
                .call("synthesize", json!({}), Duration::from_secs(10), None)
                .await;
        });
        tokio::time::sleep(Duration::from_millis(80)).await;
        handle.abort();
        let _ = handle.await;

        assert!(!wp.is_alive().await);
        let err = wp
            .call("synthesize", json!({}), Duration::from_secs(2), None)
            .await
            .expect_err("desynced worker must reject follow-up calls");
        assert!(
            err.to_string().contains("desynchronized"),
            "unexpected error: {err}"
        );
        wp.terminate().await;
    }
}
