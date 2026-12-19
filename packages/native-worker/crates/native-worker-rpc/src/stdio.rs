//! Stdio JSON-RPC 2.0 transport with `fd 1 -> fd 2` stdout isolation.

use std::io::{self, BufRead, Write};

use serde::Serialize;
use serde_json::{Value, json};

use crate::error::WorkerError;
use crate::protocol::{
    AudioChunkNotification, LoadParams, ProgressNotification, RpcNotification, RpcRequest,
    RpcResponse, SynthesisRequest, TranscriptionRequest,
};
use crate::NativeWorker;

/// Callback handle passed to workers for emitting one-way streaming notifications.
pub struct NotificationSender<'a> {
    writer: &'a mut dyn Write,
}

impl<'a> NotificationSender<'a> {
    /// Create a notification sender backed by the isolated RPC output stream.
    #[must_use]
    pub fn new(writer: &'a mut dyn Write) -> Self {
        Self { writer }
    }

    /// Emit a one-way `notifications/progress` message.
    pub fn progress(&mut self, payload: &ProgressNotification) -> Result<(), WorkerError> {
        self.emit("notifications/progress", payload)
    }

    /// Emit a one-way `notifications/audio_chunk` message.
    pub fn audio_chunk(&mut self, payload: &AudioChunkNotification) -> Result<(), WorkerError> {
        self.emit("notifications/audio_chunk", payload)
    }

    fn emit<T: Serialize>(&mut self, method: &'static str, params: &T) -> Result<(), WorkerError> {
        let msg = RpcNotification {
            jsonrpc: "2.0",
            method,
            params: serde_json::to_value(params)?,
        };
        write_json_line(self.writer, &msg)
    }
}

fn write_json_line<T: Serialize + ?Sized>(writer: &mut dyn Write, msg: &T) -> Result<(), WorkerError> {
    let encoded = serde_json::to_vec(msg)?;
    writer.write_all(&encoded)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

/// Duplicate original `fd 1` (stdout) for private RPC output and redirect `fd 1 -> fd 2` (stderr).
///
/// Any noisy `printf` / `std::cout` logs from C/C++ libraries (`onnxruntime`, `whisper.cpp`,
/// `llama.cpp`) are safely routed to `stderr` so the JSON-RPC channel stays clean.
pub fn isolate_rpc_stdout() -> io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::io::FromRawFd;

        // SAFETY: `dup(1)` duplicates the live stdout file descriptor inherited from the parent
        // process. The returned descriptor is immediately wrapped in an owned `std::fs::File`.
        let rpc_fd = unsafe { libc::dup(libc::STDOUT_FILENO) };
        if rpc_fd < 0 {
            return Err(io::Error::last_os_error());
        }

        // SAFETY: `dup2(2, 1)` atomically redirects fd 1 to stderr so C/C++ libraries writing to
        // stdout cannot corrupt the newline-delimited JSON-RPC pipe.
        let rc = unsafe { libc::dup2(libc::STDERR_FILENO, libc::STDOUT_FILENO) };
        if rc < 0 {
            // SAFETY: Close the duplicated descriptor before returning the error to avoid leaking it.
            unsafe {
                libc::close(rpc_fd);
            }
            return Err(io::Error::last_os_error());
        }

        // SAFETY: `rpc_fd` is a valid, freshly duplicated descriptor exclusively owned by this `File`.
        let file = unsafe { std::fs::File::from_raw_fd(rpc_fd) };
        Ok(file)
    }

    #[cfg(windows)]
    {
        use std::os::windows::io::FromRawHandle;

        unsafe extern "C" {
            fn _dup(fd: i32) -> i32;
            fn _dup2(fd1: i32, fd2: i32) -> i32;
            fn _close(fd: i32) -> i32;
            fn _get_osfhandle(fd: i32) -> isize;
        }

        // SAFETY: Standard CRT stdout (1) and stderr (2) descriptors are duplicated and redirected
        // identically to POSIX so native C/C++ stdout logs go to stderr.
        let rpc_fd = unsafe { _dup(1) };
        if rpc_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let rc = unsafe { _dup2(2, 1) };
        if rc < 0 {
            // SAFETY: Close the duplicated CRT descriptor before returning the error.
            unsafe {
                _close(rpc_fd);
            }
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `rpc_fd` is a valid CRT descriptor whose OS handle is transferred to `File`.
        let raw_handle = unsafe { _get_osfhandle(rpc_fd) };
        if raw_handle == -1 {
            unsafe {
                _close(rpc_fd);
            }
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { std::fs::File::from_raw_handle(raw_handle as *mut _) };
        Ok(file)
    }
}

fn dispatch_request<W: NativeWorker>(
    worker: &mut W,
    method: &str,
    params: Value,
    notifier: &mut NotificationSender<'_>,
) -> Result<(Value, bool), WorkerError> {
    match method {
        "ping" => Ok((json!({ "status": "ok" }), false)),
        "load" => {
            let parsed: LoadParams = serde_json::from_value(params)
                .map_err(|e| WorkerError::InvalidParams(e.to_string()))?;
            worker.load(&parsed)?;
            Ok((json!({ "loaded": true }), false))
        }
        "synthesize" => {
            let parsed: SynthesisRequest = serde_json::from_value(params)
                .map_err(|e| WorkerError::InvalidParams(e.to_string()))?;
            let result = worker.synthesize(&parsed, notifier)?;
            Ok((serde_json::to_value(result)?, false))
        }
        "transcribe" => {
            let parsed: TranscriptionRequest = serde_json::from_value(params)
                .map_err(|e| WorkerError::InvalidParams(e.to_string()))?;
            let result = worker.transcribe(&parsed, notifier)?;
            Ok((serde_json::to_value(result)?, false))
        }
        "list_voices" => {
            let voices = worker.list_voices()?;
            Ok((json!({ "voices": voices }), false))
        }
        "unload" => {
            worker.unload();
            Ok((json!({ "unloaded": true }), false))
        }
        "shutdown" => {
            worker.unload();
            Ok((json!({ "shutdown": true }), true))
        }
        other => Err(WorkerError::UnknownMethod(other.to_string())),
    }
}

/// Run the blocking newline-delimited JSON-RPC 2.0 loop over arbitrary reader/writer streams.
pub fn run_rpc_loop<W, R, O>(worker: &mut W, reader: R, mut writer: O) -> Result<(), WorkerError>
where
    W: NativeWorker,
    R: BufRead,
    O: Write,
{
    let mut line = String::new();
    let mut reader = reader;
    loop {
        line.clear();
        let bytes_read = reader.read_line(&mut line)?;
        if bytes_read == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: RpcRequest = match serde_json::from_str(trimmed) {
            Ok(parsed) => parsed,
            Err(err) => {
                let resp = RpcResponse::err(Value::Null, -32700, format!("parse error: {err}"));
                write_json_line(&mut writer, &resp)?;
                continue;
            }
        };

        let req_id = req.id.unwrap_or(Value::Null);
        let outcome = {
            let mut notifier = NotificationSender::new(&mut writer);
            dispatch_request(worker, &req.method, req.params, &mut notifier)
        };

        match outcome {
            Ok((result, should_exit)) => {
                let resp = RpcResponse::ok(req_id, result);
                write_json_line(&mut writer, &resp)?;
                if should_exit {
                    break;
                }
            }
            Err(err) => {
                let resp = RpcResponse::err(req_id, err.rpc_code(), err.to_string());
                write_json_line(&mut writer, &resp)?;
            }
        }
    }
    Ok(())
}
