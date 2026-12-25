// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Broadcast event bus powering Server-Sent Events (`/api/v1/events`).

use std::convert::Infallible;
use std::time::Duration;

use axum::response::sse::{Event, KeepAlive, Sse};
use chrono::Utc;
use futures_util::stream::{self, Stream, StreamExt};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::{broadcast, watch};
use tokio_stream::wrappers::BroadcastStream;

/// Structured event published to all SSE subscribers.
#[derive(Debug, Clone, Serialize)]
pub struct BusEvent {
    #[serde(rename = "type")]
    pub event_type: String,
    pub timestamp: String,
    pub data: Value,
}

/// Non-blocking multi-subscriber broadcast bus.
#[derive(Clone)]
pub struct EventBus {
    tx: broadcast::Sender<BusEvent>,
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new(256)
    }
}

impl EventBus {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let (tx, _rx) = broadcast::channel(capacity.max(16));
        Self { tx }
    }

    /// Publish an event to all active subscribers without blocking.
    pub fn publish(&self, event_type: impl Into<String>, data: Value) {
        let event = BusEvent {
            event_type: event_type.into(),
            timestamp: Utc::now().to_rfc3339(),
            data,
        };
        let _ = self.tx.send(event);
    }

    /// Subscribe to raw [`BusEvent`] broadcasts.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<BusEvent> {
        self.tx.subscribe()
    }

    /// Return an Axum SSE response emitting an initial `connected` event and live updates.
    ///
    /// The stream ends when `shutdown` becomes `true`; otherwise open browsers would block
    /// graceful shutdown forever.
    pub fn sse_response(
        &self,
        mut shutdown: watch::Receiver<bool>,
    ) -> Sse<impl Stream<Item = Result<Event, Infallible>> + Send + 'static + use<>> {
        let rx = self.tx.subscribe();
        let initial = stream::once(async {
            let ev = Event::default()
                .event("connected")
                .data(json!({ "status": "ok" }).to_string());
            Ok::<Event, Infallible>(ev)
        });

        let updates = BroadcastStream::new(rx).filter_map(|msg| async move {
            let event = msg.ok()?;
            let serialized = serde_json::to_string(&event).ok()?;
            Some(Ok::<Event, Infallible>(
                Event::default().event(event.event_type).data(serialized),
            ))
        });

        let until_shutdown = async move {
            let _ = shutdown.wait_for(|stopping| *stopping).await;
        };

        Sse::new(initial.chain(updates).take_until(until_shutdown)).keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keepalive"),
        )
    }
}
