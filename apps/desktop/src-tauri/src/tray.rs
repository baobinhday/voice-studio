//! System Tray integration for background keep-alive, quick dictation toggle, and on-demand status popover.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, PhysicalPosition, Rect, WebviewUrl, WebviewWindowBuilder};

use crate::audio::AudioCaptureState;
use crate::dictation::{DictationState, toggle_dictation};
use crate::sidecar::BackendState;

/// Window label used for the on-demand menubar/system-tray status popover.
pub const TRAY_POPOVER_LABEL: &str = "tray-popover";
pub const POPOVER_WIDTH: f64 = 368.0;
pub const POPOVER_HEIGHT: f64 = 540.0;
const POPOVER_AUTO_DESTROY_SECS: u64 = 15;
const BLUR_REOPEN_DEBOUNCE_MS: u64 = 250;

/// Coordinates automatic destruction and click-vs-blur debouncing for the tray popover.
#[derive(Clone, Default)]
pub struct PopoverLifecycleState {
    destroy_gen: Arc<AtomicU64>,
    last_blur_hide: Arc<Mutex<Option<Instant>>>,
}

impl PopoverLifecycleState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn bump_gen(&self) -> u64 {
        self.destroy_gen.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn record_blur_hide(&self) {
        if let Ok(mut guard) = self.last_blur_hide.lock() {
            *guard = Some(Instant::now());
        }
    }

    fn consume_recent_blur(&self) -> bool {
        let Ok(mut guard) = self.last_blur_hide.lock() else {
            return false;
        };
        if let Some(at) = *guard {
            *guard = None;
            return at.elapsed() < Duration::from_millis(BLUR_REOPEN_DEBOUNCE_MS);
        }
        false
    }
}

/// Compute physical pixel `(x, y)` coordinates for placing the popover near the tray icon.
///
/// Places the popover below the icon when it sits in the top half of the monitor (macOS menubar
/// / Linux top panel) and above the icon when it sits in the bottom half (Windows taskbar).
#[must_use]
pub fn compute_popover_position(
    icon_pos: (f64, f64),
    icon_size: (f64, f64),
    monitor_pos: (f64, f64),
    monitor_size: (f64, f64),
    scale: f64,
) -> (i32, i32) {
    let pop_w = POPOVER_WIDTH * scale;
    let pop_h = POPOVER_HEIGHT * scale;
    let margin = 6.0 * scale;
    let gap = 4.0 * scale;

    let icon_center_x = icon_pos.0 + icon_size.0 / 2.0;
    let ideal_x = icon_center_x - pop_w / 2.0;
    let min_x = monitor_pos.0 + margin;
    let max_x = (monitor_pos.0 + monitor_size.0 - pop_w - margin).max(min_x);
    let x = ideal_x.clamp(min_x, max_x);

    let icon_center_y = icon_pos.1 + icon_size.1 / 2.0;
    let monitor_mid_y = monitor_pos.1 + monitor_size.1 / 2.0;
    let ideal_y = if icon_center_y <= monitor_mid_y {
        icon_pos.1 + icon_size.1 + gap
    } else {
        icon_pos.1 - pop_h - gap
    };
    let min_y = monitor_pos.1 + margin;
    let max_y = (monitor_pos.1 + monitor_size.1 - pop_h - margin).max(min_y);
    let y = ideal_y.clamp(min_y, max_y);

    (x.round() as i32, y.round() as i32)
}

fn position_popover_window(
    app_handle: &AppHandle,
    win: &tauri::WebviewWindow,
    click_rect: Option<Rect>,
) {
    let Some(rect) = click_rect else {
        let _ = win.center();
        return;
    };

    let monitors = app_handle.available_monitors().unwrap_or_default();
    let fallback_monitor = app_handle.primary_monitor().ok().flatten();

    let chosen_monitor = monitors
        .into_iter()
        .find(|m| {
            let scale = m.scale_factor();
            let pos = rect.position.to_physical::<f64>(scale);
            let mpos = m.position();
            let msize = m.size();
            let mx0 = f64::from(mpos.x);
            let my0 = f64::from(mpos.y);
            let mx1 = mx0 + f64::from(msize.width);
            let my1 = my0 + f64::from(msize.height);
            pos.x >= mx0 && pos.x <= mx1 && pos.y >= my0 && pos.y <= my1
        })
        .or(fallback_monitor);

    let Some(monitor) = chosen_monitor else {
        return;
    };

    let scale = monitor.scale_factor();
    let icon_pos = rect.position.to_physical::<f64>(scale);
    let icon_size = rect.size.to_physical::<f64>(scale);
    let mpos = monitor.position();
    let msize = monitor.size();

    let (x, y) = compute_popover_position(
        (icon_pos.x, icon_pos.y),
        (icon_size.width, icon_size.height),
        (f64::from(mpos.x), f64::from(mpos.y)),
        (f64::from(msize.width), f64::from(msize.height)),
        scale,
    );
    let _ = win.set_position(PhysicalPosition::new(x, y));
}

/// Toggle the on-demand status popover anchored to the tray icon.
pub fn toggle_tray_popover(app_handle: &AppHandle, click_rect: Option<Rect>) {
    let lifecycle = app_handle.state::<PopoverLifecycleState>().inner().clone();
    if lifecycle.consume_recent_blur() {
        return;
    }

    if let Some(win) = app_handle.get_webview_window(TRAY_POPOVER_LABEL) {
        if win.is_visible().unwrap_or(false) {
            hide_tray_popover(app_handle, false);
            return;
        }
        let _ = lifecycle.bump_gen();
        if click_rect.is_some() {
            position_popover_window(app_handle, &win, click_rect);
        }
        let _ = win.show();
        let _ = win.set_focus();
        return;
    }

    let _ = lifecycle.bump_gen();
    let builder = WebviewWindowBuilder::new(
        app_handle,
        TRAY_POPOVER_LABEL,
        WebviewUrl::App("index.html?window=tray".into()),
    )
    .title("Voice Studio Status")
    .inner_size(POPOVER_WIDTH, POPOVER_HEIGHT)
    .resizable(false)
    .decorations(false)
    .transparent(true)
    .always_on_top(true)
    .skip_taskbar(true)
    .visible(false);
    #[cfg(target_os = "windows")]
    let builder = builder.shadow(false).no_redirection_bitmap(true);
    let built = builder.build();

    if let Ok(win) = built {
        position_popover_window(app_handle, &win, click_rect);
        let _ = win.show();
        let _ = win.set_focus();
    }
}

/// Hide the tray popover and schedule its destruction after an idle grace period to free WebView RAM.
pub fn hide_tray_popover(app_handle: &AppHandle, from_blur: bool) {
    let lifecycle = app_handle.state::<PopoverLifecycleState>().inner().clone();
    if from_blur {
        lifecycle.record_blur_hide();
    }
    if let Some(win) = app_handle.get_webview_window(TRAY_POPOVER_LABEL) {
        let _ = win.hide();
    }
    let generation = lifecycle.bump_gen();
    let app_c = app_handle.clone();
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_secs(POPOVER_AUTO_DESTROY_SECS)).await;
        if lifecycle.destroy_gen.load(Ordering::SeqCst) != generation {
            return;
        }
        if let Some(win) = app_c.get_webview_window(TRAY_POPOVER_LABEL)
            && !win.is_visible().unwrap_or(false)
        {
            let _ = win.destroy();
        }
    });
}

/// Initialize the Voice Studio system tray icon and menu.
///
/// # Errors
/// Returns an error if tray icon or menu creation fails.
pub fn setup_system_tray(app: &tauri::App) -> tauri::Result<()> {
    let show_item =
        MenuItem::with_id(app, "show", "Show Voice Studio Pro Max", true, None::<&str>)?;
    let dict_item = MenuItem::with_id(app, "dictation", "Toggle Dictation", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let about_item = MenuItem::with_id(
        app,
        "tray-about",
        "About Voice Studio Pro Max",
        true,
        None::<&str>,
    )?;
    let quit_item =
        MenuItem::with_id(app, "quit", "Quit Voice Studio Pro Max", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show_item, &dict_item, &sep, &about_item, &quit_item])?;

    let mut builder = TrayIconBuilder::new()
        .menu(&menu)
        .tooltip("Voice Studio Pro Max")
        .show_menu_on_left_click(false)
        .on_menu_event(|app_handle, event| match event.id().as_ref() {
            "show" => {
                crate::open_or_focus_main_window(app_handle);
            }
            "tray-about" => {
                crate::show_main_and_open_about(app_handle);
            }
            "dictation" => {
                let app_c = app_handle.clone();
                let d_state = app_handle.state::<DictationState>().inner().clone();
                let a_state = app_handle.state::<AudioCaptureState>().inner().clone();
                let b_state = app_handle.state::<BackendState>().inner().clone();
                tauri::async_runtime::spawn(async move {
                    let _ = toggle_dictation(&app_c, &d_state, &a_state, &b_state).await;
                });
            }
            "quit" => {
                crate::request_quit(app_handle);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                rect,
                ..
            } = event
            {
                toggle_tray_popover(tray.app_handle(), Some(rect));
            }
        });

    #[cfg(target_os = "macos")]
    {
        if let Ok(icon) =
            tauri::image::Image::from_bytes(include_bytes!("../icons/tray-template.png"))
        {
            builder = builder.icon_templated(icon);
        } else if let Some(icon) = app.default_window_icon() {
            builder = builder.icon(icon.clone());
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        if let Some(icon) = app.default_window_icon() {
            builder = builder.icon(icon.clone());
        }
    }

    builder.build(app)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_popover_below_and_clamps_on_macos_top_right_menubar() {
        let (x, y) = compute_popover_position(
            (3360.0, 0.0),
            (48.0, 44.0),
            (0.0, 0.0),
            (3456.0, 2234.0),
            2.0,
        );
        // Right edge clamped inside 3456 - 12 = 3444 -> x = 3444 - 736 = 2708
        assert_eq!(x, 2708);
        // Below menubar: 0 + 44 + 8 = 52
        assert_eq!(y, 52);
    }

    #[test]
    fn places_popover_above_on_windows_bottom_right_taskbar() {
        let (x, y) = compute_popover_position(
            (1800.0, 1040.0),
            (32.0, 40.0),
            (0.0, 0.0),
            (1920.0, 1080.0),
            1.0,
        );
        // Clamped right: 1920 - 368 - 6 = 1546
        assert_eq!(x, 1546);
        // Above taskbar: 1040 - 540 - 4 = 496
        assert_eq!(y, 496);
    }

    #[test]
    fn respects_negative_secondary_monitor_origin() {
        let (x, y) = compute_popover_position(
            (-1900.0, 10.0),
            (24.0, 24.0),
            (-1920.0, 0.0),
            (1920.0, 1080.0),
            1.0,
        );
        // Left edge clamped to -1920 + 6 = -1914
        assert_eq!(x, -1914);
        // Below icon: 10 + 24 + 4 = 38
        assert_eq!(y, 38);
    }
}
