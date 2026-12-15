//! System Tray integration for background keep-alive and quick dictation toggle.

use tauri::Manager;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};

use crate::audio::AudioCaptureState;
use crate::dictation::{DictationState, toggle_dictation};
use crate::sidecar::BackendState;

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
                if let Some(win) = app_handle.get_webview_window("main") {
                    let _ = win.unminimize();
                    let _ = win.show();
                    let _ = win.set_focus();
                }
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
                app_handle.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app_handle = tray.app_handle();
                if let Some(win) = app_handle.get_webview_window("main") {
                    let _ = win.unminimize();
                    let _ = win.show();
                    let _ = win.set_focus();
                }
            }
        });

    #[cfg(target_os = "macos")]
    {
        if let Ok(icon) = tauri::image::Image::from_bytes(include_bytes!("../icons/tray-template.png"))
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
