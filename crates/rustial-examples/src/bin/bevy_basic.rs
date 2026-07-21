//! Minimal Bevy app with `RustialBevyPlugin`.
//!
//! Run with: `cargo run -p rustial-examples --bin bevy_basic`
//!
//! Override the GPU backend with `RUSTIAL_BACKEND=vulkan|metal|dx12|gl|webgpu|all`.
//!
//! Controls (built into the plugin):
//! - Left-drag: pan
//! - Right-drag: rotate (yaw/pitch)
//! - Mouse wheel: zoom
//! - Space: toggle perspective / orthographic

use bevy::prelude::*;
use rustial::{default_plugins, DebugConfig, RustialBevyConfig, RustialBevyPlugin};

fn main() {
    App::new()
        .add_plugins(default_plugins("rustial - Bevy basic", (1280, 720)))
        .insert_resource(RustialBevyConfig {
            center: (51.1, 17.0),
            zoom: 10,
            fog: true,
            debug: DebugConfig {
                overlay: false,
                log_console: false,
                log_file_txt: false,
                log_file_csv: false,
                log_file_jpg: false,
                ..default()
            },
            ..default()
        })
        .add_plugins(RustialBevyPlugin)
        .run();
}
