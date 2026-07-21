//! Bevy app with 3D terrain rendered from **real** elevation data.
//!
//! Run with: `cargo run -p rustial-examples --bin bevy_terrain`
//!
//! Map and elevation tiles prefer **MapTiler**.
//! Set `MAPTILER_API_KEY` to use MapTiler; otherwise the example falls
//! back to default map tiles and AWS Terrain Tiles.
//!
//! Controls (built into the plugin):
//! - Left-drag: pan
//! - Right-drag: rotate (yaw/pitch)
//! - Mouse wheel: zoom
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use bevy::prelude::*;
use rustial::{default_plugins, DebugConfig, RustialBevyConfig, RustialBevyPlugin, TerrainConfig};
use rustial_examples::{bevy_map_tile_config_from_env, terrain_elevation_source_from_env};

fn main() {
    App::new()
        .add_plugins(default_plugins("rustial - Bevy terrain", (1280, 720)))
        .insert_resource(bevy_map_tile_config_from_env())
        .insert_resource(RustialBevyConfig {
            center: (46.5, 7.6), // Swiss Alps
            zoom: 11,
            fog: false, // atmospheric fog, obscuring distant tiles.
            pitch: Some(68.0),
            max_pitch: Some(85.0),
            terrain: Some(TerrainConfig {
                enabled: true,
                mesh_resolution: 64,
                vertical_exaggeration: 1.0,
                source: terrain_elevation_source_from_env(),
                ..TerrainConfig::default()
            }),
            debug: DebugConfig {
                overlay: true,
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
