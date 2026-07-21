//! Bevy app: Chamonix Valley terrain fly-through.
//!
//! Run with: `cargo run -p rustial-examples --bin bevy_flyto_terrain_ground`
//! Set `MAPTILER_API_KEY` to use MapTiler map tiles and Terrain-RGB v2
//! elevation; otherwise the example falls back to default map tiles and
//! AWS Terrain Tiles.
//!
//! The camera starts above the Col de Balme (north entrance of the
//! Chamonix Valley, France) and automatically flies through the valley
//! from north to south at close range (zoom 16-18), ending with a
//! panoramic look-back up the valley toward Mont Blanc.
//!
//! Purpose: evaluate terrain mesh accuracy in a steep Alpine setting.
//!
//! Press **Space** to skip to the next waypoint immediately.
//!
//! Controls (built into the plugin):
//! - Left-drag: pan
//! - Right-drag: rotate (yaw/pitch)
//! - Mouse wheel: zoom
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use bevy::prelude::*;
use rustial::{
    default_plugins, DebugConfig, MapStateResource, RustialBevyConfig, RustialBevyPlugin,
    TerrainConfig,
};
use rustial_examples::flyto_showcase::{start_fly_to_destination, CHAMONIX_TERRAIN_DESTINATIONS};
use rustial_examples::{bevy_map_tile_config_from_env, terrain_elevation_source_from_env};

// ---------------------------------------------------------------------------
// Resources
// ---------------------------------------------------------------------------

/// Tracks the current destination index and a cooldown timer so the
/// next `fly_to` is only triggered a short time after the previous one
/// completes.
#[derive(Resource)]
struct FlyToState {
    current: usize,
    /// Seconds remaining before the next flight is initiated.
    cooldown: f64,
}

impl Default for FlyToState {
    fn default() -> Self {
        Self {
            current: 0,
            cooldown: 2.0,
        }
    }
}

/// Cooldown between arriving at a destination and starting the next flight.
const DWELL_SECONDS: f64 = 2.0;

// ---------------------------------------------------------------------------
// Systems
// ---------------------------------------------------------------------------

/// Triggers the first `fly_to` shortly after startup.
fn initial_fly_to(mut state: ResMut<MapStateResource>, mut fly: ResMut<FlyToState>) {
    let dest = &CHAMONIX_TERRAIN_DESTINATIONS[fly.current];
    log::info!("Flying to {} ...", dest.name);
    start_fly_to_destination(&mut state.0, dest);
    fly.cooldown = -1.0; // Sentinel: wait for animation to finish.
}

/// Each frame: when the animation has completed and the dwell timer
/// expires, fly to the next destination in the list.
fn cycle_destinations(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut state: ResMut<MapStateResource>,
    mut fly: ResMut<FlyToState>,
) {
    let dt = time.delta_secs_f64();
    let skip = keys.just_pressed(KeyCode::Space);

    // While animation is running, just wait (unless Space is pressed).
    if state.0.is_animating() && !skip {
        return;
    }

    // If we just finished, start the dwell cooldown.
    if fly.cooldown < 0.0 {
        fly.cooldown = DWELL_SECONDS;
    }

    // Count down the dwell (or skip it).
    if !skip {
        fly.cooldown -= dt;
        if fly.cooldown > 0.0 {
            return;
        }
    }

    // Advance to the next destination.
    fly.current = (fly.current + 1) % CHAMONIX_TERRAIN_DESTINATIONS.len();
    let dest = &CHAMONIX_TERRAIN_DESTINATIONS[fly.current];
    log::info!("Flying to {} ...", dest.name);
    start_fly_to_destination(&mut state.0, dest);

    fly.cooldown = -1.0;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    App::new()
        .add_plugins(default_plugins(
            "rustial - Chamonix Valley Terrain",
            (1280, 720),
        ))
        .insert_resource(bevy_map_tile_config_from_env())
        .insert_resource(RustialBevyConfig {
            center: (46.027, 6.975), // Start above Col de Balme (north Chamonix Valley)
            zoom: 11,
            terrain: Some(TerrainConfig {
                enabled: true,
                mesh_resolution: 64,
                vertical_exaggeration: 1.8,
                source: terrain_elevation_source_from_env(),
                ..TerrainConfig::default()
            }),
            debug: DebugConfig {
                overlay: true,
                log_console: false,
                log_file_txt: false,
                log_file_csv: true,
                log_file_jpg: true,
                ..default()
            },
            ..default()
        })
        .add_plugins(RustialBevyPlugin)
        .init_resource::<FlyToState>()
        .add_systems(PostStartup, initial_fly_to)
        .add_systems(PreUpdate, cycle_destinations)
        .run();
}
