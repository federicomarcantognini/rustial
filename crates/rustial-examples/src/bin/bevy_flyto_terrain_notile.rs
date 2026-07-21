//! Bevy app demonstrating `fly_to` camera animation over terrain only.
//!
//! Run with: `cargo run -p rustial-examples --bin bevy_flyto_terrain_notile`
//!
//! Uses the public AWS Terrain Tiles dataset (Terrarium encoding) — no API
//! key required and no aggressive rate limit.  This is intentional: the
//! fly-to demo cycles between widely separated regions and would otherwise
//! exhaust the free MapTiler quota within seconds, leaving the terrain
//! mesh flat (zero elevation) for the rest of the run.
//!
//! This example intentionally removes the built-in raster map tile layer so
//! the rendered scene contains the terrain mesh without basemap imagery.
//!
//! Press **Space** to skip to the next destination immediately.
//!
//! Controls (built into the plugin):
//! - Left-drag: pan
//! - Right-drag: rotate (yaw/pitch)
//! - Mouse wheel: zoom
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use bevy::prelude::*;
use rustial::{
    default_plugins, AwsTerrainSource, DebugConfig, ElevationSource, MapStateResource,
    RustialBevyConfig, RustialBevyPlugin, TerrainConfig,
};
use rustial_examples::flyto_showcase::{start_fly_to_destination, TERRAIN_CITY_DESTINATIONS};

const BUILTIN_RASTER_TILE_LAYER_NAME: &str = "__rustial_builtin_http_tiles";
const MAX_TERRAIN_REQUESTS: usize = 4;

fn terrain_elevation_source() -> Box<dyn ElevationSource> {
    Box::new(AwsTerrainSource::new().with_max_concurrent_requests(MAX_TERRAIN_REQUESTS))
}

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
const DWELL_SECONDS: f64 = 3.0;

// ---------------------------------------------------------------------------
// Systems
// ---------------------------------------------------------------------------

fn remove_builtin_raster_tile_layer(mut state: ResMut<MapStateResource>) {
    if state
        .0
        .layers_mut()
        .remove_by_name(BUILTIN_RASTER_TILE_LAYER_NAME)
        .is_some()
    {
        log::info!("Removed built-in raster tile layer for terrain-only example");
    }
}

/// Triggers the first `fly_to` shortly after startup.
fn initial_fly_to(mut state: ResMut<MapStateResource>, mut fly: ResMut<FlyToState>) {
    let dest = &TERRAIN_CITY_DESTINATIONS[fly.current];
    log::info!("Flying to {} ...", dest.name);
    start_fly_to_destination(&mut state.0, dest);
    fly.cooldown = -1.0;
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

    if state.0.is_animating() && !skip {
        return;
    }

    if fly.cooldown < 0.0 {
        fly.cooldown = DWELL_SECONDS;
    }

    if !skip {
        fly.cooldown -= dt;
        if fly.cooldown > 0.0 {
            return;
        }
    }

    fly.current = (fly.current + 1) % TERRAIN_CITY_DESTINATIONS.len();
    let dest = &TERRAIN_CITY_DESTINATIONS[fly.current];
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
            "rustial - bevy_flyto_terrain_notile",
            (1280, 720),
        ))
        .insert_resource(RustialBevyConfig {
            center: (51.5074, -0.1278),
            zoom: 12,
            fog: false,
            terrain: Some(TerrainConfig {
                enabled: true,
                mesh_resolution: 64,
                // 1.0 keeps elevation in meters: real-world relief without
                // amplifying cross-parent seam mismatches into kilometre-tall
                // walls when the terrain mesh is rendered far above the
                // DEM source's native max zoom.
                vertical_exaggeration: 1.0,
                // AWS Terrain Tiles (Terrarium) publish data up to z15.
                // Capping at z15 (rather than 13) keeps the overzoom factor
                // small (≤ 4× per mesh axis at z17) so each child mesh
                // samples enough texels of the parent DEM to render as
                // smooth relief rather than as a stack of flat slabs.
                source_max_zoom: 15,
                source: terrain_elevation_source(),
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
        .add_systems(PostStartup, remove_builtin_raster_tile_layer)
        .add_systems(PostStartup, initial_fly_to)
        .add_systems(PreUpdate, cycle_destinations)
        .run();
}
