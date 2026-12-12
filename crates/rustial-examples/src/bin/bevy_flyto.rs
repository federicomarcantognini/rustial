//! Bevy app demonstrating `fly_to` camera animation.
//!
//! Run with: `cargo run -p rustial-examples --bin bevy_flyto`
//!
//! The map starts over London and automatically cycles through a series
//! of destinations using the van Wijk smooth zoom-pan animation
//! (matching MapLibre/Mapbox `flyTo` behaviour).
//!
//! Press **Space** to skip to the next destination immediately.
//!
//! Controls (built into the plugin):
//! - Left-drag: pan
//! - Right-drag: rotate (yaw/pitch)
//! - Mouse wheel: zoom

//#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use bevy::prelude::*;
use rustial::{
    default_plugins, DebugConfig, MapStateResource, RustialBevyConfig, RustialBevyPlugin,
};
use rustial_examples::flyto_showcase::{start_fly_to_destination, WORLD_FLYTO_DESTINATIONS};
use rustial_renderer_bevy::TileFetchConfig;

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

/// Optional automatic-exit timer. When `RUSTIAL_AUTOEXIT_SECONDS` is set
/// the app shuts down deterministically after the configured wall-clock
/// duration, so timed measurement runs never need manual closing.
#[derive(Resource)]
struct AutoExit {
    remaining: f64,
}

// ---------------------------------------------------------------------------
// Systems
// ---------------------------------------------------------------------------

/// Triggers the first `fly_to` shortly after startup.
fn initial_fly_to(mut state: ResMut<MapStateResource>, mut fly: ResMut<FlyToState>) {
    // Throttle tile-layer selection to ~20 Hz during the flight to flatten
    // frame-time variance at the zoom-out apex, where raw candidate counts
    // can reach 1000+ tiles per frame.  A full catch-up selection runs the
    // moment the animation ends, so this only affects mid-flight tile
    // issuance latency, not final tile coverage.
    state.set_selection_update_interval(0.05);

    let dest = &WORLD_FLYTO_DESTINATIONS[fly.current];

    // `fly_to` automatically installs a great-circle prefetch polyline
    // (default behaviour) so destination tiles start loading mid-flight.
    log::info!("Flying to {} ...", dest.name);
    start_fly_to_destination(&mut state, dest);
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
    if state.is_animating() && !skip {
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
    fly.current = (fly.current + 1) % WORLD_FLYTO_DESTINATIONS.len();
    let dest = &WORLD_FLYTO_DESTINATIONS[fly.current];

    log::info!("Flying to {} ...", dest.name);
    start_fly_to_destination(&mut state, dest);

    fly.cooldown = -1.0;
}

/// Counts down the optional auto-exit timer and shuts the app down once
/// it elapses. Only present when `RUSTIAL_AUTOEXIT_SECONDS` was set.
fn auto_exit(time: Res<Time>, mut auto: ResMut<AutoExit>, mut exit: MessageWriter<AppExit>) {
    auto.remaining -= time.delta_secs_f64();
    if auto.remaining <= 0.0 {
        log::info!("Auto-exit timer elapsed; shutting down.");
        exit.write(AppExit::Success);
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    // Tile concurrency: how many raster tile requests may be in-flight at
    // once.  Higher = faster fly_to fill at the cost of more open TCP
    // connections, more decode threads, and more GPU upload pressure.
    // Now safe to push higher because PNG decode runs on a bounded tokio
    // blocking pool (core-aware, override via `RUSTIAL_TILE_DECODE_THREADS`),
    // so it no longer competes with the Bevy main thread for CPU.  Defaults
    // to 24; override with `RUSTIAL_TILE_MAX_CONCURRENT=N`.
    let max_concurrent = std::env::var("RUSTIAL_TILE_MAX_CONCURRENT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(24);

    // Optional deterministic shutdown for timed measurement runs.
    let autoexit_seconds = std::env::var("RUSTIAL_AUTOEXIT_SECONDS")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|s| *s > 0.0);

    let mut app = App::new();
    app.add_plugins(default_plugins("rustial - Bevy fly_to", (1280, 720)))
        .insert_resource(TileFetchConfig {
            url_template: "https://tiles.openfreemap.org/natural_earth/ne2sr/{z}/{x}/{y}.png"
                .into(),
            user_agent: concat!(
                "rustial-examples/",
                env!("CARGO_PKG_VERSION"),
                " (+https://github.com/federicomarcantognini/rustial)"
            )
            .into(),
            max_concurrent,
            max_cached: 2_048,
            max_visible_per_frame: 128,
            source_max_zoom: 6,
            ..default()
        })
        .insert_resource(RustialBevyConfig {
            center: (51.5074, -0.1278), // Start over London
            zoom: 12,
            debug: DebugConfig {
                overlay: true,
                log_console: false,
                log_file_txt: false,
                log_file_csv: false,
                log_file_jpg: true,
                // Per-frame stutter diagnostics: warn on any stage > ~16 ms
                // and dump per-system breakdowns for update-stage spikes
                // > 50 ms.  Used to track down remaining flyTo hitches.
                spike_detector: true,
                profile_update_systems: true,
                // ..default() // Default is all false, so we need to specify the ones we want..
            },
            ..default()
        })
        .add_plugins(RustialBevyPlugin)
        .init_resource::<FlyToState>()
        .add_systems(PostStartup, initial_fly_to)
        .add_systems(PreUpdate, cycle_destinations);

    if let Some(seconds) = autoexit_seconds {
        app.insert_resource(AutoExit { remaining: seconds })
            .add_systems(Update, auto_exit);
    }

    app.run();
}
