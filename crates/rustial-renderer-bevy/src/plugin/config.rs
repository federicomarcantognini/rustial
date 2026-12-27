//! Plugin configuration resources.

use bevy::camera::Exposure;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::prelude::*;
use std::path::PathBuf;

/// Debug output switches for the Bevy renderer.
///
/// Keep this nested under [`RustialBevyConfig::debug`] so callers can enable
/// only the diagnostic surfaces they need without carrying unrelated top-level
/// flags in the map configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DebugConfig {
    /// Show the on-screen HUD overlay with camera, tile, terrain, and FPS data.
    pub overlay: bool,
    /// Emit once-per-second CPU-side stage timing and FPS lines to the log.
    pub log_console: bool,
    /// Append the debug snapshot text to `rustial_debug_values.txt` in [`DebugOutputDir`].
    pub log_file_txt: bool,
    /// Append structured debug snapshot rows to `rustial_debug_values.csv` in [`DebugOutputDir`].
    pub log_file_csv: bool,
    /// Capture once-per-second application-window screenshots into [`DebugOutputDir`].
    pub log_file_jpg: bool,
    /// Emit a `perf_spike: …` `warn!` line for every frame whose
    /// `engine_update`, `update_stage`, or `post_update_stage` exceeds
    /// the single-vsync budget (~16 ms).
    ///
    /// Independent of [`Self::log_console`] so the once-per-second
    /// trace summary and the per-frame spike detector can be toggled
    /// separately when diagnosing stutters.
    pub spike_detector: bool,
    /// Record per-system CPU timings for every Bevy `Update` system
    /// instrumented with `PhaseTimer`,
    /// and emit a `perf_spike_breakdown: …` line on update-stage
    /// spikes > 50 ms.
    ///
    /// Off by default because each instrumented system pays a single
    /// relaxed atomic load even when this flag is `false`; enabling it
    /// also pays a `Mutex<Vec<_>>::lock()` per system per frame.
    /// Useful for attributing stalls to a specific `sync_*` system,
    /// but should be left off in shipping builds.
    pub profile_update_systems: bool,
}

/// Directory for the debug files enabled by [`DebugConfig`].
///
/// Defaults to `target/rustial-debug`, resolved against the process working
/// directory, so captures stay out of source trees. Insert this resource
/// **before** adding [`RustialBevyPlugin`](crate::RustialBevyPlugin) to choose
/// another directory; it is read once when the plugin is built.
#[derive(Resource, Debug, Clone, PartialEq, Eq)]
pub struct DebugOutputDir(pub PathBuf);

impl Default for DebugOutputDir {
    fn default() -> Self {
        Self(PathBuf::from("target").join("rustial-debug"))
    }
}

/// Configuration resource for the initial map view.
///
/// Insert this **before** adding [`RustialBevyPlugin`](crate::RustialBevyPlugin) (or in the same
/// `App` builder) to control the starting centre, zoom, and viewport.
/// If not inserted, the plugin uses [`Default`] values (equator,
/// zoom 2, auto-detect window size).
///
/// # Example
///
/// ```rust,no_run
/// use bevy::prelude::*;
/// use rustial_renderer_bevy::{RustialBevyPlugin, RustialBevyConfig};
///
/// App::new()
///     .add_plugins(DefaultPlugins)
///     .insert_resource(RustialBevyConfig {
///         center: (51.1, 17.0),
///         zoom: 10,
///         ..default()
///     })
///     .add_plugins(RustialBevyPlugin)
///     .run();
/// ```
#[derive(Resource)]
pub struct RustialBevyConfig {
    /// Initial centre as `(latitude, longitude)` in WGS-84 degrees.
    pub center: (f64, f64),
    /// Initial slippy-map zoom level (0--22, clamped).
    ///
    /// **The default HTTP basemap is Natural Earth, capped at source zoom 6.**
    /// Camera zooms above 6 magnify existing imagery, not street-level detail.
    /// Configure a different tile provider and its actual source zoom range
    /// for detailed maps.
    pub zoom: u8,
    /// Initial viewport size `(width, height)` in **logical** pixels.
    ///
    /// `(0, 0)` (the default) means "read from the Bevy primary window
    /// at startup".  If no window is available either (e.g. headless
    /// tests), the plugin falls back to 1280 x 720.
    pub viewport: (u32, u32),
    /// Optional terrain configuration.
    ///
    /// When `Some`, terrain rendering is enabled at startup with the
    /// given configuration.  The pitch and max-pitch are automatically
    /// adjusted for 3D terrain viewing when not explicitly overridden.
    pub terrain: Option<rustial_engine::TerrainConfig>,
    /// Optional initial camera pitch in **degrees**.
    ///
    /// When `Some`, overrides the default zero-degree pitch. Useful for tilting
    /// the camera to see 3D terrain relief.
    pub pitch: Option<f64>,
    /// Optional maximum camera pitch in **degrees**.
    ///
    /// When `Some`, overrides the default max-pitch constraint. Values above
    /// 90° (up to 180°) enable subsurface orbit: the camera may rotate below
    /// the target horizon and look up at the underside of the ground. Pair
    /// with [`MapState::set_ground_translucency`](rustial_engine::MapState::set_ground_translucency)
    /// to see models below the terrain through the surface.
    pub max_pitch: Option<f64>,
    /// Optional debug overlay, console trace, and file export controls.
    pub debug: DebugConfig,
    /// Automatically resize the built-in tile fetch budget (`max_cached`,
    /// `max_visible_per_frame`) when the viewport changes.
    ///
    /// When `true`, the plugin watches the primary window's logical size
    /// and, on a >=10% change, re-applies a freshly recommended
    /// [`TileFetchConfig::for_horizon_viewport`](crate::TileFetchConfig::for_horizon_viewport) (or `for_overhead_viewport`
    /// at low pitch) to the engine-owned tile layer, since steep-pitch views
    /// need a larger budget to fill toward the horizon.
    pub auto_size_tile_budget: bool,
    /// Enable atmospheric fog (pitch-adaptive horizon fade).
    ///
    /// When `true` (default) the engine recomputes fog parameters each
    /// frame from camera pitch / distance and an optional style /
    /// [`FogConfig`](rustial_engine::FogConfig) override. When `false`,
    /// the renderer draws no fog at all (zero density, no horizon tint).
    pub fog: bool,
    /// Tone mapping applied by the map camera.
    /// Tone mapping applied by the map camera. Defaults to `None` to preserve
    /// authored map colours; set a Bevy tone mapper for high-dynamic-range scenes.
    pub tonemapping: Tonemapping,
    /// EV100 exposure applied by the map camera. Defaults to Bevy's calibrated
    /// default exposure.
    pub exposure: Exposure,
}

impl Default for RustialBevyConfig {
    fn default() -> Self {
        Self {
            center: (0.0, 0.0),
            zoom: 2,
            viewport: (0, 0),
            terrain: None,
            pitch: None,
            max_pitch: None,
            debug: DebugConfig::default(),
            auto_size_tile_budget: false,
            fog: true,
            tonemapping: Tonemapping::None,
            exposure: Exposure::default(),
        }
    }
}

impl std::fmt::Debug for RustialBevyConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RustialBevyConfig")
            .field("center", &self.center)
            .field("zoom", &self.zoom)
            .field("viewport", &self.viewport)
            .field("terrain", &self.terrain.is_some())
            .field("pitch", &self.pitch)
            .field("max_pitch", &self.max_pitch)
            .field("debug", &self.debug)
            .field("auto_size_tile_budget", &self.auto_size_tile_budget)
            .field("fog", &self.fog)
            .field("tonemapping", &self.tonemapping)
            .field("exposure", &self.exposure.ev100)
            .finish()
    }
}
