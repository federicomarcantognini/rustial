use rustial::MapState;
use std::time::Instant;
use winit::event_loop::ActiveEventLoop;

pub use crate::raster_tile_source_config_from_env;

/// Create a primary-backend WGPU instance tied to the active winit display.
pub fn primary_wgpu_instance(event_loop: &ActiveEventLoop) -> wgpu::Instance {
    let mut descriptor = wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
        event_loop.owned_display_handle(),
    ));
    descriptor.backends = wgpu::Backends::PRIMARY;
    wgpu::Instance::new(descriptor)
}

/// Acquire a surface texture and report whether the surface should be reconfigured after present.
pub fn acquire_surface_texture(
    surface: &wgpu::Surface<'_>,
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
) -> Option<(wgpu::SurfaceTexture, bool)> {
    match surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(frame) => Some((frame, false)),
        wgpu::CurrentSurfaceTexture::Suboptimal(frame) => Some((frame, true)),
        wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
            surface.configure(device, config);
            None
        }
        wgpu::CurrentSurfaceTexture::Timeout
        | wgpu::CurrentSurfaceTexture::Occluded
        | wgpu::CurrentSurfaceTexture::Validation => None,
    }
}

/// Small reusable host-side configuration for WGPU examples.
#[derive(Debug, Clone)]
pub struct RustialWgpuExampleConfig {
    /// Emit debug-oriented state logs.
    pub debug: bool,
    /// Emit lightweight periodic frame/performance logs.
    pub performance_trace: bool,
    /// Number of frames between performance-trace log lines.
    pub performance_trace_interval_frames: u64,
}

impl Default for RustialWgpuExampleConfig {
    fn default() -> Self {
        Self {
            debug: false,
            performance_trace: false,
            performance_trace_interval_frames: 60,
        }
    }
}

impl RustialWgpuExampleConfig {
    /// Build the config from environment variables.
    ///
    /// Supported variables:
    /// - `RUSTIAL_DEBUG`
    /// - `RUSTIAL_PERFORMANCE_TRACE`
    /// - `RUSTIAL_PERFORMANCE_TRACE_INTERVAL_FRAMES`
    pub fn from_env() -> Self {
        Self {
            debug: parse_bool_env("RUSTIAL_DEBUG").unwrap_or(false),
            performance_trace: parse_bool_env("RUSTIAL_PERFORMANCE_TRACE").unwrap_or(false),
            performance_trace_interval_frames: std::env::var(
                "RUSTIAL_PERFORMANCE_TRACE_INTERVAL_FRAMES",
            )
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(60),
        }
    }

    /// Log one-time startup configuration for an example.
    pub fn log_startup(&self, example_name: &str) {
        if self.debug || self.performance_trace {
            log::info!(
                "{example_name}: debug={}, performance_trace={}, performance_trace_interval_frames={}",
                self.debug,
                self.performance_trace,
                self.performance_trace_interval_frames,
            );
        }
    }

    /// Emit debug-oriented per-frame state details.
    pub fn log_debug_state(&self, state: &MapState) {
        if !self.debug {
            return;
        }

        log::debug!(
            "map_state: zoom={}, visible_tiles={}, terrain_meshes={}, hillshade_rasters={}, vector_meshes={}, model_instances={}",
            state.zoom_level(),
            state.visible_tiles().len(),
            state.terrain_meshes().len(),
            state.hillshade_rasters().len(),
            state.vector_meshes().len(),
            state.model_instances().len(),
        );
    }
}

/// Lightweight frame tracer for WGPU examples.
#[derive(Debug)]
pub struct WgpuExampleTracer {
    frame_index: u64,
    frame_started_at: Instant,
}

impl Default for WgpuExampleTracer {
    fn default() -> Self {
        Self {
            frame_index: 0,
            frame_started_at: Instant::now(),
        }
    }
}

impl WgpuExampleTracer {
    /// Mark the beginning of a frame.
    pub fn begin_frame(&mut self) {
        self.frame_started_at = Instant::now();
    }

    /// Emit a lightweight periodic frame trace when enabled.
    pub fn end_frame(&mut self, config: &RustialWgpuExampleConfig, state: &MapState) {
        self.frame_index = self.frame_index.saturating_add(1);

        if !config.performance_trace {
            return;
        }

        if !self
            .frame_index
            .is_multiple_of(config.performance_trace_interval_frames)
        {
            return;
        }

        let frame_ms = self.frame_started_at.elapsed().as_secs_f64() * 1000.0;
        log::info!(
            "frame={} frame_ms={:.2} zoom={} visible_tiles={} terrain_meshes={} hillshade_rasters={} vector_meshes={} model_instances={}",
            self.frame_index,
            frame_ms,
            state.zoom_level(),
            state.visible_tiles().len(),
            state.terrain_meshes().len(),
            state.hillshade_rasters().len(),
            state.vector_meshes().len(),
            state.model_instances().len(),
        );
    }
}

fn parse_bool_env(key: &str) -> Option<bool> {
    let value = std::env::var(key).ok()?;
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}
