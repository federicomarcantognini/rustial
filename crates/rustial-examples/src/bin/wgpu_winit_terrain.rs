//! Terrain rendering example that prefers MapTiler map tiles and Terrain-RGB v2.
//!
//! Run with: `cargo run -p rustial-examples --bin wgpu_winit_terrain`
//! Set `MAPTILER_API_KEY` to use MapTiler; otherwise the example falls
//! back to default map tiles and AWS Terrain Tiles.

use rustial::{
    DecodedImage, InputEvent, MapBuilder, MapState, TerrainConfig, TileData, TileError, TileSource,
    VisibleTile, WgpuMapRenderer,
};
use rustial_engine as rustial_math;
use rustial_engine::{TileId, TileResponse};
use rustial_examples::terrain_elevation_source_from_env;
use rustial_examples::wgpu_example::{
    acquire_surface_texture, primary_wgpu_instance, raster_tile_source_config_from_env,
    RustialWgpuExampleConfig, WgpuExampleTracer,
};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use winit::application::ApplicationHandler;
use winit::event::{MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

// ---------------------------------------------------------------------------
// Blocking tile source (same as wgpu_basic)
// ---------------------------------------------------------------------------

struct BlockingTileSource {
    url_template: String,
    client: reqwest::blocking::Client,
    ready: Mutex<Vec<(TileId, Result<TileData, TileError>)>>,
}

impl BlockingTileSource {
    fn new(config: &rustial_engine::PooledRasterTileSourceConfig) -> Self {
        let mut client = reqwest::blocking::Client::builder();
        if let Some((_, user_agent)) = config
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("User-Agent"))
        {
            client = client.user_agent(user_agent.clone());
        }

        Self {
            url_template: config.url_template.clone(),
            client: client.build().expect("HTTP client"),
            ready: Mutex::new(Vec::new()),
        }
    }
}

impl TileSource for BlockingTileSource {
    fn request(&self, id: TileId) {
        let url = self
            .url_template
            .replace("{z}", &id.zoom.to_string())
            .replace("{x}", &id.x.to_string())
            .replace("{y}", &id.y.to_string());

        let result = (|| -> Result<TileData, TileError> {
            let bytes = self
                .client
                .get(&url)
                .send()
                .map_err(|e| TileError::Network(e.to_string()))?
                .bytes()
                .map_err(|e| TileError::Network(e.to_string()))?;

            let img = image::load_from_memory(&bytes)
                .map_err(|e| TileError::Decode(e.to_string()))?
                .to_rgba8();

            Ok(TileData::Raster(DecodedImage::new(
                img.width(),
                img.height(),
                Arc::new(img.into_raw()),
            )))
        })();

        if let Ok(mut ready) = self.ready.lock() {
            ready.push((id, result));
        }
    }

    fn poll(&self) -> Vec<(TileId, Result<TileResponse, rustial_engine::TileError>)> {
        match self.ready.lock() {
            Ok(mut r) => std::mem::take(&mut *r)
                .into_iter()
                .map(|(id, result)| (id, result.map(TileResponse::from_data)))
                .collect(),
            Err(_) => Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

struct App {
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    config: Option<wgpu::SurfaceConfiguration>,
    renderer: Option<WgpuMapRenderer>,
    example_config: RustialWgpuExampleConfig,
    tracer: WgpuExampleTracer,
    state: MapState,
    tile_source_config: rustial_engine::PooledRasterTileSourceConfig,
    tile_source: Arc<BlockingTileSource>,
    requested: HashSet<TileId>,
    tile_cache: HashMap<TileId, TileData>,
}

impl App {
    fn new() -> Self {
        let example_config = RustialWgpuExampleConfig::from_env();
        example_config.log_startup("wgpu_winit_terrain");
        let tile_source_config = raster_tile_source_config_from_env();

        let tile_source = Arc::new(BlockingTileSource::new(&tile_source_config));

        let terrain_config = TerrainConfig {
            enabled: true,
            vertical_exaggeration: 1.8,
            mesh_resolution: 32,

            source: terrain_elevation_source_from_env(),
            ..TerrainConfig::default()
        };

        let state = MapBuilder::new()
            .center(46.5, 7.6) // Swiss Alps
            .zoom(11)
            .pitch(68_f64.to_radians())
            .viewport(1280, 720)
            .terrain(terrain_config)
            .build();

        Self {
            window: None,
            surface: None,
            device: None,
            queue: None,
            config: None,
            renderer: None,
            example_config,
            tracer: WgpuExampleTracer::default(),
            state,
            tile_source_config,
            tile_source,
            requested: HashSet::new(),
            tile_cache: HashMap::new(),
        }
    }

    fn fetch_and_build_tiles(&mut self) {
        for (id, result) in self.tile_source.poll() {
            self.requested.remove(&id);
            if let Ok(response) = result {
                self.tile_cache.insert(id, response.data);
            }
        }

        let zoom = self.state.zoom_level();
        let desired = if let Some(view) = self.state.camera().flat_tile_view() {
            rustial_math::visible_tiles_flat_view_refined_capped(
                self.state.viewport_bounds(),
                zoom,
                &view,
                self.tile_source_config.max_cached,
            )
        } else {
            rustial_math::visible_tiles(self.state.viewport_bounds(), zoom)
        };

        for id in &desired {
            if !self.tile_cache.contains_key(id) && !self.requested.contains(id) {
                self.requested.insert(*id);
                self.tile_source.request(*id);
            }
        }

        let visible: Vec<VisibleTile> = desired
            .into_iter()
            .map(|id| {
                if let Some(data) = self.tile_cache.get(&id) {
                    return VisibleTile {
                        target: id,
                        actual: id,
                        data: Some(data.clone()),
                        fade_opacity: 1.0,
                    };
                }
                let mut current = id;
                while let Some(parent) = current.parent() {
                    if let Some(data) = self.tile_cache.get(&parent) {
                        return VisibleTile {
                            target: id,
                            actual: parent,
                            data: Some(data.clone()),
                            fade_opacity: 1.0,
                        };
                    }
                    current = parent;
                }
                VisibleTile {
                    target: id,
                    actual: id,
                    data: None,
                    fade_opacity: 1.0,
                }
            })
            .collect();

        self.state.set_visible_tiles(visible);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("rustial - terrain")
            .with_inner_size(winit::dpi::PhysicalSize::new(1280u32, 720u32));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        let instance = primary_wgpu_instance(event_loop);

        let surface = instance
            .create_surface(window.clone())
            .expect("create surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("request adapter");

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rustial_device"),
            ..Default::default()
        }))
        .expect("request device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            color_space: wgpu::SurfaceColorSpace::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let renderer = WgpuMapRenderer::new(&device, &queue, format, config.width, config.height);

        self.state.handle_input(InputEvent::Resize {
            width: config.width,
            height: config.height,
        });

        self.window = Some(window);
        self.surface = Some(surface);
        self.device = Some(device);
        self.queue = Some(queue);
        self.config = Some(config);
        self.renderer = Some(renderer);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let (Some(surface), Some(device), Some(config), Some(renderer)) = (
                    self.surface.as_ref(),
                    self.device.as_ref(),
                    self.config.as_mut(),
                    self.renderer.as_mut(),
                ) {
                    config.width = size.width.max(1);
                    config.height = size.height.max(1);
                    surface.configure(device, config);
                    renderer.resize(device, config.width, config.height);
                    self.state.handle_input(InputEvent::Resize {
                        width: config.width,
                        height: config.height,
                    });
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 100.0,
                };
                let factor = if y > 0.0 { 1.1 } else { 1.0 / 1.1 };
                self.state.handle_input(InputEvent::Zoom {
                    factor,
                    x: None,
                    y: None,
                });
            }
            WindowEvent::RedrawRequested => {
                self.tracer.begin_frame();
                self.state.update();
                self.fetch_and_build_tiles();
                self.example_config.log_debug_state(&self.state);

                let visible: Vec<VisibleTile> = self.state.visible_tiles().to_vec();

                if let (Some(surface), Some(device), Some(queue), Some(config), Some(renderer)) = (
                    self.surface.as_ref(),
                    self.device.as_ref(),
                    self.queue.as_ref(),
                    self.config.as_ref(),
                    self.renderer.as_mut(),
                ) {
                    let Some((frame, reconfigure_after_present)) =
                        acquire_surface_texture(surface, device, config)
                    else {
                        return;
                    };

                    let view = frame
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());

                    renderer.render(&self.state, device, queue, &view, &visible);
                    drop(view);
                    queue.present(frame);
                    if reconfigure_after_present {
                        surface.configure(device, config);
                    }
                }

                self.tracer.end_frame(&self.example_config, &self.state);

                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App::new();
    event_loop.run_app(&mut app).expect("run");
}
