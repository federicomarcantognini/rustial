//! Offline tile source example using a local directory.
//!
//! Demonstrates how to implement a custom `TileSource` that reads
//! tile images from a local directory rather than fetching them
//! over HTTP.
//!
//! Run with: `cargo run -p rustial-examples --bin wgpu_offline_tiles -- <tile_dir>`
//!
//! The directory should be structured as `{base_path}/{z}/{x}/{y}.png`.
//! If no directory is provided, the example uses a dummy 2x2 magenta
//! tile for every request, demonstrating the API without real data.

use rustial::{InputEvent, MapBuilder, MapState, VisibleTile, WgpuMapRenderer};
use rustial_engine as rustial_math;
use rustial_engine::{DecodedImage, TileData, TileError, TileId, TileResponse, TileSource};
use rustial_examples::wgpu_example::{acquire_surface_texture, primary_wgpu_instance};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use winit::application::ApplicationHandler;
use winit::event::{MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

// ---------------------------------------------------------------------------
// Local directory tile source
// ---------------------------------------------------------------------------

struct LocalTileSource {
    base_path: Option<PathBuf>,
    ready: Mutex<Vec<(TileId, Result<TileResponse, TileError>)>>,
}

impl LocalTileSource {
    fn new(base_path: Option<PathBuf>) -> Self {
        Self {
            base_path,
            ready: Mutex::new(Vec::new()),
        }
    }

    /// Create a dummy 2x2 magenta tile (for demo without real data).
    fn dummy_tile() -> TileData {
        // 2x2 RGBA magenta
        let mut data = vec![0u8; 256 * 256 * 4];
        for pixel in data.chunks_exact_mut(4) {
            pixel[0] = 200; // R
            pixel[1] = 50; // G
            pixel[2] = 200; // B
            pixel[3] = 255; // A
        }
        TileData::Raster(DecodedImage::new(256, 256, Arc::new(data)))
    }
}

impl TileSource for LocalTileSource {
    fn request(&self, id: TileId) {
        let result = match &self.base_path {
            Some(base) => {
                let path = base
                    .join(id.zoom.to_string())
                    .join(id.x.to_string())
                    .join(format!("{}.png", id.y));

                (|| -> Result<TileData, TileError> {
                    let bytes = std::fs::read(&path)
                        .map_err(|e| TileError::Network(format!("{path:?}: {e}")))?;
                    let img = image::load_from_memory(&bytes)
                        .map_err(|e| TileError::Decode(e.to_string()))?
                        .to_rgba8();
                    Ok(TileData::Raster(DecodedImage::new(
                        img.width(),
                        img.height(),
                        Arc::new(img.into_raw()),
                    )))
                })()
                .map(TileResponse::from_data)
            }
            None => Ok(TileResponse::from_data(Self::dummy_tile())),
        };

        if let Ok(mut ready) = self.ready.lock() {
            ready.push((id, result));
        }
    }

    fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
        match self.ready.lock() {
            Ok(mut r) => std::mem::take(&mut *r),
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
    state: MapState,
    tile_source: Arc<LocalTileSource>,
    requested: HashSet<TileId>,
    tile_cache: HashMap<TileId, TileData>,
}

impl App {
    fn new(base_path: Option<PathBuf>) -> Self {
        let tile_source = Arc::new(LocalTileSource::new(base_path));

        let state = MapBuilder::new()
            .center(51.1, 17.0)
            .zoom(3)
            .viewport(1280, 720)
            .build();

        Self {
            window: None,
            surface: None,
            device: None,
            queue: None,
            config: None,
            renderer: None,
            state,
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
                512,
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
            .with_title("rustial - offline tiles")
            .with_inner_size(winit::dpi::PhysicalSize::new(1280u32, 720u32));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        let instance = primary_wgpu_instance(event_loop);
        let surface = instance.create_surface(window.clone()).expect("surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .expect("adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("rustial_device"),
            ..Default::default()
        }))
        .expect("device");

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
                self.state.update();
                self.fetch_and_build_tiles();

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

    let base_path = std::env::args().nth(1).map(PathBuf::from);
    if base_path.is_none() {
        eprintln!("No tile directory provided; using dummy magenta tiles.");
        eprintln!("Usage: wgpu_offline_tiles <path/to/tiles>");
    }

    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App::new(base_path);
    event_loop.run_app(&mut app).expect("run");
}
