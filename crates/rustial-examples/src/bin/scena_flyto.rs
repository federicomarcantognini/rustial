//! Native-window scena demo of `fly_to` camera animation.
//!
//! Opens a winit window, attaches it through scena's
//! [`ScenaPlatformSurface::native_window_handle`](rustial::ScenaPlatformSurface),
//! and cycles the shared world destinations with the van Wijk smooth zoom-pan
//! animation (same path as `bevy_flyto`).
//!
//! Tile HTTP runs on worker threads so the event loop can keep presenting.
//! Unloaded tiles draw as coloured placeholders so the map is never blank.
//!
//! Per scena platform guidance, the host owns the event loop / window; scena
//! owns the renderer and accepts surface events from the host.
//!
//! Run with:
//! `cargo run -p rustial-examples --no-default-features --features scena-examples --release --bin scena_flyto`
//!
//! Prefer `--release`: scena compiles GPU pipelines on first frames and also
//! performs a full-framebuffer readback every present. Debug builds often sit
//! near 1 FPS during that warmup; release recovers to interactive rates.
//!
//! Press **Space** to skip to the next destination.
//!
//! # Environment variables
//!
//! | Variable | Default | Description |
//! |----------|---------|-------------|
//! | `RUSTIAL_TILE_URL` | shared engine default | Tile URL template (`{z}/{x}/{y}`) |
//! | `RUSTIAL_TILE_USER_AGENT` | shared engine default | HTTP `User-Agent` header |
//! | `RUSTIAL_AUTOEXIT_SECONDS` | unset | Exit after this many wall-clock seconds |

#![deny(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rustial::{
    InputEvent, MapBuilder, MapState, ScenaMapRenderer, ScenaPlatformSurface, ScenaSurfaceEvent,
    TileData, TileId, TileResponse, TileSource, VisibleTile,
};
use rustial_engine as rustial_math;
use rustial_engine::{DecodedImage, TileError};
use rustial_examples::flyto_showcase::{start_fly_to_destination, WORLD_FLYTO_DESTINATIONS};
use rustial_examples::raster_tile_source_config_from_env;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const DWELL_SECONDS: f64 = 3.0;
/// Keep the demo interactive during fly_to apex zoom-outs.
const MAX_VISIBLE_TILES: usize = 24;
/// Do not start more than this many HTTP fetches from a single frame.
const MAX_NEW_REQUESTS_PER_FRAME: usize = 6;

type ReadyTiles = Arc<Mutex<Vec<(TileId, Result<TileData, TileError>)>>>;

struct AsyncTileSource {
    url_template: String,
    client: reqwest::blocking::Client,
    ready: ReadyTiles,
    in_flight: Arc<Mutex<HashSet<TileId>>>,
    max_concurrent: usize,
}

impl AsyncTileSource {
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
            ready: Arc::new(Mutex::new(Vec::new())),
            in_flight: Arc::new(Mutex::new(HashSet::new())),
            max_concurrent: config.max_concurrent.max(1),
        }
    }

    fn in_flight_count(&self) -> usize {
        self.in_flight.lock().map(|set| set.len()).unwrap_or(0)
    }
}

impl TileSource for AsyncTileSource {
    fn request(&self, id: TileId) {
        {
            let Ok(mut in_flight) = self.in_flight.lock() else {
                return;
            };
            if in_flight.contains(&id) || in_flight.len() >= self.max_concurrent {
                return;
            }
            in_flight.insert(id);
        }

        let url = self
            .url_template
            .replace("{z}", &id.zoom.to_string())
            .replace("{x}", &id.x.to_string())
            .replace("{y}", &id.y.to_string());
        let client = self.client.clone();
        let ready = Arc::clone(&self.ready);
        let in_flight = Arc::clone(&self.in_flight);

        std::thread::spawn(move || {
            let result = (|| -> Result<TileData, TileError> {
                let bytes = client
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

            if let Ok(mut ready) = ready.lock() {
                ready.push((id, result));
            }
            if let Ok(mut in_flight) = in_flight.lock() {
                in_flight.remove(&id);
            }
        });
    }

    fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
        match self.ready.lock() {
            Ok(mut r) => std::mem::take(&mut *r)
                .into_iter()
                .map(|(id, result)| (id, result.map(TileResponse::from_data)))
                .collect(),
            Err(_) => Vec::new(),
        }
    }
}

struct FlyToState {
    current: usize,
    cooldown: f64,
    /// False until the first destination flight has been started.
    started: bool,
}

impl Default for FlyToState {
    fn default() -> Self {
        Self {
            current: 0,
            cooldown: 2.0,
            started: false,
        }
    }
}

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<ScenaMapRenderer>,
    state: MapState,
    tile_source_config: rustial_engine::PooledRasterTileSourceConfig,
    tile_source: AsyncTileSource,
    requested: HashSet<TileId>,
    tile_cache: HashMap<TileId, TileData>,
    fly: FlyToState,
    last_frame: Instant,
    started: Instant,
    autoexit: Option<f64>,
    skip_next: bool,
    last_dest: usize,
    frame: u64,
    fps_window_start: Instant,
    fps_frames: u32,
}

impl App {
    fn new() -> Self {
        let mut tile_source_config = raster_tile_source_config_from_env();
        tile_source_config.max_cached = MAX_VISIBLE_TILES;
        tile_source_config.max_concurrent = tile_source_config.max_concurrent.min(12);
        let tile_source = AsyncTileSource::new(&tile_source_config);
        let autoexit = std::env::var("RUSTIAL_AUTOEXIT_SECONDS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|s| *s > 0.0);

        let mut state = MapBuilder::new()
            .center(51.5074, -0.1278)
            .zoom(12)
            .viewport(WIDTH, HEIGHT)
            .build();
        state.handle_input(InputEvent::Resize {
            width: WIDTH,
            height: HEIGHT,
        });
        state.set_selection_update_interval(0.05);

        // Short settle so the first tile sync lands before fly_to. Scena/wgpu
        // still spends a few seconds compiling pipelines (~1 FPS); after that
        // the demo should hold interactive rates.
        let fly = FlyToState {
            cooldown: 0.75,
            ..FlyToState::default()
        };
        log::info!(
            "Settling over London, then flying to {} ...",
            WORLD_FLYTO_DESTINATIONS[fly.current].name
        );

        Self {
            window: None,
            renderer: None,
            state,
            tile_source_config,
            tile_source,
            requested: HashSet::new(),
            tile_cache: HashMap::new(),
            fly,
            last_frame: Instant::now(),
            started: Instant::now(),
            autoexit,
            skip_next: false,
            last_dest: 0,
            frame: 0,
            fps_window_start: Instant::now(),
            fps_frames: 0,
        }
    }

    fn fetch_and_build_tiles(&mut self) {
        for (id, result) in self.tile_source.poll() {
            self.requested.remove(&id);
            match result {
                Ok(response) => {
                    self.tile_cache.insert(id, response.data);
                }
                Err(error) => {
                    log::debug!("tile {id:?} failed: {error}");
                }
            }
        }

        let zoom = self.state.zoom_level();
        let mut desired = if let Some(view) = self.state.camera().flat_tile_view() {
            rustial_math::visible_tiles_flat_view_refined_capped(
                self.state.viewport_bounds(),
                zoom,
                &view,
                self.tile_source_config.max_cached,
            )
        } else {
            rustial_math::visible_tiles(self.state.viewport_bounds(), zoom)
        };
        if desired.len() > MAX_VISIBLE_TILES {
            desired.truncate(MAX_VISIBLE_TILES);
        }

        let mut started = 0usize;
        for id in &desired {
            if self.tile_cache.contains_key(id) || self.requested.contains(id) {
                continue;
            }
            if started >= MAX_NEW_REQUESTS_PER_FRAME {
                break;
            }
            if self.tile_source.in_flight_count() >= self.tile_source.max_concurrent {
                break;
            }
            self.requested.insert(*id);
            self.tile_source.request(*id);
            started += 1;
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
                // Distinct placeholder colour per tile so unloaded cells are
                // still visible on screen while HTTP is in flight.
                VisibleTile {
                    target: id,
                    actual: id,
                    data: Some(placeholder_tile_data(id)),
                    fade_opacity: 1.0,
                }
            })
            .collect();

        self.state.set_visible_tiles(visible);
    }

    fn cycle_destinations(&mut self, dt: f64) {
        let skip = self.skip_next;
        self.skip_next = false;

        if self.state.is_animating() && !skip {
            return;
        }

        if self.fly.cooldown < 0.0 {
            self.fly.cooldown = DWELL_SECONDS;
        }

        self.fly.cooldown -= dt;
        if self.fly.cooldown > 0.0 && !skip {
            return;
        }

        if self.fly.started {
            self.fly.current = (self.fly.current + 1) % WORLD_FLYTO_DESTINATIONS.len();
        }
        self.fly.started = true;
        let dest = &WORLD_FLYTO_DESTINATIONS[self.fly.current];
        log::info!("Flying to {} ...", dest.name);
        start_fly_to_destination(&mut self.state, dest);
        self.fly.cooldown = -1.0;
    }

    fn tick(&mut self) {
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_frame)
            .as_secs_f64()
            .clamp(1.0 / 240.0, 0.1);
        self.last_frame = now;

        self.state.update_with_dt(dt);
        self.cycle_destinations(dt);
        // Poll/build first, then render so this frame always presents.
        self.fetch_and_build_tiles();

        let mut prepare_ms = 0.0;
        let mut present_ms = 0.0;
        if let Some(renderer) = self.renderer.as_mut() {
            if let Err(error) = renderer.render(&self.state) {
                log::error!("scena render failed: {error}");
            } else {
                prepare_ms = renderer.last_prepare_ms();
                present_ms = renderer.last_present_ms();
            }
        }

        self.frame += 1;
        self.fps_frames += 1;
        let fps_elapsed = self.fps_window_start.elapsed().as_secs_f64();
        if fps_elapsed >= 1.0 {
            let fps = f64::from(self.fps_frames) / fps_elapsed;
            log::info!(
                "fps={fps:.1} frame={} prepare_ms={prepare_ms:.1} present_ms={present_ms:.1} tiles={} cached={} in_flight={} animating={}",
                self.frame,
                self.state.visible_tiles().len(),
                self.tile_cache.len(),
                self.tile_source.in_flight_count(),
                self.state.is_animating()
            );
            self.fps_window_start = Instant::now();
            self.fps_frames = 0;
        }

        if self.fly.current != self.last_dest {
            self.last_dest = self.fly.current;
            let dest = &WORLD_FLYTO_DESTINATIONS[self.fly.current];
            let cam = self.state.camera();
            log::info!(
                "Now targeting {} (tiles={}, lat={:.4}, lon={:.4}, zoom={})",
                dest.name,
                self.state.visible_tiles().len(),
                cam.target().lat,
                cam.target().lon,
                self.state.zoom_level()
            );
        }
    }
}

fn placeholder_tile_data(id: TileId) -> TileData {
    // Coarse palette so placeholders share scena materials.
    let band = (id.x.wrapping_add(id.y).wrapping_add(u32::from(id.zoom))) % 4;
    let (r, g, b) = match band {
        0 => (70, 120, 180),
        1 => (90, 150, 110),
        2 => (160, 120, 80),
        _ => (120, 100, 150),
    };
    TileData::Raster(DecodedImage::new(
        2,
        2,
        Arc::new(vec![r, g, b, 255, r, g, b, 255, r, g, b, 255, r, g, b, 255]),
    ))
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("rustial - scena fly_to")
            .with_inner_size(winit::dpi::PhysicalSize::new(WIDTH, HEIGHT));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let surface = ScenaPlatformSurface::native_window_handle(window.clone(), width, height);
        let renderer = match ScenaMapRenderer::from_surface(surface) {
            Ok(renderer) => renderer,
            Err(error) => {
                log::error!("failed to create scena surface renderer: {error}");
                event_loop.exit();
                return;
            }
        };

        log::info!(
            "scena flyto window ready backend={:?} size={width}x{height}",
            renderer.scena_renderer().capabilities().backend
        );

        self.state
            .handle_input(InputEvent::Resize { width, height });
        // Prime placeholders before the first present.
        self.fetch_and_build_tiles();
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.last_frame = Instant::now();
        self.fps_window_start = Instant::now();

        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(limit) = self.autoexit {
            if self.started.elapsed().as_secs_f64() >= limit {
                log::info!("Auto-exit timer elapsed; shutting down.");
                event_loop.exit();
                return;
            }
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                let width = size.width.max(1);
                let height = size.height.max(1);
                self.state
                    .handle_input(InputEvent::Resize { width, height });
                if let Some(renderer) = self.renderer.as_mut() {
                    if let Err(error) =
                        renderer.handle_surface_event(ScenaSurfaceEvent::Resize { width, height })
                    {
                        log::error!("scena resize failed: {error}");
                    }
                }
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            WindowEvent::Occluded(occluded) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    let _ = renderer.handle_surface_event(ScenaSurfaceEvent::Occluded { occluded });
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        state: ElementState::Pressed,
                        physical_key: PhysicalKey::Code(KeyCode::Space),
                        repeat: false,
                        ..
                    },
                ..
            } => {
                self.skip_next = true;
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                self.tick();
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    // scena/wgpu debug builds enable Vulkan validation; the shared mesh vertex
    // layout triggers PERFORMANCE spam for attributes unused by unlit/depth
    // shaders. Keep example logs focused on the demo itself.
    env_logger::Builder::from_env(
        env_logger::Env::default()
            .default_filter_or("info,wgpu_hal=error,wgpu_core=error,naga=error"),
    )
    .init();
    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App::new();
    event_loop.run_app(&mut app).expect("run");
}
