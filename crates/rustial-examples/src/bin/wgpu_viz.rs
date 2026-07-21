//! WGPU visualization showcase for Rustial overlay primitives.
//!
//! Run with: `cargo run -p rustial-examples --bin wgpu_viz`
//!
//! This example demonstrates all four visualization layer types rendered
//! through the pure WGPU renderer with a winit window:
//!
//! - **NW quadrant**: flat 2D `GridScalarLayer` — a colour-mapped scalar grid
//! - **NE quadrant**: 3D `GridExtrusionLayer` — extruded prisms from a scalar grid
//! - **SW quadrant**: `InstancedColumnLayer` — 3D bars with per-instance colour
//! - **SE quadrant**: `PointCloudLayer` — scatter plot of coloured points
//!
//! Controls:
//! - Left-drag: pan
//! - Right-drag: rotate (yaw/pitch)
//! - Mouse wheel: zoom
//! - Space: toggle perspective / orthographic
#![deny(unsafe_code)]

use rustial::{CameraMode, InputEvent, MapState, WgpuMapRenderer};
use rustial_examples::visualization_showcase::build_wgpu_visualization_state;
use rustial_examples::wgpu_example::{acquire_surface_texture, primary_wgpu_instance};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App::new();
    let _ = event_loop.run_app(&mut app);
}

struct App {
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    config: Option<wgpu::SurfaceConfiguration>,
    renderer: Option<WgpuMapRenderer>,
    state: MapState,
    mouse_pos: (f64, f64),
    dragging: Option<(f64, f64)>,
    right_dragging: Option<(f64, f64)>,
}

impl App {
    fn new() -> Self {
        let state = build_wgpu_visualization_state();

        Self {
            window: None,
            surface: None,
            device: None,
            queue: None,
            config: None,
            renderer: None,
            state,
            mouse_pos: (0.0, 0.0),
            dragging: None,
            right_dragging: None,
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("rustial - WGPU Visualization")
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
            label: Some("wgpu_viz_device"),
            ..Default::default()
        }))
        .expect("request device");

        let size = window.inner_size();
        let format = surface.get_capabilities(&adapter).formats[0];
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        self.state.set_viewport(size.width, size.height);
        let renderer = WgpuMapRenderer::new(&device, &queue, format, size.width, size.height);

        self.window = Some(window);
        self.surface = Some(surface);
        self.device = Some(device);
        self.queue = Some(queue);
        self.config = Some(config);
        self.renderer = Some(renderer);

        log::info!("WGPU visualization example started — all 4 viz layer types loaded");
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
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
                    self.state.set_viewport(config.width, config.height);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let old = self.mouse_pos;
                self.mouse_pos = (position.x, position.y);

                if let Some(start) = self.dragging {
                    let dx = position.x - start.0;
                    let dy = position.y - start.1;
                    self.state.handle_input(InputEvent::Pan {
                        dx,
                        dy,
                        x: Some(position.x),
                        y: Some(position.y),
                    });
                    self.dragging = Some((position.x, position.y));
                }
                if let Some(start) = self.right_dragging {
                    let dx = position.x - start.0;
                    let dy = position.y - start.1;
                    self.state.handle_input(InputEvent::Rotate {
                        delta_yaw: dx * 0.005,
                        delta_pitch: dy * 0.005,
                    });
                    self.right_dragging = Some((position.x, position.y));
                }
                let _ = old;
            }
            WindowEvent::MouseInput {
                state: btn_state,
                button,
                ..
            } => {
                use winit::event::ElementState;
                use winit::event::MouseButton;
                match (button, btn_state) {
                    (MouseButton::Left, ElementState::Pressed) => {
                        self.dragging = Some(self.mouse_pos);
                    }
                    (MouseButton::Left, ElementState::Released) => {
                        self.dragging = None;
                    }
                    (MouseButton::Right, ElementState::Pressed) => {
                        self.right_dragging = Some(self.mouse_pos);
                    }
                    (MouseButton::Right, ElementState::Released) => {
                        self.right_dragging = None;
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64 * 80.0,
                    MouseScrollDelta::PixelDelta(p) => p.y,
                };
                self.state.handle_input(InputEvent::Zoom {
                    factor: (-dy * 0.005).exp(),
                    x: Some(self.mouse_pos.0),
                    y: Some(self.mouse_pos.1),
                });
            }
            WindowEvent::KeyboardInput { event, .. } => {
                use winit::keyboard::{Key, NamedKey};
                if event.state == winit::event::ElementState::Pressed {
                    if let Key::Named(NamedKey::Space) = event.logical_key {
                        let mode = if matches!(self.state.camera().mode(), CameraMode::Perspective)
                        {
                            CameraMode::Orthographic
                        } else {
                            CameraMode::Perspective
                        };
                        self.state.set_camera_mode(mode);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.state.update_camera(1.0 / 60.0);
                self.state.update();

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

                    renderer.render_full(&rustial::RenderParams {
                        state: &self.state,
                        device,
                        queue,
                        color_view: &view,
                        visible_tiles: self.state.visible_tiles(),
                        vector_meshes: self.state.vector_meshes(),
                        model_instances: self.state.model_instances(),
                        clear_color: self.state.computed_fog().clear_color,
                    });

                    drop(view);
                    frame.present();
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
