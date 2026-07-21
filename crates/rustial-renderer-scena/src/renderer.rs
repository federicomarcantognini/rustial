//! Top-level scena map renderer.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use rustial_engine::MapState;
use scena::{
    Assets, Background, BuildError, CameraKey, DepthRange, GeometryHandle, LookupError,
    PerspectiveCamera, PlatformSurface, PrepareError, Profile, RenderError, RenderOutcome,
    Renderer, RendererOptions, Scene, SurfaceEvent, Transform, Vec3,
};
use thiserror::Error;

use crate::painter::PainterPlan;
use crate::sync::{sync_camera, sync_tiles, unit_tile_quad, TileSyncState};

/// Errors produced by [`ScenaMapRenderer`].
#[derive(Debug, Error)]
pub enum ScenaRendererError {
    /// scena failed while constructing a renderer / surface.
    #[error(transparent)]
    Build(#[from] BuildError),
    /// scena failed while preparing GPU/CPU resources.
    #[error(transparent)]
    Prepare(#[from] PrepareError),
    /// scena failed while drawing a prepared frame.
    #[error(transparent)]
    Render(#[from] RenderError),
    /// scena scene-graph lookup failed during sync.
    #[error(transparent)]
    Lookup(#[from] LookupError),
}

/// Scena-backed renderer for the rustial map engine.
///
/// Owns a scena [`Scene`], [`Assets`], and [`Renderer`]. Each call to
/// [`render`](Self::render) synchronises the current [`MapState`] into the
/// scene graph, then runs scena's explicit `prepare` / `render` lifecycle.
pub struct ScenaMapRenderer {
    assets: Assets,
    scene: Scene,
    renderer: Renderer,
    camera: CameraKey,
    unit_quad: GeometryHandle,
    tiles: TileSyncState,
    last_plan: PainterPlan,
    /// Fingerprint of the last synced visible-tile geometry set.
    last_tile_set_fingerprint: u64,
    /// Previous frame's animation flag (detect fly_to completion).
    was_animating: bool,
    /// Last `prepare_with_assets` duration (milliseconds).
    last_prepare_ms: f64,
    /// Last `render_active` duration (milliseconds).
    last_render_ms: f64,
}

impl ScenaMapRenderer {
    /// Create a deterministic headless renderer at `(width, height)`.
    pub fn headless(width: u32, height: u32) -> Result<Self, ScenaRendererError> {
        let renderer = Renderer::headless(width, height)?;
        Self::from_renderer(renderer)
    }

    /// Create a renderer attached to a scena [`PlatformSurface`].
    pub fn from_surface(surface: PlatformSurface) -> Result<Self, ScenaRendererError> {
        // Compatibility = no MSAA/FXAA. scena still does a full-frame GPU
        // readback every present (needed for `frame_rgba8`); keeping quality
        // low avoids compounding that cost during pipeline warmup.
        let renderer = Renderer::from_surface_with_options(
            surface,
            RendererOptions::default().with_profile(Profile::Compatibility),
        )?;
        Self::from_renderer(renderer)
    }

    fn from_renderer(mut renderer: Renderer) -> Result<Self, ScenaRendererError> {
        // Flat backdrop: Studio looks blank; Sky is heavier during warmup.
        renderer.set_background(Background::NeutralGray);

        let assets = Assets::new();
        let unit_quad = assets.create_geometry(unit_tile_quad());

        let mut scene = Scene::new();
        let camera = scene.add_perspective_camera(
            scene.root(),
            PerspectiveCamera::default()
                .with_fov_degrees(45.0)
                .with_aspect(1.0)
                .with_depth_range(DepthRange::new(1.0, 50_000_000.0)),
            Transform::at(Vec3::new(0.0, 0.0, 1_000.0)),
        )?;
        scene.set_active_camera(camera)?;

        Ok(Self {
            assets,
            scene,
            renderer,
            camera,
            unit_quad,
            tiles: TileSyncState::new(),
            last_plan: PainterPlan::default(),
            last_tile_set_fingerprint: 0,
            was_animating: false,
            last_prepare_ms: 0.0,
            last_render_ms: 0.0,
        })
    }

    /// Synchronise `state` into the scena scene and draw one frame.
    pub fn render(&mut self, state: &MapState) -> Result<RenderOutcome, ScenaRendererError> {
        let (sticky, rebased) = self.tiles.sticky_origin_or(state.scene_world_origin());
        self.camera = sync_camera(&mut self.scene, self.camera, state, sticky)?;

        // Mesh add/remove forces a full scena GPU prepare. Bootstrap once,
        // freeze during fly_to, then refresh once when the camera settles so
        // the destination tiles appear without mid-flight thrash.
        let fingerprint = visible_tile_fingerprint(state);
        let became_idle = self.was_animating && !state.is_animating();
        self.was_animating = state.is_animating();
        let should_sync = self.tiles.is_empty()
            || rebased
            || (became_idle && fingerprint != self.last_tile_set_fingerprint);
        if should_sync {
            sync_tiles(
                &mut self.scene,
                &self.assets,
                state,
                self.unit_quad,
                &mut self.tiles,
                sticky,
            )?;
            self.last_tile_set_fingerprint = fingerprint;
        }

        let has_hillshade = !state.hillshade_rasters().is_empty();
        self.last_plan = PainterPlan::new(has_hillshade);

        let prepare_started = Instant::now();
        self.renderer
            .prepare_with_assets(&mut self.scene, &self.assets)?;
        self.last_prepare_ms = prepare_started.elapsed().as_secs_f64() * 1_000.0;

        let present_started = Instant::now();
        let outcome = self.renderer.render_active(&self.scene)?;
        self.last_render_ms = present_started.elapsed().as_secs_f64() * 1_000.0;
        Ok(outcome)
    }

    /// Milliseconds spent in the last `prepare_with_assets` call.
    pub fn last_prepare_ms(&self) -> f64 {
        self.last_prepare_ms
    }

    /// Milliseconds spent in the last `render_active` call.
    pub fn last_present_ms(&self) -> f64 {
        self.last_render_ms
    }

    /// Forward a scena surface event (resize, loss, restore, …).
    pub fn handle_surface_event(&mut self, event: SurfaceEvent) -> Result<(), ScenaRendererError> {
        self.renderer.handle_surface_event(event)?;
        Ok(())
    }

    /// Resize the headless / surface render target.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), ScenaRendererError> {
        self.renderer
            .handle_surface_event(SurfaceEvent::Resize { width, height })?;
        Ok(())
    }

    /// Read back the last rendered RGBA8 frame (headless / offscreen).
    pub fn frame_rgba8(&self) -> &[u8] {
        self.renderer.frame_rgba8()
    }

    /// Borrow the owned scena scene graph.
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Borrow the owned scena renderer.
    pub fn scena_renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// Borrow the owned scena asset store.
    pub fn assets(&self) -> &Assets {
        &self.assets
    }

    /// Last computed painter pass plan.
    pub fn painter_plan(&self) -> &PainterPlan {
        &self.last_plan
    }

    /// Active scena camera key.
    pub fn camera_key(&self) -> CameraKey {
        self.camera
    }
}

fn visible_tile_fingerprint(state: &MapState) -> u64 {
    let mut hasher = DefaultHasher::new();
    let mut ids: Vec<_> = state
        .visible_tiles()
        .iter()
        .map(|tile| {
            if tile.actual.zoom > tile.target.zoom {
                tile.actual
            } else {
                tile.target
            }
        })
        .collect();
    ids.sort_by_key(|id| (id.zoom, id.x, id.y));
    ids.len().hash(&mut hasher);
    for id in ids {
        id.zoom.hash(&mut hasher);
        id.x.hash(&mut hasher);
        id.y.hash(&mut hasher);
    }
    hasher.finish()
}
