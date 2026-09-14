//! Drape compositing infrastructure: off-screen render-to-texture
//! pipeline that bakes drapeable vector layers (fill, line, generic)
//! into a per-frame "drape atlas" texture which the terrain mesh
//! shader then composites over raster imagery.
//!
//! This is the Bevy implementation of [`PainterPass::DrapeLayers`].
//! It mirrors the WGPU renderer's drape pipeline in *behaviour*
//! (vector layers drape onto displaced terrain rather than floating
//! beneath it on a flat Z plane) while using Bevy idioms: one camera,
//! one [`Image`] render target, one [`RenderLayers`] segregation.
//!
//! ## Architecture
//!
//! - [`DrapeAtlas`]: resource holding the [`Handle<Image>`] used as the
//!   drape render target plus the world-XY bounds the atlas covers.
//! - [`DrapeCamera`]: marker component for the single orthographic
//!   camera that renders drapeable geometry into the atlas.
//! - [`DRAPE_RENDER_LAYER`]: the [`RenderLayers`] index drapeable
//!   vector entities live on; the main map camera does not render this
//!   layer.
//!
//! ## Systems
//!
//! - [`init_drape_atlas`] (Startup): creates the empty drape atlas
//!   [`Image`] and spawns the drape camera (disabled by default).
//! - [`sync_drape_atlas`] (Update, in [`PainterSet::DrapeLayers`]):
//!   each frame, when [`FrameOutput::drape_enabled`] is true,
//!   recomputes the world-XY AABB of visible terrain meshes and
//!   updates the drape camera's orthographic projection + transform so
//!   that the AABB maps onto the full atlas. When drape is disabled
//!   the camera is deactivated.
//!
//! ## Status
//!
//! Drape atlas + camera run in scene-relative space. Vector sync routes
//! draped fill/line batches onto [`DRAPE_RENDER_LAYER`] with
//! [`DrapeMaterial`](crate::materials::DrapeMaterial). Terrain
//! [`TileFogMaterial`](crate::tile_fog_material::TileFogMaterial)
//! samples the atlas and composites it in `tile_fog.wgsl`.

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{ImageRenderTarget, RenderTarget, ScalingMode};
use bevy::image::{Image, ImageSampler};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use rustial_engine::WebMercator;

use crate::plugin::MapStateResource;

/// RenderLayers index used for drapeable geometry.
///
/// Geometry on this layer is rendered ONLY by the off-screen drape
/// camera and is invisible to the main map camera. The main map
/// camera implicitly renders [`RenderLayers::layer(0)`].
pub const DRAPE_RENDER_LAYER: usize = 5;

/// Drape atlas texture edge length in pixels.
///
/// Matches the WGPU renderer's `DRAPE_TEXTURE_SIZE` (per-tile); here
/// it is a single atlas covering the world-XY AABB of all visible
/// terrain meshes.
pub const DRAPE_ATLAS_SIZE: u32 = 2048;

/// Drape atlas pixel format.
pub const DRAPE_ATLAS_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

/// Resource describing the drape atlas: render-target handle and the
/// world-XY AABB it covers this frame.
#[derive(Resource, Debug, Clone)]
pub struct DrapeAtlas {
    /// Handle to the GPU image used as the drape render target.
    pub texture: Handle<Image>,
    /// World-XY axis-aligned bounding box `(min_x, min_y, max_x, max_y)`
    /// covered by the current drape atlas, in scene-relative meters.
    ///
    /// `(0,0,0,0)` when no drape pass is active.
    pub world_bounds: Vec4,
    /// Whether the drape pass is active this frame (mirrors
    /// `FrameOutput::drape_enabled`).
    pub active: bool,
}

impl Default for DrapeAtlas {
    fn default() -> Self {
        Self {
            texture: Handle::default(),
            world_bounds: Vec4::ZERO,
            active: false,
        }
    }
}

/// Marker component for the off-screen drape camera entity.
#[derive(Component, Debug, Default)]
pub struct DrapeCamera;

/// Create the drape atlas [`Image`] and spawn the drape camera entity.
///
/// Runs once at startup. The camera is created disabled; the per-frame
/// [`sync_drape_atlas`] system activates and re-projects it when the
/// engine reports `drape_enabled`.
pub fn init_drape_atlas(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut atlas: ResMut<DrapeAtlas>,
) {
    // Create the drape atlas image: RGBA8, RENDER_ATTACHMENT | TEXTURE_BINDING.
    let size = Extent3d {
        width: DRAPE_ATLAS_SIZE,
        height: DRAPE_ATLAS_SIZE,
        depth_or_array_layers: 1,
    };
    let mut image = Image::new_fill(
        size,
        TextureDimension::D2,
        &[0u8, 0, 0, 0],
        DRAPE_ATLAS_FORMAT,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.usage =
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC;
    image.sampler = ImageSampler::linear();

    let handle = images.add(image);
    atlas.texture = handle.clone();
    atlas.world_bounds = Vec4::ZERO;
    atlas.active = false;

    // Spawn the drape camera (disabled by default). Orthographic, looking
    // straight down along -Z. World-XY plane projects onto the atlas;
    // we update the orthographic extents and translation each frame.
    commands.spawn((
        Camera3d::default(),
        Camera {
            order: -10,
            clear_color: ClearColorConfig::Custom(Color::NONE),
            is_active: false,
            ..default()
        },
        RenderTarget::Image(ImageRenderTarget {
            handle,
            scale_factor: 1.0,
        }),
        Projection::Orthographic(OrthographicProjection {
            near: -1000.0,
            far: 1000.0,
            scaling_mode: ScalingMode::Fixed {
                width: 1.0,
                height: 1.0,
            },
            ..OrthographicProjection::default_3d()
        }),
        // Look straight down at the world XY plane from above.
        Transform::from_xyz(0.0, 0.0, 500.0).looking_at(Vec3::ZERO, Vec3::Y),
        RenderLayers::layer(DRAPE_RENDER_LAYER),
        DrapeCamera,
        Name::new("rustial_drape_camera"),
    ));
}

/// Per-frame drape atlas sync: enables / disables the drape camera
/// and updates its orthographic projection to cover the world-XY AABB
/// of visible terrain meshes.
///
/// Runs in [`PainterSet::DrapeLayers`].
/// Push the current drape atlas into every [`TileFogMaterial`].
///
/// Terrain / tile materials sample this atlas in `tile_fog.wgsl` and
/// alpha-composite draped vectors over raster imagery.
pub fn sync_drape_materials(
    atlas: Res<DrapeAtlas>,
    mut materials: ResMut<Assets<crate::tile_fog_material::TileFogMaterial>>,
) {
    if atlas.texture == Handle::default() {
        return;
    }
    let active = if atlas.active { 1.0 } else { 0.0 };
    for (_, material) in materials.iter_mut() {
        material.drape_texture = atlas.texture.clone();
        material.drape.world_bounds = atlas.world_bounds;
        material.drape.options = Vec4::new(active, 0.0, 0.0, 0.0);
    }
}

pub fn sync_drape_atlas(
    state: Res<MapStateResource>,
    mut atlas: ResMut<DrapeAtlas>,
    mut cameras: Query<(&mut Camera, &mut Transform, &mut Projection), With<DrapeCamera>>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_drape_atlas");
    let frame = state.0.frame_output();
    let drape_enabled = frame.drape_enabled;

    let Ok((mut camera, mut transform, mut projection)) = cameras.single_mut() else {
        // Camera not spawned yet (startup ordering); nothing to do.
        return;
    };

    if !drape_enabled {
        camera.is_active = false;
        atlas.active = false;
        atlas.world_bounds = Vec4::ZERO;
        return;
    }

    // Compute world-XY AABB from visible terrain mesh tile geo bounds,
    // projected to Web Mercator world meters.
    let meshes = state.0.terrain_meshes();
    if meshes.is_empty() {
        camera.is_active = false;
        atlas.active = false;
        atlas.world_bounds = Vec4::ZERO;
        return;
    }

    // Scene-relative AABB so the drape camera shares the same origin as
    // vector / terrain meshes (camera-relative f32 space).
    let origin = state.0.scene_world_origin();
    let mut min_x = f64::MAX;
    let mut min_y = f64::MAX;
    let mut max_x = f64::MIN;
    let mut max_y = f64::MIN;
    for mesh in meshes {
        let nw_geo = rustial_engine::tile_to_geo(&mesh.tile);
        let se_geo = rustial_engine::tile_xy_to_geo(
            mesh.tile.zoom,
            mesh.tile.x as f64 + 1.0,
            mesh.tile.y as f64 + 1.0,
        );
        let nw = WebMercator::project_clamped(&nw_geo);
        let se = WebMercator::project_clamped(&se_geo);
        min_x = min_x.min(nw.position.x).min(se.position.x);
        max_x = max_x.max(nw.position.x).max(se.position.x);
        // In Web Mercator NW.y > SE.y.
        min_y = min_y.min(se.position.y).min(nw.position.y);
        max_y = max_y.max(nw.position.y).max(se.position.y);
    }

    if !(max_x.is_finite() && max_y.is_finite() && min_x.is_finite() && min_y.is_finite())
        || max_x <= min_x
        || max_y <= min_y
    {
        camera.is_active = false;
        atlas.active = false;
        atlas.world_bounds = Vec4::ZERO;
        return;
    }

    let rel_min_x = (min_x - origin.x) as f32;
    let rel_min_y = (min_y - origin.y) as f32;
    let rel_max_x = (max_x - origin.x) as f32;
    let rel_max_y = (max_y - origin.y) as f32;
    let width = (rel_max_x - rel_min_x).max(1.0);
    let height = (rel_max_y - rel_min_y).max(1.0);
    let center_x = (rel_min_x + rel_max_x) * 0.5;
    let center_y = (rel_min_y + rel_max_y) * 0.5;

    // Position the orthographic camera above the AABB centre, looking down -Z.
    transform.translation = Vec3::new(center_x, center_y, 500.0);
    transform.look_at(Vec3::new(center_x, center_y, 0.0), Vec3::Y);

    // Set orthographic extents to exactly cover the AABB.
    if let Projection::Orthographic(ortho) = projection.as_mut() {
        ortho.scaling_mode = ScalingMode::Fixed { width, height };
        ortho.near = -1000.0;
        ortho.far = 1000.0;
    }

    camera.is_active = true;
    atlas.active = true;
    atlas.world_bounds = Vec4::new(rel_min_x, rel_min_y, rel_max_x, rel_max_y);
}
