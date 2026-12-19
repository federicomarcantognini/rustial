// ---------------------------------------------------------------------------
//! # Bevy ECS marker components for map entities
//!
//! Every visual entity managed by the rustial Bevy plugin carries one
//! of the marker components defined here.  The plugin's sync systems
//! use these components to query, reposition, and despawn entities as
//! the map state changes each frame.
//!
//! ## Component to system mapping
//!
//! ```text
//! Component        Spawned / consumed by            Schedule
//! ---------------------------------------------------------------
//! MapCamera        setup_from_config                Startup
//! TileEntity       sync_tiles                       Update
//! TerrainEntity    sync_terrain                     Update
//! VectorEntity     sync_vectors                     Update
//! SymbolTextEntity sync_symbol_text                 Update
//! SymbolIconEntity sync_symbol_icons                Update
//! ModelEntity      sync_models                      Update
//! MapEntity +      sync_geo_entities                Update
//!   GeoTransform     (user-spawned, system repositions)
//! ```
//!
//! ## Camera-relative positioning
//!
//! All map entities are rendered relative to the camera's world-space
//! origin ([`Camera::target_world`](rustial_engine::Camera::target_world))
//! so that large Web Mercator coordinates are reduced to small f32
//! values before reaching the GPU (avoids floating-point jitter).
//!
//! Two patterns are used depending on how the entity's mesh data is
//! produced:
//!
//! ### Pattern A -- `spawn_origin` offset (terrain, vectors)
//!
//! Vertex positions are baked into the mesh at spawn time as
//! `world_pos - camera_origin`.  The entity stores that camera
//! origin in a `spawn_origin` field.  Each frame the sync system
//! sets `Transform.translation = spawn_origin - current_camera_origin`,
//! so the net vertex position is always `world_pos - current_camera_origin`
//! without ever re-uploading mesh data.
//!
//! ### Pattern B -- per-frame world query (tiles, models)
//!
//! Tile quad meshes use small half-extent vertices centred on the
//! mesh origin; the tile's world centre is recomputed from
//! [`tile_bounds_world`](rustial_engine::tile_bounds_world) each frame.
//! Model entities reproject their `GeoCoord` each frame.  These
// entities do not need a `spawn_origin` because the world position is
// cheap to recompute and the mesh data is position-independent.
//
// ### Pattern C -- user entities (MapEntity + GeoTransform)
//
// User-spawned entities are repositioned each frame by
// `sync_geo_entities`, which projects the `GeoTransform` coordinate and
// writes `Transform.translation` directly.
// ---------------------------------------------------------------------------

use bevy::prelude::*;
use glam::DVec3;
use rustial_engine::{CameraProjection, GeoCoord, TileId, TileTextureRegion, VectorRenderMode};

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

/// Marker component for the Bevy camera controlled by the map plugin.
#[derive(Component)]
pub struct MapCamera;

// ---------------------------------------------------------------------------
// Deferred asset cleanup
// ---------------------------------------------------------------------------

/// Resource that holds mesh and material handles for one extra frame
/// after their entities are despawned.
///
/// When an entity is despawned, its `Handle<Mesh>` and
/// `Handle<TileFogMaterial>` may be the last strong references.  If
/// dropped immediately, Bevy frees the underlying GPU buffers -- but
/// the render world may have already extracted them for the current
/// frame's render pass.  Accessing a freed buffer triggers a wgpu
/// validation panic ("Buffer is invalid").
///
/// This resource acts as a one-frame keep-alive: handles are pushed
/// here on the frame of despawn and drained on the *next* frame,
/// giving the render pipeline time to finish using them.
#[derive(Resource, Default)]
pub struct DeferredAssetDrop {
    /// Mesh handles kept alive from the previous frame's despawns.
    prev_meshes: Vec<Handle<bevy::prelude::Mesh>>,
    /// Material handles kept alive from the previous frame's despawns.
    prev_materials: Vec<Handle<crate::tile_fog_material::TileFogMaterial>>,
    /// Hillshade material handles kept alive from the previous frame's despawns.
    prev_hillshade_materials: Vec<Handle<crate::hillshade_material::HillshadeMaterial>>,
    /// Grid scalar material handles kept alive from the previous frame's despawns.
    prev_grid_scalar_materials: Vec<Handle<crate::grid_scalar_material::GridScalarMaterial>>,
    /// Symbol icon material handles kept alive from the previous frame's despawns.
    prev_symbol_icon_materials: Vec<Handle<crate::materials::VectorSymbolIconMaterial>>,
    /// Symbol icon occlusion materials kept alive from the previous frame's despawns.
    prev_symbol_icon_occlusion_materials:
        Vec<Handle<crate::materials::VectorSymbolIconOcclusionMaterial>>,
    /// Mesh handles from this frame's despawns (promoted to `prev` next frame).
    curr_meshes: Vec<Handle<bevy::prelude::Mesh>>,
    /// Material handles from this frame's despawns (promoted to `prev` next frame).
    curr_materials: Vec<Handle<crate::tile_fog_material::TileFogMaterial>>,
    /// Hillshade material handles from this frame's despawns (promoted to `prev` next frame).
    curr_hillshade_materials: Vec<Handle<crate::hillshade_material::HillshadeMaterial>>,
    /// Grid scalar material handles from this frame's despawns (promoted to `prev` next frame).
    curr_grid_scalar_materials: Vec<Handle<crate::grid_scalar_material::GridScalarMaterial>>,
    /// Symbol icon material handles from this frame's despawns (promoted next frame).
    curr_symbol_icon_materials: Vec<Handle<crate::materials::VectorSymbolIconMaterial>>,
    /// Symbol icon occlusion materials from this frame's despawns.
    curr_symbol_icon_occlusion_materials:
        Vec<Handle<crate::materials::VectorSymbolIconOcclusionMaterial>>,
}

impl DeferredAssetDrop {
    /// Stash a mesh handle to keep it alive until the next frame.
    pub fn keep_mesh(&mut self, handle: Handle<bevy::prelude::Mesh>) {
        self.curr_meshes.push(handle);
    }

    /// Stash a material handle to keep it alive until the next frame.
    pub fn keep_material(&mut self, handle: Handle<crate::tile_fog_material::TileFogMaterial>) {
        self.curr_materials.push(handle);
    }

    /// Stash a hillshade material handle to keep it alive until the next frame.
    pub fn keep_hillshade_material(
        &mut self,
        handle: Handle<crate::hillshade_material::HillshadeMaterial>,
    ) {
        self.curr_hillshade_materials.push(handle);
    }

    /// Stash a grid scalar material handle to keep it alive until the next frame.
    pub fn keep_grid_scalar_material(
        &mut self,
        handle: Handle<crate::grid_scalar_material::GridScalarMaterial>,
    ) {
        self.curr_grid_scalar_materials.push(handle);
    }

    /// Stash a symbol icon material handle to keep it alive until the next frame.
    pub fn keep_symbol_icon_material(
        &mut self,
        handle: Handle<crate::materials::VectorSymbolIconMaterial>,
    ) {
        self.curr_symbol_icon_materials.push(handle);
    }

    /// Stash a symbol icon occlusion material handle until the next frame.
    pub fn keep_symbol_icon_occlusion_material(
        &mut self,
        handle: Handle<crate::materials::VectorSymbolIconOcclusionMaterial>,
    ) {
        self.curr_symbol_icon_occlusion_materials.push(handle);
    }

    /// Advance the deferred drop by one frame: drop `prev` handles
    /// (now two frames old) and promote `curr` to `prev`.
    pub fn advance_frame(&mut self) {
        self.prev_meshes.clear();
        self.prev_materials.clear();
        self.prev_hillshade_materials.clear();
        self.prev_grid_scalar_materials.clear();
        self.prev_symbol_icon_materials.clear();
        self.prev_symbol_icon_occlusion_materials.clear();
        std::mem::swap(&mut self.prev_meshes, &mut self.curr_meshes);
        std::mem::swap(&mut self.prev_materials, &mut self.curr_materials);
        std::mem::swap(
            &mut self.prev_hillshade_materials,
            &mut self.curr_hillshade_materials,
        );
        std::mem::swap(
            &mut self.prev_grid_scalar_materials,
            &mut self.curr_grid_scalar_materials,
        );
        std::mem::swap(
            &mut self.prev_symbol_icon_materials,
            &mut self.curr_symbol_icon_materials,
        );
        std::mem::swap(
            &mut self.prev_symbol_icon_occlusion_materials,
            &mut self.curr_symbol_icon_occlusion_materials,
        );
    }
}

// ---------------------------------------------------------------------------
// Tile entities
// ---------------------------------------------------------------------------

/// Marker component for tile quad entities.
///
/// Each tile stores the camera origin and map projection used when its
/// projection-specialized quad was baked, allowing the mesh to be
/// repositioned cheaply as the camera moves and rebuilt when the active
/// planar projection changes.
///
/// `upload_textures` binds imagery and updates the mesh's sampling region.
#[derive(Component)]
#[require(crate::tile_fog_material::GroundInstance)]
pub struct TileEntity {
    /// The slippy-map tile this entity represents (`zoom/x/y`).
    pub tile_id: TileId,
    /// The slippy-map tile whose raster imagery should be bound to this entity.
    pub texture_tile_id: TileId,
    /// Camera world-space origin at the time the tile mesh was built.
    pub spawn_origin: DVec3,
    /// Active camera projection at the time the tile mesh was built.
    pub projection: CameraProjection,
    /// Whether the entity currently has the exact tile texture (not a
    /// cropped parent fallback). When `false`, the texture upload system
    /// continues checking each frame so it can replace the fallback with
    /// exact imagery as soon as it becomes available.
    pub has_exact_texture: bool,
}

// ---------------------------------------------------------------------------
// Terrain entities
// ---------------------------------------------------------------------------

/// Marker component for terrain mesh entities.
///
/// Tracks both the tile identity and the camera origin at which the
/// mesh vertex positions were baked.  The
/// `sync_terrain`
/// system uses `spawn_origin` to compute a `Transform` offset each
/// frame so that vertices remain correctly camera-relative as the
/// user pans, without needing to rebuild the mesh.
///
/// ## Repositioning formula
///
/// ```text
/// Transform.translation = spawn_origin - current_camera_origin
///
/// vertex_world = vertex_mesh + translation
///              = (world_pos - spawn_origin) + (spawn_origin - camera_origin)
///              = world_pos - camera_origin
/// ```
#[derive(Component)]
#[require(crate::tile_fog_material::GroundInstance)]
pub struct TerrainEntity {
    /// The tile this terrain mesh represents.
    pub tile_id: TileId,
    /// Camera world-space origin at the time the mesh was built.
    ///
    /// Vertex positions in the mesh asset are stored as
    /// `world_pos - spawn_origin`.  Each frame the system sets
    /// `Transform.translation = spawn_origin - current_camera_origin`
    /// so that the net position equals `world_pos - current_camera_origin`.
    pub spawn_origin: DVec3,
    /// Active camera projection at the time the terrain mesh was built.
    pub projection: CameraProjection,
    /// Whether the entity uses the shared reusable grid plus GPU height
    /// sampling path instead of CPU-materialized displaced geometry.
    pub gpu_displaced: bool,
    /// Elevation source tile currently backing this terrain mesh.
    pub elevation_source_tile: TileId,
    /// Elevation texture sub-region sampled by this terrain mesh.
    pub elevation_region: TileTextureRegion,
    /// Reusable grid resolution or materialized mesh resolution used by this entity.
    pub grid_resolution: u16,
    /// Vertical exaggeration encoded in the terrain uniforms/geometry.
    pub vertical_exaggeration: f32,
    /// Elevation-cache generation at the time this entity was spawned.
    ///
    /// When the engine's `TerrainMeshData::generation` for this tile
    /// exceeds this value, the mesh must be rebuilt (e.g. a flat
    /// placeholder was replaced by real elevation data).
    pub mesh_generation: u64,
    /// Whether the entity currently has the exact tile texture (not a
    /// parent fallback).  When `false`, the texture upload system will
    /// try to replace the fallback with the exact texture each frame.
    pub has_exact_texture: bool,
}

/// Marker component for dedicated hillshade overlay entities.
#[derive(Component)]
#[require(crate::tile_fog_material::GroundInstance)]
pub struct HillshadeEntity {
    /// The tile this hillshade overlay represents.
    pub tile_id: TileId,
    /// Camera world-space origin at the time the mesh was built.
    pub spawn_origin: DVec3,
    /// Active camera projection at the time the terrain mesh was built.
    pub projection: CameraProjection,
    /// Whether the entity uses the shared reusable grid plus GPU height
    /// sampling path instead of CPU-materialized displaced geometry.
    pub gpu_displaced: bool,
    /// Elevation source tile currently backing this hillshade overlay.
    pub elevation_source_tile: TileId,
    /// Elevation texture sub-region sampled by this hillshade overlay.
    pub elevation_region: TileTextureRegion,
    /// Reusable grid resolution or materialized mesh resolution used by this entity.
    pub grid_resolution: u16,
    /// Vertical exaggeration encoded in the terrain uniforms/geometry.
    pub vertical_exaggeration: f32,
    /// Elevation-cache generation at the time this entity was spawned.
    pub mesh_generation: u64,
}

// ---------------------------------------------------------------------------
// Vector entities
// ---------------------------------------------------------------------------

/// Marker component for vector geometry entities.
///
/// Tracks the layer name and the camera origin at which the mesh
/// vertex positions were baked.  The
/// `sync_vectors`
/// system uses `spawn_origin` to compute a `Transform` offset each
/// frame -- the same repositioning formula as [`TerrainEntity`].
///
/// ## Rebuild strategy
///
/// Vector entities use a **rebuild-on-change** lifecycle: when the
/// engine's `vector_meshes` count changes all entities are despawned
/// and respawned.  When the count is stable, only the `Transform`
/// translation is updated (cheap reposition path).
#[derive(Component)]
pub struct VectorEntity {
    /// Name of the vector layer this entity belongs to.
    pub layer_name: String,
    /// Batch index within the layer (usually 0).
    pub batch_index: u32,
    /// Engine data generation stamped when this mesh was built.
    pub data_generation: u64,
    /// Camera world-space origin at the time the mesh was built.
    ///
    /// Vertex positions in the mesh asset are stored as
    /// `world_pos - spawn_origin`.  Each frame the system sets
    /// `Transform.translation = spawn_origin - current_camera_origin`
    /// so that the net position equals `world_pos - current_camera_origin`.
    pub spawn_origin: DVec3,
    /// Render mode of the vector layer this entity belongs to.
    pub render_mode: VectorRenderMode,
    /// Whether this entity lives on the drape render layer.
    pub draped: bool,
}

/// Marker component for the placed-symbol text label entity.
///
/// `sync_symbol_text`
/// draws every placed text label in one batched glyph mesh and uses
/// `spawn_origin` for camera-relative repositioning (same formula as
/// [`VectorEntity`]).
#[derive(Component)]
pub struct SymbolTextEntity {
    /// Camera world-space origin at the time the mesh was built.
    pub spawn_origin: DVec3,
}

/// Marks the dim, depth-independent copy of a text label used for occlusion fading.
#[derive(Component)]
pub struct SymbolTextOcclusionEntity;

/// Marker component for a symbol-icon mesh, rebuilt from placed symbols.
#[derive(Component)]
pub struct SymbolIconEntity {
    /// Camera world-space origin at the time the mesh was built.
    pub spawn_origin: DVec3,
    /// Image id used to resolve this icon's texture and sprite rectangle.
    pub image_id: String,
}

/// Marks the dim, depth-independent copy of a symbol icon used for occlusion fading.
#[derive(Component)]
pub struct SymbolIconOcclusionEntity;

/// Marker component for image overlay entities.
///
/// Each image overlay is a textured quad spanning four geographic
/// corners. The sync system spawns one entity per
/// [`ImageOverlayData`](rustial_engine::layers::ImageOverlayData)
/// and uses `spawn_origin` for camera-relative repositioning.
#[derive(Component)]
pub struct ImageOverlayEntity {
    /// Engine layer id that produced this overlay.
    pub layer_id: rustial_engine::LayerId,
    /// Camera world-space origin at the time the mesh was built.
    pub spawn_origin: DVec3,
}

/// Marker component for grid scalar overlay entities.
#[derive(Component)]
pub struct GridScalarEntity {
    /// Layer identity from the engine visualization overlay.
    pub layer_id: rustial_engine::LayerId,
    /// Structural generation of the scalar field.
    pub generation: u64,
    /// Value-only generation of the scalar field.
    pub value_generation: u64,
    /// Fingerprint of the color ramp used by this entity.
    pub ramp_fingerprint: u64,
}

/// Marker component for extruded grid overlay entities.
#[derive(Component)]
pub struct GridExtrusionEntity {
    /// Layer identity from the engine visualization overlay.
    pub layer_id: rustial_engine::LayerId,
    /// Camera-relative origin at the time the mesh was baked.
    pub spawn_origin: DVec3,
    /// Value-only generation of the scalar field at the time the mesh was last updated.
    pub value_generation: u64,
    /// Active projection at the time the mesh was baked.
    pub projection: CameraProjection,
}

/// Marker component for instanced column overlay entities.
#[derive(Component)]
pub struct ColumnEntity {
    /// Layer identity from the engine visualization overlay.
    pub layer_id: rustial_engine::LayerId,
    /// Stable per-layer column index.
    pub column_index: usize,
}

/// Marker component for point-cloud overlay entities.
#[derive(Component)]
pub struct PointCloudEntity {
    /// Layer identity from the engine visualization overlay.
    pub layer_id: rustial_engine::LayerId,
    /// Stable per-layer point index.
    pub point_index: usize,
}

/// Marker component for map marker overlay entities.
#[derive(Component)]
pub struct MapMarkerEntity {
    /// Layer identity from the engine visualization overlay.
    pub layer_id: rustial_engine::LayerId,
    /// Stable per-layer marker index.
    pub marker_index: usize,
    /// Depth behavior currently represented by this entity's material.
    pub depth_policy: rustial_engine::OverlayDepthPolicy,
    /// Glyph currently represented by this entity's mesh.
    pub glyph: rustial_engine::MarkerGlyph,
}

// ---------------------------------------------------------------------------
// Model entities
// ---------------------------------------------------------------------------

/// Marker component for 3D model entities.
///
/// Used by `sync_models`
/// to preserve the engine asset and primitive IDs for each
/// [`PreparedModelDraw`](rustial_engine::PreparedModelDraw).
#[derive(Component, Debug)]
pub struct ModelEntity {
    /// Index of this primitive in [`MapState::model_draws`](rustial_engine::MapState::model_draws).
    pub draw_index: usize,
    /// Exact immutable source-asset identity.
    pub asset_identity: rustial_engine::ModelAssetIdentity,
    /// Placement index within the submitted engine placement slice.
    pub placement: usize,
    /// Selected source scene.
    pub scene: rustial_engine::ModelSceneId,
    /// Geometry containing the rendered primitive.
    pub geometry: rustial_engine::ModelGeometryId,
    /// Primitive index within `geometry`.
    pub primitive: usize,
    /// Material referenced by the primitive.
    pub material: rustial_engine::ModelMaterialId,
    /// Exact camera-relative transform supplied by the engine.
    pub transform: glam::Mat4,
}

// ---------------------------------------------------------------------------
// User geographic entities
// ---------------------------------------------------------------------------

/// Tag component for user-placed entities that should be automatically
/// repositioned each frame relative to the map camera origin.
///
/// Attach this to any Bevy entity along with a [`GeoTransform`] to
/// have the plugin keep its `Transform.translation` in sync with the
/// map view.  User-supplied rotation and scale are preserved -- only
/// the translation is overwritten.
///
/// ## Required companion components
///
/// | Component | Purpose |
/// |-----------|---------|
/// | [`GeoTransform`] | Geographic position + altitude mode |
/// | [`Transform`] | Written by `sync_geo_entities` |
/// | [`Visibility`] | Standard Bevy visibility |
///
/// ## Example
///
/// ```rust,no_run
/// use bevy::prelude::*;
/// use rustial_renderer_bevy::components::{MapEntity, GeoTransform};
///
/// fn spawn_pin(mut commands: Commands) {
///     commands.spawn((
///         MapEntity,
///         GeoTransform::from_lat_lon(48.8566, 2.3522), // Paris
///         Transform::default(),
///         Visibility::default(),
///         // ... add your own mesh, sprite, etc.
///     ));
/// }
/// ```
#[derive(Component)]
pub struct MapEntity;

/// Geographic position and altitude mode for a user entity on the map.
///
/// Pair with [`MapEntity`] on a Bevy entity.  Each frame the
/// `sync_geo_entities`
/// system projects this coordinate to camera-relative Bevy
/// `Transform.translation`, keeping the entity aligned with the tile
/// layer regardless of panning, zooming, or rotation.
///
/// # Construction
///
/// | Method | Altitude | Mode |
/// |--------|----------|------|
/// | [`from_lat_lon`](Self::from_lat_lon) | 0 | `ClampToGround` |
/// | [`new`](Self::new) | from `GeoCoord.alt` | explicit |
///
/// # Example
///
/// ```rust,no_run
/// use bevy::prelude::*;
/// use rustial_renderer_bevy::components::{MapEntity, GeoTransform};
///
/// fn spawn_pin(mut commands: Commands) {
///     commands.spawn((
///         MapEntity,
///         GeoTransform::from_lat_lon(48.8566, 2.3522),
///         Transform::default(),
///         Visibility::default(),
///     ));
/// }
/// ```
#[derive(Component, Debug, Clone, Copy)]
pub struct GeoTransform {
    /// Geographic position (WGS-84, degrees + meters).
    pub coord: GeoCoord,
    /// How the entity's altitude is resolved relative to terrain.
    pub altitude_mode: GeoAltitudeMode,
}

/// Positions a Bevy UI node at a geographic coordinate in the map viewport.
///
/// Attach this to a root `Node` to keep that node and its arbitrary UI
/// descendants anchored to the map as it moves. The root's `left` and `top`
/// values are managed by Rustial; sizing, styling, and child layout remain
/// host-owned. The geographic point maps to the root node's top-left corner;
/// use [`Self::offset_px`] to shift the node around that point.
///
/// The plugin targets the root node to the Rustial map camera and hides it
/// when its coordinate is behind the camera. Use [`Self::with_occlusion`]
/// to hide the whole UI tree when its anchor is obstructed.
#[derive(Component, Debug, Clone)]
pub struct GeoUiMarker {
    /// Geographic position (WGS-84, degrees + meters).
    pub anchor: GeoCoord,
    /// Logical-pixel offset from the projected anchor to the node's top-left.
    pub offset_px: Vec2,
    /// Optional engine label whose collision placement controls visibility.
    ///
    /// Match the label layer name and feature id supplied to `MapLabel`.
    /// When set, this UI marker is hidden unless the corresponding engine
    /// label survives collision placement in the current frame.
    pub collision_label: Option<GeoUiLabelRef>,
    /// Hide when terrain, or a mesh tagged with [`GeoUiMarkerOccluder`],
    /// blocks the anchor from the camera.
    pub occlusion: bool,
    /// Host-controlled visibility gate.
    pub enabled: bool,
}

impl GeoUiMarker {
    /// Create an enabled UI marker at a WGS-84 coordinate.
    pub fn new(anchor: GeoCoord) -> Self {
        Self {
            anchor,
            offset_px: Vec2::ZERO,
            collision_label: None,
            occlusion: false,
            enabled: true,
        }
    }

    /// Shift the UI root by logical pixels relative to the geographic point.
    pub fn with_offset_px(mut self, offset_px: Vec2) -> Self {
        self.offset_px = offset_px;
        self
    }

    /// Test the anchor against map ground and tagged Bevy meshes.
    pub fn with_occlusion(mut self) -> Self {
        self.occlusion = true;
        self
    }

    /// Hide this marker whenever the matching engine label is collision-hidden.
    ///
    /// `layer_name` is the `MapLabelLayer` name, and `feature_id` is the
    /// `MapLabel.id`. The UI marker remains a separate screen-space overlay;
    /// this binding mirrors placement visibility, not label depth occlusion.
    pub fn with_collision_label(
        mut self,
        layer_name: impl Into<String>,
        feature_id: impl Into<String>,
    ) -> Self {
        self.collision_label = Some(GeoUiLabelRef {
            layer_name: layer_name.into(),
            feature_id: feature_id.into(),
        });
        self
    }
}

/// Marks an opaque scene mesh as an occluder for geographic UI markers.
///
/// Attach to the entity holding `Mesh3d`. The CPU ray cast uses the mesh
/// geometry (or Bevy's `SimplifiedMesh`), not shader displacement or alpha.
#[derive(Component, Debug, Default)]
pub struct GeoUiMarkerOccluder;

/// Stable identity of an engine label followed by a [`GeoUiMarker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeoUiLabelRef {
    /// Name of the engine `MapLabelLayer`.
    pub layer_name: String,
    /// The matching engine `MapLabel.id`.
    pub feature_id: String,
}

/// Axes authored by children of a [`GeoFrame`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GeoFrameAxes {
    /// X east, Y north, Z up before heading rotation.
    #[default]
    ZUp,
    /// X east, Y up, Z south before heading rotation (right-handed).
    YUp,
}

/// A root entity whose children are authored in physical metres.
///
/// Rustial owns the full `Transform`, updating translation, rotation and scale
/// every frame. Heading is right-handed about geographic up, in radians.
/// Mercator horizontal scale is latitude-dependent; vertical metres match
/// terrain. Do not parent this entity or also author its transform elsewhere.
///
/// Nonconformal projections can produce shear, which Bevy's `Transform` cannot
/// represent. Such frames are rejected with a warning; use the engine's
/// `MapState::local_frame` matrix for a custom matrix-based renderer instead.
#[derive(Component, Debug, Clone, Copy)]
#[require(Transform, Visibility)]
pub struct GeoFrame {
    /// Geographic origin, including altitude in metres.
    pub anchor: GeoCoord,
    /// Right-handed heading about local up.
    pub heading_rad: f64,
    /// Altitude interpretation shared with engine model placement.
    pub altitude_mode: rustial_engine::AltitudeMode,
    /// Coordinate axes of children authored in metres.
    pub axes: GeoFrameAxes,
}

impl GeoFrame {
    fn camera_relative_frame(&self, state: &crate::MapStateResource) -> Option<glam::DAffine3> {
        let mut frame = state
            .try_local_frame(self.anchor, self.heading_rad, self.altitude_mode)
            .ok()?;
        if self.axes == GeoFrameAxes::YUp {
            frame *= glam::DAffine3::from_quat(glam::DQuat::from_rotation_x(
                std::f64::consts::FRAC_PI_2,
            ));
        }
        Some(frame)
    }

    /// Transform a frame-local metre position to camera-relative scene space.
    ///
    /// Use in `RustialSet::PostEngine` or later so the map camera and frame are
    /// synchronized for the current frame.
    pub fn to_world(&self, local: Vec3, state: &crate::MapStateResource) -> Option<Vec3> {
        if !local.is_finite() {
            return None;
        }
        let world = self
            .camera_relative_frame(state)?
            .transform_point3(local.as_dvec3())
            .as_vec3();
        world.is_finite().then_some(world)
    }

    /// Transform a camera-relative scene position to frame-local metres.
    pub fn to_local(&self, world: Vec3, state: &crate::MapStateResource) -> Option<Vec3> {
        if !world.is_finite() {
            return None;
        }
        let local = self
            .camera_relative_frame(state)?
            .inverse()
            .transform_point3(world.as_dvec3())
            .as_vec3();
        local.is_finite().then_some(local)
    }

    /// Convert a local ENU metre position to a geographic coordinate.
    ///
    /// This uses the frame's projection-relative tangent transform and
    /// inverse-projects the resulting scene position. Use after the map state
    /// has synchronized for the current frame.
    pub fn local_to_geo(&self, local: Vec3, state: &crate::MapStateResource) -> Option<GeoCoord> {
        if !local.is_finite() {
            return None;
        }
        let scene = self
            .camera_relative_frame(state)?
            .transform_point3(local.as_dvec3())
            + state.0.scene_world_origin();
        if !scene.is_finite() {
            return None;
        }
        let geo = state
            .0
            .camera()
            .projection()
            .unproject(&rustial_engine::rustial_math::WorldCoord::from(scene));
        GeoCoord::try_new(geo.lat, geo.lon, geo.alt).ok()
    }

    /// Convert a geographic coordinate to this frame's local ENU metres.
    pub fn geo_to_local(&self, geo: GeoCoord, state: &crate::MapStateResource) -> Option<Vec3> {
        let projection = state.0.camera().projection();
        let scene = projection.project(&geo).position - state.0.scene_world_origin();
        let local = self
            .camera_relative_frame(state)?
            .inverse()
            .transform_point3(scene)
            .as_vec3();
        local.is_finite().then_some(local)
    }

    /// Transform a camera-relative ray to frame-local coordinates.
    ///
    /// Direction magnitude is preserved, so ray parameters remain unchanged.
    pub fn ray_to_local(
        &self,
        origin: glam::DVec3,
        direction: glam::DVec3,
        state: &crate::MapStateResource,
    ) -> Option<(glam::DVec3, glam::DVec3)> {
        if !origin.is_finite() || !direction.is_finite() || direction.length_squared() == 0.0 {
            return None;
        }
        let inverse = self.camera_relative_frame(state)?.inverse();
        let local_origin = inverse.transform_point3(origin);
        let local_direction = inverse.transform_vector3(direction);
        (local_origin.is_finite() && local_direction.is_finite())
            .then_some((local_origin, local_direction))
    }
}

#[cfg(test)]
mod geo_frame_conversion_tests {
    use super::*;

    #[test]
    fn geo_frame_world_local_and_ray_conversions_round_trip() {
        let mut map = crate::MapStateResource::new(rustial_engine::MapState::new());
        map.0.set_viewport(128, 128);
        map.0.set_camera_target(GeoCoord::from_lat_lon(51.5, -0.12));
        let frame = GeoFrame {
            anchor: GeoCoord::from_lat_lon(51.5, -0.12),
            heading_rad: 0.4,
            altitude_mode: rustial_engine::AltitudeMode::Absolute,
            axes: GeoFrameAxes::ZUp,
        };
        let local = Vec3::new(12.0, -8.0, 3.0);
        let world = frame.to_world(local, &map).expect("frame to world");
        let round_trip = frame.to_local(world, &map).expect("world to frame");
        assert!((round_trip - local).length() < 1e-4);

        let local_direction = glam::DVec3::new(1.0, 0.5, 0.25);
        let frame_affine = map
            .try_local_frame(frame.anchor, frame.heading_rad, frame.altitude_mode)
            .expect("local frame");
        let world_direction = frame_affine.transform_vector3(local_direction);
        let (origin, direction) = frame
            .ray_to_local(world.as_dvec3(), world_direction, &map)
            .expect("ray to frame");
        assert!((origin.as_vec3() - local).length() < 1e-4);
        assert!((direction - local_direction).length() < 1e-8);
    }

    #[test]
    fn geo_frame_local_geographic_conversions_round_trip() {
        let mut map = crate::MapStateResource::new(rustial_engine::MapState::new());
        map.0.set_viewport(128, 128);
        let anchor = GeoCoord::new(51.5, -0.12, 24.0);
        map.0.set_camera_target(anchor);
        let frame = GeoFrame {
            anchor,
            heading_rad: 0.4,
            altitude_mode: rustial_engine::AltitudeMode::Absolute,
            axes: GeoFrameAxes::ZUp,
        };
        let local = Vec3::new(12.0, -8.0, 3.0);
        let geo = frame.local_to_geo(local, &map).expect("local to geo");
        let round_trip = frame.geo_to_local(geo, &map).expect("geo to local");
        assert!(
            (round_trip - local).length() < 1e-3,
            "round-trip error: {}",
            (round_trip - local).length()
        );
    }
}

/// How a [`GeoTransform`] entity's altitude is resolved.
///
/// Used by `sync_geo_entities`
/// to compute the Z component of `Transform.translation`.
///
/// When terrain is disabled or the elevation tile for the entity's
/// coordinate has not loaded yet, ground elevation is treated as 0 m.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GeoAltitudeMode {
    /// Place the entity on the ground surface (Z = terrain elevation,
    /// or 0 when terrain data is unavailable).
    #[default]
    ClampToGround,
    /// Altitude is meters **above the ground surface**
    /// (Z = terrain elevation + `GeoCoord.alt`).
    RelativeToGround,
    /// Altitude is the absolute Z value in world space
    /// (Z = `GeoCoord.alt`, terrain ignored).
    Absolute,
}

impl GeoAltitudeMode {
    pub(crate) fn engine_mode(self) -> rustial_engine::AltitudeMode {
        match self {
            Self::ClampToGround => rustial_engine::AltitudeMode::ClampToGround,
            Self::RelativeToGround => rustial_engine::AltitudeMode::RelativeToGround,
            Self::Absolute => rustial_engine::AltitudeMode::Absolute,
        }
    }
}

impl GeoTransform {
    /// Create a ground-clamped position from latitude and longitude.
    ///
    /// Altitude defaults to 0, mode defaults to
    /// [`ClampToGround`](GeoAltitudeMode::ClampToGround).
    #[inline]
    pub fn from_lat_lon(lat: f64, lon: f64) -> Self {
        Self {
            coord: GeoCoord::from_lat_lon(lat, lon),
            altitude_mode: GeoAltitudeMode::ClampToGround,
        }
    }

    /// Create a position with an explicit coordinate and altitude mode.
    #[inline]
    pub fn new(coord: GeoCoord, altitude_mode: GeoAltitudeMode) -> Self {
        Self {
            coord,
            altitude_mode,
        }
    }
}

// ---------------------------------------------------------------------------
// Placeholder entities
// ---------------------------------------------------------------------------

/// Marker component for loading-placeholder entities.
///
/// Placeholder entities are flat coloured quads displayed at tile
/// world bounds while tile data is still loading.  They are managed
/// by `sync_placeholders`
/// which despawns and respawns them every frame based on the engine's
/// [`LoadingPlaceholder`](rustial_engine::LoadingPlaceholder) list.
#[derive(Component)]
pub struct PlaceholderEntity {
    /// The tile this placeholder stands in for.
    pub tile_id: TileId,
}
