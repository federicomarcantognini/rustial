// ---------------------------------------------------------------------------
//! # Terrain mesh sync system
//!
//! Synchronises terrain meshes produced by the engine's
//! [`TerrainManager`](rustial_engine::TerrainManager) to Bevy mesh
//! entities each frame.
//!
//! ## Entity lifecycle
//!
//! Terrain entities are managed with a **diff-based** strategy keyed
//! on [`TileId`]:
//!
//! 1. **Despawn** -- entities whose `TileId` is no longer in the
//!    engine's desired set are scheduled for despawn.
//! 2. **Reposition** -- entities whose `TileId` *is* still desired
//!    have their [`Transform`] updated so that vertices stay
//!    camera-relative as the user pans (avoids f32 jitter).
//! 3. **Spawn** -- tiles present in the engine but not yet in the ECS
//!    get a fresh `Mesh`, `StandardMaterial`, and `TerrainEntity`
//!    marker component.
//!
//! ### Why not rebuild every frame?
//!
//! Terrain meshes can be large (thousands of vertices with skirts).
//! Uploading a new `Mesh` asset each frame would be wasteful.  Instead,
//! vertex positions are stored in **world space** (f64, from the
//! engine's `TerrainMeshData`) and the camera offset is applied via a
//! `Transform` translation.  This means mesh data is uploaded only
//! once per tile; subsequent frames just update a single `Vec3`
//! translation.
//!
//! ## Coordinate pipeline
//!
//! ```text
//! TerrainMeshData.positions (f64, Web Mercator metres)
//!     |
//!     |  subtract camera_origin  (at spawn time, baked into vertex data)
//!     v
//! mesh-local (f32)  -- small values at spawn, centred near camera
//!     |
//!     |  Transform.translation  (updated every frame)
//!     v
//! camera-relative (f32)  -- accounts for camera drift since spawn
//! ```
//!
//! At **spawn** the camera origin at that instant is subtracted from
//! every vertex and stored in the mesh.  The entity remembers this
//! origin in [`TerrainEntity::spawn_origin`].  Each subsequent frame,
//! the `Transform` translation is set to `spawn_origin - current_origin`
//! so that the net effect is always `vertex - current_origin`.
//!
//! ## Scheduling
//!
//! Registered in [`Update`](bevy::prelude::Update) -- after
//! `PreUpdate` has ticked the engine state and synced the camera.
// ---------------------------------------------------------------------------

use crate::components::DeferredAssetDrop;
use crate::components::TerrainEntity;
use crate::painter::{
    non_overlapping_terrain_tiles, terrain_has_renderable_meshes, terrain_mesh_is_renderable,
    tile_covers_tile, tiles_overlap,
};
use crate::plugin::MapStateResource;
use crate::systems::frame_change_detection::FrameChangeDetection;
use crate::tile_fog_material::{TerrainUniforms, TileFogMaterial};
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use rustial_engine::{materialize_terrain_mesh, CameraProjection, TerrainMeshData, TileId};
use std::collections::{HashMap, HashSet};

const PROJECTION_WEB_MERCATOR: f32 = 0.0;
const PROJECTION_EQUIRECTANGULAR: f32 = 1.0;

// ---------------------------------------------------------------------------
// Placeholder texture
// ---------------------------------------------------------------------------

/// Shared 1x1 placeholder image for terrain materials.
///
/// Terrain entities are spawned before their map-tile textures are
/// available.  Bevy's `AsBindGroup` pipeline may silently skip
/// rendering a material whose `Option<Handle<Image>>` is `None`
/// because it cannot create a valid bind group.  Providing a concrete
/// (tiny) texture as a placeholder guarantees that the material is
/// always renderable, with the shader's `has_texture = 0` flag
/// steering it to the neutral-tint code path.
#[derive(Resource)]
pub struct TerrainPlaceholderTexture(pub Handle<Image>);

/// Shared 1x1 placeholder image for terrain height textures.
#[derive(Resource)]
pub struct TerrainHeightPlaceholderTexture(pub Handle<Image>);

/// Shared 1x1 placeholder image for hillshade overlay materials.
#[derive(Resource)]
pub struct HillshadePlaceholderTexture(pub Handle<Image>);

/// Shared reusable terrain grid meshes keyed by grid resolution.
#[derive(Resource, Default)]
pub struct SharedTerrainGridMeshes {
    handles: HashMap<u16, Handle<Mesh>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TerrainHeightTextureKey {
    source_tile: TileId,
    generation: u64,
}

/// Uploaded terrain height textures keyed by tile and generation.
#[derive(Resource, Default)]
pub struct UploadedTerrainHeightTextures {
    handles: HashMap<TerrainHeightTextureKey, Handle<Image>>,
}

/// System to initialise the placeholder texture at startup.
pub fn init_placeholder_texture(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let image = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![13, 14, 17, 255],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    let handle = images.add(image);
    commands.insert_resource(TerrainPlaceholderTexture(handle));

    let height = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        0.0f32.to_le_bytes().to_vec(),
        TextureFormat::R32Float,
        RenderAssetUsages::default(),
    );
    let height_handle = images.add(height);
    commands.insert_resource(TerrainHeightPlaceholderTexture(height_handle));

    let hillshade = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![128, 128, 255, 255],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    let hillshade_handle = images.add(hillshade);
    commands.insert_resource(HillshadePlaceholderTexture(hillshade_handle));
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

pub(crate) fn supports_gpu_terrain_path(
    mesh: &TerrainMeshData,
    projection: CameraProjection,
) -> bool {
    mesh.elevation_texture.is_some()
        && matches!(
            projection,
            CameraProjection::WebMercator | CameraProjection::Equirectangular
        )
}

/// Compute the scene-relative planar bounds of `tile` as an `f32` `Vec4`
/// laid out as `(nw_x, nw_y, se_x, se_y)`.
///
/// The subtraction is performed in `f64` so that the `f32` downcast keeps
/// millimetre precision even at high mercator latitudes where absolute
/// world coordinates are millions of meters.  Passing the result directly
/// to the shader avoids the precision loss that the previous
/// "project on GPU, then subtract `scene_origin`" path suffered from,
/// which manifested as a visible vertical shake of terrain tiles during
/// camera animation.
pub(crate) fn local_bounds_for_tile(
    tile: TileId,
    camera_origin: glam::DVec3,
    projection: CameraProjection,
) -> Vec4 {
    let nw = projection.project_tile_corner(&tile, 0.0, 0.0);
    let se = projection.project_tile_corner(&tile, 1.0, 1.0);
    Vec4::new(
        (nw[0] - camera_origin.x) as f32,
        (nw[1] - camera_origin.y) as f32,
        (se[0] - camera_origin.x) as f32,
        (se[1] - camera_origin.y) as f32,
    )
}

pub(crate) fn terrain_uniforms_for_mesh(
    mesh: &TerrainMeshData,
    camera_origin: glam::DVec3,
    projection: CameraProjection,
    skirt_mask: u32,
) -> TerrainUniforms {
    let effective_skirt = rustial_engine::effective_skirt_height(mesh) as f32;
    let (skirt_depth, scene_floor, max_elev) = mesh
        .elevation_texture
        .as_ref()
        .map(|elevation| {
            // `elev_params.y` is the skirt depth in meters.  See the
            // tile_fog.wesl vertex shader for the precise skirt
            // semantics (hybrid relative-+-absolute floor).
            //
            // `elev_params.z` is the absolute scene floor in world Z
            // (meters above sea level, pre-camera-relative).  Set it
            // to 0 m (sea level) -- below any plausible coastal /
            // urban surface elevation -- so skirts of all
            // cross-zoom-level neighbour tiles drop to a shared
            // absolute floor that fully bridges LOD-mismatch seams.
            (effective_skirt, 0.0_f32, elevation.max_elev)
        })
        .unwrap_or((effective_skirt, 0.0, 0.0));

    let elev_region = mesh
        .elevation_texture
        .as_ref()
        .map(|elevation| {
            // Always run through the border-bias remap, even when the
            // tile matches its DEM source (`mesh.tile == elevation_source_tile`).
            // The DEM is stored as a (W+2)x(H+2) border-expanded texture,
            // so a "FULL" region (0..1) still has to be biased by half a
            // texel on each side -- otherwise the shader reads from the
            // border pixels at u=0/u=1 instead of the interior, and
            // bilinear sampling at the tile edges blends own-edge with
            // neighbour-edge consistently across cross-parent seams.
            rustial_engine::elevation_region_in_texture_space(
                mesh.elevation_region,
                elevation.width,
                elevation.height,
            )
        })
        .unwrap_or(mesh.elevation_region);

    TerrainUniforms {
        local_bounds: local_bounds_for_tile(mesh.tile, camera_origin, projection),
        scene_origin: scene_origin_uniform(camera_origin, projection),
        elev_params: Vec4::new(
            mesh.vertical_exaggeration,
            skirt_depth,
            scene_floor,
            max_elev,
        ),
        elev_region: Vec4::new(
            elev_region.u_min,
            elev_region.v_min,
            elev_region.u_max,
            elev_region.v_max,
        ),
        options: Vec4::new(1.0, (skirt_mask & 0xF) as f32, 0.0, 0.0),
    }
}

/// Bit definitions for the per-tile skirt mask:
///   bit 0 = north (smaller y / v=0)
///   bit 1 = south (larger y  / v=1)
///   bit 2 = west  (smaller x / u=0)
///   bit 3 = east  (larger x  / u=1)
pub(crate) const SKIRT_BIT_NORTH: u32 = 1;
pub(crate) const SKIRT_BIT_SOUTH: u32 = 1 << 1;
pub(crate) const SKIRT_BIT_WEST: u32 = 1 << 2;
pub(crate) const SKIRT_BIT_EAST: u32 = 1 << 3;

fn has_coarser_neighbor_across_edge(tile: TileId, desired: &HashSet<TileId>, edge: u32) -> bool {
    desired.iter().copied().any(|other| {
        if other.zoom >= tile.zoom {
            return false;
        }

        let shift = tile.zoom - other.zoom;
        match edge {
            SKIRT_BIT_NORTH => {
                tile.y > 0 && other.x == (tile.x >> shift) && other.y == ((tile.y - 1) >> shift)
            }
            SKIRT_BIT_SOUTH => {
                let axis = TileId::axis_tiles(tile.zoom);
                tile.y + 1 < axis
                    && other.x == (tile.x >> shift)
                    && other.y == ((tile.y + 1) >> shift)
            }
            SKIRT_BIT_WEST => {
                tile.x > 0 && other.x == ((tile.x - 1) >> shift) && other.y == (tile.y >> shift)
            }
            SKIRT_BIT_EAST => {
                let axis = TileId::axis_tiles(tile.zoom);
                tile.x + 1 < axis
                    && other.x == ((tile.x + 1) >> shift)
                    && other.y == (tile.y >> shift)
            }
            _ => false,
        }
    })
}

/// Compute the skirt mask for `tile` given the set of all desired terrain
/// tiles in the current frame.
///
/// Open perimeter edges and same-LOD internal edges remain skirtless. The only
/// enabled case is a finer tile bordering a coarser LOD neighbor; that narrow
/// stitch hides the near/far LOD gap without drawing full coarse-edge wall
/// panels across partially-covered spans.
pub(crate) fn skirt_mask_for_tile(tile: TileId, desired: &HashSet<TileId>) -> u32 {
    let mut mask = 0;
    for edge in [
        SKIRT_BIT_NORTH,
        SKIRT_BIT_SOUTH,
        SKIRT_BIT_WEST,
        SKIRT_BIT_EAST,
    ] {
        if has_coarser_neighbor_across_edge(tile, desired, edge) {
            mask |= edge;
        }
    }
    mask
}

pub(crate) fn scene_origin_uniform(
    camera_origin: glam::DVec3,
    projection: CameraProjection,
) -> Vec4 {
    let projection_kind = match projection {
        CameraProjection::WebMercator => PROJECTION_WEB_MERCATOR,
        CameraProjection::Equirectangular => PROJECTION_EQUIRECTANGULAR,
        _ => PROJECTION_WEB_MERCATOR,
    };
    Vec4::new(
        camera_origin.x as f32,
        camera_origin.y as f32,
        camera_origin.z as f32,
        projection_kind,
    )
}

pub(crate) fn get_or_create_shared_grid_mesh_handle(
    meshes: &mut Assets<Mesh>,
    shared_grids: &mut SharedTerrainGridMeshes,
    resolution: u16,
) -> Handle<Mesh> {
    if let Some(handle) = shared_grids.handles.get(&resolution) {
        return handle.clone();
    }

    let res = (resolution as usize).max(2);
    let (positions, uvs, indices) = build_shared_grid_mesh(res);
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; uvs.len()]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));

    let handle = meshes.add(mesh);
    shared_grids.handles.insert(resolution, handle.clone());
    handle
}

pub(crate) fn get_or_create_height_texture_handle(
    images: &mut Assets<Image>,
    height_cache: &mut UploadedTerrainHeightTextures,
    mesh: &TerrainMeshData,
    fallback: &Handle<Image>,
) -> Handle<Image> {
    let Some(elevation) = mesh.elevation_texture.as_ref() else {
        return fallback.clone();
    };
    let key = TerrainHeightTextureKey {
        source_tile: mesh.elevation_source_tile,
        generation: mesh.generation,
    };
    if let Some(handle) = height_cache.handles.get(&key) {
        return handle.clone();
    }

    let bytes = bytemuck::cast_slice::<f32, u8>(&elevation.data).to_vec();

    let image = Image::new(
        Extent3d {
            width: elevation.width.max(1),
            height: elevation.height.max(1),
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::R32Float,
        RenderAssetUsages::default(),
    );
    let handle = images.add(image);
    height_cache.handles.insert(key, handle.clone());
    handle
}

fn terrain_descriptor_changed(entity: &TerrainEntity, mesh: &TerrainMeshData) -> bool {
    entity.mesh_generation != mesh.generation
        || entity.elevation_source_tile != mesh.elevation_source_tile
        || entity.elevation_region != mesh.elevation_region
        || entity.grid_resolution != mesh.grid_resolution
        || entity.vertical_exaggeration.to_bits() != mesh.vertical_exaggeration.to_bits()
}

fn update_terrain_entity_descriptor(entity: &mut TerrainEntity, mesh: &TerrainMeshData) {
    entity.mesh_generation = mesh.generation;
    entity.elevation_source_tile = mesh.elevation_source_tile;
    entity.elevation_region = mesh.elevation_region;
    entity.grid_resolution = mesh.grid_resolution;
    entity.vertical_exaggeration = mesh.vertical_exaggeration;
}

fn build_shared_grid_mesh(resolution: usize) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
    let mut positions = Vec::with_capacity(resolution * resolution);
    let mut uvs = Vec::with_capacity(resolution * resolution);
    let mut indices = Vec::with_capacity((resolution - 1) * (resolution - 1) * 6);

    for row in 0..resolution {
        for col in 0..resolution {
            let u = col as f32 / (resolution - 1) as f32;
            let v = row as f32 / (resolution - 1) as f32;
            positions.push([u, v, 0.0]);
            uvs.push([u, v]);
        }
    }

    for row in 0..(resolution - 1) {
        for col in 0..(resolution - 1) {
            let tl = (row * resolution + col) as u32;
            let tr = tl + 1;
            let bl = ((row + 1) * resolution + col) as u32;
            let br = bl + 1;
            indices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
        }
    }

    let edges: [Vec<usize>; 4] = [
        (0..resolution).collect(),
        ((resolution - 1) * resolution..resolution * resolution).collect(),
        (0..resolution).map(|r| r * resolution).collect(),
        (0..resolution)
            .map(|r| r * resolution + resolution - 1)
            .collect(),
    ];

    // Encode the edge identity directly in the skirt vertex `position.z`:
    //
    //   0.0 = interior surface vertex
    //   1.0 = north skirt (top row,    v = 0)
    //   2.0 = south skirt (bottom row, v = 1)
    //   3.0 = west  skirt (left col,   u = 0)
    //   4.0 = east  skirt (right col,  u = 1)
    //
    // The fragment / vertex shader reads this to look up the matching bit
    // of `terrain.options.y` (the per-tile skirt mask).  Because this is
    // a whole-edge mask, terrain sync keeps the bits clear unless an edge
    // can be drawn without exposing an open-span wall panel.
    for (edge_index, edge) in edges.iter().enumerate() {
        let skirt_id = (edge_index + 1) as f32;
        for i in 0..edge.len() - 1 {
            let a = edge[i] as u32;
            let b = edge[i + 1] as u32;
            let uv_a = uvs[edge[i]];
            let uv_b = uvs[edge[i + 1]];
            let base_a = positions.len() as u32;
            let base_b = base_a + 1;
            positions.push([uv_a[0], uv_a[1], skirt_id]);
            positions.push([uv_b[0], uv_b[1], skirt_id]);
            uvs.push(uv_a);
            uvs.push(uv_b);
            indices.extend_from_slice(&[a, base_a, b, b, base_a, base_b]);
        }
    }

    (positions, uvs, indices)
}

// ---------------------------------------------------------------------------
// Resource: LastSceneOrigin
// ---------------------------------------------------------------------------

/// Tracks the previous scene origin to avoid unnecessary material updates
/// when the camera hasn't moved.
#[derive(Resource, Default)]
pub struct LastSceneOrigin {
    origin: Option<[i64; 3]>,
}

impl LastSceneOrigin {
    fn quantise(origin: glam::DVec3) -> [i64; 3] {
        [
            (origin.x * 100.0) as i64,
            (origin.y * 100.0) as i64,
            (origin.z * 100.0) as i64,
        ]
    }

    fn changed(&self, origin: glam::DVec3) -> bool {
        let q = Self::quantise(origin);
        self.origin.as_ref() != Some(&q)
    }

    fn update(&mut self, origin: glam::DVec3) {
        self.origin = Some(Self::quantise(origin));
    }
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

/// Synchronise engine terrain meshes to Bevy mesh entities.
///
/// See the [module-level documentation](self) for the full entity
/// lifecycle, coordinate pipeline, and repositioning strategy.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn sync_terrain(
    mut commands: Commands,
    state: Res<MapStateResource>,
    mut existing: Query<(
        Entity,
        &mut TerrainEntity,
        &mut Transform,
        &mut Visibility,
        &Mesh3d,
        &MeshMaterial3d<TileFogMaterial>,
    )>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<TileFogMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut deferred: ResMut<DeferredAssetDrop>,
    mut shared_grids: ResMut<SharedTerrainGridMeshes>,
    mut height_cache: ResMut<UploadedTerrainHeightTextures>,
    placeholder: Option<Res<TerrainPlaceholderTexture>>,
    height_placeholder: Option<Res<TerrainHeightPlaceholderTexture>>,
    mut last_origin: ResMut<LastSceneOrigin>,
    detection: Res<FrameChangeDetection>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_terrain");
    // Whole-frame skip: if nothing in the engine changed, terrain sync
    // has no work to do.
    let terrain_active = terrain_has_renderable_meshes(&state.0);
    if !(detection.changed() || materials.is_changed() || terrain_active && existing.is_empty()) {
        return;
    }

    let terrain_meshes = state.0.terrain_meshes();
    let camera_origin = state.0.scene_world_origin();
    let projection = state.0.camera().projection();

    let origin_changed = last_origin.changed(camera_origin);

    // -----------------------------------------------------------------
    // Fast path: terrain disabled -> despawn everything.
    // -----------------------------------------------------------------
    if !state.0.terrain().enabled() {
        for (entity, _, _, mut visibility, mesh_handle, mat_handle) in existing.iter_mut() {
            *visibility = Visibility::Hidden;
            deferred.keep_mesh(mesh_handle.0.clone());
            deferred.keep_material(mat_handle.0.clone());
            commands.entity(entity).despawn();
            log::trace!("terrain_sync: despawned (terrain disabled)");
        }
        last_origin.update(camera_origin);
        return;
    }

    if !terrain_active {
        for (_, terrain, mut transform, _, _, material_handle) in existing.iter_mut() {
            if terrain.projection != projection {
                continue;
            }
            if origin_changed {
                if terrain.gpu_displaced {
                    transform.translation = Vec3::ZERO;
                    if let Some(mut material) = materials.get_mut(&material_handle.0) {
                        material.terrain.scene_origin =
                            scene_origin_uniform(camera_origin, projection);
                        material.terrain.local_bounds =
                            local_bounds_for_tile(terrain.tile_id, camera_origin, projection);
                    }
                } else {
                    let offset = terrain.spawn_origin - camera_origin;
                    transform.translation =
                        Vec3::new(offset.x as f32, offset.y as f32, offset.z as f32);
                }
            }
        }
        last_origin.update(camera_origin);
        return;
    }

    // -----------------------------------------------------------------
    // Build the desired set of tile IDs from the engine.
    // -----------------------------------------------------------------
    let current_tiles: HashSet<TileId> = terrain_meshes.iter().map(|m| m.tile).collect();
    let all_renderable_meshes: Vec<&TerrainMeshData> = terrain_meshes
        .iter()
        .filter(|mesh| terrain_mesh_is_renderable(mesh))
        .collect();
    let all_renderable_tiles: HashSet<TileId> =
        all_renderable_meshes.iter().map(|mesh| mesh.tile).collect();
    let desired = non_overlapping_terrain_tiles(&all_renderable_tiles);
    let renderable_meshes: Vec<&TerrainMeshData> = all_renderable_meshes
        .into_iter()
        .filter(|mesh| desired.contains(&mesh.tile))
        .collect();
    let engine_generations: HashMap<TileId, u64> = renderable_meshes
        .iter()
        .map(|&m| (m.tile, m.generation))
        .collect();
    let engine_gpu_path: HashMap<TileId, bool> = renderable_meshes
        .iter()
        .map(|&m| (m.tile, supports_gpu_terrain_path(m, projection)))
        .collect();
    let engine_meshes: HashMap<TileId, &TerrainMeshData> =
        renderable_meshes.iter().map(|&m| (m.tile, m)).collect();
    let keep_pending_refresh = |tile_id: TileId| {
        current_tiles.contains(&tile_id)
            && !engine_generations.contains_key(&tile_id)
            && !desired
                .iter()
                .any(|&desired_tile| tiles_overlap(desired_tile, tile_id))
    };

    let Some(height_placeholder) = height_placeholder else {
        return;
    };

    // -----------------------------------------------------------------
    // Readiness gate: avoid white flashes during LOD transitions.
    //
    // The engine flips `desired` instantaneously when the camera
    // changes zoom level.  Newly-spawned tile entities are
    // `Visibility::Hidden` until `upload_textures` finds a raster
    // texture for them (one to several frames after spawn).  If we
    // despawn the previously-rendered tiles in the same frame the
    // new ones spawn, the user sees the background colour where the
    // tile used to be -- the "white flash".
    //
    // To prevent that, this gate keeps an entity alive across an LOD
    // transition until its successor tile(s) in `desired` are
    // *actually rendering* (texture uploaded + visible).
    //
    //  * Case A -- subdivision (zoom in):
    //      a coarse parent is replaced by finer descendants. Hold
    //      the coarse parent until all finer descendants in
    //      `desired` are ready.
    //  * Case B -- coalesce (zoom out):
    //      finer descendants are replaced by a coarser ancestor.
    //      Hold each finer descendant until its coarser ancestor in
    //      `desired` is ready.
    //
    // Holding an already-invisible entity cannot fill the gap, so
    // both cases require the entity itself to be currently rendering
    // (in `ready_tile_ids`).
    let ready_tile_ids: HashSet<TileId> = existing
        .iter()
        .filter_map(|(_, terrain, _, _, _, material)| {
            if materials
                .get(&material.0)
                .is_some_and(|material| material.flags.has_texture > 0.5)
            {
                Some(terrain.tile_id)
            } else {
                None
            }
        })
        .collect();

    let held_tiles: HashSet<TileId> = existing
        .iter()
        .filter_map(|(_, terrain, _, _, _, _)| {
            let id = terrain.tile_id;
            if desired.contains(&id) || keep_pending_refresh(id) {
                return None;
            }
            // Only entities currently rendering can fill a gap.
            if !ready_tile_ids.contains(&id) {
                return None;
            }

            // Case A: subdivision -- coarse parent waiting for finer descendants.
            let mut subdivide_any = false;
            let mut subdivide_all_ready = true;
            for &d in desired.iter() {
                if d.zoom > id.zoom && tile_covers_tile(id, d) {
                    subdivide_any = true;
                    if !ready_tile_ids.contains(&d) {
                        subdivide_all_ready = false;
                        break;
                    }
                }
            }
            if subdivide_any {
                return if subdivide_all_ready { None } else { Some(id) };
            }

            // Case B: coalesce -- fine descendant waiting for coarser ancestor.
            for &d in desired.iter() {
                if d.zoom < id.zoom && tile_covers_tile(d, id) {
                    return if ready_tile_ids.contains(&d) {
                        None
                    } else {
                        Some(id)
                    };
                }
            }

            None
        })
        .collect();

    // -----------------------------------------------------------------
    // Phase 1: Despawn entities whose tile is no longer desired OR
    //          whose mesh generation is stale (elevation data arrived
    //          after the entity was spawned with a placeholder mesh).
    // -----------------------------------------------------------------
    for (entity, mut terrain, _, mut visibility, mesh_handle, mat_handle) in existing.iter_mut() {
        let pending_refresh = keep_pending_refresh(terrain.tile_id);
        let held = held_tiles.contains(&terrain.tile_id);
        let dominated = !desired.contains(&terrain.tile_id) && !pending_refresh && !held;
        let descriptor_changed = engine_meshes
            .get(&terrain.tile_id)
            .is_some_and(|mesh| terrain_descriptor_changed(&terrain, mesh));
        let gpu_path_changed = engine_gpu_path
            .get(&terrain.tile_id)
            .is_some_and(|&gpu| gpu != terrain.gpu_displaced);
        let grid_resolution_changed = engine_meshes
            .get(&terrain.tile_id)
            .is_some_and(|mesh| mesh.grid_resolution != terrain.grid_resolution);

        if dominated
            || terrain.projection != projection
            || gpu_path_changed
            || grid_resolution_changed
        {
            *visibility = Visibility::Hidden;
            deferred.keep_mesh(mesh_handle.0.clone());
            deferred.keep_material(mat_handle.0.clone());
            commands.entity(entity).despawn();
            log::trace!(
                "terrain_sync: despawned tile {:?} (dominated={dominated}, descriptor_changed={descriptor_changed}, gpu_path_changed={gpu_path_changed}, grid_resolution_changed={grid_resolution_changed})",
                terrain.tile_id,
            );
            continue;
        }

        if descriptor_changed {
            let refreshed = if terrain.gpu_displaced {
                match (
                    engine_meshes.get(&terrain.tile_id),
                    materials.get_mut(&mat_handle.0),
                ) {
                    (Some(terrain_mesh), Some(mut material)) => {
                        material.height_texture = get_or_create_height_texture_handle(
                            &mut images,
                            &mut height_cache,
                            terrain_mesh,
                            &height_placeholder.0,
                        );
                        material.terrain = terrain_uniforms_for_mesh(
                            terrain_mesh,
                            camera_origin,
                            projection,
                            skirt_mask_for_tile(terrain_mesh.tile, &desired),
                        );
                        update_terrain_entity_descriptor(&mut terrain, terrain_mesh);
                        true
                    }
                    _ => false,
                }
            } else {
                false
            };

            if !refreshed {
                *visibility = Visibility::Hidden;
                deferred.keep_mesh(mesh_handle.0.clone());
                deferred.keep_material(mat_handle.0.clone());
                commands.entity(entity).despawn();
                log::trace!(
                    "terrain_sync: despawned tile {:?} (descriptor_changed={descriptor_changed}, gpu_path_changed={gpu_path_changed})",
                    terrain.tile_id,
                );
            }
        }
    }

    // -----------------------------------------------------------------
    // Phase 2: Reposition surviving entities.
    // -----------------------------------------------------------------
    let mut existing_ids: HashSet<TileId> = HashSet::with_capacity(desired.len());
    for (_, terrain, mut transform, _, _, material_handle) in existing.iter_mut() {
        let held = held_tiles.contains(&terrain.tile_id);
        if !desired.contains(&terrain.tile_id) && !keep_pending_refresh(terrain.tile_id) && !held {
            // Already scheduled for despawn above -- skip.
            continue;
        }
        // Also skip stale entities scheduled for despawn above.
        if engine_meshes
            .get(&terrain.tile_id)
            .is_some_and(|mesh| terrain_descriptor_changed(&terrain, mesh))
        {
            continue;
        }
        if terrain.projection != projection {
            continue;
        }
        if engine_gpu_path
            .get(&terrain.tile_id)
            .is_some_and(|&gpu| gpu != terrain.gpu_displaced)
        {
            continue;
        }
        existing_ids.insert(terrain.tile_id);

        // Refresh the skirt mask every frame: the desired tile set can
        // change as new tiles stream in or as the LOD cascade shifts.
        // This is a cheap uniform write and keeps whole-edge skirt
        // suppression in sync without a full respawn.
        if terrain.gpu_displaced {
            let mask = skirt_mask_for_tile(terrain.tile_id, &desired);
            if let Some(mut material) = materials.get_mut(&material_handle.0) {
                material.terrain.options.y = (mask & 0xF) as f32;
            }
        }

        if origin_changed {
            if terrain.gpu_displaced {
                transform.translation = Vec3::ZERO;
                if let Some(mut material) = materials.get_mut(&material_handle.0) {
                    material.terrain.scene_origin = scene_origin_uniform(camera_origin, projection);
                    material.terrain.local_bounds =
                        local_bounds_for_tile(terrain.tile_id, camera_origin, projection);
                }
            } else {
                let offset = terrain.spawn_origin - camera_origin;
                transform.translation =
                    Vec3::new(offset.x as f32, offset.y as f32, offset.z as f32);
            }
        }
    }

    // -----------------------------------------------------------------
    // Phase 3: Spawn new terrain mesh entities.
    // -----------------------------------------------------------------
    let Some(placeholder) = placeholder else {
        return;
    };

    let needed_height_keys: HashSet<TerrainHeightTextureKey> = renderable_meshes
        .iter()
        .copied()
        .filter(|mesh| supports_gpu_terrain_path(mesh, projection))
        .map(|mesh| TerrainHeightTextureKey {
            source_tile: mesh.elevation_source_tile,
            generation: mesh.generation,
        })
        .collect();

    for terrain_mesh in renderable_meshes {
        if !existing_ids.insert(terrain_mesh.tile) {
            continue;
        }

        let gpu_displaced = supports_gpu_terrain_path(terrain_mesh, projection);
        let (mesh_handle, material, transform) = if gpu_displaced {
            let mesh_handle = get_or_create_shared_grid_mesh_handle(
                &mut meshes,
                &mut shared_grids,
                terrain_mesh.grid_resolution,
            );
            let height_handle = get_or_create_height_texture_handle(
                &mut images,
                &mut height_cache,
                terrain_mesh,
                &height_placeholder.0,
            );
            let material = TileFogMaterial {
                tile_texture: Some(placeholder.0.clone()),
                flags: Default::default(),
                terrain: terrain_uniforms_for_mesh(
                    terrain_mesh,
                    camera_origin,
                    projection,
                    skirt_mask_for_tile(terrain_mesh.tile, &desired),
                ),
                height_texture: height_handle,
                ..TileFogMaterial::default()
            };
            (mesh_handle, material, Transform::IDENTITY)
        } else {
            let materialized = materialize_terrain_mesh(
                terrain_mesh,
                projection,
                rustial_engine::effective_skirt_height(terrain_mesh),
            );
            if materialized.positions.is_empty() || materialized.indices.is_empty() {
                log::trace!(
                    "terrain_sync: skipping degenerate mesh for tile {:?}",
                    terrain_mesh.tile,
                );
                continue;
            }

            let positions: Vec<[f32; 3]> = materialized
                .positions
                .iter()
                .map(|p| {
                    [
                        (p[0] - camera_origin.x) as f32,
                        (p[1] - camera_origin.y) as f32,
                        (p[2] - camera_origin.z) as f32,
                    ]
                })
                .collect();

            let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, materialized.normals);
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, materialized.uvs);
            mesh.insert_indices(Indices::U32(materialized.indices));

            let mesh_handle = meshes.add(mesh);
            let material = TileFogMaterial {
                tile_texture: Some(placeholder.0.clone()),
                height_texture: height_placeholder.0.clone(),
                ..TileFogMaterial::default()
            };
            (mesh_handle, material, Transform::IDENTITY)
        };

        let material_handle = materials.add(material);

        commands.spawn((
            Mesh3d(mesh_handle),
            MeshMaterial3d(material_handle),
            transform,
            Visibility::Hidden,
            NoFrustumCulling,
            TerrainEntity {
                tile_id: terrain_mesh.tile,
                spawn_origin: camera_origin,
                projection,
                gpu_displaced,
                elevation_source_tile: terrain_mesh.elevation_source_tile,
                elevation_region: terrain_mesh.elevation_region,
                grid_resolution: terrain_mesh.grid_resolution,
                vertical_exaggeration: terrain_mesh.vertical_exaggeration,
                mesh_generation: terrain_mesh.generation,
                has_exact_texture: false,
            },
        ));

        log::trace!("terrain_sync: spawned tile {:?}", terrain_mesh.tile);
    }

    // Only clean up the height texture cache when it has grown beyond
    // the working set.  During fly-to animations the needed set changes
    // every frame, so pruning every frame is wasteful.  A 2× headroom
    // lets recently-expired entries linger a few frames (cheap in GPU
    // memory: each entry is a single R32Float tile) while avoiding
    // O(cache_size) retain() on every frame.
    let cache_headroom = needed_height_keys.len().max(16) * 2;
    if height_cache.handles.len() > cache_headroom {
        height_cache
            .handles
            .retain(|key, _| needed_height_keys.contains(key));
    }

    last_origin.update(camera_origin);
}

pub(crate) fn sync_terrain_visibility(
    materials: Res<Assets<TileFogMaterial>>,
    mut terrain: Query<(
        &TerrainEntity,
        &MeshMaterial3d<TileFogMaterial>,
        &mut Visibility,
    )>,
) {
    let ready: HashSet<_> = terrain
        .iter()
        .filter(|(_, handle, _)| {
            materials
                .get(&handle.0)
                .is_some_and(|material| material.flags.has_texture > 0.5)
        })
        .map(|(entity, _, _)| entity.tile_id)
        .collect();
    for (entity, _, mut visibility) in &mut terrain {
        let covered_by_parent = ready
            .iter()
            .any(|&tile| tile.zoom < entity.tile_id.zoom && tile_covers_tile(tile, entity.tile_id));
        let next = if ready.contains(&entity.tile_id) && !covered_by_parent {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *visibility != next {
            *visibility = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::DeferredAssetDrop;
    use crate::plugin::MapStateResource;
    use rustial_engine::{ElevationGrid, MapState, TerrainConfig, TileId, TileTextureRegion};

    fn test_app() -> App {
        let mut app = App::new();
        app.init_resource::<Assets<Image>>();
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<TileFogMaterial>>();
        app.init_resource::<DeferredAssetDrop>();
        app.init_resource::<SharedTerrainGridMeshes>();
        app.init_resource::<UploadedTerrainHeightTextures>();
        app.init_resource::<LastSceneOrigin>();
        app.init_resource::<FrameChangeDetection>();
        app.add_systems(Startup, init_placeholder_texture);
        app.add_systems(Update, (sync_terrain, sync_terrain_visibility).chain());
        app.insert_resource(MapStateResource::new(MapState::with_terrain(
            TerrainConfig {
                enabled: true,
                mesh_resolution: 4,
                ..TerrainConfig::default()
            },
            16,
        )));
        app
    }

    #[test]
    fn terrain_lod_handoff_never_overlaps_parent_and_children() {
        let mut app = test_app();
        let parent = TileId::new(3, 4, 2);
        let descriptor = |tile| {
            rustial_engine::build_terrain_descriptor(
                &tile,
                &ElevationGrid::flat(tile, 4, 4),
                4,
                1.0,
                1,
            )
        };
        app.world_mut()
            .resource_mut::<MapStateResource>()
            .set_terrain_meshes(vec![descriptor(parent)]);
        app.update();
        let mark_uploaded = |app: &mut App, tile: TileId| {
            let world = app.world_mut();
            let mut query = world.query::<(&TerrainEntity, &MeshMaterial3d<TileFogMaterial>)>();
            let handle = query
                .iter(world)
                .find(|(entity, _)| entity.tile_id == tile)
                .expect("terrain entity")
                .1
                 .0
                .clone();
            world
                .resource_mut::<Assets<TileFogMaterial>>()
                .get_mut(&handle)
                .expect("terrain material")
                .flags
                .has_texture = 1.0;
        };
        mark_uploaded(&mut app, parent);
        let children = parent.children();
        app.world_mut()
            .resource_mut::<MapStateResource>()
            .set_terrain_meshes(children.iter().copied().map(descriptor).collect());
        app.update();

        for (index, child) in children.iter().enumerate() {
            mark_uploaded(&mut app, *child);
            app.update();
            let world = app.world_mut();
            let mut query = world.query::<(&TerrainEntity, &Visibility)>();
            let shown: HashSet<_> = query
                .iter(world)
                .filter(|(_, visibility)| **visibility != Visibility::Hidden)
                .map(|(terrain, _)| terrain.tile_id)
                .collect();
            let expected = if index + 1 < children.len() {
                HashSet::from([parent])
            } else {
                children.iter().copied().collect()
            };
            assert_eq!(shown, expected, "partial child upload {index}");
        }

        app.world_mut()
            .resource_mut::<MapStateResource>()
            .set_terrain_meshes(vec![descriptor(parent)]);
        app.update();
        {
            let world = app.world_mut();
            let mut query = world.query::<(&TerrainEntity, &Visibility)>();
            let shown: HashSet<_> = query
                .iter(world)
                .filter(|(_, visibility)| **visibility != Visibility::Hidden)
                .map(|(terrain, _)| terrain.tile_id)
                .collect();
            assert_eq!(shown, children.iter().copied().collect());
        }
        mark_uploaded(&mut app, parent);
        app.update();
        let world = app.world_mut();
        let mut query = world.query::<(&TerrainEntity, &Visibility)>();
        let shown: HashSet<_> = query
            .iter(world)
            .filter(|(_, visibility)| **visibility != Visibility::Hidden)
            .map(|(terrain, _)| terrain.tile_id)
            .collect();
        assert_eq!(shown, HashSet::from([parent]));
    }

    #[test]
    fn terrain_stays_hidden_until_imagery_is_uploaded() {
        let mut app = test_app();
        let tile = TileId::new(3, 4, 2);
        let elevation = ElevationGrid::flat(tile, 4, 4);
        let mesh = rustial_engine::build_terrain_descriptor(&tile, &elevation, 4, 1.0, 1);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_terrain_meshes(vec![mesh]);
        }

        app.update();

        let world = app.world_mut();
        let mut query = world.query::<(&TerrainEntity, &Visibility)>();
        let (_, visibility) = query
            .iter(world)
            .find(|(terrain, _)| terrain.tile_id == tile)
            .expect("terrain entity should be spawned");

        assert_eq!(*visibility, Visibility::Hidden);
    }

    #[test]
    fn terrain_sync_spawns_loaded_dem_without_waiting_for_pending_tiles() {
        let mut app = test_app();
        let loaded_tile = TileId::new(3, 4, 2);
        let pending_tile = TileId::new(3, 5, 2);
        let elevation = ElevationGrid::flat(loaded_tile, 4, 4);
        let loaded_mesh =
            rustial_engine::build_terrain_descriptor(&loaded_tile, &elevation, 4, 1.0, 1);
        let pending_mesh = rustial_engine::build_terrain_descriptor(
            &pending_tile,
            &ElevationGrid::flat(pending_tile, 4, 4),
            4,
            1.0,
            0,
        );

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_terrain_meshes(vec![loaded_mesh, pending_mesh]);
        }

        app.update();

        let world = app.world_mut();
        let mut query = world.query::<&TerrainEntity>();
        let terrain_tiles = query
            .iter(world)
            .map(|terrain| terrain.tile_id)
            .collect::<HashSet<_>>();

        assert_eq!(terrain_tiles, HashSet::from([loaded_tile]));
    }

    #[test]
    fn terrain_refreshes_gpu_height_in_place_when_generation_changes() {
        let mut app = test_app();
        let tile = TileId::new(3, 4, 2);
        let elevation = ElevationGrid::flat(tile, 4, 4);
        let first = rustial_engine::build_terrain_descriptor(&tile, &elevation, 4, 1.0, 1);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_terrain_meshes(vec![first]);
        }

        app.update();

        let (entity, material_handle) = {
            let world = app.world_mut();
            let mut query = world.query::<(
                Entity,
                &mut TerrainEntity,
                &mut Visibility,
                &MeshMaterial3d<TileFogMaterial>,
            )>();
            let (entity, mut terrain, mut visibility, material_handle) = query
                .iter_mut(world)
                .find(|(_, terrain, _, _)| terrain.tile_id == tile)
                .expect("terrain entity should be spawned");
            terrain.has_exact_texture = true;
            *visibility = Visibility::Inherited;
            (entity, material_handle.0.clone())
        };

        {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            let mut material = materials
                .get_mut(&material_handle)
                .expect("terrain material should exist");
            material.tile_texture = Some(material.height_texture.clone());
            material.flags.has_texture = 1.0;
        }

        let original_tile_texture = {
            let materials = app.world().resource::<Assets<TileFogMaterial>>();
            materials
                .get(&material_handle)
                .and_then(|material| material.tile_texture.clone())
                .expect("terrain material should have a tile texture")
        };

        let second = rustial_engine::build_terrain_descriptor(&tile, &elevation, 4, 1.0, 2);
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_terrain_meshes(vec![second]);
        }

        app.update();

        let world = app.world_mut();
        let mut query = world.query::<(
            Entity,
            &TerrainEntity,
            &Visibility,
            &MeshMaterial3d<TileFogMaterial>,
        )>();
        let (updated_entity, terrain, visibility, updated_material_handle) = query
            .iter(world)
            .find(|(_, terrain, _, _)| terrain.tile_id == tile)
            .expect("terrain entity should still exist");
        let updated_material_handle = updated_material_handle.0.clone();

        assert_eq!(updated_entity, entity);
        assert_eq!(terrain.mesh_generation, 2);
        assert!(terrain.has_exact_texture);
        assert_eq!(*visibility, Visibility::Inherited);
        assert_eq!(updated_material_handle, material_handle);

        let materials = app.world().resource::<Assets<TileFogMaterial>>();
        let material = materials
            .get(&updated_material_handle)
            .expect("terrain material should still exist");
        assert_eq!(material.flags.has_texture, 1.0);
        assert_eq!(material.tile_texture.as_ref(), Some(&original_tile_texture));
    }

    #[test]
    fn terrain_refreshes_gpu_height_in_place_when_source_mapping_changes() {
        let mut app = test_app();
        let parent = TileId::new(3, 4, 2);
        let child = TileId::new(4, 8, 4);
        let parent_elevation = ElevationGrid::flat(parent, 4, 4);
        let child_elevation = ElevationGrid::flat(child, 4, 4);
        let parent_region = TileTextureRegion::from_tiles(&child, &parent);
        let first = rustial_engine::build_terrain_descriptor_with_source(
            &child,
            parent,
            parent_region,
            &parent_elevation,
            4,
            1.0,
            7,
        );

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_terrain_meshes(vec![first]);
        }

        app.update();

        let (entity, material_handle, original_height_texture) = {
            let world = app.world_mut();
            let mut query =
                world.query::<(Entity, &TerrainEntity, &MeshMaterial3d<TileFogMaterial>)>();
            let (entity, terrain, material_handle) = query
                .iter(world)
                .find(|(_, terrain, _)| terrain.tile_id == child)
                .expect("terrain entity should be spawned");
            assert_eq!(terrain.elevation_source_tile, parent);
            assert_eq!(terrain.elevation_region, parent_region);
            let material_handle = material_handle.0.clone();
            let height_texture = world
                .resource::<Assets<TileFogMaterial>>()
                .get(&material_handle)
                .expect("terrain material should exist")
                .height_texture
                .clone();
            (entity, material_handle, height_texture)
        };

        let second = rustial_engine::build_terrain_descriptor(&child, &child_elevation, 4, 1.0, 7);
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_terrain_meshes(vec![second]);
        }

        app.update();

        let world = app.world_mut();
        let mut query = world.query::<(Entity, &TerrainEntity, &MeshMaterial3d<TileFogMaterial>)>();
        let (updated_entity, terrain, updated_material_handle) = query
            .iter(world)
            .find(|(_, terrain, _)| terrain.tile_id == child)
            .expect("terrain entity should still exist");
        assert_eq!(updated_entity, entity);
        assert_eq!(updated_material_handle.0, material_handle);
        assert_eq!(terrain.mesh_generation, 7);
        assert_eq!(terrain.elevation_source_tile, child);
        assert_eq!(terrain.elevation_region, TileTextureRegion::FULL);

        let material = world
            .resource::<Assets<TileFogMaterial>>()
            .get(&updated_material_handle.0)
            .expect("terrain material should exist");
        assert_ne!(material.height_texture, original_height_texture);
    }

    #[test]
    fn terrain_sync_prefers_finer_mesh_over_overlapping_parent() {
        let mut app = test_app();
        let parent = TileId::new(3, 4, 2);
        let parent_elevation = ElevationGrid::flat(parent, 4, 4);
        let parent_mesh =
            rustial_engine::build_terrain_descriptor(&parent, &parent_elevation, 4, 1.0, 1);
        let child_meshes = parent.children().map(|child| {
            let child_elevation = ElevationGrid::flat(child, 4, 4);
            rustial_engine::build_terrain_descriptor(&child, &child_elevation, 4, 1.0, 1)
        });

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_terrain_meshes(std::iter::once(parent_mesh).chain(child_meshes).collect());
        }

        app.update();

        let world = app.world_mut();
        let mut query = world.query::<&TerrainEntity>();
        let terrain_tiles: HashSet<TileId> =
            query.iter(world).map(|terrain| terrain.tile_id).collect();

        assert!(!terrain_tiles.contains(&parent));
        assert_eq!(terrain_tiles, parent.children().into_iter().collect());
    }

    #[test]
    fn skirt_mask_suppresses_same_zoom_internal_edges() {
        let tile = TileId::new(4, 5, 4);
        let east = TileId::new(4, 6, 4);
        let desired = HashSet::from([tile, east]);

        let mask = skirt_mask_for_tile(tile, &desired);

        assert_eq!(mask & SKIRT_BIT_EAST, 0);
        assert_eq!(mask & SKIRT_BIT_WEST, 0);
    }

    #[test]
    fn skirt_mask_suppresses_open_perimeter_edges() {
        let tile = TileId::new(4, 5, 4);
        let desired = HashSet::from([tile]);

        let mask = skirt_mask_for_tile(tile, &desired);

        assert_eq!(mask, 0);
    }

    #[test]
    fn skirt_mask_stitches_finer_edge_against_coarser_lod_neighbor() {
        let tile = TileId::new(4, 5, 4);
        let coarse_east = TileId::new(3, 3, 2);
        let desired = HashSet::from([tile, coarse_east]);

        let mask = skirt_mask_for_tile(tile, &desired);

        assert_ne!(mask & SKIRT_BIT_EAST, 0);
        assert_eq!(mask & SKIRT_BIT_WEST, 0);
        assert_eq!(mask & SKIRT_BIT_NORTH, 0);
        assert_eq!(mask & SKIRT_BIT_SOUTH, 0);
    }

    #[test]
    fn skirt_mask_suppresses_partial_finer_lod_edge_coverage() {
        let tile = TileId::new(3, 2, 2);
        let east_child_north = TileId::new(4, 6, 4);
        let east_child_south = TileId::new(4, 6, 5);

        let partial = HashSet::from([tile, east_child_north]);
        let partial_mask = skirt_mask_for_tile(tile, &partial);
        assert_eq!(partial_mask & SKIRT_BIT_EAST, 0);

        let full = HashSet::from([tile, east_child_north, east_child_south]);
        let full_mask = skirt_mask_for_tile(tile, &full);
        assert_eq!(full_mask & SKIRT_BIT_EAST, 0);
    }
}
