//! # Tile entity sync system
//!
//! Synchronises the engine's visible tile set to Bevy mesh entities
//! each frame.
//!
//! ## Entity lifecycle
//!
//! Tile entities are managed with a **diff-based, pooled** strategy
//! keyed on [`TileId`]:
//!
//! 1. **Retire** -- entities whose `TileId` is no longer in the
//!    engine's desired set are hidden, their material is reset to the
//!    placeholder state, and they are pushed into a recycle pool
//!    ([`TileEntityPool`]).  They stay alive in the ECS so a future
//!    frame can revive them in place.
//! 2. **Reposition** -- active (non-retired) entities whose `TileId`
//!    *is* still desired have their [`Transform`] updated so that
//!    tile quads stay camera-relative as the user pans (avoids f32
//!    jitter).
//! 3. **Revive or Spawn** -- tiles present in the desired set but not
//!    yet active are first matched against a pooled entity: its
//!    `TileEntity`, [`Mesh3d`], and [`Transform`] are mutated in
//!    place and the existing `Handle<TileFogMaterial>` is reused
//!    (only its uniform fields are reset).  When the pool is empty,
//!    a fresh entity + material handle is allocated.
//!
//! Reusing the material handle is the dominant win: every fresh
//! `materials.add(...)` forces Bevy's render world to extract a new
//! `Handle<TileFogMaterial>` and rebuild its bind group, which is
//! what previously produced the 200--450 ms `update_stage` spikes at
//! every `fly_to` arrival.
//!
//! ## Coordinate pipeline
//!
//! ```text
//! tile_bounds_world(tile_id)
//!     |
//!     |  -> WorldBounds { min, max }  (f64, Web Mercator metres)
//!     v
//! half-extents = (max - min) / 2     (baked into mesh vertices at spawn)
//!     |
//!     |  -> mesh-local quad: [-half_w..+half_w, -half_h..+half_h]
//!     v
//! centre = (min + max) / 2 - camera_origin   (updated every frame)
//!     |
//!     |  -> Transform.translation  (camera-relative, f32)
//!     v
//! Bevy world-space = mesh-local + translation
//!                   = camera-relative tile centre + half-extent offsets
//! ```
//!
//! ### Why mesh-local half-extents?
//!
//! Tile quad vertices are stored as small values centred on the mesh
//! origin (`[-half_w, -half_h` to `[+half_w, +half_h]`), not as
//! absolute world positions.  The `Transform` translation then
//! positions the quad.  Because the half-extents are zoom-dependent
//! and identical across the tile's lifetime, they are baked once at
//! spawn time.  Only the `Transform.translation` changes each frame
//! to track the camera origin.
//!
//! This differs from the WGPU renderer's `build_tile_mesh`, which
//! computes camera-relative vertex positions each frame.  The Bevy
//! approach avoids re-uploading mesh data and instead relies on!
//! Bevy's transform propagation, which is cheaper.
//!
//! ## Mesh geometry
//!
//! Each tile entity is a flat quad (two triangles) lying in the XY
//! plane at Z=0:
//!
//! ```text
//!   v3 ???? v2        UV origin is top-left (matching raster tile
//!   ? ?     ?         conventions: row 0 is the north edge).
//!   ?   ?   ?
//!   ?     ? ?         Winding: CCW (Bevy default front-face).
//!   v0 ???? v1        Indices: [0,1,2], [0,2,3].
//! ```
//!
//! | Vertex | Position (mesh-local)     | UV      |
//! |--------|---------------------------|---------|
//! | v0     | `(-half_w, -half_h, 0)`   | (0, 1)  |
//! | v1     | `(+half_w, -half_h, 0)`   | (1, 1)  |
//! | v2     | `(+half_w, +half_h, 0)`   | (1, 0)  |
//! | v3     | `(-half_w, +half_h, 0)`   | (0, 0)  |
//!
//! ## Texturing
//!
//! Tile entities are spawned **visible** with a neutral basemap colour
//! baked into the `TileFogMaterial` shader (`has_texture=0` branch).
//! The [`upload_textures`](super::texture_upload) system (running in
//! `PostUpdate`) assigns the actual tile imagery -- exact, parent
//! fallback, or child fallback -- as `base_color_texture`. Spawning
//! visible (rather than `Hidden` until first upload) avoids the
//! camera clear-colour flashing through the tile during the 1-5 frame
//! window that `MAX_FALLBACK_UPLOADS_PER_FRAME` budget-throttling
//! introduces after a `fly_to`.
//!
//! ## Scheduling
//!
//! Registered in [`Update`](bevy::prelude::Update) -- after
//! `PreUpdate` has ticked the engine state, fetched tiles, and synced
//! the camera.

use crate::components::DeferredAssetDrop;
use crate::components::TileEntity;
use crate::painter::terrain_has_renderable_meshes;
use crate::plugin::MapStateResource;
use crate::systems::distance_fog::apply_current_fog_to_tile_material;
use crate::systems::frame_change_detection::FrameChangeDetection;
use crate::systems::terrain_sync::TerrainHeightPlaceholderTexture;
use crate::tile_fog_material::TileFogMaterial;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use glam::DVec3;
use rustial_engine::{CameraProjection, TileId, VisibleTile};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, Ordering};

/// Per-frame counter of pool revivals (incremented inside `sync_tiles`).
///
/// Drained by [`crate::systems::performance::drain_tile_pool_metrics`]
/// when a spike breakdown is logged.  Atomic so we can mutate it
/// without taking another `&mut` parameter on `sync_tiles`.
pub(crate) static TILE_POOL_REVIVALS: AtomicU32 = AtomicU32::new(0);
/// Per-frame counter of fresh tile entity spawns.
pub(crate) static TILE_POOL_SPAWNS: AtomicU32 = AtomicU32::new(0);

/// Tile ID used for the Bevy flat quad geometry for one engine-visible tile.
///
/// Child fallback entries carry a coarser `target` and a loaded finer
/// `actual`; they must render at the child's grid-cell bounds, matching the
/// WGPU renderer's batch builder. Exact and parent-fallback entries render at
/// the target bounds.
pub(crate) fn flat_tile_geometry_id(tile: &VisibleTile) -> TileId {
    if tile.actual.zoom > tile.target.zoom {
        tile.actual
    } else {
        tile.target
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FlatTileRenderKey {
    pub(crate) tile_id: TileId,
    pub(crate) texture_tile_id: TileId,
}

pub(crate) fn flat_tile_render_key(tile: &VisibleTile) -> FlatTileRenderKey {
    FlatTileRenderKey {
        tile_id: flat_tile_geometry_id(tile),
        texture_tile_id: tile.actual,
    }
}

pub(crate) fn entity_render_key(tile: &TileEntity) -> FlatTileRenderKey {
    FlatTileRenderKey {
        tile_id: tile.tile_id,
        texture_tile_id: tile.texture_tile_id,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CachedTileKey {
    tile_id: TileId,
    projection: CachedProjectionKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum CachedProjectionKey {
    WebMercator,
    Equirectangular,
}

impl CachedProjectionKey {
    fn from_projection(projection: CameraProjection) -> Option<Self> {
        match projection {
            CameraProjection::WebMercator => Some(Self::WebMercator),
            CameraProjection::Equirectangular => Some(Self::Equirectangular),
            _ => None,
        }
    }
}

/// Retained flat-tile mesh cache for projection-stable Bevy tile quads.
///
/// **Performance gate**: every `Handle<Mesh>` here is extracted by Bevy's
/// render world each frame in O(asset_count) systems. Letting the cache
/// grow without bound during a long `fly_to` cycle (where thousands of
/// unique tile IDs are visited) inflates extract time from ~5 ms to
/// hundreds of milliseconds and collapses FPS into the single digits.
///
/// The cache uses an insertion-order eviction policy: once the size hits
/// [`MAX_RETAINED_TILE_MESHES`], the oldest mesh handles are dropped.
/// Re-visited tiles simply rebuild their quad (a trivial 4-vertex mesh).
#[derive(Resource, Default)]
pub struct CachedTileAssets {
    meshes: HashMap<CachedTileKey, Handle<Mesh>>,
    insertion_order: std::collections::VecDeque<CachedTileKey>,
}

/// Upper bound on retained tile mesh handles; see [`CachedTileAssets`].
const MAX_RETAINED_TILE_MESHES: usize = 256;

/// Upper bound on retired (pooled) tile entities kept alive for
/// recycling.  When the pool is at capacity, retired tiles are
/// actually despawned instead of being added to the pool.
///
/// Sized to comfortably exceed `max_visible_per_frame` in the typical
/// `bevy_flyto` workload (128) so that a long `fly_to` over varied
/// destinations can usually revive entities instead of allocating
/// fresh ones, while keeping the render world's per-asset extract
/// cost bounded.
const MAX_RETAINED_TILE_ENTITIES: usize = 256;

/// Maximum fresh entities spawned per `sync_tiles` invocation.
///
/// When a frame needs more new allocations, the work is split across
/// subsequent frames so a single `Update` schedule never spends an
/// unbounded time in the tile sync stage.  See `docs/fix.md` §8.
///
/// Lowered from 64 to 24 in tandem with entity/material pooling: most
/// fly_to arrivals can now revive pooled entities (no ECS spawn, no
/// `materials.add`, no fresh GPU bind group), so the per-frame cap
/// only needs to absorb the residual reposition + mesh-handle swap
/// cost.  A smaller cap flattens the worst-case `update_stage` spike
/// at the price of a few extra frames of progressive tile pop-in.
const TILE_SYNC_MAX_OPS_PER_FRAME: usize = 24;

/// Maximum pooled entities revived per `sync_tiles` invocation.
///
/// Reviving a pooled tile mutates existing components and reuses the
/// material handle, so it is much cheaper than allocating fresh ECS and
/// render assets.  Allowing the pool to drain in one frame prevents the
/// loaded-but-hidden tile gaps seen after zoom jumps.
const TILE_SYNC_MAX_POOLED_REVIVALS_PER_FRAME: usize = MAX_RETAINED_TILE_ENTITIES;

/// Reusable scratch buffers for [`sync_tiles`] to avoid per-frame
/// `HashSet`/`Vec` allocations.
///
/// Bevy resources are stable across frames; cleared and reused on each
/// call.  See `docs/fix.md` §8.
#[derive(Resource, Default)]
pub struct TileSyncScratch {
    desired_set: HashSet<FlatTileRenderKey>,
    existing_ids: HashSet<FlatTileRenderKey>,
    despawn_queue: Vec<Entity>,
    retire_queue: Vec<Entity>,
    spawn_queue: Vec<FlatTileRenderKey>,
}

impl TileSyncScratch {
    fn reset(&mut self) {
        self.desired_set.clear();
        self.existing_ids.clear();
        self.despawn_queue.clear();
        self.retire_queue.clear();
        self.spawn_queue.clear();
    }
}

/// Recycle pool of retired tile entities.
///
/// Retired entities remain in the ECS (hidden, with their material
/// reset to the placeholder state) so future `sync_tiles` calls can
/// revive them in place instead of paying the entity-spawn +
/// `materials.add` cost (which was the dominant contributor to the
/// 200--450 ms `update_stage` stalls at `fly_to` arrivals).
///
/// Two mirrored containers are maintained:
///
/// * `available` -- LIFO order for revive lookup.
/// * `set` -- O(1) membership test used during the per-frame
///   active/retired classification in `sync_tiles`.
#[derive(Resource, Default)]
pub struct TileEntityPool {
    available: Vec<Entity>,
    set: HashSet<Entity>,
}

impl TileEntityPool {
    pub(crate) fn push(&mut self, entity: Entity) {
        if self.set.insert(entity) {
            self.available.push(entity);
        }
    }

    fn pop(&mut self) -> Option<Entity> {
        let entity = self.available.pop()?;
        self.set.remove(&entity);
        Some(entity)
    }

    fn drop_entity(&mut self, entity: Entity) {
        if self.set.remove(&entity) {
            self.available.retain(|e| *e != entity);
        }
    }

    pub(crate) fn contains(&self, entity: Entity) -> bool {
        self.set.contains(&entity)
    }

    fn len(&self) -> usize {
        self.available.len()
    }
}

/// Synchronise the engine's visible tile set to Bevy mesh entities.
///
/// See the [module-level documentation](self) for the full entity
/// lifecycle, coordinate pipeline, and mesh geometry.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn sync_tiles(
    mut commands: Commands,
    state: Res<MapStateResource>,
    mut existing: Query<(
        Entity,
        &mut TileEntity,
        &mut Transform,
        &mut Visibility,
        &MeshMaterial3d<TileFogMaterial>,
        &mut Mesh3d,
    )>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<TileFogMaterial>>,
    mut deferred: ResMut<DeferredAssetDrop>,
    height_placeholder: Option<Res<TerrainHeightPlaceholderTexture>>,
    mut cache: ResMut<CachedTileAssets>,
    mut scratch: ResMut<TileSyncScratch>,
    mut pool: ResMut<TileEntityPool>,
    detection: Res<FrameChangeDetection>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_tiles");
    let terrain_enabled = terrain_has_renderable_meshes(&state.0);

    if terrain_enabled {
        // Whole-frame skip: if terrain is unchanged and there are no flat
        // entities left to remove, tile sync has no work to do.
        if !detection.changed() && existing.is_empty() {
            return;
        }

        // Terrain mode is a hard reset of the flat-tile lifecycle:
        // despawn every flat tile (active and pooled) so we don't
        // carry hidden entities into a session that won't use them.
        for (entity, _, _, mut visibility, mat_handle, mesh_handle) in existing.iter_mut() {
            if scratch.despawn_queue.len() >= TILE_SYNC_MAX_OPS_PER_FRAME {
                break;
            }
            *visibility = Visibility::Hidden;
            deferred.keep_mesh(mesh_handle.0.clone());
            deferred.keep_material(mat_handle.0.clone());
            scratch.despawn_queue.push(entity);
        }
        for entity in scratch.despawn_queue.drain(..) {
            pool.drop_entity(entity);
            commands.entity(entity).despawn();
        }
        return;
    }

    scratch.reset();

    let camera_origin = state.0.scene_world_origin();
    let projection = state.0.camera().projection();
    scratch
        .desired_set
        .extend(state.0.visible_tiles().iter().map(flat_tile_render_key));

    // Whole-frame skip: if nothing in the engine changed, tile sync has no
    // work to do only after every desired flat tile has an active entity. The
    // spawn path is time-sliced, so an unchanged frame may still need to drain
    // the remaining desired tiles from the previous frame.
    if !detection.changed()
        && flat_tile_sync_complete(&scratch.desired_set, projection, &existing, &pool)
    {
        return;
    }

    // ------------------------------------------------------------------
    // Phase 1: classify active tiles.
    //
    // * Active and still desired -> reposition.
    // * Active and undesired (or wrong projection) -> queue for retirement
    //   (hide + reset material in place).
    // * Pooled (retired) -> skip; they wait silently for revive.
    // ------------------------------------------------------------------
    for (entity, mut tile, mut transform, mut visibility, mat_handle, _) in existing.iter_mut() {
        if pool.contains(entity) {
            continue;
        }
        let render_key = entity_render_key(&tile);
        if !scratch.desired_set.contains(&render_key) || tile.projection != projection {
            *visibility = Visibility::Hidden;
            tile.has_exact_texture = false;
            if let Some(mut material) = materials.get_mut(&mat_handle.0) {
                material.tile_texture = None;
                material.flags.has_texture = 0.0;
                material.flags.fade_opacity = 1.0;
                material.flags.texture_region = Vec4::new(0.0, 0.0, 1.0, 1.0);
            }
            if pool.len() + scratch.retire_queue.len() < MAX_RETAINED_TILE_ENTITIES {
                scratch.retire_queue.push(entity);
                log::trace!("tile_sync: retire queued for tile {:?}", tile.tile_id);
            }
            continue;
        }
        scratch.existing_ids.insert(render_key);
        *visibility = Visibility::Inherited;
        transform.translation = tile_translation(tile.tile_id, projection, camera_origin);
    }

    // Move retirees into the pool (or despawn if the pool is full).
    for entity in scratch.retire_queue.drain(..) {
        if pool.len() < MAX_RETAINED_TILE_ENTITIES {
            pool.push(entity);
        } else {
            commands.entity(entity).despawn();
        }
    }

    let Some(height_placeholder) = height_placeholder else {
        return;
    };

    let Some(cached_projection) = CachedProjectionKey::from_projection(projection) else {
        return;
    };

    // ------------------------------------------------------------------
    // Phase 2: build the spawn list (time-sliced).
    // ------------------------------------------------------------------
    let TileSyncScratch {
        desired_set,
        existing_ids,
        spawn_queue,
        ..
    } = &mut *scratch;
    let spawn_queue_limit =
        TILE_SYNC_MAX_OPS_PER_FRAME + pool.len().min(TILE_SYNC_MAX_POOLED_REVIVALS_PER_FRAME);
    for render_key in desired_set.iter() {
        if existing_ids.contains(render_key) {
            continue;
        }
        if spawn_queue.len() >= spawn_queue_limit {
            break;
        }
        spawn_queue.push(*render_key);
    }

    // ------------------------------------------------------------------
    // Phase 3: revive from the pool first; only allocate a fresh entity
    // + material handle when the pool is exhausted.
    // ------------------------------------------------------------------
    for render_key in scratch.spawn_queue.drain(..) {
        let mesh_handle = get_or_create_tile_mesh_handle(
            &mut meshes,
            &mut cache,
            render_key.tile_id,
            projection,
            cached_projection,
        );

        // Try to revive a pooled entity.  Skip stale IDs (entities that
        // were despawned outside our control) and fall through to a
        // fresh spawn if the pool is empty.
        let mut revived = false;
        while let Some(entity) = pool.pop() {
            let Ok((_, mut tile, mut transform, mut visibility, mat_handle, mut mesh3d)) =
                existing.get_mut(entity)
            else {
                continue;
            };
            *tile = TileEntity {
                tile_id: render_key.tile_id,
                texture_tile_id: render_key.texture_tile_id,
                spawn_origin: camera_origin,
                projection,
                has_exact_texture: false,
            };
            transform.translation = tile_translation(render_key.tile_id, projection, camera_origin);
            *visibility = Visibility::Inherited;
            mesh3d.0 = mesh_handle.clone();
            if let Some(mut material) = materials.get_mut(&mat_handle.0) {
                material.tile_texture = None;
                material.flags.has_texture = 0.0;
                material.flags.fade_opacity = 1.0;
                material.flags.texture_region = Vec4::new(0.0, 0.0, 1.0, 1.0);
                apply_current_fog_to_tile_material(&mut material, &state.0);
            }
            revived = true;
            TILE_POOL_REVIVALS.fetch_add(1, Ordering::Relaxed);
            log::trace!("tile_sync: revived tile {:?}", render_key);
            break;
        }
        if revived {
            continue;
        }

        let mut material = TileFogMaterial {
            height_texture: height_placeholder.0.clone(),
            ..TileFogMaterial::default()
        };
        apply_current_fog_to_tile_material(&mut material, &state.0);
        let material_handle = materials.add(material);

        commands.spawn((
            Mesh3d(mesh_handle),
            MeshMaterial3d(material_handle),
            Transform::from_translation(tile_translation(
                render_key.tile_id,
                projection,
                camera_origin,
            )),
            // Keep progressive coverage visible while imagery is queued. The
            // material is initialized from the current atmosphere above, so
            // every textureless tile uses the same background colour.
            Visibility::Inherited,
            NoFrustumCulling,
            TileEntity {
                tile_id: render_key.tile_id,
                texture_tile_id: render_key.texture_tile_id,
                spawn_origin: camera_origin,
                projection,
                has_exact_texture: false,
            },
        ));

        TILE_POOL_SPAWNS.fetch_add(1, Ordering::Relaxed);
        log::trace!("tile_sync: spawned tile {:?}", render_key);
    }
}

#[allow(clippy::type_complexity)]
fn flat_tile_sync_complete(
    desired_set: &HashSet<FlatTileRenderKey>,
    projection: CameraProjection,
    existing: &Query<(
        Entity,
        &mut TileEntity,
        &mut Transform,
        &mut Visibility,
        &MeshMaterial3d<TileFogMaterial>,
        &mut Mesh3d,
    )>,
    pool: &TileEntityPool,
) -> bool {
    let mut active_desired = HashSet::with_capacity(desired_set.len());

    for (entity, tile, _, visibility, _, _) in existing.iter() {
        if pool.contains(entity) || *visibility == Visibility::Hidden {
            continue;
        }
        let render_key = entity_render_key(tile);
        if tile.projection == projection && desired_set.contains(&render_key) {
            active_desired.insert(render_key);
        } else {
            return false;
        }
    }

    active_desired.len() == desired_set.len()
}

fn get_or_create_tile_mesh_handle(
    meshes: &mut Assets<Mesh>,
    cache: &mut CachedTileAssets,
    tile_id: TileId,
    projection: CameraProjection,
    cached_projection: CachedProjectionKey,
) -> Handle<Mesh> {
    let key = CachedTileKey {
        tile_id,
        projection: cached_projection,
    };

    if let Some(handle) = cache.meshes.get(&key) {
        return handle.clone();
    }

    let (positions, uvs) = centered_projected_tile_quad(tile_id, projection);

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 4]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]));

    let handle = meshes.add(mesh);
    cache.meshes.insert(key, handle.clone());
    cache.insertion_order.push_back(key);
    // Evict oldest entries when the cache exceeds its bound so the
    // render world's per-asset extract cost stays bounded.
    while cache.insertion_order.len() > MAX_RETAINED_TILE_MESHES {
        if let Some(old_key) = cache.insertion_order.pop_front() {
            cache.meshes.remove(&old_key);
        }
    }
    handle
}

fn centered_projected_tile_quad(
    tile_id: TileId,
    projection: CameraProjection,
) -> (Vec<[f32; 3]>, Vec<[f32; 2]>) {
    let southwest = DVec3::from_array(projection.project_tile_corner(&tile_id, 0.0, 1.0));
    let southeast = DVec3::from_array(projection.project_tile_corner(&tile_id, 1.0, 1.0));
    let northeast = DVec3::from_array(projection.project_tile_corner(&tile_id, 1.0, 0.0));
    let northwest = DVec3::from_array(projection.project_tile_corner(&tile_id, 0.0, 0.0));
    let center = DVec3::from_array(projection.project_tile_center(&tile_id));

    (
        vec![
            relative_vertex(southwest, center),
            relative_vertex(southeast, center),
            relative_vertex(northeast, center),
            relative_vertex(northwest, center),
        ],
        vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
    )
}

fn relative_vertex(position: DVec3, center: DVec3) -> [f32; 3] {
    let relative = position - center;
    [relative.x as f32, relative.y as f32, relative.z as f32]
}

fn tile_translation(tile_id: TileId, projection: CameraProjection, origin: DVec3) -> Vec3 {
    let center = DVec3::from_array(projection.project_tile_center(&tile_id)) - origin;
    Vec3::new(center.x as f32, center.y as f32, center.z as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::DeferredAssetDrop;
    use crate::systems::frame_change_detection::update_frame_change_detection;
    use crate::systems::terrain_sync::{init_placeholder_texture, TerrainHeightPlaceholderTexture};
    use rustial_engine::{
        build_terrain_descriptor, ElevationGrid, MapState, TerrainConfig, VisibleTile,
    };

    fn flat_terrain_mesh(tile: TileId, generation: u64) -> rustial_engine::TerrainMeshData {
        let elevation = ElevationGrid::flat(tile, 4, 4);
        build_terrain_descriptor(&tile, &elevation, 4, 1.0, generation)
    }

    fn visible_tile(tile: TileId) -> VisibleTile {
        VisibleTile {
            target: tile,
            actual: tile,
            data: None,
            fade_opacity: 1.0,
        }
    }

    fn test_app() -> App {
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<Image>>();
        app.init_resource::<Assets<TileFogMaterial>>();
        app.init_resource::<DeferredAssetDrop>();
        app.init_resource::<CachedTileAssets>();
        app.init_resource::<TileSyncScratch>();
        app.init_resource::<TileEntityPool>();
        app.init_resource::<FrameChangeDetection>();
        app.add_systems(Startup, init_placeholder_texture);
        app.add_systems(Update, sync_tiles);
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
    fn flat_tiles_are_not_spawned_while_terrain_is_enabled() {
        let mut app = test_app();
        let loaded_tile = TileId::new(1, 0, 0);
        let pending_tile = TileId::new(1, 1, 1);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_visible_tiles(vec![visible_tile(loaded_tile), visible_tile(pending_tile)]);
            state.0.set_terrain_meshes(vec![
                flat_terrain_mesh(loaded_tile, 1),
                flat_terrain_mesh(pending_tile, 0),
            ]);
        }

        app.update();

        let flat_tiles = {
            let world = app.world_mut();
            world
                .query::<&TileEntity>()
                .iter(world)
                .map(|tile| tile.tile_id)
                .collect::<Vec<_>>()
        };

        assert!(
            flat_tiles.is_empty(),
            "terrain-enabled rendering should not spawn flat tile quads"
        );
        assert!(app
            .world()
            .contains_resource::<TerrainHeightPlaceholderTexture>());
    }

    #[test]
    fn existing_flat_tiles_are_despawned_when_terrain_is_enabled() {
        let mut app = test_app();
        let loaded_tile = TileId::new(1, 0, 0);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![visible_tile(loaded_tile)]);
            state
                .0
                .set_terrain_meshes(vec![flat_terrain_mesh(loaded_tile, 1)]);
        }

        let mesh = {
            let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
            meshes.add(Mesh::new(
                PrimitiveTopology::TriangleList,
                Default::default(),
            ))
        };
        let material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            Mesh3d(mesh),
            MeshMaterial3d(material),
            Transform::default(),
            Visibility::Inherited,
            TileEntity {
                tile_id: loaded_tile,
                texture_tile_id: loaded_tile,
                spawn_origin: DVec3::ZERO,
                projection: CameraProjection::WebMercator,
                has_exact_texture: true,
            },
        ));

        app.update();

        let flat_tiles = {
            let world = app.world_mut();
            world
                .query::<&TileEntity>()
                .iter(world)
                .map(|tile| tile.tile_id)
                .collect::<Vec<_>>()
        };

        assert!(flat_tiles.is_empty());
        assert!(app
            .world()
            .contains_resource::<TerrainHeightPlaceholderTexture>());
    }

    fn flat_tile_test_app() -> App {
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<Image>>();
        app.init_resource::<Assets<TileFogMaterial>>();
        app.init_resource::<DeferredAssetDrop>();
        app.init_resource::<CachedTileAssets>();
        app.init_resource::<TileSyncScratch>();
        app.init_resource::<TileEntityPool>();
        app.init_resource::<FrameChangeDetection>();
        app.add_systems(Startup, init_placeholder_texture);
        app.add_systems(PreUpdate, update_frame_change_detection);
        app.add_systems(Update, sync_tiles);
        app.insert_resource(MapStateResource::new(MapState::new()));
        app
    }

    #[test]
    fn unchanged_frames_continue_time_sliced_tile_spawns() {
        let mut app = flat_tile_test_app();
        let desired_count = TILE_SYNC_MAX_OPS_PER_FRAME + 7;
        let desired_tiles = (0..desired_count as u32)
            .map(|x| visible_tile(TileId::new(8, x, 0)))
            .collect::<Vec<_>>();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(desired_tiles);
        }

        app.update();
        assert_eq!(
            visible_flat_tile_count(&mut app),
            TILE_SYNC_MAX_OPS_PER_FRAME
        );

        app.update();
        assert_eq!(visible_flat_tile_count(&mut app), desired_count);
    }

    #[test]
    fn large_tile_replacements_revive_from_pool_in_one_frame() {
        let mut app = flat_tile_test_app();
        let desired_count = TILE_SYNC_MAX_OPS_PER_FRAME * 3;
        let desired_tiles = (0..desired_count as u32)
            .map(|x| visible_tile(TileId::new(8, x, 1)))
            .collect::<Vec<_>>();

        for x in 0..desired_count as u32 {
            let stale_tile = TileId::new(8, x, 0);
            let mesh = {
                let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
                meshes.add(Mesh::new(
                    PrimitiveTopology::TriangleList,
                    Default::default(),
                ))
            };
            let material = {
                let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
                materials.add(TileFogMaterial::default())
            };
            app.world_mut().spawn((
                Mesh3d(mesh),
                MeshMaterial3d(material),
                Transform::default(),
                Visibility::Inherited,
                TileEntity {
                    tile_id: stale_tile,
                    texture_tile_id: stale_tile,
                    spawn_origin: DVec3::ZERO,
                    projection: CameraProjection::WebMercator,
                    has_exact_texture: true,
                },
            ));
        }

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(desired_tiles);
        }

        app.update();

        assert_eq!(visible_flat_tile_count(&mut app), desired_count);
    }

    fn visible_flat_tile_count(app: &mut App) -> usize {
        let world = app.world_mut();
        let mut query = world.query::<(&TileEntity, &Visibility)>();
        query
            .iter(world)
            .filter(|(_, visibility)| **visibility != Visibility::Hidden)
            .count()
    }

    #[test]
    fn stale_tiles_are_hidden_even_when_retire_budget_is_exhausted() {
        let mut app = flat_tile_test_app();
        let desired_tile = TileId::new(4, 8, 8);
        let stale_count = TILE_SYNC_MAX_OPS_PER_FRAME + 5;

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![visible_tile(desired_tile)]);
        }

        for x in 0..stale_count as u32 {
            let stale_tile = TileId::new(6, x, 0);
            let mesh = {
                let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
                meshes.add(Mesh::new(
                    PrimitiveTopology::TriangleList,
                    Default::default(),
                ))
            };
            let material = {
                let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
                materials.add(TileFogMaterial::default())
            };
            app.world_mut().spawn((
                Mesh3d(mesh),
                MeshMaterial3d(material),
                Transform::default(),
                Visibility::Inherited,
                TileEntity {
                    tile_id: stale_tile,
                    texture_tile_id: stale_tile,
                    spawn_origin: DVec3::ZERO,
                    projection: CameraProjection::WebMercator,
                    has_exact_texture: true,
                },
            ));
        }

        app.update();

        let (visible_tiles, hidden_tiles) = {
            let world = app.world_mut();
            let mut query = world.query::<(&TileEntity, &Visibility)>();
            query.iter(world).fold(
                (Vec::new(), Vec::new()),
                |(mut visible, mut hidden), (tile, visibility)| {
                    if *visibility == Visibility::Hidden {
                        hidden.push(tile.tile_id);
                    } else {
                        visible.push(tile.tile_id);
                    }
                    (visible, hidden)
                },
            )
        };

        assert_eq!(visible_tiles, vec![desired_tile]);
        assert_eq!(hidden_tiles.len(), stale_count - 1);
        assert!(hidden_tiles.iter().all(|tile| *tile != desired_tile));
    }

    #[test]
    fn child_fallback_tiles_spawn_child_geometry_entities() {
        let mut app = flat_tile_test_app();
        let parent = TileId::new(3, 4, 2);
        let children = parent.children();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(
                children
                    .iter()
                    .copied()
                    .map(|child| VisibleTile {
                        target: parent,
                        actual: child,
                        data: None,
                        fade_opacity: 1.0,
                    })
                    .collect(),
            );
        }

        app.update();

        let mut visible_tiles = {
            let world = app.world_mut();
            let mut query = world.query::<(&TileEntity, &Visibility)>();
            query
                .iter(world)
                .filter(|(_, visibility)| **visibility != Visibility::Hidden)
                .map(|(tile, _)| tile.tile_id)
                .collect::<Vec<_>>()
        };
        visible_tiles.sort_by_key(|tile| (tile.zoom, tile.x, tile.y));

        let mut expected = children.to_vec();
        expected.sort_by_key(|tile| (tile.zoom, tile.x, tile.y));
        assert_eq!(visible_tiles, expected);
        assert!(!visible_tiles.contains(&parent));
    }

    #[test]
    fn crossfade_parent_and_exact_tiles_do_not_collapse_to_one_entity() {
        let mut app = flat_tile_test_app();
        let child = TileId::new(4, 8, 4);
        let parent = child.parent().expect("child should have parent");

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![
                VisibleTile {
                    target: child,
                    actual: parent,
                    data: Some(rustial_engine::TileData::Raster(
                        rustial_engine::DecodedImage::new(1, 1, vec![255, 255, 255, 255].into()),
                    )),
                    fade_opacity: 0.6,
                },
                VisibleTile {
                    target: child,
                    actual: child,
                    data: Some(rustial_engine::TileData::Raster(
                        rustial_engine::DecodedImage::new(1, 1, vec![128, 128, 128, 255].into()),
                    )),
                    fade_opacity: 0.4,
                },
            ]);
        }

        app.update();

        let mut visible_keys = {
            let world = app.world_mut();
            let mut query = world.query::<(&TileEntity, &Visibility)>();
            query
                .iter(world)
                .filter(|(_, visibility)| **visibility != Visibility::Hidden)
                .map(|(tile, _)| (tile.tile_id, tile.texture_tile_id))
                .collect::<Vec<_>>()
        };
        visible_keys.sort_by_key(|(tile, texture)| {
            (
                tile.zoom,
                tile.x,
                tile.y,
                texture.zoom,
                texture.x,
                texture.y,
            )
        });

        assert_eq!(visible_keys, vec![(child, parent), (child, child)]);
    }
}
