//! # Vector geometry sync system
//!
//! Synchronises tessellated vector layer meshes from the engine's
//! [`MapState::vector_meshes`](rustial_engine::MapState) to Bevy mesh
//! entities each frame.
//!
//! ## Data flow
//!
//! ```text
//! VectorLayer::tessellate()  (engine, during MapState::update)
//!     |
//!     |  produces Vec<VectorMeshData>
//!     |  positions in Web Mercator metres (f64)
//!     |  per-vertex RGBA colours
//!     v
//! sync_vectors (Update)            <-- this system
//!     |
//!     |  Phase 1: despawn stale entities
//!     |  Phase 2: reposition surviving entities
//!     |  Phase 3: spawn new entities from VectorMeshData
//!     v
//! Bevy render graph picks up mesh + material
//! ```
//!
//! ## Entity lifecycle
//!
//! Vector entities use **per-batch generation tokens**:
//!
//! 1. **Data gone** -- empty `vector_meshes` despawns every entity.
//! 2. **Batch dirty** -- `(layer_name, batch_index)` with a changed
//!    `data_generation` / structural fingerprint is despawned and respawned.
//! 3. **Batch stable** -- only [`Transform`] is updated (camera-relative).
//! 4. **Drape** -- when the engine reports `drape_enabled`, fill/line/generic
//!    batches spawn on the drape render layer with [`DrapeMaterial`].
//!
//! ## Coordinate pipeline
//!
//! ```text
//! VectorMeshData.positions  (f64, Web Mercator metres)
//!     |
//!     |  subtract camera_origin  (at spawn time, baked into vertex data)
//!     v
//! mesh-local (f32)  -- small values, centred near camera at spawn
//!     |
//!     |  Transform.translation  (updated every frame)
//!     v
//! camera-relative (f32)  -- accounts for camera drift since spawn
//! ```
//!
//! At **spawn** the camera origin at that instant is subtracted from
//! every vertex position and stored in the mesh.  The entity remembers
//! this origin in [`VectorEntity::spawn_origin`].  Each subsequent
//! frame the `Transform` translation is set to
//! `spawn_origin - current_origin` so that the net position equals
//! `world_pos - current_origin`.
//!
//! ## Vertex colours
//!
//! [`VectorMeshData`] carries per-vertex colours in linear RGBA and all
//! vector paths now bind shaders that consume `Mesh::ATTRIBUTE_COLOR`.
//! This keeps Bevy output aligned with engine tessellation and avoids the
//! old single-colour fallback behaviour on generic batches.
//!
//! ## Material
//!
//! Dedicated material types are used per render mode, including the
//! generic fallback path (`VectorGenericMaterial`). Materials are created
//! at spawn time and not mutated on subsequent frames.
//!
//! ## Scheduling
//!
//! Registered in [`Update`](bevy::prelude::Update) -- after
//! `PreUpdate` has ticked the engine state and synced the camera.
// ---------------------------------------------------------------------------

use crate::components::{MapCamera, VectorEntity};
use crate::drape::DRAPE_RENDER_LAYER;
use crate::materials::{
    circle::CircleUniforms,
    fill::FillUniforms,
    fill_extrusion::FillExtrusionUniforms,
    heatmap::HeatmapUniforms,
    line::{LineUniforms, ATTRIBUTE_LINE_ARROW_DIRECTION_Z, ATTRIBUTE_LINE_DATA},
    symbol::SymbolUniforms,
    DrapeMaterial, VectorCircleMaterial, VectorFillExtrusionMaterial, VectorFillMaterial,
    VectorGenericMaterial, VectorHeatmapMaterial, VectorLineMaterial, VectorSymbolMaterial,
};
use crate::plugin::MapStateResource;
use crate::systems::frame_change_detection::FrameChangeDetection;
use bevy::camera::visibility::RenderLayers;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use glam::DVec3;
use rustial_engine::{VectorMeshData, VectorRenderMode};
use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// Per-batch sync state
// ---------------------------------------------------------------------------

fn quantise_origin(origin: DVec3) -> [i64; 3] {
    [
        (origin.x * 100.0) as i64,
        (origin.y * 100.0) as i64,
        (origin.z * 100.0) as i64,
    ]
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VectorBatchKey {
    layer_name: String,
    batch_index: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct VectorBatchFp {
    data_generation: u64,
    cache_fingerprint: u64,
    vertex_count: usize,
    index_count: usize,
    render_mode: u8,
    fill_opacity_bits: u32,
    draped: bool,
}

impl VectorBatchFp {
    fn from_mesh(mesh: &VectorMeshData, draped: bool) -> Self {
        Self {
            data_generation: mesh.data_generation,
            cache_fingerprint: mesh.cache_fingerprint,
            vertex_count: mesh.positions.len().max(mesh.circle_instances.len()),
            index_count: mesh.indices.len(),
            render_mode: mesh.render_mode as u8,
            fill_opacity_bits: mesh.fill_opacity.to_bits(),
            draped,
        }
    }
}

fn should_drape(mesh: &VectorMeshData, drape_enabled: bool) -> bool {
    let explicit_line_depth = mesh.render_mode == VectorRenderMode::Line
        && mesh.line_depth_policy != rustial_engine::OverlayDepthPolicy::DepthTest;
    let has_billboard_arrows =
        mesh.line_arrow_billboard && mesh.line_cap_joins.iter().any(|flag| *flag > 1.5);
    drape_enabled
        && mesh.render_mode.is_draped()
        && !explicit_line_depth
        && !has_billboard_arrows
        && mesh.line_dash_count == 0
}

/// Tracks live vector entities by layer batch key.
#[derive(Resource, Default)]
pub struct VectorSyncState {
    circle_material: Option<Handle<VectorCircleMaterial>>,
    entities: HashMap<VectorBatchKey, Entity>,
    fingerprints: HashMap<VectorBatchKey, VectorBatchFp>,
    /// Quantised camera origin from the previous sync.
    last_origin: [i64; 3],
    last_line_animation_time: Option<u32>,
    last_arrow_viewport: Option<[u32; 3]>,
}

fn batch_key(mesh: &VectorMeshData) -> VectorBatchKey {
    let layer_name = if mesh.layer_name.is_empty() {
        format!("vector_{}", mesh.batch_index)
    } else {
        mesh.layer_name.clone()
    };
    VectorBatchKey {
        layer_name,
        batch_index: mesh.batch_index,
    }
}

fn vector_entity(
    mesh: &VectorMeshData,
    key: &VectorBatchKey,
    spawn_origin: DVec3,
    draped: bool,
) -> VectorEntity {
    VectorEntity {
        layer_name: key.layer_name.clone(),
        batch_index: key.batch_index,
        data_generation: mesh.data_generation,
        spawn_origin,
        render_mode: mesh.render_mode,
        draped,
    }
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

/// Synchronise engine vector meshes to Bevy mesh entities.
///
/// See the [module-level documentation](self) for the full entity
/// lifecycle, coordinate pipeline, and rebuild strategy.
#[allow(clippy::too_many_arguments)]
pub fn sync_vectors(
    mut commands: Commands,
    state: Res<MapStateResource>,
    mut existing: Query<(Entity, &VectorEntity, &mut Transform)>,
    line_entities: Query<&MeshMaterial3d<VectorLineMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut generic_materials: ResMut<Assets<VectorGenericMaterial>>,
    mut fill_materials: ResMut<Assets<VectorFillMaterial>>,
    mut line_materials: ResMut<Assets<VectorLineMaterial>>,
    mut circle_materials: ResMut<Assets<VectorCircleMaterial>>,
    mut heatmap_materials: ResMut<Assets<VectorHeatmapMaterial>>,
    mut fe_materials: ResMut<Assets<VectorFillExtrusionMaterial>>,
    mut symbol_materials: ResMut<Assets<VectorSymbolMaterial>>,
    mut drape_materials: ResMut<Assets<DrapeMaterial>>,
    mut sync_state: ResMut<VectorSyncState>,
    detection: Res<FrameChangeDetection>,
    cameras: Query<&Camera, With<MapCamera>>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_vectors");
    let animation_time = state.0.line_animation_time();
    let animation_time_bits = animation_time as f32;
    let (viewport_width, viewport_height, pixel_ratio) = cameras
        .iter()
        .find_map(|camera| {
            let physical = camera.physical_viewport_size()?;
            let logical = camera.logical_viewport_size()?;
            Some((
                physical.x as f32,
                physical.y as f32,
                physical.y as f32 / logical.y.max(1.0),
            ))
        })
        .unwrap_or((1.0, 1.0, 1.0));
    let arrow_viewport = [
        viewport_width.to_bits(),
        viewport_height.to_bits(),
        pixel_ratio.to_bits(),
    ];
    if !detection.changed()
        && sync_state.last_line_animation_time == Some(animation_time_bits.to_bits())
        && sync_state.last_arrow_viewport == Some(arrow_viewport)
    {
        return;
    }
    let arrow_metrics_changed = sync_state.last_arrow_viewport != Some(arrow_viewport);
    sync_state.last_arrow_viewport = Some(arrow_viewport);
    let time_changed = sync_state.last_line_animation_time != Some(animation_time_bits.to_bits());
    if time_changed || arrow_metrics_changed {
        for material_handle in &line_entities {
            let Some(material) = line_materials.get(&material_handle.0) else {
                continue;
            };
            let animated = time_changed
                && material.uniforms.animation.x > 0.0
                && material.uniforms.animation.y != 0.0;
            let billboard = arrow_metrics_changed && material.uniforms.arrow.x > 0.5;
            if !animated && !billboard {
                continue;
            }
            let Some(mut material) = line_materials.get_mut(&material_handle.0) else {
                continue;
            };
            if animated {
                material.uniforms.animation.z = animation_time_bits;
            }
            if billboard {
                material.uniforms.arrow.z = viewport_width;
                material.uniforms.arrow.w = viewport_height;
                material.uniforms.arrow_viewport.x = pixel_ratio;
            }
        }
        sync_state.last_line_animation_time = Some(animation_time_bits.to_bits());
    }

    let camera_origin: DVec3 = state.0.scene_world_origin();
    let drape_enabled = state.0.frame_output().drape_enabled;
    let vector_data = state.0.vector_meshes();

    if vector_data.is_empty() {
        for (entity, _, _) in existing.iter() {
            commands.entity(entity).despawn();
        }
        sync_state.entities.clear();
        sync_state.fingerprints.clear();
        sync_state.last_origin = [0; 3];
        return;
    }

    let mut desired: HashMap<VectorBatchKey, VectorBatchFp> = HashMap::new();
    for vmesh in vector_data.iter() {
        let draped = should_drape(vmesh, drape_enabled);
        desired.insert(batch_key(vmesh), VectorBatchFp::from_mesh(vmesh, draped));
    }

    // Despawn removed or dirty batches.
    let stale_keys: Vec<VectorBatchKey> = sync_state
        .fingerprints
        .iter()
        .filter(|(key, fp)| desired.get(*key) != Some(*fp))
        .map(|(key, _)| key.clone())
        .collect();
    for key in &stale_keys {
        if let Some(entity) = sync_state.entities.remove(key) {
            commands.entity(entity).despawn();
        }
        sync_state.fingerprints.remove(key);
    }

    // Reposition survivors when the camera origin moved.
    let origin_key = quantise_origin(camera_origin);
    if origin_key != sync_state.last_origin {
        let live: HashSet<Entity> = sync_state.entities.values().copied().collect();
        for (entity, vec_entity, mut transform) in existing.iter_mut() {
            if !live.contains(&entity) {
                continue;
            }
            let offset = vec_entity.spawn_origin - camera_origin;
            let z_bias = if vec_entity.draped { 0.0 } else { 0.1 };
            transform.translation =
                Vec3::new(offset.x as f32, offset.y as f32, offset.z as f32 + z_bias);
        }
        sync_state.last_origin = origin_key;
    }

    // Spawn only missing batches.
    let mut spawned = 0usize;
    for (idx, vmesh) in vector_data.iter().enumerate() {
        let key = batch_key(vmesh);
        if sync_state.entities.contains_key(&key) {
            continue;
        }

        let has_renderable = match vmesh.render_mode {
            VectorRenderMode::Circle => !vmesh.circle_instances.is_empty(),
            VectorRenderMode::Heatmap => !vmesh.heatmap_points.is_empty(),
            _ => !vmesh.positions.is_empty() && !vmesh.indices.is_empty(),
        };
        if !has_renderable {
            log::trace!(
                "vector_sync: skipping degenerate mesh at index {} ({:?})",
                idx,
                vmesh.render_mode,
            );
            continue;
        }

        let draped = should_drape(vmesh, drape_enabled);
        let fp = VectorBatchFp::from_mesh(vmesh, draped);

        match vmesh.render_mode {
            VectorRenderMode::Fill => {
                let Some(build) =
                    rustial_engine::gpu_vertex::build_fill_vertices(vmesh, camera_origin)
                else {
                    continue;
                };

                let positions: Vec<[f32; 3]> = build.vertices.iter().map(|v| v.position).collect();
                let colors: Vec<[f32; 4]> = build.vertices.iter().map(|v| v.color).collect();
                let normals: Vec<[f32; 3]> = vec![[0.0, 0.0, 1.0]; positions.len()];
                let vertex_count = positions.len();
                let triangle_count = build.indices.len() / 3;

                let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
                mesh.insert_indices(Indices::U32(build.indices));

                let mesh_handle = meshes.add(mesh);
                let entity = if draped {
                    let material_handle = drape_materials.add(DrapeMaterial::default());
                    commands
                        .spawn((
                            Mesh3d(mesh_handle),
                            MeshMaterial3d(material_handle),
                            Transform::IDENTITY,
                            Visibility::default(),
                            RenderLayers::layer(DRAPE_RENDER_LAYER),
                            vector_entity(vmesh, &key, camera_origin, true),
                        ))
                        .id()
                } else {
                    let material_handle = fill_materials.add(VectorFillMaterial {
                        uniforms: FillUniforms::from_engine(
                            build.fill_translate,
                            build.fill_opacity,
                            build.fill_antialias,
                            build.outline_color,
                        ),
                    });
                    commands
                        .spawn((
                            Mesh3d(mesh_handle),
                            MeshMaterial3d(material_handle),
                            Transform::from_xyz(0.0, 0.0, 0.1),
                            Visibility::default(),
                            vector_entity(vmesh, &key, camera_origin, false),
                        ))
                        .id()
                };
                sync_state.entities.insert(key.clone(), entity);
                sync_state.fingerprints.insert(key.clone(), fp);
                spawned += 1;
                log::trace!(
                    "vector_sync: spawned Fill mesh idx {} ({} verts, {} tris, draped={})",
                    idx,
                    vertex_count,
                    triangle_count,
                    draped,
                );
            }
            VectorRenderMode::Line => {
                let Some(build) =
                    rustial_engine::gpu_vertex::build_line_vertices(vmesh, camera_origin)
                else {
                    continue;
                };

                let positions: Vec<[f32; 3]> = build.vertices.iter().map(|v| v.position).collect();
                let colors: Vec<[f32; 4]> = build.vertices.iter().map(|v| v.color).collect();
                let normals: Vec<[f32; 3]> = vec![[0.0, 0.0, 1.0]; positions.len()];
                let vertex_count = positions.len();
                let triangle_count = build.indices.len() / 3;

                let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
                if !draped {
                    // Dash/cap evaluation inputs for the line shader.
                    let line_data: Vec<[f32; 4]> = build
                        .vertices
                        .iter()
                        .map(|v| {
                            [
                                v.line_normal[0],
                                v.line_normal[1],
                                v.line_distance,
                                v.cap_join,
                            ]
                        })
                        .collect();
                    mesh.insert_attribute(ATTRIBUTE_LINE_DATA, line_data);
                    mesh.insert_attribute(
                        ATTRIBUTE_LINE_ARROW_DIRECTION_Z,
                        build
                            .vertices
                            .iter()
                            .map(|v| v.arrow_direction_z)
                            .collect::<Vec<_>>(),
                    );
                }
                mesh.insert_indices(Indices::U32(build.indices));

                let mesh_handle = meshes.add(mesh);
                let entity = if draped {
                    let material_handle = drape_materials.add(DrapeMaterial::default());
                    commands
                        .spawn((
                            Mesh3d(mesh_handle),
                            MeshMaterial3d(material_handle),
                            Transform::IDENTITY,
                            Visibility::default(),
                            RenderLayers::layer(DRAPE_RENDER_LAYER),
                            vector_entity(vmesh, &key, camera_origin, true),
                        ))
                        .id()
                } else {
                    let material_handle = line_materials.add(VectorLineMaterial {
                        uniforms: LineUniforms::from_engine(
                            vmesh,
                            state.0.line_animation_time(),
                            Vec2::new(viewport_width, viewport_height),
                            pixel_ratio,
                        ),
                        depth_policy: vmesh.line_depth_policy,
                    });
                    commands
                        .spawn((
                            Mesh3d(mesh_handle),
                            MeshMaterial3d(material_handle),
                            Transform::from_xyz(0.0, 0.0, 0.1),
                            Visibility::default(),
                            vector_entity(vmesh, &key, camera_origin, false),
                        ))
                        .id()
                };
                sync_state.entities.insert(key.clone(), entity);
                sync_state.fingerprints.insert(key.clone(), fp);
                spawned += 1;
                log::trace!(
                    "vector_sync: spawned Line mesh idx {} ({} verts, {} tris, draped={})",
                    idx,
                    vertex_count,
                    triangle_count,
                    draped,
                );
            }
            VectorRenderMode::Circle => {
                let Some(build) =
                    rustial_engine::gpu_vertex::build_circle_vertices(vmesh, camera_origin)
                else {
                    continue;
                };

                let positions: Vec<[f32; 3]> = build
                    .vertices
                    .iter()
                    .map(|v| {
                        let radius = v.params[0] + v.params[1];
                        [
                            v.position[0] + v.quad_offset[0] * radius,
                            v.position[1] + v.quad_offset[1] * radius,
                            v.position[2],
                        ]
                    })
                    .collect();
                let colors: Vec<[f32; 4]> = build.vertices.iter().map(|v| v.color).collect();
                let normals: Vec<[f32; 3]> = vec![[0.0, 0.0, 1.0]; positions.len()];
                let uvs: Vec<[f32; 2]> = build.vertices.iter().map(|v| v.quad_offset).collect();
                let vertex_count = positions.len();
                let triangle_count = build.indices.len() / 3;

                let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
                mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
                mesh.insert_indices(Indices::U32(build.indices));

                let mesh_handle = meshes.add(mesh);
                // Colour and radius are baked into the batch, not the material.
                let material_handle = sync_state
                    .circle_material
                    .get_or_insert_with(|| {
                        circle_materials.add(VectorCircleMaterial {
                            uniforms: CircleUniforms::default(),
                        })
                    })
                    .clone();

                let entity = commands
                    .spawn((
                        Mesh3d(mesh_handle),
                        MeshMaterial3d(material_handle),
                        Transform::from_xyz(0.0, 0.0, 0.1),
                        Visibility::default(),
                        vector_entity(vmesh, &key, camera_origin, false),
                    ))
                    .id();
                sync_state.entities.insert(key.clone(), entity);
                sync_state.fingerprints.insert(key.clone(), fp);
                spawned += 1;
                log::trace!(
                    "vector_sync: spawned Circle mesh idx {} ({} verts, {} tris)",
                    idx,
                    vertex_count,
                    triangle_count,
                );
            }
            VectorRenderMode::Heatmap => {
                let Some(build) =
                    rustial_engine::gpu_vertex::build_heatmap_vertices(vmesh, camera_origin)
                else {
                    continue;
                };

                let positions: Vec<[f32; 3]> = build
                    .vertices
                    .iter()
                    .map(|v| {
                        let radius = v.params[1];
                        [
                            v.position[0] + v.quad_offset[0] * radius,
                            v.position[1] + v.quad_offset[1] * radius,
                            v.position[2],
                        ]
                    })
                    .collect();
                let uvs: Vec<[f32; 2]> = build.vertices.iter().map(|v| v.quad_offset).collect();
                let colors: Vec<[f32; 4]> = build
                    .vertices
                    .iter()
                    .map(|v| {
                        let value = v.params[0] * v.params[2];
                        [value, value, value, value]
                    })
                    .collect();
                let normals: Vec<[f32; 3]> = vec![[0.0, 0.0, 1.0]; positions.len()];
                let vertex_count = positions.len();
                let triangle_count = build.indices.len() / 3;

                let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
                mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
                mesh.insert_indices(Indices::U32(build.indices));

                let mesh_handle = meshes.add(mesh);
                let material_handle = heatmap_materials.add(VectorHeatmapMaterial {
                    uniforms: HeatmapUniforms {
                        params: Vec4::new(build.intensity, 0.0, 0.0, 0.0),
                    },
                });

                let entity = commands
                    .spawn((
                        Mesh3d(mesh_handle),
                        MeshMaterial3d(material_handle),
                        Transform::from_xyz(0.0, 0.0, 0.1),
                        Visibility::default(),
                        vector_entity(vmesh, &key, camera_origin, false),
                    ))
                    .id();
                sync_state.entities.insert(key.clone(), entity);
                sync_state.fingerprints.insert(key.clone(), fp);
                spawned += 1;
                log::trace!(
                    "vector_sync: spawned Heatmap mesh idx {} ({} verts, {} tris)",
                    idx,
                    vertex_count,
                    triangle_count,
                );
            }
            VectorRenderMode::FillExtrusion => {
                let Some(build) =
                    rustial_engine::gpu_vertex::build_fill_extrusion_vertices(vmesh, camera_origin)
                else {
                    continue;
                };

                let positions: Vec<[f32; 3]> = build.vertices.iter().map(|v| v.position).collect();
                let normals: Vec<[f32; 3]> = build.vertices.iter().map(|v| v.normal).collect();
                let colors: Vec<[f32; 4]> = build.vertices.iter().map(|v| v.color).collect();
                let vertex_count = positions.len();
                let triangle_count = build.indices.len() / 3;

                let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
                mesh.insert_indices(Indices::U32(build.indices));

                let mesh_handle = meshes.add(mesh);
                let material_handle = fe_materials.add(VectorFillExtrusionMaterial {
                    uniforms: FillExtrusionUniforms {
                        params: Vec4::new(vmesh.fill_opacity, 0.0, 0.0, 0.0),
                        ..Default::default()
                    },
                });

                let entity = commands
                    .spawn((
                        Mesh3d(mesh_handle),
                        MeshMaterial3d(material_handle),
                        Transform::from_xyz(0.0, 0.0, 0.1),
                        Visibility::default(),
                        vector_entity(vmesh, &key, camera_origin, false),
                    ))
                    .id();
                sync_state.entities.insert(key.clone(), entity);
                sync_state.fingerprints.insert(key.clone(), fp);
                spawned += 1;
                log::trace!(
                    "vector_sync: spawned FillExtrusion mesh idx {} ({} verts, {} tris)",
                    idx,
                    vertex_count,
                    triangle_count,
                );
            }
            VectorRenderMode::Symbol => {
                let positions: Vec<[f32; 3]> = vmesh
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

                let vertex_count = positions.len();
                let normals: Vec<[f32; 3]> = vec![[0.0, 0.0, 1.0]; positions.len()];
                let colors: Vec<[f32; 4]> = if vmesh.colors.len() == positions.len() {
                    vmesh.colors.clone()
                } else {
                    vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]
                };
                let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
                mesh.insert_indices(Indices::U32(vmesh.indices.clone()));

                let mesh_handle = meshes.add(mesh);
                let material_handle = symbol_materials.add(VectorSymbolMaterial {
                    uniforms: SymbolUniforms::default(),
                });

                let entity = commands
                    .spawn((
                        Mesh3d(mesh_handle),
                        MeshMaterial3d(material_handle),
                        Transform::from_xyz(0.0, 0.0, 0.1),
                        Visibility::default(),
                        vector_entity(vmesh, &key, camera_origin, false),
                    ))
                    .id();
                sync_state.entities.insert(key.clone(), entity);
                sync_state.fingerprints.insert(key.clone(), fp);
                spawned += 1;
                log::trace!(
                    "vector_sync: spawned Symbol mesh idx {} ({} verts, {} tris)",
                    idx,
                    vertex_count,
                    vmesh.indices.len() / 3,
                );
            }
            _ => {
                // Generic vector meshes — drape when terrain is active.
                let positions: Vec<[f32; 3]> = vmesh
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

                let vertex_count = positions.len();
                let normals = if vmesh.has_normals() {
                    vmesh.normals.clone()
                } else {
                    compute_vertex_normals(&positions, &vmesh.indices)
                };
                let colors: Vec<[f32; 4]> = if vmesh.colors.len() == positions.len() {
                    vmesh.colors.clone()
                } else {
                    vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]
                };
                let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
                mesh.insert_indices(Indices::U32(vmesh.indices.clone()));

                let mesh_handle = meshes.add(mesh);
                let entity = if draped {
                    let material_handle = drape_materials.add(DrapeMaterial::default());
                    commands
                        .spawn((
                            Mesh3d(mesh_handle),
                            MeshMaterial3d(material_handle),
                            Transform::IDENTITY,
                            Visibility::default(),
                            RenderLayers::layer(DRAPE_RENDER_LAYER),
                            vector_entity(vmesh, &key, camera_origin, true),
                        ))
                        .id()
                } else {
                    let material_handle = generic_materials.add(VectorGenericMaterial {});
                    commands
                        .spawn((
                            Mesh3d(mesh_handle),
                            MeshMaterial3d(material_handle),
                            Transform::from_xyz(0.0, 0.0, 0.1),
                            Visibility::default(),
                            vector_entity(vmesh, &key, camera_origin, false),
                        ))
                        .id()
                };
                sync_state.entities.insert(key.clone(), entity);
                sync_state.fingerprints.insert(key.clone(), fp);
                spawned += 1;
                log::trace!(
                    "vector_sync: spawned generic ({:?}) mesh idx {} ({} verts, {} tris, draped={})",
                    vmesh.render_mode,
                    idx,
                    vertex_count,
                    vmesh.indices.len() / 3,
                    draped,
                );
            }
        }
    }

    if spawned > 0 {
        log::trace!("vector_sync: spawned {spawned} new batch(es)");
    }
    sync_state.last_origin = quantise_origin(camera_origin);
}

fn compute_vertex_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];

    for tri in indices.chunks_exact(3) {
        let ia = tri[0] as usize;
        let ib = tri[1] as usize;
        let ic = tri[2] as usize;

        if ia >= positions.len() || ib >= positions.len() || ic >= positions.len() {
            continue;
        }

        let a = Vec3::from_array(positions[ia]);
        let b = Vec3::from_array(positions[ib]);
        let c = Vec3::from_array(positions[ic]);
        let normal = (b - a).cross(c - a);

        if normal.length_squared() > 1e-12 {
            accum[ia] += normal;
            accum[ib] += normal;
            accum[ic] += normal;
        }
    }

    accum
        .into_iter()
        .map(|normal| {
            let normal = if normal.length_squared() > 1e-12 {
                normal.normalize()
            } else {
                Vec3::Z
            };
            [normal.x, normal.y, normal.z]
        })
        .collect()
}

#[cfg(test)]
mod route_line_tests {
    use super::*;

    #[test]
    fn line_depth_policy_bypasses_drape_material_when_explicit() {
        let depth_test = VectorMeshData {
            render_mode: VectorRenderMode::Line,
            ..VectorMeshData::default()
        };
        assert!(should_drape(&depth_test, true));
        let dashed = VectorMeshData {
            line_dash_count: 2,
            ..depth_test.clone()
        };
        assert!(!should_drape(&dashed, true));

        for policy in [
            rustial_engine::OverlayDepthPolicy::DepthTestWithBias,
            rustial_engine::OverlayDepthPolicy::AlwaysOnTop,
        ] {
            let line = VectorMeshData {
                render_mode: VectorRenderMode::Line,
                line_depth_policy: policy,
                ..VectorMeshData::default()
            };
            assert!(
                !should_drape(&line, true),
                "{policy:?} must reach VectorLineMaterial's depth pipeline"
            );
        }

        let configured_without_arrows = VectorMeshData {
            render_mode: VectorRenderMode::Line,
            line_arrow_billboard: true,
            ..VectorMeshData::default()
        };
        assert!(should_drape(&configured_without_arrows, true));

        let billboard_arrows = VectorMeshData {
            render_mode: VectorRenderMode::Line,
            line_arrow_billboard: true,
            line_cap_joins: vec![2.0, 2.0, 2.0],
            ..VectorMeshData::default()
        };
        assert!(!should_drape(&billboard_arrows, true));
    }

    #[test]
    fn line_batch_fingerprint_covers_depth_and_decorated_geometry() {
        let mut baseline = VectorMeshData {
            render_mode: VectorRenderMode::Line,
            ..VectorMeshData::default()
        };
        baseline.refresh_cache_fingerprint();
        let baseline_fp = VectorBatchFp::from_mesh(&baseline, false);

        let mut depth_changed = baseline.clone();
        depth_changed.line_depth_policy = rustial_engine::OverlayDepthPolicy::AlwaysOnTop;
        depth_changed.refresh_cache_fingerprint();
        assert_ne!(
            baseline_fp,
            VectorBatchFp::from_mesh(&depth_changed, false),
            "depth-only changes must respawn the line material"
        );

        let mut decorated = baseline.clone();
        decorated.positions.push([1.0, 0.0, 0.0]);
        decorated.colors.push([1.0, 1.0, 1.0, 1.0]);
        decorated.refresh_cache_fingerprint();
        assert_ne!(
            baseline_fp,
            VectorBatchFp::from_mesh(&decorated, false),
            "casing/arrow mesh changes must invalidate cached line batches"
        );
    }
}
