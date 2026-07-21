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
//! Vector entities use a **fingerprint-based rebuild** strategy:
//!
//! 1. **Data gone** -- if the engine's `vector_meshes` is empty, all
//!    existing [`VectorEntity`] entities are despawned.
//! 2. **Fingerprint changed** -- if the vector data fingerprint (count
//!    plus per-layer vertex/index sizes) differs from the cached value,
//!    all old entities are despawned and new ones are spawned.
//! 3. **Fingerprint stable** -- only [`Transform`] translations are
//!    updated (camera-relative repositioning) without re-creating
//!    meshes or materials.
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
//! [`VectorMeshData`] carries per-vertex colours in linear RGBA.  When
//! at least one colour is present, the material's `base_color` is set
//! from the **first** vertex colour (uniform across the mesh).  The
//! vector pipeline does not yet use `Mesh::ATTRIBUTE_COLOR` because
//! Bevy's `StandardMaterial` does not blend per-vertex colour with the
//! base texture by default.  A custom shader or `MaterialExtension`
//! could be added in the future for full per-vertex colour support.
//!
//! ## Material
//!
//! Each entity uses an unlit [`StandardMaterial`] with
//! [`AlphaMode::Blend`] so that semi-transparent vector fills render
//! correctly.  The material is created at spawn time and is not
//! updated on subsequent frames.
//!
//! ## Scheduling
//!
//! Registered in [`Update`](bevy::prelude::Update) -- after
//! `PreUpdate` has ticked the engine state and synced the camera.
// ---------------------------------------------------------------------------

use crate::components::VectorEntity;
use crate::materials::{
    circle::CircleUniforms, fill::FillUniforms, fill_extrusion::FillExtrusionUniforms,
    heatmap::HeatmapUniforms, line::LineUniforms, symbol::SymbolUniforms, VectorCircleMaterial,
    VectorFillExtrusionMaterial, VectorFillMaterial, VectorHeatmapMaterial, VectorLineMaterial,
    VectorSymbolMaterial,
};
use crate::plugin::MapStateResource;
use crate::systems::frame_change_detection::{frame_unchanged, FrameChangeDetection};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use glam::DVec3;
use rustial_engine::{VectorMeshData, VectorRenderMode};

// ---------------------------------------------------------------------------
// Fingerprint cache
// ---------------------------------------------------------------------------

fn quantise_origin(origin: DVec3) -> [i64; 3] {
    [
        (origin.x * 100.0) as i64,
        (origin.y * 100.0) as i64,
        (origin.z * 100.0) as i64,
    ]
}

/// Fingerprint of the current vector mesh data set.
///
/// When the fingerprint is unchanged between frames the sync system
/// takes the cheap reposition-only path instead of rebuilding all
/// entities.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct VectorFingerprint {
    /// Per-layer `(vertex_count, index_count, render_mode, fill_opacity_bits)`.
    layers: Vec<(usize, usize, u8, u32)>,
}

impl VectorFingerprint {
    fn from_meshes(meshes: &[VectorMeshData]) -> Self {
        Self {
            layers: meshes
                .iter()
                .map(|m| {
                    (
                        m.positions.len(),
                        m.indices.len(),
                        m.render_mode as u8,
                        m.fill_opacity.to_bits(),
                    )
                })
                .collect(),
        }
    }
}

/// Tracks the last-spawned vector fingerprint so steady-state frames
/// can skip the rebuild entirely.
#[derive(Resource, Default)]
pub struct VectorSyncState {
    fingerprint: VectorFingerprint,
    entity_count: usize,
    /// Quantised camera origin from the previous sync.
    last_origin: [i64; 3],
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

/// Synchronise engine vector meshes to Bevy mesh entities.
///
/// See the [module-level documentation](self) for the full entity
/// lifecycle, coordinate pipeline, and rebuild strategy.
pub fn sync_vectors(
    mut commands: Commands,
    state: Res<MapStateResource>,
    mut existing: Query<(Entity, &VectorEntity, &mut Transform)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut fill_materials: ResMut<Assets<VectorFillMaterial>>,
    mut line_materials: ResMut<Assets<VectorLineMaterial>>,
    mut circle_materials: ResMut<Assets<VectorCircleMaterial>>,
    mut heatmap_materials: ResMut<Assets<VectorHeatmapMaterial>>,
    mut fe_materials: ResMut<Assets<VectorFillExtrusionMaterial>>,
    mut symbol_materials: ResMut<Assets<VectorSymbolMaterial>>,
    mut sync_state: ResMut<VectorSyncState>,
    detection: Res<FrameChangeDetection>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_vectors");
    // Whole-frame skip: if nothing in the engine changed, vector sync
    // has no work to do.
    if frame_unchanged(&detection, &state.0) {
        return;
    }

    let camera_origin: DVec3 = state.0.scene_world_origin();
    let vector_data = &state.0.vector_meshes();

    // -----------------------------------------------------------------
    // Fast path: no vector data -- despawn everything and return.
    // -----------------------------------------------------------------
    if vector_data.is_empty() {
        for (entity, _, _) in existing.iter() {
            commands.entity(entity).despawn();
            log::trace!("vector_sync: despawned (vector data empty)");
        }
        sync_state.fingerprint = VectorFingerprint::default();
        sync_state.entity_count = 0;
        sync_state.last_origin = [0; 3];
        return;
    }

    // -----------------------------------------------------------------
    // Stable path: fingerprint matches -- reposition only.
    //
    // The mesh vertices were baked relative to `spawn_origin`.  To
    // keep the entity at the correct world position when the camera
    // has since moved to `camera_origin`, we set:
    //
    //   Transform.translation = spawn_origin - camera_origin
    //
    // so that  vertex_world = vertex_mesh + translation
    //        = (world - spawn_origin) + (spawn_origin - camera_origin)
    //        = world - camera_origin
    // -----------------------------------------------------------------
    let new_fingerprint = VectorFingerprint::from_meshes(vector_data);
    if new_fingerprint == sync_state.fingerprint && sync_state.entity_count == vector_data.len() {
        let origin_key = quantise_origin(camera_origin);
        if origin_key == sync_state.last_origin {
            return;
        }

        for (_, vec_entity, mut transform) in existing.iter_mut() {
            let offset = vec_entity.spawn_origin - camera_origin;
            // Add a small Z offset to ensure vectors render cleanly above tiles.
            transform.translation =
                Vec3::new(offset.x as f32, offset.y as f32, offset.z as f32 + 0.1);
        }

        sync_state.last_origin = origin_key;
        return;
    }

    // -----------------------------------------------------------------
    // Structural change: fingerprint mismatch -- full despawn + respawn.
    // -----------------------------------------------------------------
    for (entity, _, _) in existing.iter() {
        commands.entity(entity).despawn();
        log::trace!("vector_sync: despawned (structural change)");
    }

    // -----------------------------------------------------------------
    // Spawn new vector mesh entities.
    //
    // For each kind, the engine `gpu_vertex` builder is the **single
    // source of truth** for camera-relative vertex packing -- the
    // exact same code that the WGPU renderer's `build_*_batch`
    // delegates to.  Bevy then takes the engine vertex output and
    // hydrates a `Mesh` with the appropriate attributes.
    // -----------------------------------------------------------------
    let mut spawned = 0usize;
    for (idx, vmesh) in vector_data.iter().enumerate() {
        // Guard: skip degenerate meshes with no renderable geometry.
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

        // Dispatch per render mode. Every non-generic mode uses a dedicated
        // `crate::materials::*` material path.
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
                let material_handle = fill_materials.add(VectorFillMaterial {
                    uniforms: FillUniforms::from_engine(
                        build.fill_translate,
                        build.fill_opacity,
                        build.fill_antialias,
                        build.outline_color,
                    ),
                });

                commands.spawn((
                    Mesh3d(mesh_handle),
                    MeshMaterial3d(material_handle),
                    Transform::from_xyz(0.0, 0.0, 0.1),
                    Visibility::default(),
                    VectorEntity {
                        layer_name: format!("vector_{idx}"),
                        spawn_origin: camera_origin,
                        render_mode: vmesh.render_mode,
                    },
                ));

                spawned += 1;
                log::trace!(
                    "vector_sync: spawned Fill mesh idx {} ({} verts, {} tris)",
                    idx,
                    vertex_count,
                    triangle_count,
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
                mesh.insert_indices(Indices::U32(build.indices));

                let mesh_handle = meshes.add(mesh);
                let material_handle = line_materials.add(VectorLineMaterial {
                    uniforms: LineUniforms::from_engine(build.line_params),
                });

                commands.spawn((
                    Mesh3d(mesh_handle),
                    MeshMaterial3d(material_handle),
                    Transform::from_xyz(0.0, 0.0, 0.1),
                    Visibility::default(),
                    VectorEntity {
                        layer_name: format!("vector_{idx}"),
                        spawn_origin: camera_origin,
                        render_mode: vmesh.render_mode,
                    },
                ));

                spawned += 1;
                log::trace!(
                    "vector_sync: spawned Line mesh idx {} ({} verts, {} tris)",
                    idx,
                    vertex_count,
                    triangle_count,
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
                let material_handle = circle_materials.add(VectorCircleMaterial {
                    uniforms: CircleUniforms::default(),
                });

                commands.spawn((
                    Mesh3d(mesh_handle),
                    MeshMaterial3d(material_handle),
                    Transform::from_xyz(0.0, 0.0, 0.1),
                    Visibility::default(),
                    VectorEntity {
                        layer_name: format!("vector_{idx}"),
                        spawn_origin: camera_origin,
                        render_mode: vmesh.render_mode,
                    },
                ));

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

                commands.spawn((
                    Mesh3d(mesh_handle),
                    MeshMaterial3d(material_handle),
                    Transform::from_xyz(0.0, 0.0, 0.1),
                    Visibility::default(),
                    VectorEntity {
                        layer_name: format!("vector_{idx}"),
                        spawn_origin: camera_origin,
                        render_mode: vmesh.render_mode,
                    },
                ));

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

                commands.spawn((
                    Mesh3d(mesh_handle),
                    MeshMaterial3d(material_handle),
                    Transform::from_xyz(0.0, 0.0, 0.1),
                    Visibility::default(),
                    VectorEntity {
                        layer_name: format!("vector_{idx}"),
                        spawn_origin: camera_origin,
                        render_mode: vmesh.render_mode,
                    },
                ));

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

                commands.spawn((
                    Mesh3d(mesh_handle),
                    MeshMaterial3d(material_handle),
                    Transform::from_xyz(0.0, 0.0, 0.1),
                    Visibility::default(),
                    VectorEntity {
                        layer_name: format!("vector_{idx}"),
                        spawn_origin: camera_origin,
                        render_mode: vmesh.render_mode,
                    },
                ));

                spawned += 1;
                log::trace!(
                    "vector_sync: spawned Symbol mesh idx {} ({} verts, {} tris)",
                    idx,
                    vertex_count,
                    vmesh.indices.len() / 3,
                );
            }
            _ => {
                // Generic vector meshes use a shared material path.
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
                let material_handle = material_for_mode(vmesh, &mut materials);

                commands.spawn((
                    Mesh3d(mesh_handle),
                    MeshMaterial3d(material_handle),
                    Transform::from_xyz(0.0, 0.0, 0.1),
                    Visibility::default(),
                    VectorEntity {
                        layer_name: format!("vector_{idx}"),
                        spawn_origin: camera_origin,
                        render_mode: vmesh.render_mode,
                    },
                ));

                spawned += 1;
                log::trace!(
                    "vector_sync: spawned generic ({:?}) mesh idx {} ({} verts, {} tris)",
                    vmesh.render_mode,
                    idx,
                    vertex_count,
                    vmesh.indices.len() / 3,
                );
            }
        }
    }

    sync_state.fingerprint = new_fingerprint;
    sync_state.entity_count = spawned;
    sync_state.last_origin = quantise_origin(camera_origin);
}

// ---------------------------------------------------------------------------
// Mode-specific material factory
// ---------------------------------------------------------------------------

/// Create a Bevy [`StandardMaterial`] tuned for the given
/// [`VectorRenderMode`].
///
/// | Mode            | Lighting | Blend       | Notes |
/// |-----------------|----------|-------------|-------|
/// | Generic         | unlit    | alpha blend | flat 2-D geometry |
fn material_for_mode(
    vmesh: &VectorMeshData,
    materials: &mut Assets<StandardMaterial>,
) -> Handle<StandardMaterial> {
    let _ = vmesh;
    materials.add(StandardMaterial {
        base_color: Color::WHITE,
        alpha_mode: AlphaMode::Blend,
        double_sided: true,
        depth_bias: 1000.0,
        perceptual_roughness: 0.95,
        unlit: true,
        ..Default::default()
    })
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
