//! Synchronise marker visualization overlays to Bevy ECS.

use crate::components::{MapCamera, MapMarkerEntity};
use crate::materials::MapMarkerMaterial;
use crate::plugin::MapStateResource;
use crate::systems::frame_change_detection::{frame_unchanged, FrameChangeDetection};
use crate::systems::visualization_sync_stats::VisualizationSyncStats;
use crate::systems::visualization_visibility::markers_intersect_scene_viewport;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use rustial_engine::{
    CameraProjection, LayerId, MapMarkerInstance, MarkerAlignment, MarkerGlyph, MarkerSizeMode,
    OverlayDepthPolicy, VisualizationOverlay,
};
use std::collections::{HashMap, HashSet};

/// Shared mesh/material cache for marker entities.
#[derive(Resource, Default)]
pub struct CachedMarkerAssets {
    meshes: HashMap<MarkerMeshKey, Handle<Mesh>>,
    materials: HashMap<MarkerMaterialKey, Handle<MapMarkerMaterial>>,
}

/// Retained sync statistics for marker overlays.
#[derive(Resource, Default)]
pub struct MarkerSyncState {
    /// Cumulative sync activity.
    pub stats: VisualizationSyncStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MarkerMeshKey {
    Circle,
    Square,
    Diamond,
}

impl From<&MarkerGlyph> for MarkerMeshKey {
    fn from(glyph: &MarkerGlyph) -> Self {
        match glyph {
            MarkerGlyph::Circle => Self::Circle,
            MarkerGlyph::Square => Self::Square,
            MarkerGlyph::Diamond => Self::Diamond,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MarkerMaterialKey {
    color: [u32; 4],
    depth_policy: u8,
}

impl MarkerMaterialKey {
    fn new(color: [f32; 4], depth_policy: OverlayDepthPolicy) -> Self {
        Self {
            color: [
                color[0].to_bits(),
                color[1].to_bits(),
                color[2].to_bits(),
                color[3].to_bits(),
            ],
            depth_policy: depth_policy_key(depth_policy),
        }
    }
}

/// Synchronise `VisualizationOverlay::Markers` items into Bevy entities.
#[allow(clippy::too_many_arguments)]
pub fn sync_markers(
    mut commands: Commands,
    state: Res<MapStateResource>,
    existing: Query<(Entity, &MapMarkerEntity)>,
    camera: Query<&Transform, With<MapCamera>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<MapMarkerMaterial>>,
    mut cache: ResMut<CachedMarkerAssets>,
    mut sync_state: ResMut<MarkerSyncState>,
    detection: Res<FrameChangeDetection>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_markers");
    if frame_unchanged(&detection, &state.0) {
        sync_state.stats.skipped_frames += 1;
        return;
    }

    let frame = state.0.frame_output();
    let overlays: Vec<_> = frame
        .visualization
        .iter()
        .filter_map(|overlay| match overlay {
            VisualizationOverlay::Markers { layer_id, markers } => Some((*layer_id, markers)),
            _ => None,
        })
        .collect();

    if overlays.is_empty() {
        for (entity, _) in &existing {
            commands.entity(entity).despawn();
            sync_state.stats.despawned_entities += 1;
        }
        return;
    }

    let camera_origin = state.0.scene_world_origin();
    let camera_rotation = camera.iter().next().map(|transform| transform.rotation);
    let visible_overlay_ids: HashSet<LayerId> = overlays
        .iter()
        .filter_map(|(layer_id, markers)| {
            markers_intersect_scene_viewport(markers, &state.0, camera_origin).then_some(*layer_id)
        })
        .collect();
    let mut existing_map = HashMap::new();

    for (entity, marker) in &existing {
        existing_map.insert((marker.layer_id, marker.marker_index), (entity, marker));
    }

    for (layer_id, markers) in overlays {
        if !visible_overlay_ids.contains(&layer_id) {
            continue;
        }
        for (marker_index, marker) in markers.markers.iter().enumerate() {
            if let Err(reason) = validate_marker(marker) {
                log::warn!(
                    target: "rustial::markers",
                    "marker layer={layer_id:?} index={marker_index} skipped: {reason}"
                );
                continue;
            }

            let key = (layer_id, marker_index);
            let mesh_handle = cached_mesh_handle(&mut meshes, &mut cache, &marker.glyph);
            let material_handle = cached_material_handle(
                &mut materials,
                &mut cache,
                marker.color,
                marker.depth_policy,
            );
            let transform =
                build_marker_transform(marker, &state.0, camera_origin, camera_rotation);

            if let Some((entity, current)) = existing_map.remove(&key) {
                if current.depth_policy != marker.depth_policy || current.glyph != marker.glyph {
                    commands.entity(entity).despawn();
                    spawn_marker_entity(
                        &mut commands,
                        mesh_handle,
                        material_handle,
                        transform,
                        layer_id,
                        marker_index,
                        marker,
                    );
                    sync_state.stats.despawned_entities += 1;
                    sync_state.stats.spawned_entities += 1;
                } else {
                    commands.entity(entity).insert((
                        Mesh3d(mesh_handle),
                        MeshMaterial3d(material_handle),
                        transform,
                        Visibility::Visible,
                    ));
                    sync_state.stats.updated_entities += 1;
                }
            } else {
                spawn_marker_entity(
                    &mut commands,
                    mesh_handle,
                    material_handle,
                    transform,
                    layer_id,
                    marker_index,
                    marker,
                );
                sync_state.stats.spawned_entities += 1;
            }
        }
    }

    for ((layer_id, _), (entity, _)) in existing_map {
        if visible_overlay_ids.contains(&layer_id) {
            commands.entity(entity).despawn();
            sync_state.stats.despawned_entities += 1;
        } else {
            commands.entity(entity).insert(Visibility::Hidden);
            sync_state.stats.hidden_entities += 1;
        }
    }
}

fn spawn_marker_entity(
    commands: &mut Commands,
    mesh_handle: Handle<Mesh>,
    material_handle: Handle<MapMarkerMaterial>,
    transform: Transform,
    layer_id: LayerId,
    marker_index: usize,
    marker: &MapMarkerInstance,
) {
    commands.spawn((
        Mesh3d(mesh_handle),
        MeshMaterial3d(material_handle),
        transform,
        Visibility::Visible,
        MapMarkerEntity {
            layer_id,
            marker_index,
            depth_policy: marker.depth_policy,
            glyph: marker.glyph.clone(),
        },
    ));
}

fn cached_mesh_handle(
    meshes: &mut Assets<Mesh>,
    cache: &mut CachedMarkerAssets,
    glyph: &MarkerGlyph,
) -> Handle<Mesh> {
    let key = MarkerMeshKey::from(glyph);
    if let Some(handle) = cache.meshes.get(&key) {
        return handle.clone();
    }
    let handle = meshes.add(build_marker_mesh(key));
    cache.meshes.insert(key, handle.clone());
    handle
}

fn cached_material_handle(
    materials: &mut Assets<MapMarkerMaterial>,
    cache: &mut CachedMarkerAssets,
    color: [f32; 4],
    depth_policy: OverlayDepthPolicy,
) -> Handle<MapMarkerMaterial> {
    let key = MarkerMaterialKey::new(color, depth_policy);
    if let Some(handle) = cache.materials.get(&key) {
        return handle.clone();
    }
    let handle = materials.add(MapMarkerMaterial::new(color, depth_policy));
    cache.materials.insert(key, handle.clone());
    handle
}

fn build_marker_transform(
    marker: &MapMarkerInstance,
    state: &rustial_engine::MapState,
    camera_origin: glam::DVec3,
    camera_rotation: Option<Quat>,
) -> Transform {
    let projected = state.camera().projection().project(&marker.position);
    let z = resolve_marker_altitude(marker, state) + marker.clearance_meters;
    let (width, height) = resolve_marker_size(marker.size, state.camera().meters_per_pixel());
    Transform {
        translation: Vec3::new(
            (projected.position.x - camera_origin.x) as f32,
            (projected.position.y - camera_origin.y) as f32,
            (z - camera_origin.z) as f32,
        ),
        rotation: marker_rotation(
            marker,
            state.camera().projection(),
            projected.position,
            camera_rotation,
        ),
        scale: Vec3::new(width as f32, height as f32, 1.0),
    }
}

fn marker_rotation(
    marker: &MapMarkerInstance,
    projection: CameraProjection,
    projected_position: glam::DVec3,
    camera_rotation: Option<Quat>,
) -> Quat {
    match marker.alignment {
        MarkerAlignment::ScreenAligned => camera_rotation.unwrap_or(Quat::IDENTITY),
        MarkerAlignment::LocalUp => {
            let up = local_up(projection, projected_position);
            Quat::from_rotation_arc(Vec3::Z, up)
        }
    }
}

fn local_up(projection: CameraProjection, projected_position: glam::DVec3) -> Vec3 {
    match projection {
        CameraProjection::Globe => {
            let candidate = Vec3::new(
                projected_position.x as f32,
                projected_position.y as f32,
                projected_position.z as f32,
            );
            if candidate.length_squared() > 1.0 {
                candidate.normalize()
            } else {
                Vec3::Z
            }
        }
        CameraProjection::WebMercator
        | CameraProjection::Equirectangular
        | CameraProjection::VerticalPerspective { .. } => Vec3::Z,
    }
}

fn resolve_marker_size(size: MarkerSizeMode, meters_per_pixel: f64) -> (f64, f64) {
    match size {
        MarkerSizeMode::Meters { width, height } => (width, height),
        MarkerSizeMode::Pixels { width, height } => (
            width as f64 * meters_per_pixel,
            height as f64 * meters_per_pixel,
        ),
        MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => (
            (pixels_width as f64 * meters_per_pixel).max(min_width_meters),
            (pixels_height as f64 * meters_per_pixel).max(min_height_meters),
        ),
    }
}

fn resolve_marker_altitude(marker: &MapMarkerInstance, state: &rustial_engine::MapState) -> f64 {
    let terrain = state.elevation_at(&marker.position).unwrap_or(0.0);
    match marker.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + marker.position.alt,
        rustial_engine::AltitudeMode::Absolute => marker.position.alt,
    }
}

fn validate_marker(marker: &MapMarkerInstance) -> Result<(), &'static str> {
    if !marker.position.lat.is_finite()
        || !marker.position.lon.is_finite()
        || !marker.position.alt.is_finite()
    {
        return Err("position contains a non-finite coordinate");
    }
    if !marker.clearance_meters.is_finite() {
        return Err("clearance is not finite");
    }
    if marker.color.iter().any(|component| !component.is_finite()) {
        return Err("color contains a non-finite component");
    }
    match marker.size {
        MarkerSizeMode::Meters { width, height } => validate_positive_pair(width, height),
        MarkerSizeMode::Pixels { width, height } => {
            validate_positive_pair(width as f64, height as f64)
        }
        MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => validate_positive_pair(pixels_width as f64, pixels_height as f64)
            .and_then(|_| validate_positive_pair(min_width_meters, min_height_meters)),
    }
}

fn validate_positive_pair(width: f64, height: f64) -> Result<(), &'static str> {
    if !width.is_finite() || !height.is_finite() {
        return Err("size contains a non-finite component");
    }
    if width <= 0.0 || height <= 0.0 {
        return Err("size must be positive");
    }
    Ok(())
}

fn depth_policy_key(depth_policy: OverlayDepthPolicy) -> u8 {
    match depth_policy {
        OverlayDepthPolicy::DepthTest => 0,
        OverlayDepthPolicy::DepthTestWithBias => 1,
        OverlayDepthPolicy::AlwaysOnTop => 2,
    }
}

fn build_marker_mesh(key: MarkerMeshKey) -> Mesh {
    match key {
        MarkerMeshKey::Circle => build_circle_mesh(32),
        MarkerMeshKey::Square => build_polygon_mesh(&[
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ]),
        MarkerMeshKey::Diamond => build_polygon_mesh(&[
            [0.0, -0.5, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [-0.5, 0.0, 0.0],
        ]),
    }
}

fn build_polygon_mesh(points: &[[f32; 3]]) -> Mesh {
    let mut indices = Vec::with_capacity((points.len() - 2) * 3);
    for index in 1..(points.len() - 1) {
        indices.extend_from_slice(&[0, index as u32, index as u32 + 1]);
    }
    let normals = vec![[0.0, 0.0, 1.0]; points.len()];
    let uvs = points
        .iter()
        .map(|point| [point[0] + 0.5, point[1] + 0.5])
        .collect::<Vec<_>>();
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, points.to_vec());
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn build_circle_mesh(segments: usize) -> Mesh {
    let mut positions = Vec::with_capacity(segments + 1);
    let mut uvs = Vec::with_capacity(segments + 1);
    let mut indices = Vec::with_capacity(segments * 3);
    positions.push([0.0, 0.0, 0.0]);
    uvs.push([0.5, 0.5]);
    for index in 0..segments {
        let angle = index as f32 / segments as f32 * std::f32::consts::TAU;
        let (sin, cos) = angle.sin_cos();
        let x = cos * 0.5;
        let y = sin * 0.5;
        positions.push([x, y, 0.0]);
        uvs.push([x + 0.5, y + 0.5]);
    }
    for index in 1..=segments {
        let next = if index == segments { 1 } else { index + 1 };
        indices.extend_from_slice(&[0, index as u32, next as u32]);
    }
    let normals = vec![[0.0, 0.0, 1.0]; positions.len()];
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::RustialBevyPlugin;
    use rustial_engine::{GeoCoord, MapMarkerInstanceSet};

    fn test_app() -> App {
        let mut app = App::new();
        app.add_plugins(bevy::app::TaskPoolPlugin::default());
        app.add_plugins(bevy::time::TimePlugin);
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<MapMarkerMaterial>>();
        app.init_resource::<Assets<Image>>();
        app.add_plugins(RustialBevyPlugin);
        app
    }

    #[test]
    fn marker_sync_spawns_marker_entities() {
        let mut app = test_app();
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_markers(
                "markers",
                MapMarkerInstanceSet::new(vec![
                    rustial_engine::MapMarkerInstance::from_geo_pixels(
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        24.0,
                        24.0,
                    )
                    .with_glyph(MarkerGlyph::Circle)
                    .with_depth_policy(OverlayDepthPolicy::AlwaysOnTop),
                ]),
            );
        }

        app.update();
        app.update();

        let count = {
            let world = app.world_mut();
            world.query::<&MapMarkerEntity>().iter(world).count()
        };
        assert_eq!(count, 1);
    }

    #[test]
    fn marker_sync_spawns_with_async_pipeline_active() {
        // The bevy renderer enables an async data pipeline whenever a
        // `RenderPlugin` is present (i.e. in every real app). On that path
        // `update_heavy_layers` is not run, so the engine must still collect
        // host-driven visualization overlays each frame; otherwise markers
        // added via `set_markers` never reach `frame_output()` and never
        // spawn. This reproduces that scenario headlessly.
        // Use a real-world location far from the projection origin so the
        // scene-viewport visibility gate is actually exercised. At (0,0) the
        // origin-relative and absolute coordinate spaces coincide and the gate
        // passes trivially, masking origin-handling bugs.
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut app = test_app();
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_task_pool(std::sync::Arc::new(
                rustial_engine::BoundedThreadDataTaskPool::new(2),
            ));
            assert!(state.0.has_async_pipeline());
            state.0.set_viewport(800, 600);
            state.0.set_camera_target(here);
            state.0.set_markers(
                "markers",
                MapMarkerInstanceSet::new(vec![
                    rustial_engine::MapMarkerInstance::from_geo_pixels(here, 24.0, 24.0)
                        .with_glyph(MarkerGlyph::Circle)
                        .with_depth_policy(OverlayDepthPolicy::AlwaysOnTop),
                ]),
            );
        }

        app.update();
        app.update();

        let count = {
            let world = app.world_mut();
            world.query::<&MapMarkerEntity>().iter(world).count()
        };
        assert_eq!(
            count, 1,
            "markers must spawn while the async data pipeline is active"
        );
    }

    #[test]
    fn hybrid_size_uses_pixel_size_until_minimum() {
        let size = MarkerSizeMode::hybrid(10.0, 12.0, 50.0, 4.0);
        assert_eq!(resolve_marker_size(size, 2.0), (50.0, 24.0));
    }

    #[test]
    fn local_up_is_planar_for_stable_projections() {
        let projected = CameraProjection::WebMercator
            .project(&GeoCoord::from_lat_lon(51.5, -0.12))
            .position;

        assert_eq!(local_up(CameraProjection::WebMercator, projected), Vec3::Z);
        assert_eq!(
            local_up(CameraProjection::Equirectangular, projected),
            Vec3::Z
        );
    }

    #[test]
    fn local_up_uses_position_normal_for_globe() {
        let projected = CameraProjection::Globe
            .project(&GeoCoord::from_lat_lon(51.5, -0.12))
            .position;
        let up = local_up(CameraProjection::Globe, projected);

        assert!((up.length() - 1.0).abs() < 1e-5);
        assert!(up.z > 0.5);
    }

    #[test]
    fn material_cache_separates_depth_policies() {
        assert_ne!(
            MarkerMaterialKey::new([1.0, 1.0, 1.0, 1.0], OverlayDepthPolicy::DepthTest),
            MarkerMaterialKey::new([1.0, 1.0, 1.0, 1.0], OverlayDepthPolicy::AlwaysOnTop)
        );
    }
}
