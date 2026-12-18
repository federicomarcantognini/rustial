//! Synchronise construction grid overlays to Bevy ECS.
//!
//! Each grid is one unit-quad entity whose material uniform places it under
//! the eye. Placement follows the exact camera, so this system runs every
//! frame and writes a material only when its uniforms change.

use crate::materials::construction_grid::{ConstructionGridMaterial, ConstructionGridUniforms};
use crate::plugin::MapStateResource;
use crate::systems::visualization_sync_stats::VisualizationSyncStats;
use crate::MapCamera;
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use rustial_engine::{LayerId, VisualizationOverlay};
use std::collections::HashMap;

/// Marks the entity drawing one construction grid layer.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstructionGridEntity {
    /// Engine layer drawn by this entity.
    pub layer_id: LayerId,
}

/// Retained sync state for construction grid overlays.
#[derive(Resource, Default)]
pub struct ConstructionGridSyncState {
    quad: Option<Handle<Mesh>>,
    /// Cumulative sync activity; `skipped_frames` counts unchanged grids.
    pub stats: VisualizationSyncStats,
}

/// Synchronise `VisualizationOverlay::ConstructionGrid` items into Bevy entities.
pub fn sync_construction_grids(
    mut commands: Commands,
    state: Res<MapStateResource>,
    cameras: Query<&Camera, With<MapCamera>>,
    existing: Query<(
        Entity,
        &ConstructionGridEntity,
        &MeshMaterial3d<ConstructionGridMaterial>,
    )>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<ConstructionGridMaterial>>,
    mut sync_state: ResMut<ConstructionGridSyncState>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_construction_grids");
    let frame = state.0.frame_output();
    // Shader line widths and spacing thresholds are in engine viewport
    // pixels; the framebuffer may be denser (HiDPI).
    let pixel_ratio = cameras
        .iter()
        .find_map(Camera::physical_viewport_size)
        .map(|size| size.y as f32 / state.0.camera().viewport_height().max(1) as f32)
        .unwrap_or(1.0);
    let mut desired: HashMap<LayerId, ConstructionGridMaterial> = HashMap::new();
    for overlay in frame.visualization.iter() {
        let VisualizationOverlay::ConstructionGrid {
            layer_id,
            grid,
            opacity,
        } = overlay
        else {
            continue;
        };
        match state.0.construction_grid_placement(grid) {
            Ok(placement) => {
                let params = placement.shader_params(grid, *opacity, pixel_ratio);
                desired.insert(
                    *layer_id,
                    ConstructionGridMaterial {
                        uniforms: ConstructionGridUniforms::from_params(params),
                        depth_policy: grid.depth,
                    },
                );
            }
            Err(error) => log::debug!("construction grid {layer_id} not drawn: {error}"),
        }
    }

    for (entity, grid_entity, material_handle) in &existing {
        let Some(next) = desired.remove(&grid_entity.layer_id) else {
            commands.entity(entity).despawn();
            sync_state.stats.despawned_entities += 1;
            continue;
        };
        let unchanged = materials.get(&material_handle.0).is_some_and(|current| {
            current.uniforms == next.uniforms && current.depth_policy == next.depth_policy
        });
        if unchanged {
            sync_state.stats.skipped_frames += 1;
        } else if let Some(mut material) = materials.get_mut(&material_handle.0) {
            *material = next;
            sync_state.stats.updated_entities += 1;
        }
    }

    for (layer_id, material) in desired {
        let mesh = sync_state
            .quad
            .get_or_insert_with(|| meshes.add(unit_quad_mesh()))
            .clone();
        commands.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(materials.add(material)),
            Transform::IDENTITY,
            Visibility::Visible,
            NoFrustumCulling,
            ConstructionGridEntity { layer_id },
        ));
        sync_state.stats.spawned_entities += 1;
    }
}

fn unit_quad_mesh() -> Mesh {
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 4]);
    mesh.insert_indices(Indices::U16(vec![0, 1, 2, 0, 2, 3]));
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::RustialBevyPlugin;
    use rustial_engine::{AltitudeMode, ConstructionGrid, GeoCoord, MapState};

    fn test_app() -> App {
        let mut app = App::new();
        app.add_plugins(bevy::app::TaskPoolPlugin::default());
        app.add_plugins(bevy::time::TimePlugin);
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Image>>();
        app.add_plugins(RustialBevyPlugin);
        app
    }

    fn grid_uniforms(app: &mut App) -> Vec<ConstructionGridUniforms> {
        let world = app.world_mut();
        let handles: Vec<_> = world
            .query_filtered::<&MeshMaterial3d<ConstructionGridMaterial>, With<ConstructionGridEntity>>()
            .iter(world)
            .map(|handle| handle.0.clone())
            .collect();
        let materials = world.resource::<Assets<ConstructionGridMaterial>>();
        handles
            .iter()
            .map(|handle| materials.get(handle).expect("grid material").uniforms)
            .collect()
    }

    fn stats(app: &App) -> VisualizationSyncStats {
        app.world().resource::<ConstructionGridSyncState>().stats
    }

    #[test]
    fn grid_entity_follows_camera_and_layer_lifetime() {
        let mut app = test_app();
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0 = MapState::new();
            state.0.set_viewport(64, 64);
            state.0.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
            state.0.set_camera_distance(100.0);
            let grid = ConstructionGrid::new(
                GeoCoord::from_lat_lon(0.0, 0.0),
                0.0,
                AltitudeMode::Absolute,
            );
            state.0.try_set_construction_grid("grid", grid).unwrap();
        }
        app.update();
        app.update();
        let first = grid_uniforms(&mut app);
        assert_eq!(first.len(), 1);
        assert_eq!(stats(&app).spawned_entities, 1);

        let before = stats(&app);
        app.update();
        let still = stats(&app);
        assert_eq!(still.updated_entities, before.updated_entities);
        assert_eq!(still.skipped_frames, before.skipped_frames + 1);

        app.world_mut()
            .resource_mut::<MapStateResource>()
            .0
            .set_camera_distance(80.0);
        app.update();
        assert_ne!(grid_uniforms(&mut app), first);
        assert_eq!(stats(&app).updated_entities, still.updated_entities + 1);

        app.world_mut()
            .resource_mut::<MapStateResource>()
            .0
            .layers_mut()
            .remove_by_name("grid");
        app.update();
        app.update();
        assert!(grid_uniforms(&mut app).is_empty());
        assert_eq!(stats(&app).despawned_entities, 1);
    }
}
