//! Synchronise host-owned Bevy UI markers with geographic map coordinates.

use crate::components::{GeoUiMarker, GeoUiMarkerOccluder, MapCamera};
use crate::plugin::MapStateResource;
use bevy::picking::mesh_picking::ray_cast::{MeshRayCast, MeshRayCastSettings, RayCastVisibility};
use bevy::prelude::*;
use rustial_engine::GeoCoord;
use std::collections::HashSet;

/// Keep each marked UI root aligned to the current map camera and viewport.
///
/// The UI layout runs later in `PostUpdate`, so the new screen position is
/// reflected in this frame's layout and in pointer picking during the next
/// `PreUpdate`.
pub(crate) fn sync_geo_ui_markers(
    mut commands: Commands,
    state: Res<MapStateResource>,
    ui_scale: Option<Res<UiScale>>,
    cameras: Query<(Entity, &Camera), With<MapCamera>>,
    occluders: Query<(), (With<GeoUiMarkerOccluder>, With<Mesh3d>)>,
    mut mesh_ray_cast: MeshRayCast,
    mut markers: Query<(
        Entity,
        &GeoUiMarker,
        &mut Node,
        &mut Visibility,
        Option<&mut UiTargetCamera>,
    )>,
) {
    if markers.is_empty() {
        return;
    }
    let map_camera = cameras.single().ok().filter(|(_, camera)| camera.is_active);
    let scale = ui_scale.as_deref().map_or(1.0, |scale| scale.0);
    let valid_scale = scale.is_finite() && scale > 0.0;
    let placed_labels: HashSet<(&str, &str)> = state
        .placed_symbols()
        .iter()
        .filter(|symbol| symbol.visible && symbol.opacity > 0.0)
        .filter_map(|symbol| Some((symbol.layer_id.as_deref()?, symbol.feature_id.as_str())))
        .collect();

    for (entity, marker, mut node, mut visibility, ui_target) in &mut markers {
        let Some((map_camera, _)) = map_camera else {
            set_visibility(&mut visibility, Visibility::Hidden);
            continue;
        };

        match ui_target {
            Some(mut target) if target.0 != map_camera => target.0 = map_camera,
            Some(_) => {}
            None => {
                commands.entity(entity).insert(UiTargetCamera(map_camera));
            }
        }

        let collision_visible = marker.collision_label.as_ref().is_none_or(|label| {
            placed_labels.contains(&(label.layer_name.as_str(), label.feature_id.as_str()))
        });
        if !marker.enabled || !collision_visible || !valid_scale {
            set_visibility(&mut visibility, Visibility::Hidden);
            continue;
        }

        let Some((x, y)) = state.geo_to_viewport(&marker.anchor) else {
            set_visibility(&mut visibility, Visibility::Hidden);
            continue;
        };
        let local = Vec2::new(x as f32, y as f32);
        let screen = local + state.logical_viewport_rect().min;
        let position = (local + marker.offset_px) / scale;
        if !position.is_finite()
            || (marker.occlusion
                && anchor_occluded(
                    &state,
                    marker.anchor,
                    screen,
                    &occluders,
                    &mut mesh_ray_cast,
                ))
        {
            set_visibility(&mut visibility, Visibility::Hidden);
            continue;
        }

        let next_left = Val::Px(position.x);
        let next_top = Val::Px(position.y);
        if node.position_type != PositionType::Absolute {
            node.position_type = PositionType::Absolute;
        }
        if node.left != next_left {
            node.left = next_left;
        }
        if node.top != next_top {
            node.top = next_top;
        }
        set_visibility(&mut visibility, Visibility::Inherited);
    }
}

fn set_visibility(visibility: &mut Mut<Visibility>, next: Visibility) {
    if **visibility != next {
        **visibility = next;
    }
}

fn anchor_occluded(
    state: &MapStateResource,
    anchor: GeoCoord,
    screen: Vec2,
    occluders: &Query<(), (With<GeoUiMarkerOccluder>, With<Mesh3d>)>,
    mesh_ray_cast: &mut MeshRayCast,
) -> bool {
    let Some((origin, direction)) = state.screen_ray(screen) else {
        return false;
    };
    let to_scene =
        |geo| state.camera().projection().project(&geo).position - state.scene_world_origin();
    let anchor_distance = (to_scene(anchor) - origin).dot(direction);
    // Ignore contact at the anchor so ground-level markers remain visible.
    let before_anchor = anchor_distance - 0.02_f64.max(anchor_distance * f64::from(f32::EPSILON));
    if state
        .ray_to_geo_on_terrain(origin, direction)
        .is_some_and(|ground| {
            let ground_distance = (to_scene(ground) - origin).dot(direction);
            (0.0..before_anchor).contains(&ground_distance)
        })
    {
        return true;
    }
    if occluders.is_empty() {
        return false;
    }
    let Ok(direction) = Dir3::new(direction.as_vec3()) else {
        return false;
    };
    let filter = |entity| occluders.contains(entity);
    let settings = MeshRayCastSettings::default()
        .with_visibility(RayCastVisibility::Visible)
        .with_filter(&filter);
    mesh_ray_cast
        .cast_ray(Ray3d::new(origin.as_vec3(), direction), &settings)
        .first()
        .is_some_and(|(_, hit)| f64::from(hit.distance) < before_anchor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::MapStateResource;
    use bevy::camera::primitives::Aabb;
    use glam::DMat4;
    use rustial_engine::{GeoCoord, MapState};

    fn marker_app(map: MapState) -> (App, Entity) {
        let mut app = App::new();
        let mut state = MapStateResource::new(map);
        state.1.scene_from_clip = Some(DMat4::IDENTITY);
        state.1.rect = Rect::from_corners(Vec2::new(100.0, 50.0), Vec2::new(900.0, 650.0));
        app.insert_resource(state);
        app.init_resource::<Assets<Mesh>>();
        app.add_systems(PostUpdate, sync_geo_ui_markers);
        let camera = app.world_mut().spawn((MapCamera, Camera::default())).id();
        (app, camera)
    }

    #[test]
    fn marker_tracks_camera_and_viewport_without_replacing_its_entity() {
        let anchor = GeoCoord::from_lat_lon(48.0, 11.0);
        let mut map = MapState::new();
        map.set_viewport(800, 600);
        map.set_camera_target(anchor);
        map.set_camera_distance(500_000.0);
        map.update();

        let (mut app, camera) = marker_app(map);
        app.insert_resource(UiScale(2.0));
        let marker = app
            .world_mut()
            .spawn((
                Node::default(),
                Visibility::Inherited,
                GeoUiMarker::new(anchor).with_offset_px(Vec2::new(10.0, -5.0)),
            ))
            .id();

        app.update();
        let node = app.world().get::<Node>(marker).expect("marker node");
        assert_eq!(node.position_type, PositionType::Absolute);
        assert_eq!(node.left, Val::Px(205.0));
        assert_eq!(node.top, Val::Px(147.5));
        assert_eq!(
            app.world()
                .get::<UiTargetCamera>(marker)
                .expect("map UI target")
                .0,
            camera
        );
        assert_eq!(
            app.world()
                .get::<GeoUiMarker>(marker)
                .expect("marker")
                .anchor,
            anchor
        );

        app.world_mut()
            .resource_mut::<MapStateResource>()
            .1
            .scene_from_clip = Some(DMat4::from_translation(glam::DVec3::new(0.5, 0.0, 0.0)));
        app.update();

        let node = app.world().get::<Node>(marker).expect("same marker node");
        assert_eq!(node.left, Val::Px(105.0));
        assert_eq!(node.top, Val::Px(147.5));
        assert!(app.world().get_entity(marker).is_ok());
    }

    #[derive(Resource, Default)]
    struct MarkerChangeCounts {
        nodes: usize,
        visibility: usize,
        ui_targets: usize,
    }

    fn count_changed_marker_components(
        nodes: Query<(), (With<GeoUiMarker>, Changed<Node>)>,
        visibility: Query<(), (With<GeoUiMarker>, Changed<Visibility>)>,
        ui_targets: Query<(), (With<GeoUiMarker>, Changed<UiTargetCamera>)>,
        mut counts: ResMut<MarkerChangeCounts>,
    ) {
        counts.nodes = nodes.iter().count();
        counts.visibility = visibility.iter().count();
        counts.ui_targets = ui_targets.iter().count();
    }

    #[test]
    fn unchanged_marker_does_not_dirty_ui_components() {
        let anchor = GeoCoord::from_lat_lon(48.0, 11.0);
        let mut map = MapState::new();
        map.set_viewport(800, 600);
        map.set_camera_target(anchor);
        map.set_camera_distance(500_000.0);
        map.update();

        let (mut app, _) = marker_app(map);
        app.insert_resource(MarkerChangeCounts::default());
        app.add_systems(
            PostUpdate,
            count_changed_marker_components.after(sync_geo_ui_markers),
        );
        let marker = app
            .world_mut()
            .spawn((
                Node::default(),
                Visibility::Inherited,
                GeoUiMarker::new(anchor),
            ))
            .id();

        app.update();
        app.update();
        app.update();
        let counts = app.world().resource::<MarkerChangeCounts>();
        assert_eq!(counts.nodes, 0, "unchanged position should not dirty Node");
        assert_eq!(
            counts.visibility, 0,
            "unchanged visibility should not dirty Visibility"
        );
        assert_eq!(
            counts.ui_targets, 0,
            "unchanged camera target should not dirty UiTargetCamera"
        );
        assert!(app.world().get_entity(marker).is_ok());
    }

    #[test]
    fn non_finite_ui_scale_hides_marker() {
        let anchor = GeoCoord::from_lat_lon(48.0, 11.0);
        let mut map = MapState::new();
        map.set_viewport(800, 600);
        map.set_camera_target(anchor);
        map.set_camera_distance(500_000.0);
        map.update();

        let (mut app, _) = marker_app(map);
        app.insert_resource(UiScale(f32::INFINITY));
        let marker = app
            .world_mut()
            .spawn((
                Node::default(),
                Visibility::Inherited,
                GeoUiMarker::new(anchor),
            ))
            .id();

        app.update();

        assert_eq!(
            app.world().get::<Visibility>(marker),
            Some(&Visibility::Hidden)
        );
    }

    #[test]
    fn disabled_marker_is_hidden() {
        let mut map = MapState::new();
        map.set_viewport(800, 600);
        map.set_camera_distance(500_000.0);
        map.update();

        let (mut app, _) = marker_app(map);
        let marker = app
            .world_mut()
            .spawn((
                Node::default(),
                Visibility::Inherited,
                GeoUiMarker {
                    enabled: false,
                    ..GeoUiMarker::new(GeoCoord::from_lat_lon(0.0, 0.0))
                },
            ))
            .id();

        app.update();

        assert_eq!(
            *app.world()
                .get::<Visibility>(marker)
                .expect("marker visibility"),
            Visibility::Hidden
        );
    }

    #[test]
    fn collision_binding_tracks_engine_label_placement() {
        use rustial_engine::layers::{MapLabel, MapLabelLayer};

        let anchor = GeoCoord::from_lat_lon(48.0, 11.0);
        let mut map = MapState::new();
        map.set_viewport(800, 600);
        map.set_camera_target(anchor);
        map.set_camera_distance(500_000.0);
        map.update();

        let (mut app, _) = marker_app(map);
        let marker = app
            .world_mut()
            .spawn((
                Node::default(),
                Visibility::Inherited,
                GeoUiMarker::new(anchor).with_collision_label("stations", "station-1"),
            ))
            .id();

        app.update();
        assert_eq!(
            *app.world()
                .get::<Visibility>(marker)
                .expect("marker visibility"),
            Visibility::Hidden
        );

        let mut competing_label = MapLabel::new("station-caption", anchor, "Station");
        competing_label.priority = 1;
        let labels = MapLabelLayer::new(
            "stations",
            vec![
                MapLabel::for_ui("station-1", anchor, [-18.0, -18.0, 18.0, 18.0]),
                competing_label,
            ],
        )
        .expect("valid label layer");
        {
            let mut map = app.world_mut().resource_mut::<MapStateResource>();
            map.push_layer(Box::new(labels));
            map.update();
        }
        app.update();

        assert_eq!(
            *app.world()
                .get::<Visibility>(marker)
                .expect("marker visibility"),
            Visibility::Inherited
        );
        let world = app.world();
        let symbols = world.resource::<MapStateResource>().placed_symbols();
        let placed = symbols
            .iter()
            .find(|symbol| symbol.feature_id == "station-1")
            .unwrap();
        assert!(placed.text.is_none() && placed.icon_image.is_none());
        assert!(!symbols
            .iter()
            .any(|symbol| symbol.feature_id == "station-caption" && symbol.visible));
    }

    #[test]
    fn only_a_tagged_mesh_in_front_hides_an_occlusion_enabled_marker() {
        let anchor = GeoCoord::from_lat_lon(0.0, 0.0);
        let mut map = MapState::new();
        map.set_camera_target(anchor);
        map.update();
        let (mut app, _) = marker_app(map);
        let marker = app
            .world_mut()
            .spawn((Node::default(), GeoUiMarker::new(anchor).with_occlusion()))
            .id();
        let mesh = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(Cuboid::new(0.2, 0.2, 0.2));
        let blocker = app
            .world_mut()
            .spawn((
                Mesh3d(mesh),
                GlobalTransform::from_translation(Vec3::new(0.0, 0.0, 0.5)),
                InheritedVisibility::VISIBLE,
                ViewVisibility::default(),
                Aabb::from_min_max(Vec3::splat(-0.1), Vec3::splat(0.1)),
            ))
            .id();

        app.update();
        assert_eq!(
            app.world().get::<Visibility>(marker),
            Some(&Visibility::Inherited)
        );
        app.world_mut()
            .entity_mut(blocker)
            .insert(GeoUiMarkerOccluder);
        app.update();
        assert_eq!(
            app.world().get::<Visibility>(marker),
            Some(&Visibility::Hidden)
        );
        app.world_mut()
            .entity_mut(blocker)
            .insert(GlobalTransform::from_translation(Vec3::new(0.0, 0.0, -0.5)));
        app.update();
        assert_eq!(
            app.world().get::<Visibility>(marker),
            Some(&Visibility::Inherited)
        );
    }
}
