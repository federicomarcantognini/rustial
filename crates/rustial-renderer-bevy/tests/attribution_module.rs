use bevy::prelude::*;
use rustial_engine::MapState;
use rustial_renderer_bevy::{
    AttributionOverlay, AttributionPlugin, AttributionRoot, MapCamera, MapStateResource,
};

#[test]
fn host_can_distinguish_attribution_root_from_its_own_map_camera_ui() {
    let mut app = App::new();
    let mut state = MapState::new();
    state.set_viewport(640, 360);
    app.insert_resource(MapStateResource::new(state))
        .add_plugins(AttributionPlugin);
    let camera = app
        .world_mut()
        .spawn((
            MapCamera,
            Camera::default(),
            AttributionOverlay {
                attribution: Some("Provider".into()),
            },
        ))
        .id();
    let host_ui = app
        .world_mut()
        .spawn((Node::default(), UiTargetCamera(camera)))
        .id();
    app.update();

    let world = app.world_mut();
    let target = world
        .query_filtered::<&UiTargetCamera, (With<Node>, With<AttributionRoot>)>()
        .single(world)
        .unwrap();
    assert_eq!(target.0, camera);
    let (entity, target) = world
        .query_filtered::<(Entity, &UiTargetCamera), (With<Node>, Without<AttributionRoot>)>()
        .single(world)
        .unwrap();
    assert_eq!((entity, target.0), (host_ui, camera));
}
