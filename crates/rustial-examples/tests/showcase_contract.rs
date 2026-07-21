use rustial::{MapBuilder, VisualizationOverlay};
use rustial_examples::flyto_showcase::{
    fly_to_options, start_fly_to_destination, ALPINE_TERRAIN_DESTINATIONS,
    CHAMONIX_TERRAIN_DESTINATIONS, TERRAIN_CITY_DESTINATIONS, WORLD_FLYTO_DESTINATIONS,
};
use rustial_examples::visualization_showcase::{
    build_wgpu_visualization_state, install_alpine_visualization_layers, ALPINE_CENTER_LAT,
    ALPINE_CENTER_LON,
};

#[test]
fn wgpu_visualization_showcase_builds_all_overlay_families() {
    let state = build_wgpu_visualization_state();
    let frame = state.frame_output();

    let mut grid_scalar = 0;
    let mut grid_extrusion = 0;
    let mut columns = 0;
    let mut points = 0;

    for overlay in frame.visualization.iter() {
        match overlay {
            VisualizationOverlay::GridScalar { .. } => grid_scalar += 1,
            VisualizationOverlay::GridExtrusion { .. } => grid_extrusion += 1,
            VisualizationOverlay::Columns { columns: set, .. } => columns += set.columns.len(),
            VisualizationOverlay::Points { points: set, .. } => points += set.points.len(),
            _ => {}
        }
    }

    assert_eq!(grid_scalar, 1);
    assert_eq!(grid_extrusion, 1);
    assert_eq!(columns, 18);
    assert_eq!(points, 25);
}

#[test]
fn alpine_bevy_visualization_showcase_builds_expected_layers() {
    let mut state = MapBuilder::new()
        .center(ALPINE_CENTER_LAT, ALPINE_CENTER_LON)
        .zoom(13)
        .pitch(68_f64.to_radians())
        .viewport(1440, 900)
        .build();

    install_alpine_visualization_layers(&mut state);
    state.update();
    let frame = state.frame_output();

    let mut grid_scalar = 0;
    let mut grid_extrusion = 0;
    let mut columns = 0;
    let mut points = 0;

    for overlay in frame.visualization.iter() {
        match overlay {
            VisualizationOverlay::GridScalar { .. } => grid_scalar += 1,
            VisualizationOverlay::GridExtrusion { .. } => grid_extrusion += 1,
            VisualizationOverlay::Columns { columns: set, .. } => columns += set.columns.len(),
            VisualizationOverlay::Points { points: set, .. } => points += set.points.len(),
            _ => {}
        }
    }

    assert_eq!(grid_scalar, 1);
    assert_eq!(grid_extrusion, 1);
    assert_eq!(columns, 6);
    assert_eq!(points, 8);
}

#[test]
fn flyto_destination_sets_are_nonempty_and_use_valid_camera_ranges() {
    for destinations in [
        WORLD_FLYTO_DESTINATIONS,
        ALPINE_TERRAIN_DESTINATIONS,
        TERRAIN_CITY_DESTINATIONS,
        CHAMONIX_TERRAIN_DESTINATIONS,
    ] {
        assert!(!destinations.is_empty());
        for destination in destinations {
            assert!((-90.0..=90.0).contains(&destination.lat));
            assert!((-180.0..=180.0).contains(&destination.lon));
            assert!((0.0..=22.0).contains(&destination.zoom));
            assert!((0.0..=120.0).contains(&destination.pitch_degrees));
        }
    }
}

#[test]
fn flyto_options_convert_degrees_to_radians() {
    let destination = &WORLD_FLYTO_DESTINATIONS[1];
    let options = fly_to_options(destination);
    let center = options.center.expect("fly-to center");

    assert_eq!(center.lat, destination.lat);
    assert_eq!(center.lon, destination.lon);
    assert_eq!(options.zoom, Some(destination.zoom));
    assert_eq!(
        options.bearing,
        Some(destination.bearing_degrees.to_radians())
    );
    assert_eq!(options.pitch, Some(destination.pitch_degrees.to_radians()));
}

#[test]
fn flyto_showcase_starts_engine_animation() {
    let mut state = MapBuilder::new()
        .center(51.5074, -0.1278)
        .zoom(12)
        .viewport(800, 600)
        .build();

    start_fly_to_destination(&mut state, &WORLD_FLYTO_DESTINATIONS[0]);
    assert!(state.is_animating());
}
