//! Bevy visualization showcase for Rustial overlay primitives.
//!
//! Run with: `cargo run -p rustial-examples --bin bevy_viz`
//! Set `MAPTILER_API_KEY` to use MapTiler map tiles and Terrain-RGB v2
//! elevation; otherwise the example falls back to default map tiles and
//! AWS Terrain Tiles.
//!
//! This example combines the reusable visualization stack in one scene:
//! - a flat 2D `GridScalarLayer`
//! - a 3D `GridExtrusionLayer`
//! - 3D `InstancedColumnLayer` bars
//! - a `PointCloudLayer` scatter cluster
//!
//! Controls (built into the plugin):
//! - Left-drag: pan
//! - Right-drag: rotate (yaw/pitch)
//! - Mouse wheel: zoom
//! - Space: toggle perspective / orthographic
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use bevy::prelude::*;
use rustial::{
    default_plugins, DebugConfig, MapStateResource, RustialBevyConfig, RustialBevyPlugin,
    TerrainConfig,
};
use rustial_examples::visualization_showcase::{
    install_alpine_visualization_layers, ALPINE_CENTER_LAT, ALPINE_CENTER_LON,
};
use rustial_examples::{bevy_map_tile_config_from_env, terrain_elevation_source_from_env};

#[derive(Component)]
struct VizInfoText;

fn main() {
    App::new()
        .add_plugins(default_plugins(
            "rustial - Visualization showcase",
            (1440, 900),
        ))
        .insert_resource(bevy_map_tile_config_from_env())
        .insert_resource(RustialBevyConfig {
            center: (ALPINE_CENTER_LAT, ALPINE_CENTER_LON),
            zoom: 13,
            pitch: Some(68.0),
            max_pitch: Some(85.0),
            terrain: Some(TerrainConfig {
                enabled: true,
                mesh_resolution: 64,
                vertical_exaggeration: 1.8,

                source: terrain_elevation_source_from_env(),
                ..TerrainConfig::default()
            }),
            debug: DebugConfig {
                overlay: true,
                log_console: false,
                log_file_txt: false,
                log_file_csv: true,
                log_file_jpg: true,
                ..default()
            },
            ..default()
        })
        .add_plugins(RustialBevyPlugin)
        .add_systems(
            Startup,
            (
                setup_visualization_layers,
                setup_scene_lighting,
                spawn_overlay_text,
            ),
        )
        .run();
}

fn setup_visualization_layers(mut state: ResMut<MapStateResource>) {
    install_alpine_visualization_layers(&mut state.0);

    log::info!(
        "Loaded visualization showcase with GridScalarLayer, GridExtrusionLayer, InstancedColumnLayer, and PointCloudLayer"
    );
}

fn setup_scene_lighting(mut commands: Commands) {
    commands.insert_resource(GlobalAmbientLight {
        color: Color::WHITE,
        brightness: 700.0,
        ..default()
    });

    commands.spawn((
        DirectionalLight {
            illuminance: 28_000.0,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::ZYX, 0.0, -0.95, -0.8)),
    ));
}

fn spawn_overlay_text(mut commands: Commands) {
    commands.spawn((
        VizInfoText,
        Text::new(
            "Visualization showcase\n\nNW: raised 2D GridScalarLayer\nNE: raised 3D GridExtrusionLayer\nSW: elevated InstancedColumnLayer\nSE: elevated PointCloudLayer",
        ),
        TextFont {
            font_size: FontSize::Px(16.0),
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(8.0),
            left: Val::Px(8.0),
            padding: UiRect::all(Val::Px(8.0)),
            ..default()
        },
        BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.62)),
    ));
}
