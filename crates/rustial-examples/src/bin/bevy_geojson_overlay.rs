//! Bevy app that renders multiple spatial overlays on top of the basemap
//!
//! Run with: `cargo run -p rustial-examples --bin bevy_geojson_overlay`
//!
//! This example combines:
//! - GeoJSON polygons, lines, and points rendered as vector overlays
//! - extruded building footprints that read like simple cubes
//! - Bevy 3D primitives (sphere, cube, cylinder, capsule) anchored to map coordinates
//! - **Picking**: middle-click anywhere to query features under the cursor
//!
//! Controls (built into the plugin):
//! - Left-drag: pan
//! - Right-drag: rotate (yaw/pitch)
//! - Mouse wheel: zoom
//! - Space: toggle perspective / orthographic
//! - Middle-click: pick features at cursor position
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use bevy::prelude::*;
use rustial::{
    default_plugins, parse_geojson, DebugConfig, GeoAltitudeMode, GeoCoord, GeoTransform,
    HitCategory, MapEntity, MapStateResource, PickOptions, PickQuery, RustialBevyConfig,
    RustialBevyPlugin, VectorLayer, VectorStyle,
};

/// Illustrative district outline.
const DISTRICT_GEOJSON: &str = r#"{
    "type": "Feature",
    "properties": { "name": "District" },
    "geometry": {
        "type": "Polygon",
        "coordinates": [[
            [17.0290, 51.1118],
            [17.0405, 51.1120],
            [17.0410, 51.1080],
            [17.0295, 51.1076],
            [17.0290, 51.1118]
        ]]
    }
}"#;

/// Illustrative walking route through the district.
const ROUTE_GEOJSON: &str = r#"{
    "type": "Feature",
    "properties": { "name": "Walking route" },
    "geometry": {
        "type": "LineString",
        "coordinates": [
            [17.0300, 51.1080],
            [17.0318, 51.1096],
            [17.0342, 51.1099],
            [17.0366, 51.1106],
            [17.0398, 51.1115]
        ]
    }
}"#;

/// GeoJSON points and multipoints for visible landmarks.
const POINT_GEOJSON: &str = r#"{
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": { "name": "Market Square" },
            "geometry": {
                "type": "Point",
                "coordinates": [17.0335, 51.1098]
            }
        },
        {
            "type": "Feature",
            "properties": { "name": "Town Hall" },
            "geometry": {
                "type": "Point",
                "coordinates": [17.0327, 51.1094]
            }
        },
        {
            "type": "Feature",
            "properties": { "name": "Landmark cluster" },
            "geometry": {
                "type": "MultiPoint",
                "coordinates": [
                    [17.0308, 51.1107],
                    [17.0368, 51.1092],
                    [17.0396, 51.1110]
                ]
            }
        }
    ]
}"#;

/// Small footprint polygons used as simple extruded buildings.
const BUILDING_GEOJSON: &str = r#"{
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": { "name": "North cube" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [17.0321, 51.1106],
                    [17.0326, 51.1106],
                    [17.0326, 51.1102],
                    [17.0321, 51.1102],
                    [17.0321, 51.1106]
                ]]
            }
        },
        {
            "type": "Feature",
            "properties": { "name": "East cube" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [17.0352, 51.1095],
                    [17.0357, 51.1095],
                    [17.0357, 51.1091],
                    [17.0352, 51.1091],
                    [17.0352, 51.1095]
                ]]
            }
        },
        {
            "type": "Feature",
            "properties": { "name": "South cube" },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [17.0310, 51.1086],
                    [17.0314, 51.1086],
                    [17.0314, 51.1082],
                    [17.0310, 51.1082],
                    [17.0310, 51.1086]
                ]]
            }
        }
    ]
}"#;

fn main() {
    App::new()
        .add_plugins(default_plugins("rustial - GeoJSON overlay", (1280, 720)))
        .insert_resource(RustialBevyConfig {
            center: (51.11, 17.034),
            zoom: 14,
            pitch: Some(60.0),
            debug: DebugConfig {
                overlay: false,
                log_console: false,
                log_file_txt: false,
                log_file_csv: false,
                log_file_jpg: false,
                ..default()
            },
            ..default()
        })
        .add_plugins(RustialBevyPlugin)
        .add_systems(
            Startup,
            (
                inject_geojson_layers,
                setup_scene_lighting,
                spawn_map_primitives,
                spawn_pick_overlay,
            ),
        )
        .add_systems(Update, pick_on_click)
        .run();
}

fn inject_geojson_layers(mut state: ResMut<MapStateResource>) {
    push_geojson_layer(
        &mut state,
        "district-fill",
        DISTRICT_GEOJSON,
        VectorStyle::fill([0.12, 0.55, 0.92, 0.28], [0.10, 0.32, 0.62, 0.95], 10.0),
    );
    push_geojson_layer(
        &mut state,
        "walking-route",
        ROUTE_GEOJSON,
        VectorStyle::line([1.0, 0.55, 0.10, 0.95], 26.0).with_elevation_offset(5.0),
    );
    push_geojson_layer(
        &mut state,
        "landmark-points",
        POINT_GEOJSON,
        VectorStyle::circle([0.95, 0.15, 0.18, 0.95], 14.0, [1.0, 1.0, 1.0, 1.0], 4.0),
    );
    push_geojson_layer(
        &mut state,
        "building-cubes",
        BUILDING_GEOJSON,
        VectorStyle::fill_extrusion([0.32, 0.88, 0.58, 0.92], 0.0, 32.0),
    );
}

fn push_geojson_layer(state: &mut MapStateResource, name: &str, geojson: &str, style: VectorStyle) {
    let features = match parse_geojson(geojson) {
        Ok(fc) => fc,
        Err(error) => {
            log::error!("Failed to parse {name} GeoJSON: {error}");
            return;
        }
    };

    log::info!(
        "Loaded layer {name} with {} features ({} total coords)",
        features.len(),
        features.total_coords(),
    );

    state.push_layer(Box::new(VectorLayer::new(name, features, style)));
}

fn setup_scene_lighting(mut commands: Commands) {
    commands.insert_resource(GlobalAmbientLight {
        color: Color::WHITE,
        brightness: 650.0,
        ..default()
    });

    commands.spawn((
        DirectionalLight {
            illuminance: 25_000.0,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::ZYX, 0.0, -0.9, -0.8)),
    ));
}

fn spawn_map_primitives(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let sphere_mesh = meshes.add(Sphere::new(18.0).mesh().uv(32, 18));
    let cube_mesh = meshes.add(Cuboid::new(28.0, 28.0, 28.0));
    let cylinder_mesh = meshes.add(Cylinder::new(11.0, 40.0).mesh().resolution(32));
    let capsule_mesh = meshes.add(Capsule3d::new(9.0, 24.0));

    let sphere_material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.98, 0.40, 0.24),
        perceptual_roughness: 0.55,
        ..default()
    });
    let cube_material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.18, 0.90, 0.96),
        perceptual_roughness: 0.75,
        ..default()
    });
    let cylinder_material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.98, 0.88, 0.24),
        perceptual_roughness: 0.65,
        ..default()
    });
    let capsule_material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.82, 0.48, 0.96),
        perceptual_roughness: 0.5,
        ..default()
    });

    spawn_geo_mesh(
        &mut commands,
        "Sphere marker",
        sphere_mesh,
        sphere_material,
        GeoCoord::new(51.1099, 17.0342, 30.0),
        GeoAltitudeMode::RelativeToGround,
        Transform::default(),
    );
    spawn_geo_mesh(
        &mut commands,
        "Cube marker",
        cube_mesh,
        cube_material,
        GeoCoord::new(51.1109, 17.0313, 24.0),
        GeoAltitudeMode::RelativeToGround,
        Transform {
            rotation: Quat::from_euler(EulerRot::XYZ, 0.45, 0.25, 0.45),
            ..default()
        },
    );
    spawn_geo_mesh(
        &mut commands,
        "Cylinder marker",
        cylinder_mesh,
        cylinder_material,
        GeoCoord::new(51.1088, 17.0368, 28.0),
        GeoAltitudeMode::RelativeToGround,
        Transform {
            rotation: Quat::from_rotation_x(0.25),
            ..default()
        },
    );
    spawn_geo_mesh(
        &mut commands,
        "Capsule marker",
        capsule_mesh,
        capsule_material,
        GeoCoord::new(51.1115, 17.0388, 28.0),
        GeoAltitudeMode::RelativeToGround,
        Transform {
            rotation: Quat::from_euler(EulerRot::XYZ, 0.85, 0.0, 0.35),
            ..default()
        },
    );
}

fn spawn_geo_mesh(
    commands: &mut Commands,
    name: &str,
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
    coord: GeoCoord,
    altitude_mode: GeoAltitudeMode,
    transform: Transform,
) {
    commands.spawn((
        Name::new(name.to_string()),
        MapEntity,
        GeoTransform::new(coord, altitude_mode),
        Mesh3d(mesh),
        MeshMaterial3d(material),
        transform,
        Visibility::default(),
    ));
}

// ---------------------------------------------------------------------------
// Picking
// ---------------------------------------------------------------------------

/// Marker component for the on-screen pick result text.
#[derive(Component)]
struct PickResultText;

/// Spawn a text overlay in the top-left corner to show pick results.
fn spawn_pick_overlay(mut commands: Commands) {
    commands.spawn((
        PickResultText,
        Text::new("Middle-click to pick features"),
        TextFont {
            font_size: FontSize::Px(16.0),
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(8.0),
            left: Val::Px(8.0),
            ..default()
        },
        BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.6)),
    ));
}

/// On middle-click, run a pick query at the cursor position and display results.
fn pick_on_click(
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    windows: Query<&Window>,
    state: Res<MapStateResource>,
    mut text_query: Query<&mut Text, With<PickResultText>>,
) {
    if !mouse_buttons.just_pressed(MouseButton::Middle) {
        return;
    }

    let Some(cursor_pos) = windows.single().ok().and_then(|w| w.cursor_position()) else {
        return;
    };

    let result = state.pick(
        PickQuery::screen(cursor_pos.x as f64, cursor_pos.y as f64),
        PickOptions::default(),
    );

    let display = if result.is_empty() {
        let coord_text = result
            .query_coord
            .map(|c| format!("({:.5}, {:.5})", c.lat, c.lon))
            .unwrap_or_default();
        format!("No features at {coord_text}")
    } else {
        let mut lines = Vec::new();
        lines.push(format!("{} hit(s):", result.len()));
        for (i, hit) in result.iter().enumerate().take(5) {
            let category = match hit.category {
                HitCategory::Terrain => "Terrain",
                HitCategory::Feature => "Feature",
                HitCategory::Symbol => "Symbol",
                HitCategory::Model => "Model",
            };
            let layer = hit.layer_id.as_deref().unwrap_or("-");
            let fid = hit.feature_id.as_deref().unwrap_or("-");
            let mut line = format!("  {}: {} layer={} fid={}", i + 1, category, layer, fid);

            // Append the "name" property if present.
            if let Some(name_val) = hit.properties.get("name") {
                line.push_str(&format!(" name={}", name_val));
            }

            if let Some(coord) = hit.hit_coord {
                line.push_str(&format!(" ({:.5},{:.5})", coord.lat, coord.lon));
            }
            lines.push(line);
        }
        if result.len() > 5 {
            lines.push(format!("  ... and {} more", result.len() - 5));
        }
        lines.join("\n")
    };

    log::info!("Pick result:\n{display}");

    for mut text in text_query.iter_mut() {
        **text = display.clone();
    }
}
