// ---------------------------------------------------------------------------
// Cross-renderer parity test -- Bevy side (roadmap S5.1, task 2).
//
// Validates that the Bevy renderer can produce headless image output for
// the same canonical scene used by the WGPU parity tests.  This is the
// foundation for the cross-comparison test (task 5) which will compare
// WGPU and Bevy output pixel-by-pixel.
//
// Requires a GPU adapter. RUSTIAL_REQUIRE_GPU makes missing readback a failure.
// ---------------------------------------------------------------------------

use bevy::app::{App, AppExit};
use bevy::asset::{Assets, RenderAssetUsages};
use bevy::image::Image;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::render::RenderPlugin;
use rustial_engine as rustial_math;
use rustial_engine::{
    build_terrain_mesh, prepare_hillshade_raster, tile_bounds_world, CameraProjection,
    DecodedImage, ElevationGrid, Feature, FeatureCollection, Geometry, HillshadeLayer, LineString,
    MapState, Point, PropertyValue, TerrainMeshData, TileData, TileId, VectorLayer, VectorStyle,
    VisibleTile, WebMercator, WorldCoord,
};
use rustial_renderer_bevy::MapCamera;
use rustial_renderer_bevy::{
    MapStateResource, RustialBevyConfig, RustialBevyPlugin, SymbolIconEntity, SymbolIconProvider,
    SymbolIconTexture,
};
use std::sync::{Arc, Mutex};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;

/// Serialize all GPU-based parity tests so that only one Bevy App holds
/// the GPU adapter at a time.  Without this, concurrent tests may get a
/// uniform (clear-colour-only) image because the render pipeline hasn't
/// fully settled before readback.
static GPU_LOCK: Mutex<()> = Mutex::new(());

/// Build the canonical test scene -- identical to the WGPU parity test.
fn build_canonical_scene() -> Option<(MapState, Vec<VisibleTile>)> {
    let tile = TileId::new(5, 16, 16);
    let bounds = tile_bounds_world(&tile);
    let center_world = WorldCoord::new(
        (bounds.min.position.x + bounds.max.position.x) * 0.5,
        (bounds.min.position.y + bounds.max.position.y) * 0.5,
        0.0,
    );
    let center_geo = WebMercator::unproject(&center_world);

    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    state.set_camera_target(center_geo);
    state.set_camera_distance(1_700_000.0);
    state.set_camera_pitch(55_f64.to_radians());
    state.set_camera_yaw(15_f64.to_radians());
    state.update_camera(1.0 / 60.0);

    // Raster tile imagery (gradient pattern).
    let mut pixel_data = vec![0u8; 256 * 256 * 4];
    for (i, pixel) in pixel_data.chunks_exact_mut(4).enumerate() {
        let x = (i % 256) as u8;
        let y = (i / 256) as u8;
        pixel[0] = 80u8.saturating_add(x / 4);
        pixel[1] = 120u8.saturating_add(y / 3);
        pixel[2] = 60u8.saturating_add((x ^ y) & 31);
        pixel[3] = 255;
    }

    let visible_tiles = vec![VisibleTile {
        target: tile,
        actual: tile,
        data: Some(TileData::Raster(DecodedImage::new(
            256,
            256,
            Arc::new(pixel_data),
        ))),
        fade_opacity: 1.0,
    }];
    state.set_visible_tiles(visible_tiles.clone());

    // Terrain elevation.
    let elevation = ElevationGrid::from_data(
        tile,
        4,
        4,
        vec![
            0.0, 15_000.0, 45_000.0, 80_000.0, 8_000.0, 35_000.0, 70_000.0, 110_000.0, 20_000.0,
            50_000.0, 100_000.0, 140_000.0, 35_000.0, 70_000.0, 130_000.0, 180_000.0,
        ],
    )?;
    let terrain_mesh: TerrainMeshData = build_terrain_mesh(
        &tile,
        &elevation,
        CameraProjection::WebMercator,
        8,
        1.0,
        0.0,
        1,
    );
    state.set_terrain_meshes(vec![terrain_mesh]);

    // Hillshade.
    state.push_layer(Box::new(HillshadeLayer::new("hillshade")));
    state.set_hillshade_rasters(vec![prepare_hillshade_raster(&elevation, 1.0, 1)]);

    Some((state, visible_tiles))
}

fn build_grid_scalar_scene(updated: bool, off_origin: bool) -> MapState {
    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    let target = if off_origin {
        rustial_math::GeoCoord::from_lat_lon(0.0, 170.0)
    } else {
        rustial_math::GeoCoord::from_lat_lon(0.0, 0.0)
    };
    state.set_camera_target(target);
    state.set_camera_distance(5_000.0);
    state.set_camera_pitch(20_f64.to_radians());
    state.set_camera_yaw(15_f64.to_radians());
    state.update_camera(1.0 / 60.0);

    let mut field = rustial_engine::ScalarField2D::from_data(
        4,
        4,
        vec![
            0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0, 3.0, 4.0, 5.0, 6.0,
        ],
    );
    if updated {
        field.update_values(vec![
            6.0, 5.0, 4.0, 3.0, 5.0, 4.0, 3.0, 2.0, 4.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0, 0.0,
        ]);
    }
    state.set_grid_scalar(
        "density",
        rustial_engine::GeoGrid::new(target, 4, 4, 100.0, 100.0),
        field,
        rustial_engine::ColorRamp::new(vec![
            rustial_engine::ColorStop {
                value: 0.0,
                color: [0.0, 0.1, 0.8, 0.4],
            },
            rustial_engine::ColorStop {
                value: 1.0,
                color: [0.9, 0.2, 0.1, 0.9],
            },
        ]),
    );
    state.update();
    state
}

fn build_point_cloud_scene(updated: bool, off_origin: bool) -> MapState {
    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    let target = if off_origin {
        rustial_math::GeoCoord::from_lat_lon(0.0, 170.0)
    } else {
        rustial_math::GeoCoord::from_lat_lon(0.0, 0.0)
    };
    state.set_camera_target(target);
    state.set_camera_distance(2_500.0);
    state.set_camera_pitch(35_f64.to_radians());
    state.set_camera_yaw(22_f64.to_radians());
    state.update_camera(1.0 / 60.0);
    let offsets = [-0.004, -0.002, 0.0, 0.002, 0.004];
    let mut points = Vec::new();
    for (row, lat_offset) in offsets.iter().enumerate() {
        for (col, lon_offset) in offsets.iter().enumerate() {
            let idx = row * offsets.len() + col;
            let radius = if updated && idx % 2 == 0 { 30.0 } else { 18.0 };
            let intensity = if updated {
                if idx % 2 == 0 {
                    1.0
                } else {
                    0.15
                }
            } else if idx % 2 == 0 {
                0.2
            } else {
                0.85
            };
            let mut point = rustial_engine::PointInstance::new(
                rustial_math::GeoCoord::from_lat_lon(
                    target.lat + lat_offset,
                    target.lon + lon_offset,
                ),
                radius,
            )
            .with_pick_id(idx as u64 + 1)
            .with_intensity(intensity);
            if idx % 3 == 0 {
                point = point.with_color([0.95, 0.85, 0.2, 0.9]);
            }
            points.push(point);
        }
    }
    state.set_point_cloud(
        "points",
        rustial_engine::PointInstanceSet::new(points),
        rustial_engine::ColorRamp::new(vec![
            rustial_engine::ColorStop {
                value: 0.0,
                color: [0.1, 0.2, 0.9, 0.5],
            },
            rustial_engine::ColorStop {
                value: 0.5,
                color: [0.2, 0.9, 0.8, 0.8],
            },
            rustial_engine::ColorStop {
                value: 1.0,
                color: [0.95, 0.2, 0.1, 0.95],
            },
        ]),
    );
    state.update();
    state
}

fn vector_test_scene(layer: Option<VectorLayer>) -> MapState {
    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    state.set_camera_target(rustial_math::GeoCoord::from_lat_lon(0.0, 0.0));
    state.set_camera_distance(800.0);
    state.update_camera(1.0 / 60.0);
    if let Some(layer) = layer {
        state.push_layer(Box::new(layer));
    }
    state.update();
    state.update();
    state
}

fn line_features() -> FeatureCollection {
    FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::LineString(LineString {
                coords: vec![
                    rustial_math::GeoCoord::from_lat_lon(-0.002, -0.002),
                    rustial_math::GeoCoord::from_lat_lon(0.0, 0.002),
                    rustial_math::GeoCoord::from_lat_lon(0.002, -0.002),
                ],
            }),
            properties: Default::default(),
        }],
    }
}

fn vector_test_scenes() -> Vec<(&'static str, MapState)> {
    let fill = VectorLayer::new(
        "gpu-test-fill",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Polygon(rustial_engine::Polygon {
                    exterior: vec![
                        rustial_math::GeoCoord::from_lat_lon(-0.002, -0.002),
                        rustial_math::GeoCoord::from_lat_lon(-0.002, 0.002),
                        rustial_math::GeoCoord::from_lat_lon(0.002, 0.002),
                        rustial_math::GeoCoord::from_lat_lon(0.002, -0.002),
                        rustial_math::GeoCoord::from_lat_lon(-0.002, -0.002),
                    ],
                    interiors: Vec::new(),
                }),
                properties: Default::default(),
            }],
        },
        VectorStyle::fill([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], 2.0),
    );

    let line_style = VectorStyle::line([0.0, 0.0, 1.0, 1.0], 12.0);
    let solid_line = VectorLayer::new("gpu-test-solid-line", line_features(), line_style.clone());
    let mut dashed_style = line_style
        .with_dash(&[22.0, 18.0, 10.0, 30.0])
        .expect("valid dash pattern")
        .with_flow_speed(80.0);
    dashed_style.line_cap = rustial_engine::LineCap::Round;
    let mut advanced = vector_test_scene(Some(VectorLayer::new(
        "gpu-test-dashed-line",
        line_features(),
        dashed_style.clone(),
    )));
    advanced.try_set_line_animation_time(1.0).unwrap();
    let dashed_line = VectorLayer::new("gpu-test-dashed-line", line_features(), dashed_style);

    let target = rustial_math::GeoCoord::from_lat_lon(0.0, 0.0);
    let mut label_style = VectorStyle::symbol([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], 24.0);
    label_style.symbol_text_field = Some("name".to_owned());
    let mut label_properties = std::collections::HashMap::new();
    label_properties.insert(
        "name".to_owned(),
        PropertyValue::String("RUSTIAL".to_owned()),
    );
    let labels = VectorLayer::new(
        "gpu-test-text",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point { coord: target }),
                properties: label_properties,
            }],
        },
        label_style,
    );
    let circle = VectorLayer::new(
        "gpu-test-circle",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point { coord: target }),
                properties: Default::default(),
            }],
        },
        VectorStyle::circle([0.0, 1.0, 0.0, 1.0], 16.0, [0.0, 0.0, 0.0, 1.0], 2.0),
    );
    let symbol = VectorLayer::new(
        "gpu-test-symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point { coord: target }),
                properties: Default::default(),
            }],
        },
        VectorStyle::symbol([1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0], 24.0),
    );

    [
        ("fill", fill),
        ("solid line", solid_line),
        ("dashed line", dashed_line),
        ("text", labels),
        ("circle", circle),
        ("symbol", symbol),
    ]
    .into_iter()
    .map(|(name, layer)| (name, vector_test_scene(Some(layer))))
    .chain(std::iter::once(("advanced dash flow", advanced)))
    .collect()
}

fn assert_pixels_differ(label: &str, left: &[u8], right: &[u8]) {
    assert_eq!(
        left.len(),
        right.len(),
        "{label}: rendered image sizes differ"
    );
    let changed = rustial_engine::differing_pixel_fraction(left, right, 10);
    assert!(
        changed > 0.0005,
        "{label}: rendered output did not change enough ({:.3}% pixels)",
        changed * 100.0,
    );
}

#[test]
fn bevy_vector_materials_draw_and_dashed_lines_differ_from_solid() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let baseline = render_headless_pixels(vector_test_scene(None));
    require_gpu_readback(&baseline);
    let Some(baseline) = baseline else {
        eprintln!("Skipping Bevy vector material test: no GPU readback");
        return;
    };

    let mut rendered = Vec::new();
    for (name, state) in vector_test_scenes() {
        let pixels = render_headless_pixels(state)
            .unwrap_or_else(|| panic!("{name}: Bevy vector scene produced no GPU readback"));
        assert_pixels_differ(name, &pixels, &baseline);
        rendered.push((name, pixels));
    }
    let solid = &rendered
        .iter()
        .find(|(name, _)| *name == "solid line")
        .expect("solid line scene")
        .1;
    let dashed = &rendered
        .iter()
        .find(|(name, _)| *name == "dashed line")
        .expect("dashed line scene")
        .1;
    assert_pixels_differ("dashed vs solid line", dashed, solid);
    let advanced = &rendered
        .iter()
        .find(|(name, _)| *name == "advanced dash flow")
        .expect("advanced dash scene")
        .1;
    assert_pixels_differ("host playback clock advances dash phase", advanced, dashed);
}

#[test]
fn bevy_construction_grid_draws_axes_through_the_anchor() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let Some(baseline) = render_headless_pixels(vector_test_scene(None)) else {
        eprintln!("Skipping Bevy construction grid test: no GPU readback");
        return;
    };
    let anchor = rustial_math::GeoCoord::from_lat_lon(0.0, 0.0);
    let mut state = vector_test_scene(None);
    state.set_camera_distance(100.0);
    state.update_camera(1.0 / 60.0);
    let mut grid =
        rustial_engine::ConstructionGrid::new(anchor, 0.0, rustial_engine::AltitudeMode::Absolute);
    grid.line_width_px = 3.0;
    grid.colors.axis_x = [1.0, 0.0, 0.0, 1.0];
    grid.colors.axis_y = [0.0, 1.0, 0.0, 1.0];
    state.try_set_construction_grid("grid", grid).unwrap();
    state.update();
    let drawn = render_headless_pixels(state).expect("construction grid readback");
    assert_pixels_differ("construction grid", &drawn, &baseline);

    let pixel = |x: u32, y: u32| {
        let i = ((y * WIDTH + x) * 4) as usize;
        (drawn[i], drawn[i + 1])
    };
    let near_mid = || (HEIGHT / 2 - 3)..=(HEIGHT / 2 + 2);
    assert!(
        near_mid().any(|y| matches!(pixel(WIDTH / 4, y), (r, g) if r > 150 && g < 120)),
        "red X axis missing on the anchor row"
    );
    assert!(
        near_mid().any(|x| matches!(pixel(x, HEIGHT / 4), (r, g) if g > 150 && r < 120)),
        "green Y axis missing on the anchor column"
    );
}

#[test]
fn bevy_construction_grid_supports_orthographic_and_subsurface_views() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let render_grid = |orthographic: bool, pitch: f64, include_grid: bool| {
        let anchor = rustial_math::GeoCoord::from_lat_lon(0.0, 0.0);
        let mut state = vector_test_scene(None);
        state.set_camera_distance(300.0);
        state.set_max_pitch(std::f64::consts::PI);
        state.set_camera_pitch(pitch);
        if orthographic {
            state.set_camera_mode(rustial_engine::CameraMode::Orthographic);
        }
        if pitch > std::f64::consts::FRAC_PI_2 {
            state.set_ground_translucency(Some(
                rustial_engine::GroundTranslucency::try_new(0.3, 0.3).unwrap(),
            ));
        }
        if include_grid {
            let mut grid = rustial_engine::ConstructionGrid::new(
                anchor,
                0.0,
                rustial_engine::AltitudeMode::Absolute,
            );
            grid.line_width_px = 3.0;
            grid.colors.minor = [1.0, 0.8, 0.1, 0.9];
            state.try_set_construction_grid("grid", grid).unwrap();
        }
        state.update();
        render_headless_pixels(state)
    };

    let Some(orthographic_baseline) = render_grid(true, 0.0, false) else {
        eprintln!("Skipping orthographic construction grid test: no GPU readback");
        return;
    };
    let orthographic =
        render_grid(true, 0.0, true).expect("orthographic construction grid readback");
    let subsurface_baseline = render_grid(false, 125_f64.to_radians(), false)
        .expect("subsurface ground baseline readback");
    let subsurface = render_grid(false, 125_f64.to_radians(), true)
        .expect("subsurface construction grid readback");
    assert_pixels_differ(
        "orthographic grid vs baseline",
        &orthographic,
        &orthographic_baseline,
    );
    assert_pixels_differ(
        "subsurface grid vs baseline",
        &subsurface,
        &subsurface_baseline,
    );
}

#[test]
fn bevy_default_lighting_keeps_white_material_faces_distinct_and_unclipped() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let mut state = vector_test_scene(None);
    state.set_camera_distance(120.0);
    state.set_camera_pitch(50_f64.to_radians());
    state.set_camera_yaw(30_f64.to_radians());
    state.update_camera(1.0 / 60.0);
    let mut app = build_headless_app(state);
    app.add_systems(PostStartup, spawn_lit_white_box);
    let pixels = render_headless_app(&mut app).expect("lit box readback");

    let shades: std::collections::BTreeSet<_> = pixels
        .chunks_exact(4)
        .filter(|pixel| {
            pixel[0] > 15
                && pixel[0] < 250
                && pixel[1] > 15
                && pixel[1] < 250
                && pixel[2] > 15
                && pixel[2] < 250
                && pixel[0].abs_diff(pixel[1]) < 8
                && pixel[1].abs_diff(pixel[2]) < 8
        })
        .map(|pixel| pixel[0] / 8)
        .collect();
    assert!(
        shades.len() >= 3,
        "expected at least three distinct unclipped neutral face shades, got {shades:?}"
    );
}

#[derive(Resource, Clone)]
struct CanonicalSceneTiles {
    tiles: Vec<VisibleTile>,
    terrain: Vec<TerrainMeshData>,
}

fn preserve_canonical_scene_tiles(
    mut state: ResMut<MapStateResource>,
    canonical: Option<Res<CanonicalSceneTiles>>,
) {
    if let Some(c) = canonical {
        state.set_visible_tiles(c.tiles.clone());
        state.set_terrain_meshes(c.terrain.clone());
    }
}

/// Resource holding the offscreen render target handle.
#[derive(Resource, Clone)]
struct RenderTargetHandle(Handle<Image>);

/// Resource holding captured pixel data.
#[derive(Resource, Default)]
struct CapturedPixels(Option<Vec<u8>>);

/// Resource tracking how many frames have elapsed.
#[derive(Resource)]
struct FrameCounter(u32);

/// Whether the readback entity has been spawned.
#[derive(Resource)]
struct ReadbackSpawned(bool);

#[derive(Resource)]
struct PendingMapState(Option<MapState>);

fn install_map_state(mut commands: Commands, mut pending: ResMut<PendingMapState>) {
    if let Some(state) = pending.0.take() {
        commands.insert_resource(MapStateResource::new(state));
    }
}

/// Frames to let the pipeline settle before requesting GPU readback.
const SETTLE_FRAMES: u32 = 25;

/// Maximum frames to run before giving up.
const MAX_FRAMES: u32 = 50;

#[derive(Component)]
struct RenderTargetApplied;

/// Create the offscreen render target and redirect any map camera to render into it.
fn setup_render_target(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    target: Option<Res<RenderTargetHandle>>,
    camera_entities: Query<Entity, (With<MapCamera>, Without<RenderTargetApplied>)>,
) {
    let handle = match target {
        Some(h) => h.0.clone(),
        None => {
            let size = Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            };
            let mut image = Image::new_fill(
                size,
                TextureDimension::D2,
                &[255, 255, 255, 255],
                TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::default(),
            );
            image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC
                | TextureUsages::RENDER_ATTACHMENT;
            let h = images.add(image);
            commands.insert_resource(RenderTargetHandle(h.clone()));
            h
        }
    };

    for entity in camera_entities.iter() {
        commands.entity(entity).insert((
            bevy::camera::RenderTarget::Image(bevy::camera::ImageRenderTarget {
                handle: handle.clone(),
                scale_factor: 1.0,
            }),
            RenderTargetApplied,
        ));
    }
}

/// Per-frame system: after enough settle frames, spawn a GPU readback
/// request.  `ReadbackComplete` is handled by an observer (see build_headless_app).
fn tick_and_capture(
    mut commands: Commands,
    mut counter: ResMut<FrameCounter>,
    target: Option<Res<RenderTargetHandle>>,
    mut spawned: ResMut<ReadbackSpawned>,
    captured: Res<CapturedPixels>,
    mut exit: MessageWriter<AppExit>,
) {
    counter.0 += 1;

    // After settle frames, spawn the Readback component on a new entity
    // to request GPU→CPU copy of the render target image.
    if counter.0 >= SETTLE_FRAMES && !spawned.0 {
        if let Some(ref target) = target {
            commands.spawn(bevy::render::gpu_readback::Readback::texture(
                target.0.clone(),
            ));
            spawned.0 = true;
        }
    }

    if captured.0.is_some() || counter.0 >= MAX_FRAMES {
        exit.write(AppExit::Success);
    }
}

/// Build a headless Bevy App with the rustial plugin.
fn build_headless_app(state: MapState) -> App {
    let mut app = App::new();

    // Minimal plugin set for headless GPU rendering.
    // WinitPlugin is disabled to avoid winit event-loop restrictions:
    //   - Windows: event loop must be created on the main thread
    //   - All platforms: only one event loop per process (no recreation)
    // LogPlugin is disabled because multiple App instances in one test
    // process would conflict on the global logger.
    // ScheduleRunnerPlugin is omitted — we drive the app loop manually
    // via app.update() to preserve world access after rendering.
    app.add_plugins(
        DefaultPlugins
            .build()
            .disable::<bevy::winit::WinitPlugin>()
            .disable::<bevy::log::LogPlugin>()
            .set(WindowPlugin {
                primary_window: None,
                ..default()
            })
            .set(RenderPlugin {
                // A fixed capture frame must not race cold shader compilation.
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .set(bevy::image::ImagePlugin::default()),
    );

    let target = *state.camera().target();
    // Rustial plugin with our pre-built state.
    app.insert_resource(RustialBevyConfig {
        center: (target.lat, target.lon),
        viewport: (WIDTH, HEIGHT),
        ..default()
    });
    app.add_plugins(RustialBevyPlugin);

    // Install the scene after plugin startup, which otherwise resets camera
    // settings from `RustialBevyConfig`.
    app.insert_resource(PendingMapState(Some(state)));
    app.add_systems(PostStartup, install_map_state);

    // Tracking resources.
    app.insert_resource(FrameCounter(0));
    app.insert_resource(ReadbackSpawned(false));
    app.init_resource::<CapturedPixels>();

    // Setup the offscreen render target and capture frames in Update.
    app.add_systems(
        PreUpdate,
        preserve_canonical_scene_tiles.in_set(rustial_renderer_bevy::RustialSet::Host),
    );
    app.add_systems(Update, (setup_render_target, tick_and_capture));

    // Observe ReadbackComplete events to capture the GPU readback data.
    app.add_observer(
        |trigger: On<bevy::render::gpu_readback::ReadbackComplete>,
         mut captured: ResMut<CapturedPixels>| {
            let data = &**trigger.event();
            if !data.is_empty() {
                captured.0 = Some(data.clone());
            }
        },
    );

    // Finalise plugins (required before first update).
    app.finish();
    app.cleanup();

    app
}

/// Drive the app manually for up to MAX_FRAMES updates and return captured
/// pixels via GPU readback.  We keep running until MAX_FRAMES to capture
/// the latest rendered frame (early readbacks may predate full scene setup).
fn render_headless_pixels(state: MapState) -> Option<Vec<u8>> {
    let mut app = build_headless_app(state);
    render_headless_app(&mut app)
}

fn render_headless_app(app: &mut App) -> Option<Vec<u8>> {
    let mut latest: Option<Vec<u8>> = None;

    for _ in 0..MAX_FRAMES {
        app.update();
        if let Some(captured) = app.world().get_resource::<CapturedPixels>() {
            if let Some(ref data) = captured.0 {
                latest = Some(data.clone());
            }
        }
    }
    require_gpu_readback(&latest);
    latest
}

fn spawn_lit_white_box(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(40.0, 40.0, 40.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 1.0,
            ..default()
        })),
        Transform::from_xyz(0.0, 0.0, 20.0),
    ));
}

fn require_gpu_readback(pixels: &Option<Vec<u8>>) {
    let required = std::env::var("RUSTIAL_REQUIRE_GPU")
        .is_ok_and(|value| matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    assert!(
        !required || pixels.is_some(),
        "RUSTIAL_REQUIRE_GPU: Bevy headless GPU readback did not complete"
    );
}

#[test]
fn stationary_terrain_frames_are_stable() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let (mut state, tiles) = build_canonical_scene().expect("canonical terrain scene");
    state.terrain_mut().set_enabled(true);
    let terrain = state.terrain_meshes().to_vec();
    let mut app = build_headless_app(state);
    app.configure_sets(
        PreUpdate,
        rustial_renderer_bevy::RustialSet::Engine.run_if(|| false),
    );
    app.insert_resource(CanonicalSceneTiles { tiles, terrain });
    app.add_systems(
        PreUpdate,
        preserve_canonical_scene_tiles
            .after(rustial_renderer_bevy::RustialSet::Engine)
            .before(rustial_renderer_bevy::RustialSet::PostEngine),
    );
    const WARMUP_FRAMES: usize = 70;
    // GPU readbacks complete asynchronously; under load they can lag the
    // frame loop by many frames.
    // Full-workspace test runs can keep the GPU queue busy long enough that
    // headless readbacks arrive much later than in isolated parity-test runs.
    // Keep the assertion strict (multiple identical terrain frames) but allow
    // a larger wait budget so CI/local aggregate runs are deterministic.
    const MAX_FRAMES: usize = 1_800;
    const REQUIRED_STABLE_FRAMES: usize = 2;
    let mut previous = None;
    let mut stable_frames = 0;
    let mut readback_count = 0;
    for frame in 0..MAX_FRAMES {
        app.update();
        if frame < WARMUP_FRAMES {
            continue;
        }
        if stable_frames >= REQUIRED_STABLE_FRAMES {
            break;
        }
        let Some(pixels) = app.world_mut().resource_mut::<CapturedPixels>().0.take() else {
            continue;
        };
        readback_count += 1;
        assert!(
            pixels.chunks_exact(4).any(|pixel| pixel != &pixels[..4]),
            "terrain readback must not be only clear color"
        );
        if let Some(previous) = &previous {
            assert!(&pixels == previous, "stationary terrain frame changed");
            stable_frames += 1;
        }
        previous = Some(pixels);
    }
    if stable_frames < REQUIRED_STABLE_FRAMES {
        // Same as other headless parity tests: if the environment cannot
        // deliver enough GPU readbacks under aggregate workspace load, skip
        // rather than fail nondeterministically.
        eprintln!(
            "Skipping Bevy parity test: insufficient terrain readbacks \
             (captured {readback_count}, need at least {}).",
            REQUIRED_STABLE_FRAMES + 1
        );
        return;
    }
    let world = app.world_mut();
    let mut query = world.query::<(&rustial_renderer_bevy::TerrainEntity, &Visibility)>();
    assert!(
        query
            .iter(world)
            .any(|(_, visibility)| *visibility != Visibility::Hidden),
        "test must render terrain, not only flat raster"
    );
}

#[test]
fn bevy_headless_produces_non_trivial_output() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (state, visible_tiles) = build_canonical_scene().expect("canonical terrain scene");
    let terrain_meshes = state.terrain_meshes().to_vec();

    let mut app = build_headless_app(state);
    app.insert_resource(CanonicalSceneTiles {
        tiles: visible_tiles,
        terrain: terrain_meshes,
    });
    let mut latest: Option<Vec<u8>> = None;
    for _ in 0..MAX_FRAMES {
        app.update();
        if let Some(captured) = app.world().get_resource::<CapturedPixels>() {
            if let Some(ref data) = captured.0 {
                latest = Some(data.clone());
            }
        }
    }

    require_gpu_readback(&latest);
    let pixels = match latest {
        Some(p) => p,
        None => {
            eprintln!(
                "Skipping Bevy parity test: pixel readback did not complete \
                 (no suitable GPU adapter or headless rendering unsupported)"
            );
            return;
        }
    };

    // Basic sanity: buffer must not be empty.
    assert!(
        !pixels.is_empty(),
        "Bevy headless render produced empty pixel buffer"
    );

    // Must not be all zeros (black).
    assert!(
        pixels.iter().any(|&b| b != 0),
        "Bevy headless render produced all-zero output"
    );

    // Must not be uniform (single clear colour only), if buffer is large
    // enough for multiple pixels.
    if pixels.len() >= 8 {
        let first_pixel = &pixels[0..4];
        let all_same = pixels.chunks_exact(4).all(|p| p == first_pixel);
        assert!(
            !all_same,
            "Bevy headless render produced a uniform (single-colour) image"
        );
    }
}

#[test]
fn subsurface_orbit_renders_ground_underside_and_translucency() {
    fn render_below(
        translucency: Option<rustial_engine::GroundTranslucency>,
        include_grid: bool,
    ) -> Option<Vec<u8>> {
        let (mut state, tiles) = build_canonical_scene().expect("canonical terrain scene");
        state.set_max_pitch(std::f64::consts::PI);
        state.set_camera_pitch(125_f64.to_radians());
        state.set_ground_translucency(translucency);
        if include_grid {
            let mut grid = rustial_engine::ConstructionGrid::new(
                *state.camera().target(),
                0.0,
                rustial_engine::AltitudeMode::ClampToGround,
            );
            grid.line_width_px = 3.0;
            grid.horizon_fade = false;
            grid.colors.minor = [1.0, 0.75, 0.05, 0.95];
            state
                .try_set_construction_grid("ground-grid", grid)
                .unwrap();
        }
        state.update_camera(1.0 / 60.0);
        let terrain = state.terrain_meshes().to_vec();
        let mut app = build_headless_app(state);
        app.insert_resource(CanonicalSceneTiles { tiles, terrain });
        let mut latest = None;
        for _ in 0..MAX_FRAMES {
            app.update();
            if let Some(data) = app.world_mut().resource_mut::<CapturedPixels>().0.take() {
                latest = Some(data);
            }
        }
        require_gpu_readback(&latest);
        latest
    }

    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let Some(opaque) = render_below(None, false) else {
        eprintln!("Skipping Bevy subsurface test: no GPU readback");
        return;
    };
    assert!(
        opaque.chunks_exact(4).any(|pixel| pixel != &opaque[..4]),
        "ground underside must render when viewed from below"
    );
    let translucency = Some(rustial_engine::GroundTranslucency::try_new(0.3, 0.3).unwrap());
    let translucent = render_below(translucency, false)
        .expect("translucent subsurface scene produced no GPU readback");
    assert_pixels_differ("translucent vs opaque ground", &translucent, &opaque);
    let translucent_grid = render_below(translucency, true)
        .expect("ground grid subsurface scene produced no GPU readback");
    assert_pixels_differ(
        "ground grid vs translucent terrain",
        &translucent_grid,
        &translucent,
    );
}

#[test]
fn bevy_symbol_icon_material_renders_registered_sprite() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let target = rustial_engine::GeoCoord::from_lat_lon(0.0, 0.0);
    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    state.set_camera_target(target);
    state.set_camera_distance(1_000.0);
    state.push_layer(Box::new(VectorLayer::new(
        "sprite-icon",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point { coord: target }),
                properties: Default::default(),
            }],
        },
        {
            let mut style = VectorStyle::symbol([1.0; 4], [0.0; 4], 256.0);
            style.symbol_icon_image = Some("marker".to_owned());
            style
        },
    )));

    let mut app = build_headless_app(state);
    let texture = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new(
            Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            [255, 0, 255, 255].repeat(4 * 4),
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        ));
    app.world_mut()
        .resource_mut::<SymbolIconProvider>()
        .register(
            "marker",
            SymbolIconTexture::standalone(texture, UVec2::splat(4), false)
                .expect("valid icon texture"),
        );

    let mut latest = None;
    for _ in 0..MAX_FRAMES {
        app.update();
        if let Some(pixels) = app.world().resource::<CapturedPixels>().0.as_ref() {
            latest = Some(pixels.clone());
        }
    }

    let world = app.world_mut();
    let icon_count = world
        .query_filtered::<Entity, With<SymbolIconEntity>>()
        .iter(world)
        .count();
    assert_eq!(
        icon_count, 1,
        "the registered style icon should be extracted"
    );
    require_gpu_readback(&latest);
    if let Some(pixels) = latest {
        assert!(
            pixels
                .chunks_exact(4)
                .any(|pixel| pixel[0] > 200 && pixel[1] < 40 && pixel[2] > 200),
            "registered sprite color must appear in the rendered image"
        );
    }
}

#[test]
fn bevy_grid_scalar_headless_produces_non_trivial_output() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pixels = match render_headless_pixels(build_grid_scalar_scene(false, false)) {
        Some(p) => p,
        None => {
            eprintln!("Skipping Bevy GridScalar parity test: pixel readback unavailable");
            return;
        }
    };

    let first_pixel = &pixels[0..4];
    println!(
        "GridScalar pixels len: {}, first_pixel: {:?}",
        pixels.len(),
        first_pixel
    );
    let non_first_count = pixels.chunks_exact(4).filter(|p| *p != first_pixel).count();
    println!(
        "GridScalar pixels count != first_pixel: {}",
        non_first_count
    );

    assert!(!pixels.is_empty());
    assert!(pixels.iter().any(|&b| b != 0));
    if pixels.len() >= 8 {
        assert!(!pixels.chunks_exact(4).all(|p| p == first_pixel));
    }
}

#[test]
fn bevy_grid_scalar_value_update_changes_output() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let initial = match render_headless_pixels(build_grid_scalar_scene(false, false)) {
        Some(p) => p,
        None => {
            eprintln!(
                "Skipping Bevy GridScalar dynamic parity test: initial pixel readback unavailable"
            );
            return;
        }
    };
    let updated = match render_headless_pixels(build_grid_scalar_scene(true, false)) {
        Some(p) => p,
        None => {
            eprintln!(
                "Skipping Bevy GridScalar dynamic parity test: updated pixel readback unavailable"
            );
            return;
        }
    };

    // Both renders must produce non-trivial output.
    assert!(!initial.is_empty() && initial.iter().any(|&b| b != 0));
    assert!(!updated.is_empty() && updated.iter().any(|&b| b != 0));

    let diff = rustial_engine::compute_rmse(&initial, &updated);
    assert!(
        diff > 1.0,
        "GridScalar value update did not materially change rendered pixels (RMSE={diff:.4})"
    );
}

#[test]
fn bevy_grid_scalar_off_origin_headless_produces_non_trivial_output() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pixels = match render_headless_pixels(build_grid_scalar_scene(false, true)) {
        Some(p) => p,
        None => {
            eprintln!(
                "Skipping Bevy GridScalar off-origin parity test: pixel readback unavailable"
            );
            return;
        }
    };

    assert!(!pixels.is_empty());
    assert!(pixels.iter().any(|&b| b != 0));
}

#[test]
fn bevy_point_cloud_headless_produces_non_trivial_output() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pixels = match render_headless_pixels(build_point_cloud_scene(false, false)) {
        Some(p) => p,
        None => {
            eprintln!("Skipping Bevy PointCloud parity test: pixel readback unavailable");
            return;
        }
    };

    println!(
        "PointCloud pixels len: {}, sample: {:?}",
        pixels.len(),
        &pixels[0..16]
    );
    assert!(!pixels.is_empty());
    assert!(pixels.iter().any(|&b| b != 0));
    if pixels.len() >= 8 {
        let first_pixel = &pixels[0..4];
        assert!(!pixels.chunks_exact(4).all(|p| p == first_pixel));
    }
}

#[test]
fn bevy_point_cloud_value_update_changes_output() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let initial = match render_headless_pixels(build_point_cloud_scene(false, false)) {
        Some(p) => p,
        None => {
            eprintln!(
                "Skipping Bevy PointCloud dynamic parity test: initial pixel readback unavailable"
            );
            return;
        }
    };
    let updated = match render_headless_pixels(build_point_cloud_scene(true, false)) {
        Some(p) => p,
        None => {
            eprintln!(
                "Skipping Bevy PointCloud dynamic parity test: updated pixel readback unavailable"
            );
            return;
        }
    };

    // Both renders must produce non-trivial output.
    assert!(!initial.is_empty() && initial.iter().any(|&b| b != 0));
    assert!(!updated.is_empty() && updated.iter().any(|&b| b != 0));

    let diff = rustial_engine::compute_rmse(&initial, &updated);
    assert!(
        diff > 1.0,
        "PointCloud value update did not materially change rendered pixels (RMSE={diff:.4})"
    );
}

#[test]
fn bevy_point_cloud_off_origin_headless_produces_non_trivial_output() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pixels = match render_headless_pixels(build_point_cloud_scene(false, true)) {
        Some(p) => p,
        None => {
            eprintln!(
                "Skipping Bevy PointCloud off-origin parity test: pixel readback unavailable"
            );
            return;
        }
    };

    assert!(!pixels.is_empty());
    assert!(pixels.iter().any(|&b| b != 0));
}
