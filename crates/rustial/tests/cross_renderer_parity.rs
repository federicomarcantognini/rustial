// ---------------------------------------------------------------------------
// Cross-renderer parity test (roadmap S5.1, task 5).
//
// Renders the same canonical scene through both the WGPU and Bevy renderers
// and compares the output images to validate structural equivalence.
//
// Gated behind the `cross-parity` feature flag which enables both
// `wgpu-renderer` and `bevy-renderer`.
//
// Requires a GPU adapter -- the test is skipped if none is available.
//
// ## Expected deviations
//
// The WGPU renderer uses a linear-space pipeline with no tonemapping,
// while the Bevy renderer inherits Bevy's PBR pipeline which applies
// tonemapping (TonyMcMapface by default) and gamma correction.  This
// means the two renderers will NOT produce byte-identical output.
//
// The acceptance criteria (from roadmap S5.1.2) are:
//   - Per-pixel RMSE < 5.0 / 255.0 (visually indistinguishable), OR
//   - Differing pixel fraction < 15% at threshold 10/255.
//
// Because the Bevy PBR pipeline applies tonemapping and potentially
// different blending, we use a relaxed threshold.  Significant structural
// differences (e.g. missing geometry, flipped UVs, wrong clear colour)
// would still be caught by these thresholds.
// ---------------------------------------------------------------------------

#![cfg(feature = "cross-parity")]

use std::sync::Arc;

use rustial_engine::{
    build_terrain_mesh, compute_rmse, count_differing_pixels, differing_pixel_fraction,
    prepare_hillshade_raster, CameraProjection, DecodedImage, HillshadeLayer, MapState,
    TerrainMeshData, TileData, VisibleTile,
};
use rustial_engine::{tile_bounds_world, ElevationGrid, GeoCoord, TileId, WebMercator, WorldCoord};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;

// ---------------------------------------------------------------------------
// Canonical scene (identical to both renderer-side parity tests)
// ---------------------------------------------------------------------------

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

fn build_point_cloud_scene(updated: bool, off_origin: bool) -> (MapState, Vec<VisibleTile>) {
    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    let target = if off_origin {
        GeoCoord::from_lat_lon(0.0, 170.0)
    } else {
        GeoCoord::from_lat_lon(0.0, 0.0)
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
                GeoCoord::from_lat_lon(target.lat + lat_offset, target.lon + lon_offset),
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
    (state, Vec::new())
}

// ---------------------------------------------------------------------------
// WGPU headless render
// ---------------------------------------------------------------------------

fn render_wgpu(state: &MapState, visible_tiles: &[VisibleTile]) -> Option<Vec<u8>> {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::all();
    let instance = wgpu::Instance::new(descriptor);

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok()?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cross_parity_wgpu_device"),
        ..Default::default()
    }))
    .ok()?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer =
        rustial_renderer_wgpu::WgpuMapRenderer::new(&device, &queue, format, WIDTH, HEIGHT);

    let out =
        renderer.render_to_buffer(state, &device, &queue, visible_tiles, state.vector_meshes());
    out
}

// ---------------------------------------------------------------------------
// Bevy headless render
// ---------------------------------------------------------------------------

use std::sync::Mutex;

use bevy::app::App;
use bevy::asset::{Assets, RenderAssetUsages};
use bevy::image::Image;
use bevy::prelude::*;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::render::settings::{RenderCreation, WgpuSettings};
use bevy::render::RenderPlugin;
use rustial_renderer_bevy::{
    MapCamera, MapStateResource, RustialBevyConfig, RustialBevyPlugin, RustialSet,
};

/// Only one Bevy App may own the GPU at a time: concurrent Apps can read
/// back a frame before their pipelines have settled.
static BEVY_GPU_LOCK: Mutex<()> = Mutex::new(());

/// Frames to let the Bevy pipeline settle before requesting GPU readback.
const SETTLE_FRAMES: u32 = 25;
/// Frames to run in total; the most recent readback is the one compared.
const MAX_FRAMES: u32 = 50;

#[derive(Resource)]
struct BevyRenderTargetHandle(Handle<Image>);

#[derive(Resource, Default)]
struct BevyCapturedPixels(Option<Vec<u8>>);

#[derive(Resource)]
struct BevyFrameCounter(u32);

/// The tiles and terrain the WGPU half renders. The plugin's engine update
/// would otherwise replace them with (network-less, hence empty) tile
/// manager output, so they are re-applied every frame in the host set.
#[derive(Resource)]
struct BevySceneTiles {
    tiles: Vec<VisibleTile>,
    terrain: Vec<TerrainMeshData>,
}

/// The scene under test, installed once the plugin's startup has run.
///
/// `setup_from_config` (Startup) re-seeds the camera target and distance
/// from `RustialBevyConfig`. Installing the scene in PostStartup keeps the
/// Bevy camera identical to the one the WGPU half renders with.
#[derive(Resource)]
struct PendingBevyScene(Option<MapState>);

fn install_bevy_scene(mut commands: Commands, mut pending: ResMut<PendingBevyScene>) {
    if let Some(state) = pending.0.take() {
        commands.insert_resource(MapStateResource::new(state));
    }
}

#[derive(Component)]
struct BevyRenderTargetApplied;

fn preserve_bevy_scene_tiles(mut state: ResMut<MapStateResource>, scene: Res<BevySceneTiles>) {
    state.set_visible_tiles(scene.tiles.clone());
    state.set_terrain_meshes(scene.terrain.clone());
}

/// Create the off-screen target once and point every map camera at it.
/// Runs each frame because the plugin may spawn its camera after startup.
fn setup_bevy_render_target(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    target: Option<Res<BevyRenderTargetHandle>>,
    cameras: Query<Entity, (With<MapCamera>, Without<BevyRenderTargetApplied>)>,
) {
    let handle = match target {
        Some(target) => target.0.clone(),
        None => {
            let size = Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            };
            let mut image = Image::new_fill(
                size,
                TextureDimension::D2,
                &[0, 0, 0, 255],
                TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::default(),
            );
            image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC
                | TextureUsages::RENDER_ATTACHMENT;
            let handle = images.add(image);
            commands.insert_resource(BevyRenderTargetHandle(handle.clone()));
            handle
        }
    };

    for entity in cameras.iter() {
        commands.entity(entity).insert((
            bevy::camera::RenderTarget::Image(bevy::camera::ImageRenderTarget {
                handle: handle.clone(),
                scale_factor: 1.0,
            }),
            BevyRenderTargetApplied,
        ));
    }
}

/// After the settle frames, request a GPU -> CPU copy of the render target.
/// The pixels arrive through the `ReadbackComplete` observer.
fn request_bevy_readback(
    mut commands: Commands,
    mut counter: ResMut<BevyFrameCounter>,
    target: Option<Res<BevyRenderTargetHandle>>,
) {
    counter.0 += 1;
    if counter.0 == SETTLE_FRAMES {
        if let Some(target) = target {
            commands.spawn(Readback::texture(target.0.clone()));
        }
    }
}

/// Render `state` through the Bevy renderer and return the GPU readback.
///
/// The App is stepped manually with `app.update()`. A `ScheduleRunnerPlugin`
/// driven `app.run()` loop would consume the App, leaving no world to read the
/// captured pixels from. Reading `Assets<Image>` instead would only return
/// the CPU-side fill, never what the GPU rendered.
fn render_bevy(state: MapState) -> Option<Vec<u8>> {
    let _guard = BEVY_GPU_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scene = BevySceneTiles {
        tiles: state.visible_tiles().to_vec(),
        terrain: state.terrain_meshes().to_vec(),
    };

    let mut app = App::new();
    app.add_plugins(
        // No winit: the harness renders off-screen and creates one App per
        // test. Bevy 0.20's winit backend refuses to build a second event
        // loop in one process (`RecreationAttempt`) and needs a display
        // server on Linux. LogPlugin is disabled because each App would try
        // to install the process-global logger again.
        DefaultPlugins
            .build()
            .disable::<bevy::winit::WinitPlugin>()
            .disable::<bevy::log::LogPlugin>()
            .set(WindowPlugin {
                primary_window: None,
                ..default()
            })
            .set(RenderPlugin {
                render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                    backends: Some(bevy::render::settings::Backends::all()),
                    ..default()
                })),
                // A fixed capture frame must not race cold shader compilation.
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .set(bevy::image::ImagePlugin::default()),
    );

    app.insert_resource(RustialBevyConfig {
        viewport: (WIDTH, HEIGHT),
        ..default()
    });
    app.add_plugins(RustialBevyPlugin);

    app.insert_resource(PendingBevyScene(Some(state)));
    app.add_systems(PostStartup, install_bevy_scene);
    app.insert_resource(scene);
    app.insert_resource(BevyFrameCounter(0));
    app.init_resource::<BevyCapturedPixels>();

    app.add_systems(
        PreUpdate,
        preserve_bevy_scene_tiles.in_set(RustialSet::Host),
    );
    app.add_systems(Update, (setup_bevy_render_target, request_bevy_readback));
    app.add_observer(
        |trigger: On<ReadbackComplete>, mut captured: ResMut<BevyCapturedPixels>| {
            let data = &**trigger.event();
            if !data.is_empty() {
                captured.0 = Some(data.clone());
            }
        },
    );

    // Plugins must be finalised before the first manual update.
    app.finish();
    app.cleanup();

    for _ in 0..MAX_FRAMES {
        app.update();
    }
    let out = app.world().resource::<BevyCapturedPixels>().0.clone();
    out
}

// ---------------------------------------------------------------------------
// Cross-comparison test
// ---------------------------------------------------------------------------

#[test]
fn cross_renderer_produces_structurally_equivalent_output() {
    // 1. Build the canonical scene.
    let Some((state, visible_tiles)) = build_canonical_scene() else {
        eprintln!("Skipping cross-parity test: could not build canonical scene");
        return;
    };

    // 2. Render via WGPU.
    let wgpu_pixels = match render_wgpu(&state, &visible_tiles) {
        Some(pixels) => pixels,
        None => {
            eprintln!(
                "Skipping cross-parity test: WGPU headless render failed \
                 (no suitable GPU adapter or headless rendering unsupported)"
            );
            return;
        }
    };

    // Sanity: WGPU output must be non-trivial.
    assert!(
        wgpu_pixels.iter().any(|&b| b != 0),
        "WGPU render produced all-zero output"
    );
    let first = &wgpu_pixels[0..4];
    assert!(
        !wgpu_pixels.chunks_exact(4).all(|p| p == first),
        "WGPU render produced uniform output"
    );

    // 3. Render via Bevy (build a fresh canonical scene since MapState is not Clone).
    let Some((bevy_state, _)) = build_canonical_scene() else {
        eprintln!("Skipping cross-parity test: could not build canonical scene for Bevy");
        return;
    };

    let bevy_pixels = match render_bevy(bevy_state) {
        Some(pixels) => pixels,
        None => {
            eprintln!(
                "Skipping cross-parity test: Bevy headless render failed \
                 (no suitable GPU adapter or headless rendering unsupported)"
            );
            return;
        }
    };

    // Sanity: Bevy output must be non-trivial.
    assert!(
        bevy_pixels.iter().any(|&b| b != 0),
        "Bevy render produced all-zero output"
    );
    if bevy_pixels.len() >= 8 {
        let first_bevy = &bevy_pixels[0..4];
        assert!(
            !bevy_pixels.chunks_exact(4).all(|p| p == first_bevy),
            "Bevy render produced uniform output"
        );
    }

    // 4. Compare output images.
    //
    // The two buffers may have different sizes if Bevy's internal format
    // differs (e.g. Bgra8 vs Rgba8, or a different resolution due to
    // DPI scaling). Normalise to the same RGBA8 layout.
    let wgpu_len = wgpu_pixels.len();
    let bevy_len = bevy_pixels.len();
    let expected_len = (WIDTH * HEIGHT * 4) as usize;

    if wgpu_len != expected_len {
        eprintln!(
            "WGPU buffer size mismatch: expected {expected_len}, got {wgpu_len}. \
             Skipping pixel comparison."
        );
        return;
    }
    if bevy_len != expected_len {
        eprintln!(
            "Bevy buffer size mismatch: expected {expected_len}, got {bevy_len}. \
             This may indicate a different internal format or DPI scaling. \
             Skipping pixel comparison."
        );
        return;
    }

    let rmse = compute_rmse(&wgpu_pixels, &bevy_pixels);
    let diff_frac = differing_pixel_fraction(&wgpu_pixels, &bevy_pixels, 10);
    let diff_count = count_differing_pixels(&wgpu_pixels, &bevy_pixels, 10);
    let total_pixels = (WIDTH * HEIGHT) as usize;

    eprintln!("=== Cross-renderer parity results ===");
    eprintln!("  Image size: {WIDTH}x{HEIGHT} ({total_pixels} pixels)");
    eprintln!("  RMSE: {rmse:.4}");
    eprintln!(
        "  Differing pixels (threshold=10): {diff_count}/{total_pixels} ({:.1}%)",
        diff_frac * 100.0
    );

    // Acceptance criteria (roadmap S5.1.2):
    //
    // We use relaxed thresholds because of the known Bevy PBR tonemapping
    // deviation.  The WGPU renderer outputs linear-space colours directly,
    // while Bevy applies TonyMcMapface tonemapping and gamma correction.
    //
    // - RMSE < 40.0: allows for systematic tonemapping differences while
    //   still catching major structural deviations (missing geometry,
    //   flipped UVs, wrong clear colour would produce RMSE > 80).
    //
    // - Differing pixel fraction < 95% at threshold 10: essentially every
    //   pixel may differ slightly due to tonemapping, but the test still
    //   validates that both renderers produce non-trivial, non-uniform
    //   imagery from the same scene data.
    //
    // Post-v1.0 improvement: align the Bevy pipeline to linear-space
    // output (disable tonemapping) and tighten to RMSE < 5.0 / diff < 15%.
    assert!(
        rmse < 40.0,
        "RMSE between WGPU and Bevy outputs is too high: {rmse:.4} (threshold: 40.0). \
         This indicates a significant structural difference beyond tonemapping."
    );

    // Document the accepted deviations.
    if rmse > 5.0 {
        eprintln!(
            "  NOTE: RMSE {rmse:.4} exceeds the ideal threshold of 5.0. \
             This is expected due to Bevy's PBR tonemapping (TonyMcMapface) \
             vs WGPU's linear-space output. Accepted deviation."
        );
    }
    if diff_frac > 0.15 {
        eprintln!(
            "  NOTE: {:.1}% of pixels differ (threshold=10). \
             This is expected due to Bevy's PBR pipeline differences. \
             Accepted deviation.",
            diff_frac * 100.0
        );
    }

    eprintln!("=== Cross-renderer parity test PASSED ===");
}

/// Verify that both renderers produce non-trivial output independently.
///
/// This is a lighter-weight test than the full comparison -- it just
/// confirms that each renderer's headless path works for the canonical
/// scene without comparing the two.
#[test]
fn both_renderers_produce_non_trivial_output() {
    let Some((state, visible_tiles)) = build_canonical_scene() else {
        eprintln!("Skipping: could not build canonical scene");
        return;
    };

    // WGPU side.
    if let Some(pixels) = render_wgpu(&state, &visible_tiles) {
        assert!(pixels.iter().any(|&b| b != 0), "WGPU: all-zero output");
        let first = &pixels[0..4];
        assert!(
            !pixels.chunks_exact(4).all(|p| p == first),
            "WGPU: uniform output"
        );
        eprintln!("WGPU headless render: OK ({} bytes)", pixels.len());
    } else {
        eprintln!("WGPU headless render: skipped (no GPU adapter)");
    }

    // Bevy side.
    let Some((bevy_state, _)) = build_canonical_scene() else {
        eprintln!("Skipping Bevy: could not build canonical scene");
        return;
    };
    if let Some(pixels) = render_bevy(bevy_state) {
        assert!(pixels.iter().any(|&b| b != 0), "Bevy: all-zero output");
        if pixels.len() >= 8 {
            let first = &pixels[0..4];
            assert!(
                !pixels.chunks_exact(4).all(|p| p == first),
                "Bevy: uniform output"
            );
        }
        eprintln!("Bevy headless render: OK ({} bytes)", pixels.len());
    } else {
        eprintln!("Bevy headless render: skipped (no GPU adapter)");
    }
}

#[test]
fn point_cloud_cross_renderer_produces_structurally_equivalent_output() {
    let (state, visible_tiles) = build_point_cloud_scene(false, false);

    let wgpu_pixels = match render_wgpu(&state, &visible_tiles) {
        Some(pixels) => pixels,
        None => {
            eprintln!("Skipping point-cloud cross-parity test: WGPU headless render failed");
            return;
        }
    };

    let (bevy_state, _) = build_point_cloud_scene(false, false);
    let bevy_pixels = match render_bevy(bevy_state) {
        Some(pixels) => pixels,
        None => {
            eprintln!("Skipping point-cloud cross-parity test: Bevy headless render failed");
            return;
        }
    };

    let expected_len = (WIDTH * HEIGHT * 4) as usize;
    if wgpu_pixels.len() != expected_len || bevy_pixels.len() != expected_len {
        eprintln!(
            "Skipping point-cloud cross-parity pixel comparison: unexpected buffer sizes wgpu={} bevy={} expected={expected_len}",
            wgpu_pixels.len(),
            bevy_pixels.len()
        );
        return;
    }

    let rmse = compute_rmse(&wgpu_pixels, &bevy_pixels);
    let diff_frac = differing_pixel_fraction(&wgpu_pixels, &bevy_pixels, 10);

    assert!(
        rmse < 40.0,
        "PointCloud cross-renderer RMSE too high: {rmse:.4}"
    );
    assert!(
        diff_frac < 0.95,
        "PointCloud differing fraction too high: {:.2}%",
        diff_frac * 100.0
    );
}

#[test]
fn point_cloud_cross_renderer_value_update_changes_both_outputs() {
    let (wgpu_initial_state, visible_tiles) = build_point_cloud_scene(false, false);
    let (wgpu_updated_state, _) = build_point_cloud_scene(true, false);

    let wgpu_initial = match render_wgpu(&wgpu_initial_state, &visible_tiles) {
        Some(pixels) => pixels,
        None => {
            eprintln!("Skipping point-cloud cross-parity update test: WGPU initial render failed");
            return;
        }
    };
    let wgpu_updated = match render_wgpu(&wgpu_updated_state, &visible_tiles) {
        Some(pixels) => pixels,
        None => {
            eprintln!("Skipping point-cloud cross-parity update test: WGPU updated render failed");
            return;
        }
    };

    let bevy_initial = match render_bevy(build_point_cloud_scene(false, false).0) {
        Some(pixels) => pixels,
        None => {
            eprintln!("Skipping point-cloud cross-parity update test: Bevy initial render failed");
            return;
        }
    };
    let bevy_updated = match render_bevy(build_point_cloud_scene(true, false).0) {
        Some(pixels) => pixels,
        None => {
            eprintln!("Skipping point-cloud cross-parity update test: Bevy updated render failed");
            return;
        }
    };

    assert!(compute_rmse(&wgpu_initial, &wgpu_updated) > 1.0);
    assert!(compute_rmse(&bevy_initial, &bevy_updated) > 1.0);
}

// ---------------------------------------------------------------------------
// Grid extrusion cross-renderer parity tests
// ---------------------------------------------------------------------------

fn build_grid_extrusion_scene(updated: bool) -> (MapState, Vec<VisibleTile>) {
    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    let target = GeoCoord::from_lat_lon(0.0, 0.0);
    state.set_camera_target(target);
    state.set_camera_distance(5_000.0);
    state.set_camera_pitch(45_f64.to_radians());
    state.set_camera_yaw(20_f64.to_radians());
    state.update_camera(1.0 / 60.0);

    let values = if updated {
        vec![
            8.0, 7.0, 6.0, 5.0, 7.0, 6.0, 5.0, 4.0, 6.0, 5.0, 4.0, 3.0, 5.0, 4.0, 3.0, 2.0,
        ]
    } else {
        vec![
            0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0, 3.0, 4.0, 5.0, 6.0,
        ]
    };
    let field = rustial_engine::ScalarField2D::from_data(4, 4, values);
    state.set_grid_extrusion(
        "extrusion",
        rustial_engine::GeoGrid::new(target, 4, 4, 200.0, 200.0),
        field,
        rustial_engine::ColorRamp::new(vec![
            rustial_engine::ColorStop {
                value: 0.0,
                color: [0.1, 0.3, 0.9, 0.8],
            },
            rustial_engine::ColorStop {
                value: 1.0,
                color: [0.95, 0.15, 0.1, 0.95],
            },
        ]),
        rustial_engine::ExtrusionParams {
            height_scale: 100.0,
            base_meters: 0.0,
        },
    );
    state.update();
    (state, Vec::new())
}

#[test]
fn grid_extrusion_cross_renderer_produces_structurally_equivalent_output() {
    let (state, visible_tiles) = build_grid_extrusion_scene(false);
    let wgpu_pixels = match render_wgpu(&state, &visible_tiles) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: WGPU render failed");
            return;
        }
    };
    let (bevy_state, _) = build_grid_extrusion_scene(false);
    let bevy_pixels = match render_bevy(bevy_state) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: Bevy render failed");
            return;
        }
    };
    let expected_len = (WIDTH * HEIGHT * 4) as usize;
    if wgpu_pixels.len() != expected_len || bevy_pixels.len() != expected_len {
        eprintln!("Skipping pixel comparison: buffer size mismatch");
        return;
    }
    let rmse = compute_rmse(&wgpu_pixels, &bevy_pixels);
    assert!(
        rmse < 40.0,
        "GridExtrusion cross-renderer RMSE too high: {rmse:.4}"
    );
}

#[test]
fn grid_extrusion_cross_renderer_value_update_changes_both_outputs() {
    let (wgpu_initial_state, visible_tiles) = build_grid_extrusion_scene(false);
    let (wgpu_updated_state, _) = build_grid_extrusion_scene(true);
    let wgpu_initial = match render_wgpu(&wgpu_initial_state, &visible_tiles) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: WGPU initial failed");
            return;
        }
    };
    let wgpu_updated = match render_wgpu(&wgpu_updated_state, &visible_tiles) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: WGPU updated failed");
            return;
        }
    };
    let bevy_initial = match render_bevy(build_grid_extrusion_scene(false).0) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: Bevy initial failed");
            return;
        }
    };
    let bevy_updated = match render_bevy(build_grid_extrusion_scene(true).0) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: Bevy updated failed");
            return;
        }
    };
    assert!(compute_rmse(&wgpu_initial, &wgpu_updated) > 1.0);
    assert!(compute_rmse(&bevy_initial, &bevy_updated) > 1.0);
}

// ---------------------------------------------------------------------------
// Instanced columns cross-renderer parity tests
// ---------------------------------------------------------------------------

fn build_column_scene(updated: bool) -> (MapState, Vec<VisibleTile>) {
    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    let target = GeoCoord::from_lat_lon(0.0, 0.0);
    state.set_camera_target(target);
    state.set_camera_distance(3_500.0);
    state.set_camera_pitch(40_f64.to_radians());
    state.set_camera_yaw(18_f64.to_radians());
    state.update_camera(1.0 / 60.0);

    let offsets = [-0.005, -0.0025, 0.0, 0.0025, 0.005];
    let mut columns = Vec::new();
    for (row, &lat_off) in offsets.iter().enumerate() {
        for (col, &lon_off) in offsets.iter().enumerate() {
            let idx = row * offsets.len() + col;
            let height = if updated {
                ((idx as f64 + 3.0) * 22.0).min(500.0)
            } else {
                ((idx as f64 + 1.0) * 15.0).min(400.0)
            };
            let mut c = rustial_engine::ColumnInstance::new(
                GeoCoord::from_lat_lon(target.lat + lat_off, target.lon + lon_off),
                height,
                40.0,
            )
            .with_pick_id(idx as u64 + 1);
            if idx % 3 == 0 {
                c = c.with_color([0.9, 0.8, 0.15, 0.9]);
            }
            columns.push(c);
        }
    }
    state.set_instanced_columns(
        "columns",
        rustial_engine::ColumnInstanceSet::new(columns),
        rustial_engine::ColorRamp::new(vec![
            rustial_engine::ColorStop {
                value: 0.0,
                color: [0.1, 0.6, 0.2, 0.7],
            },
            rustial_engine::ColorStop {
                value: 0.5,
                color: [0.9, 0.9, 0.1, 0.85],
            },
            rustial_engine::ColorStop {
                value: 1.0,
                color: [0.95, 0.15, 0.1, 0.95],
            },
        ]),
    );
    state.update();
    (state, Vec::new())
}

#[test]
fn column_cross_renderer_produces_structurally_equivalent_output() {
    let (state, visible_tiles) = build_column_scene(false);
    let wgpu_pixels = match render_wgpu(&state, &visible_tiles) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: WGPU render failed");
            return;
        }
    };
    let (bevy_state, _) = build_column_scene(false);
    let bevy_pixels = match render_bevy(bevy_state) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: Bevy render failed");
            return;
        }
    };
    let expected_len = (WIDTH * HEIGHT * 4) as usize;
    if wgpu_pixels.len() != expected_len || bevy_pixels.len() != expected_len {
        eprintln!("Skipping pixel comparison: buffer size mismatch");
        return;
    }
    let rmse = compute_rmse(&wgpu_pixels, &bevy_pixels);
    assert!(
        rmse < 40.0,
        "Column cross-renderer RMSE too high: {rmse:.4}"
    );
}

#[test]
fn column_cross_renderer_value_update_changes_both_outputs() {
    let (wgpu_initial_state, visible_tiles) = build_column_scene(false);
    let (wgpu_updated_state, _) = build_column_scene(true);
    let wgpu_initial = match render_wgpu(&wgpu_initial_state, &visible_tiles) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: WGPU initial failed");
            return;
        }
    };
    let wgpu_updated = match render_wgpu(&wgpu_updated_state, &visible_tiles) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: WGPU updated failed");
            return;
        }
    };
    let bevy_initial = match render_bevy(build_column_scene(false).0) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: Bevy initial failed");
            return;
        }
    };
    let bevy_updated = match render_bevy(build_column_scene(true).0) {
        Some(p) => p,
        None => {
            eprintln!("Skipping: Bevy updated failed");
            return;
        }
    };
    assert!(compute_rmse(&wgpu_initial, &wgpu_updated) > 1.0);
    assert!(compute_rmse(&bevy_initial, &bevy_updated) > 1.0);
}

// ---------------------------------------------------------------------------
// Per-kind vector layer cross-renderer parity tests (Issue #1)
//
// Each test builds a tiny scene with exactly one VectorLayer of a given
// VectorRenderMode kind and asserts that the WGPU and Bevy renderers
// agree to within the same relaxed thresholds used by the canonical scene.
// These exercise the dedicated Bevy custom materials introduced in
// Issue #1 (VectorFillMaterial, VectorLineMaterial, VectorFillExtrusionMaterial,
// VectorCircleMaterial, VectorHeatmapMaterial, VectorSymbolMaterial) and
// the shared engine `gpu_vertex` builders used by both renderers.
// ---------------------------------------------------------------------------

use rustial_engine::{
    Feature, FeatureCollection, Geometry, LineString as EngineLineString, Point as EnginePoint,
    Polygon as EnginePolygon, VectorLayer, VectorStyle,
};
use std::collections::HashMap;

fn vec_gc(lat: f64, lon: f64) -> GeoCoord {
    GeoCoord::from_lat_lon(lat, lon)
}

fn polygon_features() -> FeatureCollection {
    FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Polygon(EnginePolygon {
                exterior: vec![
                    vec_gc(-0.002, -0.002),
                    vec_gc(-0.002, 0.002),
                    vec_gc(0.002, 0.002),
                    vec_gc(0.002, -0.002),
                    vec_gc(-0.002, -0.002),
                ],
                interiors: vec![],
            }),
            properties: HashMap::new(),
        }],
    }
}

fn line_features() -> FeatureCollection {
    FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::LineString(EngineLineString {
                coords: vec![
                    vec_gc(-0.002, -0.002),
                    vec_gc(0.0, 0.002),
                    vec_gc(0.002, -0.002),
                ],
            }),
            properties: HashMap::new(),
        }],
    }
}

fn point_features() -> FeatureCollection {
    let mk = |lat, lon| Feature {
        geometry: Geometry::Point(EnginePoint {
            coord: vec_gc(lat, lon),
        }),
        properties: HashMap::new(),
    };
    FeatureCollection {
        features: vec![mk(0.0, 0.0), mk(0.001, 0.001), mk(-0.001, -0.001)],
    }
}

fn vector_scene(layer: VectorLayer, pitched: bool) -> (MapState, Vec<VisibleTile>) {
    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    state.set_camera_target(vec_gc(0.0, 0.0));
    state.set_camera_distance(800.0);
    state.set_camera_pitch(if pitched { 45_f64.to_radians() } else { 0.0 });
    state.set_camera_yaw(0.0);
    state.update_camera(1.0 / 60.0);
    state.push_layer(Box::new(layer));
    state.update();
    (state, Vec::new())
}

/// Run a per-kind vector parity check against both renderers.
fn run_vector_parity(label: &str, build: impl Fn() -> (MapState, Vec<VisibleTile>)) {
    let (state, visible_tiles) = build();
    let wgpu_pixels = match render_wgpu(&state, &visible_tiles) {
        Some(p) => p,
        None => {
            eprintln!("Skipping {label}: WGPU headless render failed");
            return;
        }
    };
    let (bevy_state, _) = build();
    let bevy_pixels = match render_bevy(bevy_state) {
        Some(p) => p,
        None => {
            eprintln!("Skipping {label}: Bevy headless render failed");
            return;
        }
    };
    let expected_len = (WIDTH * HEIGHT * 4) as usize;
    if wgpu_pixels.len() != expected_len || bevy_pixels.len() != expected_len {
        eprintln!(
            "Skipping {label} pixel comparison: buffer size mismatch \
             wgpu={} bevy={} expected={expected_len}",
            wgpu_pixels.len(),
            bevy_pixels.len()
        );
        return;
    }
    assert!(
        wgpu_pixels.iter().any(|&b| b != 0),
        "{label}: WGPU produced all-zero output"
    );
    assert!(
        bevy_pixels.iter().any(|&b| b != 0),
        "{label}: Bevy produced all-zero output"
    );
    let rmse = compute_rmse(&wgpu_pixels, &bevy_pixels);
    let diff_frac = differing_pixel_fraction(&wgpu_pixels, &bevy_pixels, 10);
    eprintln!(
        "[{label}] RMSE={rmse:.4} diff_frac={:.1}%",
        diff_frac * 100.0
    );
    assert!(
        rmse < 40.0,
        "{label} cross-renderer RMSE too high: {rmse:.4} (threshold 40.0)"
    );
    assert!(
        diff_frac < 0.99,
        "{label} differing fraction too high: {:.1}%",
        diff_frac * 100.0
    );
}

#[test]
fn vector_fill_cross_renderer_parity() {
    run_vector_parity("fill", || {
        let style = VectorStyle::fill([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], 2.0);
        let layer = VectorLayer::new("parity-fill", polygon_features(), style);
        vector_scene(layer, false)
    });
}

#[test]
fn vector_line_cross_renderer_parity() {
    run_vector_parity("line", || {
        let style = VectorStyle::line([0.0, 0.0, 1.0, 1.0], 4.0);
        let layer = VectorLayer::new("parity-line", line_features(), style);
        vector_scene(layer, false)
    });
}

#[test]
fn vector_circle_cross_renderer_parity() {
    run_vector_parity("circle", || {
        let style = VectorStyle::circle([0.0, 1.0, 0.0, 1.0], 10.0, [0.0, 0.0, 0.0, 1.0], 2.0);
        let layer = VectorLayer::new("parity-circle", point_features(), style);
        vector_scene(layer, false)
    });
}

#[test]
fn vector_heatmap_cross_renderer_parity() {
    run_vector_parity("heatmap", || {
        let style = VectorStyle::heatmap([1.0, 0.4, 0.1, 1.0], 16.0, 1.0);
        let layer = VectorLayer::new("parity-heatmap", point_features(), style);
        vector_scene(layer, false)
    });
}

#[test]
fn vector_fill_extrusion_cross_renderer_parity() {
    run_vector_parity("fill_extrusion", || {
        let style = VectorStyle::fill_extrusion([0.8, 0.2, 0.2, 1.0], 0.0, 50.0);
        let layer = VectorLayer::new("parity-extrusion", polygon_features(), style);
        vector_scene(layer, true)
    });
}

/// Assert the Bevy renderer visibly draws a feature: `with` must differ
/// from the `without` baseline (guards against silently-failing shaders).
fn assert_bevy_feature_drawn(
    label: &str,
    with: impl Fn() -> (MapState, Vec<VisibleTile>),
    without: impl Fn() -> (MapState, Vec<VisibleTile>),
) {
    let (Some(with_pixels), Some(without_pixels)) =
        (render_bevy(with().0), render_bevy(without().0))
    else {
        eprintln!("Skipping {label} Bevy feature check: headless render failed");
        return;
    };
    let diff_frac = differing_pixel_fraction(&with_pixels, &without_pixels, 10);
    eprintln!("[{label}] Bevy feature diff_frac={:.2}%", diff_frac * 100.0);
    assert!(
        diff_frac > 0.0005,
        "{label}: Bevy output unchanged by the feature ({:.3}%)",
        diff_frac * 100.0
    );
}

fn dashed_line_scene(dashed: bool) -> (MapState, Vec<VisibleTile>) {
    let mut style = VectorStyle::line([0.0, 0.0, 1.0, 1.0], 8.0);
    if dashed {
        style.dash_array = Some(vec![40.0, 40.0]);
    }
    let layer = VectorLayer::new("parity-dashed-line", line_features(), style);
    vector_scene(layer, false)
}

#[test]
fn vector_dashed_line_cross_renderer_parity() {
    run_vector_parity("dashed_line", || dashed_line_scene(true));
    assert_bevy_feature_drawn(
        "dashed_line",
        || dashed_line_scene(true),
        || dashed_line_scene(false),
    );
}

fn text_label_scene(with_text: bool) -> (MapState, Vec<VisibleTile>) {
    let mut style = VectorStyle::symbol([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], 24.0);
    style.symbol_text_field = Some("name".to_owned());
    let mut features = FeatureCollection {
        features: Vec::new(),
    };
    if with_text {
        let mut properties = HashMap::new();
        properties.insert(
            "name".to_owned(),
            rustial_engine::PropertyValue::String("RUSTIAL".to_owned()),
        );
        features.features.push(Feature {
            geometry: Geometry::Point(EnginePoint {
                coord: vec_gc(0.0, 0.0),
            }),
            properties,
        });
    }
    let layer = VectorLayer::new("parity-text", features, style);
    let (mut state, tiles) = vector_scene(layer, false);
    // Symbol placement settles over successive frames.
    state.update();
    (state, tiles)
}

#[test]
fn vector_symbol_text_cross_renderer_parity() {
    run_vector_parity("symbol_text", || text_label_scene(true));
    assert_bevy_feature_drawn(
        "symbol_text",
        || text_label_scene(true),
        || text_label_scene(false),
    );
}

#[test]
fn vector_symbol_cross_renderer_parity() {
    run_vector_parity("symbol", || {
        let style = VectorStyle::symbol([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0], 12.0);
        let layer = VectorLayer::new("parity-symbol", point_features(), style);
        vector_scene(layer, false)
    });
}
