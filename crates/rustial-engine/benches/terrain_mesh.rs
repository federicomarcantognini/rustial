use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rustial_engine::{
    build_terrain_mesh, CameraProjection, ElevationGrid, FlatElevationSource, TerrainConfig,
    TerrainManager, TileId, WebMercator, WorldBounds, WorldCoord,
};

fn full_world_bounds() -> WorldBounds {
    let extent = WebMercator::max_extent();
    WorldBounds::new(
        WorldCoord::new(-extent, -extent, 0.0),
        WorldCoord::new(extent, extent, 0.0),
    )
}

fn bench_terrain_mesh_64(c: &mut Criterion) {
    let tile = TileId::new(14, 8800, 5400);
    let elev = ElevationGrid::flat(tile, 64, 64);
    c.bench_function("terrain_mesh build 64x64", |b| {
        b.iter(|| {
            build_terrain_mesh(
                black_box(&tile),
                black_box(&elev),
                black_box(CameraProjection::WebMercator),
                black_box(64),
                black_box(1.0),
                black_box(100.0),
                black_box(1),
            )
        })
    });
}

fn bench_terrain_mesh_128(c: &mut Criterion) {
    let tile = TileId::new(14, 8800, 5400);
    let elev = ElevationGrid::flat(tile, 128, 128);
    c.bench_function("terrain_mesh build 128x128", |b| {
        b.iter(|| {
            build_terrain_mesh(
                black_box(&tile),
                black_box(&elev),
                black_box(CameraProjection::WebMercator),
                black_box(128),
                black_box(1.0),
                black_box(100.0),
                black_box(1),
            )
        })
    });
}

fn bench_terrain_manager_update_cached_64(c: &mut Criterion) {
    let mut manager = TerrainManager::new(
        TerrainConfig {
            enabled: true,
            mesh_resolution: 64,
            source: Box::new(FlatElevationSource::new(64, 64)),
            ..TerrainConfig::default()
        },
        256,
    );
    let bounds = full_world_bounds();

    manager.update(
        &bounds,
        0,
        (0.0, 0.0),
        CameraProjection::WebMercator,
        10_000_000.0,
        0.0,
    );
    manager.update(
        &bounds,
        0,
        (0.0, 0.0),
        CameraProjection::WebMercator,
        10_000_000.0,
        0.0,
    );

    c.bench_function("terrain_manager update cached z0 mesh=64", |b| {
        b.iter(|| {
            let meshes = manager.update(
                black_box(&bounds),
                black_box(0),
                black_box((0.0, 0.0)),
                black_box(CameraProjection::WebMercator),
                black_box(10_000_000.0),
                black_box(0.0),
            );
            black_box(meshes.len())
        })
    });
}

fn bench_terrain_manager_update_cached_pitched(c: &mut Criterion) {
    let mut manager = TerrainManager::new(
        TerrainConfig {
            enabled: true,
            mesh_resolution: 64,
            source: Box::new(FlatElevationSource::new(64, 64)),
            ..TerrainConfig::default()
        },
        256,
    );
    let bounds = full_world_bounds();

    manager.update(
        &bounds,
        5,
        (0.0, 0.0),
        CameraProjection::WebMercator,
        2_500_000.0,
        1.1,
    );
    manager.update(
        &bounds,
        5,
        (0.0, 0.0),
        CameraProjection::WebMercator,
        2_500_000.0,
        1.1,
    );

    c.bench_function("terrain_manager update cached pitched z5 mesh=64", |b| {
        b.iter(|| {
            let meshes = manager.update(
                black_box(&bounds),
                black_box(5),
                black_box((0.0, 0.0)),
                black_box(CameraProjection::WebMercator),
                black_box(2_500_000.0),
                black_box(1.1),
            );
            black_box(meshes.len())
        })
    });
}

criterion_group!(
    benches,
    bench_terrain_mesh_64,
    bench_terrain_mesh_128,
    bench_terrain_manager_update_cached_64,
    bench_terrain_manager_update_cached_pitched,
);
criterion_main!(benches);
