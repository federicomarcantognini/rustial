use rustial::{
    AltitudeMode, ColorRamp, ColorStop, ColumnInstance, ColumnInstanceSet, ExtrusionParams,
    GeoCoord, GeoGrid, MapBuilder, MapState, PointInstance, PointInstanceSet, ScalarField2D,
};

pub const ALPINE_CENTER_LAT: f64 = 46.5000;
pub const ALPINE_CENTER_LON: f64 = 7.6500;

pub const WGPU_CENTER_LAT: f64 = 0.0;
pub const WGPU_CENTER_LON: f64 = 0.0;
pub const WGPU_GRID_SIZE: usize = 8;
pub const WGPU_CELL_SIZE: f64 = 120.0;

const METERS_PER_DEG_LAT: f64 = 111_320.0;

pub fn build_wgpu_visualization_state() -> MapState {
    let center = GeoCoord::from_lat_lon(WGPU_CENTER_LAT, WGPU_CENTER_LON);

    let mut state = MapBuilder::new()
        .center(WGPU_CENTER_LAT, WGPU_CENTER_LON)
        .zoom(15)
        .pitch(55_f64.to_radians())
        .viewport(1280, 720)
        .build();

    install_wgpu_visualization_layers(&mut state, center);
    state.update();
    state
}

pub fn install_wgpu_visualization_layers(state: &mut MapState, center: GeoCoord) {
    state.set_grid_scalar(
        "grid-scalar",
        GeoGrid::new(
            offset_north(center, -500.0, -500.0),
            WGPU_GRID_SIZE,
            WGPU_GRID_SIZE,
            WGPU_CELL_SIZE,
            WGPU_CELL_SIZE,
        ),
        build_wgpu_scalar_field(WGPU_GRID_SIZE),
        wgpu_scalar_ramp(),
    );

    state.set_grid_extrusion(
        "grid-extrusion",
        GeoGrid::new(offset_north(center, 200.0, -500.0), 6, 6, 150.0, 150.0),
        build_wgpu_extrusion_field(6),
        wgpu_extrusion_ramp(),
        ExtrusionParams {
            height_scale: 200.0,
            base_meters: 0.0,
        },
    );

    state.set_instanced_columns("columns", build_wgpu_columns(center), wgpu_columns_ramp());
    state.set_point_cloud("points", build_wgpu_points(center), wgpu_points_ramp());
}

pub fn install_alpine_visualization_layers(state: &mut MapState) {
    let center = alpine_center();

    let mut scalar_grid = GeoGrid::new(
        offset_south(center, -900.0, -900.0, 90.0),
        8,
        8,
        120.0,
        120.0,
    );
    scalar_grid.altitude_mode = AltitudeMode::RelativeToGround;

    let mut extrusion_grid = GeoGrid::new(
        offset_south(center, 120.0, -900.0, 40.0),
        7,
        7,
        135.0,
        135.0,
    );
    extrusion_grid.altitude_mode = AltitudeMode::RelativeToGround;

    state.set_grid_scalar(
        "viz-grid-scalar",
        scalar_grid,
        build_alpine_scalar_field(8, 8),
        alpine_scalar_ramp(),
    );

    state.set_grid_extrusion(
        "viz-grid-extrusion",
        extrusion_grid,
        build_alpine_extrusion_field(7, 7),
        alpine_extrusion_ramp(),
        rustial::ExtrusionParams {
            height_scale: 260.0,
            base_meters: 40.0,
        },
    );

    state.set_instanced_columns(
        "viz-columns",
        build_alpine_columns(center),
        alpine_columns_ramp(),
    );

    state.set_point_cloud(
        "viz-points",
        build_alpine_points(center),
        alpine_points_ramp(),
    );
}

pub fn alpine_center() -> GeoCoord {
    GeoCoord::from_lat_lon(ALPINE_CENTER_LAT, ALPINE_CENTER_LON)
}

fn build_wgpu_scalar_field(size: usize) -> ScalarField2D {
    let mut data = Vec::with_capacity(size * size);
    for row in 0..size {
        for col in 0..size {
            let x = col as f32 / (size - 1).max(1) as f32;
            let y = row as f32 / (size - 1).max(1) as f32;
            let dx = x - 0.45;
            let dy = y - 0.55;
            data.push((-(dx * dx + dy * dy) * 10.0).exp());
        }
    }
    ScalarField2D::from_data(size, size, data)
}

fn build_wgpu_extrusion_field(size: usize) -> ScalarField2D {
    let mut data = Vec::with_capacity(size * size);
    for row in 0..size {
        for col in 0..size {
            let x = col as f32 / (size - 1).max(1) as f32;
            let y = row as f32 / (size - 1).max(1) as f32;
            let wave = (x * std::f32::consts::PI * 2.0).sin() * 0.3 + 0.5;
            let peak = (-(x - 0.7).powi(2) * 15.0 - (y - 0.4).powi(2) * 15.0).exp();
            data.push((wave + peak).max(0.0));
        }
    }
    ScalarField2D::from_data(size, size, data)
}

fn build_wgpu_columns(center: GeoCoord) -> ColumnInstanceSet {
    let mut columns = Vec::new();
    for i in 0..6 {
        for j in 0..3 {
            let east = -500.0 + i as f64 * 100.0;
            let north = 200.0 + j as f64 * 120.0;
            let height = 50.0 + (i * 3 + j) as f64 * 25.0;
            let mut column = ColumnInstance::new(offset_north(center, east, north), height, 35.0)
                .with_pick_id((i * 3 + j) as u64 + 1);
            if (i + j) % 3 == 0 {
                column = column.with_color([0.9, 0.8, 0.15, 0.9]);
            }
            columns.push(column);
        }
    }
    ColumnInstanceSet::new(columns)
}

fn build_wgpu_points(center: GeoCoord) -> PointInstanceSet {
    let mut points = Vec::new();
    for i in 0..25 {
        let angle = i as f64 * 0.25;
        let radius = 150.0 + i as f64 * 10.0;
        let east = 400.0 + angle.cos() * radius;
        let north = 300.0 + angle.sin() * radius;
        let mut point = PointInstance::new(
            offset_north(center, east, north),
            12.0 + (i % 5) as f64 * 4.0,
        )
        .with_pick_id(i as u64 + 100)
        .with_intensity(i as f32 / 24.0);
        if i % 4 == 0 {
            point = point.with_color([0.95, 0.85, 0.2, 0.9]);
        }
        points.push(point);
    }
    PointInstanceSet::new(points)
}

fn build_alpine_scalar_field(rows: usize, cols: usize) -> ScalarField2D {
    let mut data = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let x = col as f32 / (cols.saturating_sub(1).max(1)) as f32;
            let y = row as f32 / (rows.saturating_sub(1).max(1)) as f32;
            let dx = x - 0.45;
            let dy = y - 0.55;
            let gaussian = (-(dx * dx + dy * dy) * 10.0).exp();
            let ridge = (1.0 - (x - 0.2).abs() * 2.2).max(0.0) * 0.35;
            data.push(gaussian + ridge);
        }
    }
    ScalarField2D::from_data(rows, cols, data)
}

fn build_alpine_extrusion_field(rows: usize, cols: usize) -> ScalarField2D {
    let mut data = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let x = col as f32 / (cols.saturating_sub(1).max(1)) as f32;
            let y = row as f32 / (rows.saturating_sub(1).max(1)) as f32;
            let wave_x = (x * std::f32::consts::PI * 2.0).sin() * 0.35 + 0.45;
            let wave_y = (y * std::f32::consts::PI * 1.5).cos() * 0.25 + 0.35;
            let peak = (-(x - 0.7).powi(2) * 18.0 - (y - 0.35).powi(2) * 18.0).exp();
            data.push((wave_x + wave_y + peak).max(0.0));
        }
    }
    ScalarField2D::from_data(rows, cols, data)
}

fn build_alpine_columns(center: GeoCoord) -> ColumnInstanceSet {
    let offsets = [
        (-900.0, 180.0, 220.0, 120.0, [0.95, 0.32, 0.22, 0.92]),
        (-680.0, 320.0, 340.0, 130.0, [0.98, 0.62, 0.18, 0.92]),
        (-460.0, 250.0, 480.0, 140.0, [0.98, 0.84, 0.22, 0.95]),
        (-820.0, 520.0, 390.0, 125.0, [0.42, 0.86, 0.30, 0.92]),
        (-610.0, 640.0, 270.0, 120.0, [0.20, 0.72, 0.95, 0.90]),
        (-380.0, 500.0, 560.0, 150.0, [0.46, 0.34, 0.96, 0.92]),
    ];

    let columns = offsets
        .into_iter()
        .enumerate()
        .map(|(idx, (east, south, height, width, color))| {
            let mut column =
                ColumnInstance::new(offset_south(center, east, south, 70.0), height, width)
                    .with_base(25.0)
                    .with_pick_id((idx + 1) as u64)
                    .with_color(color);
            column.altitude_mode = AltitudeMode::RelativeToGround;
            column
        })
        .collect();

    ColumnInstanceSet::new(columns)
}

fn build_alpine_points(center: GeoCoord) -> PointInstanceSet {
    let offsets = [
        (220.0, 220.0, 45.0, 0.10, [0.18, 0.82, 1.0, 0.92]),
        (420.0, 320.0, 58.0, 0.20, [0.26, 0.95, 0.72, 0.92]),
        (620.0, 180.0, 72.0, 0.35, [0.92, 0.98, 0.32, 0.95]),
        (760.0, 360.0, 50.0, 0.45, [1.0, 0.72, 0.20, 0.95]),
        (320.0, 560.0, 66.0, 0.60, [1.0, 0.42, 0.22, 0.95]),
        (540.0, 660.0, 54.0, 0.75, [0.96, 0.24, 0.62, 0.95]),
        (760.0, 560.0, 48.0, 0.88, [0.76, 0.30, 1.0, 0.95]),
        (900.0, 720.0, 60.0, 1.00, [0.40, 0.58, 1.0, 0.95]),
    ];

    let points = offsets
        .into_iter()
        .enumerate()
        .map(|(idx, (east, south, radius, intensity, color))| {
            PointInstance::new(offset_south(center, east, south, 90.0), radius)
                .with_pick_id((idx + 1) as u64)
                .with_intensity(intensity)
                .with_color(color)
                .with_altitude_mode(AltitudeMode::RelativeToGround)
        })
        .collect();

    PointInstanceSet::new(points)
}

fn wgpu_scalar_ramp() -> ColorRamp {
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.05, 0.15, 0.65, 0.6],
        },
        ColorStop {
            value: 0.5,
            color: [0.2, 0.85, 0.6, 0.75],
        },
        ColorStop {
            value: 1.0,
            color: [0.95, 0.2, 0.1, 0.9],
        },
    ])
}

fn wgpu_extrusion_ramp() -> ColorRamp {
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.1, 0.3, 0.9, 0.8],
        },
        ColorStop {
            value: 0.5,
            color: [0.8, 0.8, 0.2, 0.85],
        },
        ColorStop {
            value: 1.0,
            color: [0.95, 0.15, 0.1, 0.95],
        },
    ])
}

fn wgpu_columns_ramp() -> ColorRamp {
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.1, 0.6, 0.2, 0.7],
        },
        ColorStop {
            value: 0.5,
            color: [0.9, 0.9, 0.1, 0.85],
        },
        ColorStop {
            value: 1.0,
            color: [0.95, 0.15, 0.1, 0.95],
        },
    ])
}

fn wgpu_points_ramp() -> ColorRamp {
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.1, 0.2, 0.9, 0.5],
        },
        ColorStop {
            value: 0.5,
            color: [0.2, 0.9, 0.8, 0.8],
        },
        ColorStop {
            value: 1.0,
            color: [0.95, 0.2, 0.1, 0.95],
        },
    ])
}

fn alpine_scalar_ramp() -> ColorRamp {
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.05, 0.10, 0.42, 0.12],
        },
        ColorStop {
            value: 0.35,
            color: [0.10, 0.55, 0.92, 0.22],
        },
        ColorStop {
            value: 0.65,
            color: [0.12, 0.82, 0.48, 0.32],
        },
        ColorStop {
            value: 1.0,
            color: [0.98, 0.92, 0.20, 0.42],
        },
    ])
}

fn alpine_extrusion_ramp() -> ColorRamp {
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.14, 0.24, 0.82, 0.82],
        },
        ColorStop {
            value: 0.45,
            color: [0.20, 0.82, 0.84, 0.88],
        },
        ColorStop {
            value: 0.75,
            color: [0.98, 0.78, 0.26, 0.92],
        },
        ColorStop {
            value: 1.0,
            color: [0.98, 0.32, 0.18, 0.96],
        },
    ])
}

fn alpine_columns_ramp() -> ColorRamp {
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.22, 0.66, 0.96, 0.92],
        },
        ColorStop {
            value: 0.5,
            color: [0.36, 0.92, 0.42, 0.92],
        },
        ColorStop {
            value: 1.0,
            color: [0.98, 0.76, 0.18, 0.95],
        },
    ])
}

fn alpine_points_ramp() -> ColorRamp {
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.30, 0.50, 1.0, 0.90],
        },
        ColorStop {
            value: 0.5,
            color: [0.28, 0.95, 0.78, 0.92],
        },
        ColorStop {
            value: 1.0,
            color: [1.0, 0.30, 0.48, 0.95],
        },
    ])
}

fn offset_north(center: GeoCoord, east_meters: f64, north_meters: f64) -> GeoCoord {
    let lat = center.lat + north_meters / METERS_PER_DEG_LAT;
    let lon =
        center.lon + east_meters / (METERS_PER_DEG_LAT * center.lat.to_radians().cos().max(0.01));
    GeoCoord::from_lat_lon(lat, lon)
}

fn offset_south(origin: GeoCoord, east_meters: f64, south_meters: f64, alt: f64) -> GeoCoord {
    let lat = origin.lat - south_meters / METERS_PER_DEG_LAT;
    let cos_lat = origin.lat.to_radians().cos().max(1e-10);
    let lon = origin.lon + east_meters / (METERS_PER_DEG_LAT * cos_lat);
    GeoCoord::new(lat, lon, alt)
}
