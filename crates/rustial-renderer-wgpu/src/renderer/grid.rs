//! Grid scalar and grid extrusion geometry, texture, and uniform helpers.

use super::*;

pub(super) fn build_grid_scalar_geometry(
    grid: &rustial_engine::GeoGrid,
    state: &MapState,
    scene_origin: DVec3,
) -> (Vec<GridScalarVertex>, Vec<u32>) {
    let rows = grid.rows.max(1);
    let cols = grid.cols.max(1);
    let mut vertices = Vec::with_capacity((rows + 1) * (cols + 1));
    let mut indices = Vec::with_capacity(rows * cols * 6);

    for row in 0..=rows {
        for col in 0..=cols {
            let u = col as f32 / cols as f32;
            let v = row as f32 / rows as f32;
            let coord = grid_corner_coord(grid, row, col, state);
            let projected = state.camera().projection().project(&coord);
            vertices.push(GridScalarVertex {
                position: [
                    (projected.position.x - scene_origin.x) as f32,
                    (projected.position.y - scene_origin.y) as f32,
                    (projected.position.z - scene_origin.z + 0.05) as f32,
                ],
                uv: [u, v],
            });
        }
    }

    for row in 0..rows {
        for col in 0..cols {
            let tl = (row * (cols + 1) + col) as u32;
            let tr = tl + 1;
            let bl = ((row + 1) * (cols + 1) + col) as u32;
            let br = bl + 1;
            indices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
        }
    }

    (vertices, indices)
}

pub(super) fn grid_corner_coord(
    grid: &rustial_engine::GeoGrid,
    row: usize,
    col: usize,
    state: &MapState,
) -> rustial_math::GeoCoord {
    let dx = col as f64 * grid.cell_width;
    let dy = row as f64 * grid.cell_height;
    let (sin_r, cos_r) = grid.rotation.sin_cos();
    let rx = dx * cos_r - dy * sin_r;
    let ry = dx * sin_r + dy * cos_r;
    let coord = offset_geo_coord(&grid.origin, rx, ry);
    let altitude = resolve_grid_surface_altitude(grid, &coord, state);
    rustial_math::GeoCoord::new(coord.lat, coord.lon, altitude)
}

pub(super) fn create_grid_scalar_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    field: &rustial_engine::ScalarField2D,
) -> wgpu::Texture {
    let size = wgpu::Extent3d {
        width: field.cols.max(1) as u32,
        height: field.rows.max(1) as u32,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("grid_scalar_field_texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_grid_scalar_texture(queue, &texture, field);
    texture
}

pub(super) fn write_grid_scalar_texture(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    field: &rustial_engine::ScalarField2D,
) {
    let size = wgpu::Extent3d {
        width: field.cols.max(1) as u32,
        height: field.rows.max(1) as u32,
        depth_or_array_layers: 1,
    };
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&field.data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(field.cols.max(1) as u32 * 4),
            rows_per_image: Some(field.rows.max(1) as u32),
        },
        size,
    );
}

pub(super) fn create_grid_scalar_ramp_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ramp: &rustial_engine::ColorRamp,
) -> wgpu::Texture {
    let width = 256u32;
    let data = ramp.as_texture_data(width);
    let size = wgpu::Extent3d {
        width,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("grid_scalar_ramp_texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(1),
        },
        size,
    );
    texture
}

pub(super) fn build_grid_scalar_uniform(
    grid: &rustial_engine::GeoGrid,
    field: &rustial_engine::ScalarField2D,
    state: &MapState,
    scene_origin: DVec3,
    opacity: f32,
) -> GridScalarUniform {
    let projection_kind = match state.camera().projection() {
        rustial_engine::CameraProjection::WebMercator => 0.0,
        rustial_engine::CameraProjection::Equirectangular => 1.0,
        _ => 0.0,
    };
    let base_altitude = match grid.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => 0.0,
        rustial_engine::AltitudeMode::RelativeToGround => grid.origin.alt as f32,
        rustial_engine::AltitudeMode::Absolute => grid.origin.alt as f32,
    };
    GridScalarUniform {
        origin_counts: [
            grid.origin.lat as f32,
            grid.origin.lon as f32,
            grid.rows as f32,
            grid.cols as f32,
        ],
        grid_params: [
            grid.cell_width as f32,
            grid.cell_height as f32,
            grid.rotation as f32,
            opacity,
        ],
        scene_origin: [
            scene_origin.x as f32,
            scene_origin.y as f32,
            scene_origin.z as f32,
            projection_kind,
        ],
        value_params: [
            field.min,
            field.max,
            field.nan_value.unwrap_or(0.0),
            if field.nan_value.is_some() { 1.0 } else { 0.0 },
        ],
        base_altitude: [base_altitude, 0.0, 0.0, 0.0],
    }
}

pub(super) fn grid_scalar_ramp_fingerprint(ramp: &rustial_engine::ColorRamp) -> u64 {
    let mut h = ramp.stops.len() as u64;
    for stop in &ramp.stops {
        h = h
            .wrapping_mul(31)
            .wrapping_add(stop.value.to_bits() as u64)
            .wrapping_mul(31)
            .wrapping_add(stop.color[0].to_bits() as u64)
            .wrapping_mul(31)
            .wrapping_add(stop.color[1].to_bits() as u64)
            .wrapping_mul(31)
            .wrapping_add(stop.color[2].to_bits() as u64)
            .wrapping_mul(31)
            .wrapping_add(stop.color[3].to_bits() as u64);
    }
    h
}

pub(super) fn grid_extrusion_params_fingerprint(params: &rustial_engine::ExtrusionParams) -> u64 {
    (params.height_scale.to_bits())
        .wrapping_mul(31)
        .wrapping_add(params.base_meters.to_bits())
}

pub(super) fn grid_extrusion_grid_fingerprint(grid: &rustial_engine::GeoGrid) -> u64 {
    let mut h = 17u64;
    h = h.wrapping_mul(31).wrapping_add(grid.origin.lat.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.origin.lon.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.origin.alt.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.rows as u64);
    h = h.wrapping_mul(31).wrapping_add(grid.cols as u64);
    h = h.wrapping_mul(31).wrapping_add(grid.cell_width.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.cell_height.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.rotation.to_bits());
    h = h.wrapping_mul(31).wrapping_add(match grid.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => 0,
        rustial_engine::AltitudeMode::RelativeToGround => 1,
        rustial_engine::AltitudeMode::Absolute => 2,
    });
    h
}

pub(super) fn build_grid_extrusion_geometry(
    grid: &rustial_engine::GeoGrid,
    field: &rustial_engine::ScalarField2D,
    ramp: &rustial_engine::ColorRamp,
    params: &rustial_engine::ExtrusionParams,
    state: &MapState,
    scene_origin: DVec3,
) -> (Vec<GridExtrusionVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for row in 0..grid.rows {
        for col in 0..grid.cols {
            let Some(value) = field.sample(row, col) else {
                continue;
            };

            let t = field.normalized(row, col).unwrap_or(0.5);
            let color = ramp.evaluate(t);
            let corners = grid_cell_corners_world(grid, row, col, state, scene_origin, params);
            append_extruded_cell_geometry(
                &mut vertices,
                &mut indices,
                corners,
                value * params.height_scale as f32,
                color,
            );
        }
    }

    (vertices, indices)
}

pub(super) fn append_extruded_cell_geometry(
    vertices: &mut Vec<GridExtrusionVertex>,
    indices: &mut Vec<u32>,
    corners: [[f32; 3]; 4],
    extrusion_height: f32,
    color: [f32; 4],
) {
    let [nw, ne, sw, se] = corners;
    let top = [
        [nw[0], nw[1], nw[2] + extrusion_height],
        [ne[0], ne[1], ne[2] + extrusion_height],
        [sw[0], sw[1], sw[2] + extrusion_height],
        [se[0], se[1], se[2] + extrusion_height],
    ];
    let base = [nw, ne, sw, se];

    append_quad(
        vertices,
        indices,
        top[0],
        top[1],
        top[2],
        top[3],
        [0.0, 0.0, 1.0],
        color,
    );
    append_quad(
        vertices,
        indices,
        base[0],
        base[1],
        top[0],
        top[1],
        [0.0, -1.0, 0.0],
        color,
    );
    append_quad(
        vertices,
        indices,
        top[2],
        top[3],
        base[2],
        base[3],
        [0.0, 1.0, 0.0],
        color,
    );
    append_quad(
        vertices,
        indices,
        base[0],
        top[0],
        base[2],
        top[2],
        [-1.0, 0.0, 0.0],
        color,
    );
    append_quad(
        vertices,
        indices,
        top[1],
        base[1],
        top[3],
        base[3],
        [1.0, 0.0, 0.0],
        color,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append_quad(
    vertices: &mut Vec<GridExtrusionVertex>,
    indices: &mut Vec<u32>,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    d: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
) {
    let base_index = vertices.len() as u32;
    vertices.extend_from_slice(&[
        GridExtrusionVertex {
            position: a,
            normal,
            color,
        },
        GridExtrusionVertex {
            position: b,
            normal,
            color,
        },
        GridExtrusionVertex {
            position: c,
            normal,
            color,
        },
        GridExtrusionVertex {
            position: d,
            normal,
            color,
        },
    ]);
    indices.extend_from_slice(&[
        base_index,
        base_index + 2,
        base_index + 1,
        base_index + 1,
        base_index + 2,
        base_index + 3,
    ]);
}

pub(super) fn grid_cell_corners_world(
    grid: &rustial_engine::GeoGrid,
    row: usize,
    col: usize,
    state: &MapState,
    scene_origin: DVec3,
    params: &rustial_engine::ExtrusionParams,
) -> [[f32; 3]; 4] {
    let nw = project_grid_offset(
        grid,
        col as f64 * grid.cell_width,
        row as f64 * grid.cell_height,
        state,
        scene_origin,
        params,
    );
    let ne = project_grid_offset(
        grid,
        (col + 1) as f64 * grid.cell_width,
        row as f64 * grid.cell_height,
        state,
        scene_origin,
        params,
    );
    let sw = project_grid_offset(
        grid,
        col as f64 * grid.cell_width,
        (row + 1) as f64 * grid.cell_height,
        state,
        scene_origin,
        params,
    );
    let se = project_grid_offset(
        grid,
        (col + 1) as f64 * grid.cell_width,
        (row + 1) as f64 * grid.cell_height,
        state,
        scene_origin,
        params,
    );
    [nw, ne, sw, se]
}

pub(super) fn project_grid_offset(
    grid: &rustial_engine::GeoGrid,
    dx: f64,
    dy: f64,
    state: &MapState,
    scene_origin: DVec3,
    params: &rustial_engine::ExtrusionParams,
) -> [f32; 3] {
    let (sin_r, cos_r) = grid.rotation.sin_cos();
    let rx = dx * cos_r - dy * sin_r;
    let ry = dx * sin_r + dy * cos_r;
    let coord = offset_geo_coord(&grid.origin, rx, ry);
    let altitude = resolve_grid_base_altitude(grid, &coord, state, params) as f64;
    let elevated_coord = rustial_math::GeoCoord::new(coord.lat, coord.lon, altitude);
    let projected = state.camera().projection().project(&elevated_coord);
    [
        (projected.position.x - scene_origin.x) as f32,
        (projected.position.y - scene_origin.y) as f32,
        (projected.position.z - scene_origin.z) as f32,
    ]
}

pub(super) fn offset_geo_coord(
    origin: &rustial_math::GeoCoord,
    dx_meters: f64,
    dy_meters: f64,
) -> rustial_math::GeoCoord {
    const METERS_PER_DEG_LAT: f64 = 111_320.0;
    let lat = origin.lat - dy_meters / METERS_PER_DEG_LAT;
    let cos_lat = origin.lat.to_radians().cos().max(1e-10);
    let lon = origin.lon + dx_meters / (METERS_PER_DEG_LAT * cos_lat);
    rustial_math::GeoCoord::new(lat, lon, origin.alt)
}

pub(super) fn resolve_grid_base_altitude(
    grid: &rustial_engine::GeoGrid,
    coord: &rustial_math::GeoCoord,
    state: &MapState,
    params: &rustial_engine::ExtrusionParams,
) -> f32 {
    let terrain = state.elevation_at(coord).unwrap_or(0.0);
    match grid.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => (terrain + params.base_meters) as f32,
        rustial_engine::AltitudeMode::RelativeToGround => {
            (terrain + grid.origin.alt + params.base_meters) as f32
        }
        rustial_engine::AltitudeMode::Absolute => (grid.origin.alt + params.base_meters) as f32,
    }
}

pub(super) fn resolve_grid_surface_altitude(
    grid: &rustial_engine::GeoGrid,
    coord: &rustial_math::GeoCoord,
    state: &MapState,
) -> f64 {
    let terrain = state.elevation_at(coord).unwrap_or(0.0);
    match grid.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + grid.origin.alt,
        rustial_engine::AltitudeMode::Absolute => grid.origin.alt,
    }
}
