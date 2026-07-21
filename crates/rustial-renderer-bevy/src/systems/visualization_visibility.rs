//! Shared viewport-based visibility checks for visualization overlays.

use glam::DVec3;
use rustial_engine as rustial_math;
use rustial_engine::{
    ColumnInstanceSet, GeoGrid, HaloInstanceSet, MapMarkerInstanceSet, MapState, PointInstance,
    PointInstanceSet, WorldBounds, WorldCoord,
};

/// Return whether a georeferenced grid intersects the current scene viewport bounds.
pub fn grid_intersects_scene_viewport(
    grid: &GeoGrid,
    state: &MapState,
    scene_origin: DVec3,
) -> bool {
    let bounds = grid_world_bounds(grid, state, scene_origin);
    bounds.intersects(state.scene_viewport_bounds())
}

/// Return whether any point in the set intersects the current scene viewport bounds.
pub fn points_intersect_scene_viewport(
    points: &PointInstanceSet,
    state: &MapState,
    scene_origin: DVec3,
) -> bool {
    let Some(bounds) = point_world_bounds(points, state, scene_origin) else {
        return false;
    };
    bounds.intersects(state.scene_viewport_bounds())
}

/// Return whether any column in the set intersects the current scene viewport bounds.
pub fn columns_intersect_scene_viewport(
    columns: &ColumnInstanceSet,
    state: &MapState,
    scene_origin: DVec3,
) -> bool {
    let Some(bounds) = column_world_bounds(columns, state, scene_origin) else {
        return false;
    };
    bounds.intersects(state.scene_viewport_bounds())
}

/// Return whether any marker in the set intersects the current scene viewport bounds.
pub fn markers_intersect_scene_viewport(
    markers: &MapMarkerInstanceSet,
    state: &MapState,
    scene_origin: DVec3,
) -> bool {
    if !state.camera().projection().is_tile_compatible() {
        return markers_intersect_frustum(markers, state);
    }

    let Some(bounds) = marker_world_bounds(markers, state, scene_origin) else {
        return false;
    };
    // The scene viewport bounds have z = 0 for flat projections, but marker
    // bounds carry non-zero z due to altitude clearance. Use XY-only
    // intersection so close, raised markers are not incorrectly culled.
    let vp = state.scene_viewport_bounds();
    bounds.min.position.x <= vp.max.position.x
        && bounds.max.position.x >= vp.min.position.x
        && bounds.min.position.y <= vp.max.position.y
        && bounds.max.position.y >= vp.min.position.y
}

/// Return whether any halo in the set intersects the current scene viewport bounds.
pub fn halos_intersect_scene_viewport(
    halos: &HaloInstanceSet,
    state: &MapState,
    scene_origin: DVec3,
) -> bool {
    if !state.camera().projection().is_tile_compatible() {
        return halos_intersect_frustum(halos, state);
    }

    let Some(bounds) = halo_world_bounds(halos, state, scene_origin) else {
        return false;
    };
    // The scene viewport bounds have z = 0 for flat projections, but halo
    // bounds carry non-zero z due to altitude clearance.  Use XY-only
    // intersection so the z component does not incorrectly cull halos.
    let vp = state.scene_viewport_bounds();
    bounds.min.position.x <= vp.max.position.x
        && bounds.max.position.x >= vp.min.position.x
        && bounds.min.position.y <= vp.max.position.y
        && bounds.max.position.y >= vp.min.position.y
}

fn halos_intersect_frustum(halos: &HaloInstanceSet, state: &MapState) -> bool {
    let Some(frustum) = state.frustum() else {
        return false;
    };
    let meters_per_pixel = state.camera().meters_per_pixel();

    halos.halos.iter().any(|halo| {
        if !halo.is_valid() {
            return false;
        }
        let resolved_position = rustial_math::GeoCoord::new(
            halo.position.lat,
            halo.position.lon,
            resolve_halo_altitude(halo, state) + halo.clearance_meters,
        );
        let projected = state.camera().projection().project(&resolved_position);
        let (width, height) = marker_size_bounds(halo.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let center = WorldCoord::new(
            projected.position.x,
            projected.position.y,
            projected.position.z,
        );
        frustum.intersects_sphere(&center, radius)
    })
}

fn markers_intersect_frustum(markers: &MapMarkerInstanceSet, state: &MapState) -> bool {
    let Some(frustum) = state.frustum() else {
        return false;
    };
    let meters_per_pixel = state.camera().meters_per_pixel();

    markers.markers.iter().any(|marker| {
        let resolved_position = rustial_math::GeoCoord::new(
            marker.position.lat,
            marker.position.lon,
            resolve_marker_altitude(marker, state) + marker.clearance_meters,
        );
        let projected = state.camera().projection().project(&resolved_position);
        let (width, height) = marker_size_bounds(marker.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let center = WorldCoord::new(
            projected.position.x,
            projected.position.y,
            projected.position.z,
        );
        frustum.intersects_sphere(&center, radius)
    })
}

fn grid_world_bounds(grid: &GeoGrid, state: &MapState, scene_origin: DVec3) -> WorldBounds {
    let corners = [
        project_grid_corner(grid, 0, 0, state, scene_origin),
        project_grid_corner(grid, 0, grid.cols, state, scene_origin),
        project_grid_corner(grid, grid.rows, 0, state, scene_origin),
        project_grid_corner(grid, grid.rows, grid.cols, state, scene_origin),
    ];

    let mut bounds = WorldBounds::new(
        WorldCoord::new(corners[0].x, corners[0].y, corners[0].z),
        WorldCoord::new(corners[0].x, corners[0].y, corners[0].z),
    );
    for corner in corners.into_iter().skip(1) {
        bounds.extend_point(&WorldCoord::new(corner.x, corner.y, corner.z));
    }
    bounds
}

fn project_grid_corner(
    grid: &GeoGrid,
    row: usize,
    col: usize,
    state: &MapState,
    // Absolute projected meters; see `marker_world_bounds`.
    _scene_origin: DVec3,
) -> glam::DVec3 {
    let dx = col as f64 * grid.cell_width;
    let dy = row as f64 * grid.cell_height;
    let (sin_r, cos_r) = grid.rotation.sin_cos();
    let rx = dx * cos_r - dy * sin_r;
    let ry = dx * sin_r + dy * cos_r;
    let coord = offset_geo_coord(&grid.origin, rx, ry);
    let altitude = resolve_grid_surface_altitude(grid, &coord, state);
    let projected = state
        .camera()
        .projection()
        .project(&rustial_math::GeoCoord::new(coord.lat, coord.lon, altitude));
    glam::DVec3::new(
        projected.position.x,
        projected.position.y,
        projected.position.z,
    )
}

fn column_world_bounds(
    columns: &ColumnInstanceSet,
    state: &MapState,
    // Absolute projected meters; see `marker_world_bounds`.
    _scene_origin: DVec3,
) -> Option<WorldBounds> {
    let mut bounds: Option<WorldBounds> = None;

    for column in &columns.columns {
        let projected = state.camera().projection().project(&column.position);
        let base_z = resolve_column_base_altitude(column, state);
        let half_width = column.width * 0.5;
        let min = WorldCoord::new(
            projected.position.x - half_width,
            projected.position.y - half_width,
            base_z,
        );
        let max = WorldCoord::new(
            projected.position.x + half_width,
            projected.position.y + half_width,
            base_z + column.height,
        );
        let column_bounds = WorldBounds::new(min, max);
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&column_bounds);
        } else {
            bounds = Some(column_bounds);
        }
    }

    bounds
}

fn point_world_bounds(
    points: &PointInstanceSet,
    state: &MapState,
    // Absolute projected meters; see `marker_world_bounds`.
    _scene_origin: DVec3,
) -> Option<WorldBounds> {
    let mut bounds: Option<WorldBounds> = None;

    for point in &points.points {
        let projected = state.camera().projection().project(&point.position);
        let center_z = resolve_point_altitude(point, state);
        let radius = point.radius;
        let min = WorldCoord::new(
            projected.position.x - radius,
            projected.position.y - radius,
            center_z - radius,
        );
        let max = WorldCoord::new(
            projected.position.x + radius,
            projected.position.y + radius,
            center_z + radius,
        );
        let point_bounds = WorldBounds::new(min, max);
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&point_bounds);
        } else {
            bounds = Some(point_bounds);
        }
    }

    bounds
}

fn marker_world_bounds(
    markers: &MapMarkerInstanceSet,
    state: &MapState,
    // Bounds are built in absolute projected meters to match
    // `scene_viewport_bounds`; the scene origin is intentionally not applied.
    _scene_origin: DVec3,
) -> Option<WorldBounds> {
    let mut bounds: Option<WorldBounds> = None;
    let meters_per_pixel = state.camera().meters_per_pixel();

    for marker in &markers.markers {
        let projected = state.camera().projection().project(&marker.position);
        let center_z = resolve_marker_altitude(marker, state) + marker.clearance_meters;
        let (width, height) = marker_size_bounds(marker.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let min = WorldCoord::new(
            projected.position.x - radius,
            projected.position.y - radius,
            center_z - radius,
        );
        let max = WorldCoord::new(
            projected.position.x + radius,
            projected.position.y + radius,
            center_z + radius,
        );
        let marker_bounds = WorldBounds::new(min, max);
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&marker_bounds);
        } else {
            bounds = Some(marker_bounds);
        }
    }

    bounds
}

fn halo_world_bounds(
    halos: &HaloInstanceSet,
    state: &MapState,
    _scene_origin: DVec3,
) -> Option<WorldBounds> {
    let mut bounds: Option<WorldBounds> = None;
    let meters_per_pixel = state.camera().meters_per_pixel();

    for halo in &halos.halos {
        if !halo.is_valid() {
            continue;
        }
        let resolved_position = rustial_math::GeoCoord::new(
            halo.position.lat,
            halo.position.lon,
            resolve_halo_altitude(halo, state) + halo.clearance_meters,
        );
        let projected = state.camera().projection().project(&resolved_position);
        let (width, height) = marker_size_bounds(halo.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let min = WorldCoord::new(
            projected.position.x - radius,
            projected.position.y - radius,
            projected.position.z - radius,
        );
        let max = WorldCoord::new(
            projected.position.x + radius,
            projected.position.y + radius,
            projected.position.z + radius,
        );
        let halo_bounds = WorldBounds::new(min, max);
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&halo_bounds);
        } else {
            bounds = Some(halo_bounds);
        }
    }

    bounds
}

fn offset_geo_coord(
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

fn resolve_column_base_altitude(column: &rustial_engine::ColumnInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&column.position).unwrap_or(0.0);
    match column.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain + column.base,
        rustial_engine::AltitudeMode::RelativeToGround => {
            terrain + column.position.alt + column.base
        }
        rustial_engine::AltitudeMode::Absolute => column.position.alt + column.base,
    }
}

fn resolve_point_altitude(point: &PointInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&point.position).unwrap_or(0.0);
    match point.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + point.position.alt,
        rustial_engine::AltitudeMode::Absolute => point.position.alt,
    }
}

fn resolve_marker_altitude(marker: &rustial_engine::MapMarkerInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&marker.position).unwrap_or(0.0);
    match marker.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + marker.position.alt,
        rustial_engine::AltitudeMode::Absolute => marker.position.alt,
    }
}

fn resolve_halo_altitude(halo: &rustial_engine::HaloInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&halo.position).unwrap_or(0.0);
    match halo.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + halo.position.alt,
        rustial_engine::AltitudeMode::Absolute => halo.position.alt,
    }
}

fn marker_size_bounds(size: rustial_engine::MarkerSizeMode, meters_per_pixel: f64) -> (f64, f64) {
    match size {
        rustial_engine::MarkerSizeMode::Meters { width, height } => (width, height),
        rustial_engine::MarkerSizeMode::Pixels { width, height } => (
            width as f64 * meters_per_pixel,
            height as f64 * meters_per_pixel,
        ),
        rustial_engine::MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => (
            (pixels_width as f64 * meters_per_pixel).max(min_width_meters),
            (pixels_height as f64 * meters_per_pixel).max(min_height_meters),
        ),
    }
}

fn resolve_grid_surface_altitude(
    grid: &GeoGrid,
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

#[cfg(test)]
mod tests {
    use super::*;
    use rustial_engine::GeoCoord;
    use rustial_engine::{
        AltitudeMode, CameraProjection, ColumnInstance, ColumnInstanceSet, HaloInstance,
        HaloInstanceSet, MapMarkerInstance, MapMarkerInstanceSet, MapState, MarkerSizeMode,
        PointInstance, PointInstanceSet,
    };

    #[test]
    fn markers_at_camera_target_are_visible_far_from_projection_origin() {
        // The camera looks at a location far from the Web Mercator projection
        // origin (0,0). A marker placed at that location must be considered
        // inside the viewport. This regression-guards the coordinate-space
        // bug where overlay bounds were built relative to the scene origin
        // while the viewport bounds are in absolute projected meters.
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(here);
        state.set_camera_distance(500.0);
        state.update_camera(1.0 / 60.0);

        let markers =
            MapMarkerInstanceSet::new(vec![MapMarkerInstance::from_geo_meters(here, 4.0, 4.0)]);
        assert!(
            markers_intersect_scene_viewport(&markers, &state, state.scene_world_origin()),
            "a marker at the camera target must be inside the viewport"
        );
    }

    #[test]
    fn elevated_markers_at_camera_target_are_visible() {
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(here);
        state.set_camera_distance(50.0);
        state.update_camera(1.0 / 60.0);

        let markers = MapMarkerInstanceSet::new(vec![MapMarkerInstance::new(
            here,
            MarkerSizeMode::hybrid(14.0, 14.0, 1.0, 1.0),
        )
        .with_altitude_mode(AltitudeMode::Absolute)
        .with_clearance_meters(0.45)]);

        assert!(
            markers_intersect_scene_viewport(&markers, &state, state.scene_world_origin()),
            "raised markers must not be culled by the flat scene viewport z plane"
        );
    }

    #[test]
    fn points_at_camera_target_are_visible_far_from_projection_origin() {
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(here);
        state.set_camera_distance(500.0);
        state.update_camera(1.0 / 60.0);

        let points = PointInstanceSet::new(vec![PointInstance::new(here, 4.0)]);
        assert!(
            points_intersect_scene_viewport(&points, &state, state.scene_world_origin()),
            "a point at the camera target must be inside the viewport"
        );
    }

    #[test]
    fn halos_at_camera_target_are_visible_far_from_projection_origin() {
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(here);
        state.set_camera_distance(500.0);
        state.update_camera(1.0 / 60.0);

        let halos = HaloInstanceSet::new(vec![HaloInstance::from_geo_meters(here, 4.0)]);
        assert!(
            halos_intersect_scene_viewport(&halos, &state, state.scene_world_origin()),
            "a halo at the camera target must be inside the viewport"
        );
    }

    #[test]
    fn halos_at_camera_target_are_visible_on_globe_projection() {
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_camera_projection(CameraProjection::Globe);
        state.set_viewport(800, 600);
        state.set_camera_target(here);
        state.set_camera_distance(500.0);
        state.update_camera(1.0 / 60.0);

        let halos = HaloInstanceSet::new(vec![HaloInstance::from_geo_meters(here, 4.0)]);
        assert!(
            halos_intersect_scene_viewport(&halos, &state, state.scene_world_origin()),
            "a halo at the globe camera target must be inside the viewport"
        );
    }

    #[test]
    fn grid_visibility_rejects_far_grid() {
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(1_000.0);
        state.update_camera(1.0 / 60.0);

        let grid = GeoGrid::new(GeoCoord::from_lat_lon(70.0, 120.0), 2, 2, 100.0, 100.0);
        assert!(!grid_intersects_scene_viewport(
            &grid,
            &state,
            state.scene_world_origin()
        ));
    }

    #[test]
    fn columns_visibility_rejects_far_columns() {
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(1_000.0);
        state.update_camera(1.0 / 60.0);

        let columns = ColumnInstanceSet::new(vec![ColumnInstance::new(
            GeoCoord::from_lat_lon(70.0, 120.0),
            10.0,
            5.0,
        )]);
        assert!(!columns_intersect_scene_viewport(
            &columns,
            &state,
            state.scene_world_origin()
        ));
    }

    #[test]
    fn points_visibility_rejects_far_points() {
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(1_000.0);
        state.update_camera(1.0 / 60.0);

        let points = PointInstanceSet::new(vec![PointInstance::new(
            GeoCoord::from_lat_lon(70.0, 120.0),
            10.0,
        )]);
        assert!(!points_intersect_scene_viewport(
            &points,
            &state,
            state.scene_world_origin()
        ));
    }
}
