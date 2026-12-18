use super::*;
use crate::visualization::{ConstructionGrid, ConstructionGridPlacement, ConstructionGridSpacing};
use glam::DVec2;

/// Upper bound on the drawn half extent, keeping grid-local `f32`
/// coordinates precise to a few centimetres.
const MAX_HALF_EXTENT_M: f64 = 1.0e6;

impl MapState {
    /// Place a construction grid in the current camera-relative scene.
    ///
    /// The drawn square is centred below the eye and reaches the camera's far
    /// plane, so the grid looks endless. Recompute after camera, projection,
    /// or terrain changes.
    pub fn construction_grid_placement(
        &self,
        grid: &ConstructionGrid,
    ) -> Result<ConstructionGridPlacement, RobustnessError> {
        grid.validate()?;
        let frame = self.try_local_frame(grid.anchor, grid.heading_rad, grid.altitude_mode)?;
        let eye_m = frame.inverse().transform_point3(self.camera.eye_offset());
        let scene_per_metre = frame
            .matrix3
            .x_axis
            .length()
            .min(frame.matrix3.y_axis.length());
        let far_extent_m = self.camera.far_distance() / scene_per_metre;
        if !eye_m.is_finite() || !far_extent_m.is_finite() || far_extent_m <= 0.0 {
            return Err(RobustnessError::InvalidBounds {
                reason: "construction grid has no finite placement for this camera",
            });
        }
        Ok(ConstructionGridPlacement {
            frame,
            center_m: eye_m.truncate(),
            half_extent_m: far_extent_m.min(MAX_HALF_EXTENT_M),
            eye_m,
        })
    }

    /// Grid spacing the user sees under viewport pixel `(px, py)`.
    ///
    /// Casts the pixel's ray onto the grid plane and measures grid-local
    /// metres per pixel there exactly as the renderer shaders do, so the
    /// returned spacing matches the drawn lines. Returns `None` when the ray
    /// misses the plane or the grid is invalid.
    pub fn construction_grid_spacing_at(
        &self,
        grid: &ConstructionGrid,
        px: f64,
        py: f64,
    ) -> Option<ConstructionGridSpacing> {
        grid.validate().ok()?;
        let inverse = self
            .try_local_frame(grid.anchor, grid.heading_rad, grid.altitude_mode)
            .ok()?
            .inverse();
        let scene_origin = self.scene_world_origin();
        let hit = |x: f64, y: f64| -> Option<DVec2> {
            let (origin, direction) = self.camera.screen_to_ray(x, y);
            let origin = inverse.transform_point3(origin - scene_origin);
            let direction = inverse.transform_vector3(direction);
            if direction.z.abs() < 1e-12 {
                return None;
            }
            let t = -origin.z / direction.z;
            let local = origin + direction * t;
            (t >= 0.0 && local.is_finite()).then(|| local.truncate())
        };
        let local_m = hit(px, py)?;
        let dx = hit(px + 1.0, py)? - local_m;
        let dy = hit(px, py + 1.0)? - local_m;
        // Matches `max(fwidth(local.x), fwidth(local.y))` in the shaders.
        let meters_per_pixel = (dx.x.abs() + dy.x.abs()).max(dx.y.abs() + dy.y.abs());
        if !meters_per_pixel.is_finite() || meters_per_pixel <= 0.0 {
            return None;
        }
        let level = grid.visible_level(meters_per_pixel);
        Some(ConstructionGridSpacing {
            level,
            spacing_m: grid.level_spacing_m(level),
            meters_per_pixel,
            local_m,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::AltitudeMode;

    fn top_down_map(distance: f64) -> MapState {
        let mut map = MapState::new();
        map.set_viewport(800, 600);
        map.try_set_camera_target(GeoCoord::new(51.5, -0.12, 0.0))
            .unwrap();
        map.try_set_camera_distance(distance).unwrap();
        map.try_set_camera_pitch(0.0).unwrap();
        map
    }

    fn grid(alt: f64, heading_rad: f64) -> ConstructionGrid {
        ConstructionGrid::new(
            GeoCoord::new(51.5, -0.12, alt),
            heading_rad,
            AltitudeMode::Absolute,
        )
    }

    #[test]
    fn spacing_matches_shader_resolution_and_zoom() {
        let grid = grid(0.0, 0.0);
        let near = top_down_map(100.0);
        let spacing = near
            .construction_grid_spacing_at(&grid, 400.0, 300.0)
            .unwrap();
        let scale = near.camera().projection().scale_factor(&grid.anchor);
        let expected_mpp = near.camera().meters_per_pixel() / scale;
        assert!((spacing.meters_per_pixel / expected_mpp - 1.0).abs() < 0.01);
        assert_eq!(
            spacing.spacing_m,
            grid.visible_spacing_m(spacing.meters_per_pixel)
        );
        assert!(spacing.local_m.length() < 0.01);

        let far = top_down_map(100_000.0)
            .construction_grid_spacing_at(&grid, 400.0, 300.0)
            .unwrap();
        assert!(far.spacing_m > spacing.spacing_m);
    }

    #[test]
    fn pitched_view_is_finer_near_the_viewer() {
        let mut map = top_down_map(500.0);
        map.try_set_camera_pitch(1.2).unwrap();
        let grid = grid(0.0, 0.0);
        let bottom = map
            .construction_grid_spacing_at(&grid, 400.0, 590.0)
            .unwrap();
        let top = map
            .construction_grid_spacing_at(&grid, 400.0, 150.0)
            .unwrap();
        assert!(bottom.meters_per_pixel < top.meters_per_pixel);
        assert!(bottom.spacing_m <= top.spacing_m);
    }

    #[test]
    fn heading_rotates_local_axes_and_misses_report_none() {
        let map = top_down_map(1_000.0);
        // Above the centre is north at yaw 0; heading PI/2 maps local X north.
        let rotated = map
            .construction_grid_spacing_at(&grid(0.0, std::f64::consts::FRAC_PI_2), 400.0, 100.0)
            .unwrap();
        assert!(rotated.local_m.x > 10.0);
        assert!(rotated.local_m.y.abs() < 1.0);

        // A floor above the eye is behind every downward ray.
        assert!(map
            .construction_grid_spacing_at(&grid(5_000.0, 0.0), 400.0, 300.0)
            .is_none());
        let invalid = ConstructionGrid {
            subdivisions: 0,
            ..grid(0.0, 0.0)
        };
        assert!(map
            .construction_grid_spacing_at(&invalid, 400.0, 300.0)
            .is_none());
    }

    #[test]
    fn placement_reaches_far_plane_below_the_eye() {
        let map = top_down_map(1_000.0);
        let floor = grid(20.0, 0.3);
        let placement = map.construction_grid_placement(&floor).unwrap();
        assert!((placement.eye_m.z - 980.0).abs() < 1e-6);
        assert!(placement.center_m.length() < 1e-6);
        assert!(placement.half_extent_m > 1_000.0);
        let params = placement.shader_params(&floor, 0.5, 2.0);
        assert_eq!(params[3][2], 20.0);
        assert_eq!(params[4][3], 10.0);
        assert_eq!(params[6], [1.0, 1.0, 2.0, 0.5]);
        assert_eq!(params[9], floor.colors.axis_x);

        let mut stack = top_down_map(1_000.0);
        stack
            .try_set_construction_grid("grid", floor.clone())
            .unwrap();
        assert!(stack
            .try_set_construction_grid(
                "grid",
                ConstructionGrid {
                    unit_m: -1.0,
                    ..floor
                }
            )
            .is_err());
    }
}
