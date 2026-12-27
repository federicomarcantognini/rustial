use super::{
    validate_fit_bounds_inputs, Camera, CameraMode, CameraProjection, FitBoundsMode,
    FitBoundsOptions, GeoBounds, GeoCoord, RobustnessError, WorldCoord, MAX_ZOOM, TILE_PX,
    WGS84_CIRCUMFERENCE,
};
use crate::contracts::robustness::{require_positive, require_viewport};
use glam::{DMat4, DVec3, DVec4};

fn invalid(reason: &'static str) -> RobustnessError {
    RobustnessError::InvalidBounds { reason }
}

fn ground_point(inverse: DMat4, x: f64, y: f64) -> Result<DVec3, RobustnessError> {
    let near = inverse * DVec4::new(x, y, 0.0, 1.0);
    let far = inverse * DVec4::new(x, y, 1.0, 1.0);
    let origin = near.truncate() / near.w;
    let direction = far.truncate() / far.w - origin;
    let t = -origin.z / direction.z;
    let point = origin + direction * t;
    if !point.is_finite() || !(0.0..=1.0).contains(&t) {
        return Err(invalid(
            "padded viewport has no ground intersection inside the camera frustum",
        ));
    }
    Ok(point)
}

pub(super) fn camera_for_bounds(
    camera: &Camera,
    bounds: &GeoBounds,
    options: &FitBoundsOptions,
    pitch_ceiling: f64,
) -> Result<Camera, RobustnessError> {
    validate_fit_bounds_inputs(bounds, options)?;
    require_viewport(camera.viewport_width(), camera.viewport_height())?;
    let projection = camera.projection();
    if !matches!(
        projection,
        CameraProjection::WebMercator | CameraProjection::Equirectangular
    ) {
        return Err(invalid("fit_bounds requires a supported planar projection"));
    }
    let padding = options.padding;
    if [padding.left, padding.right, padding.top, padding.bottom]
        .into_iter()
        .any(|value| value < 0.0)
    {
        return Err(invalid("padding must be nonnegative"));
    }
    let width = f64::from(camera.viewport_width());
    let height = f64::from(camera.viewport_height());
    if padding.left + padding.right >= width || padding.top + padding.bottom >= height {
        return Err(invalid("padding must leave a nonempty viewport"));
    }
    if camera.mode() == CameraMode::Perspective && camera.fov_y() >= std::f64::consts::PI {
        return Err(invalid("perspective field of view must be less than PI"));
    }

    let bounds = bounds.adjust_antimeridian();
    if !(0.0..=360.0).contains(&(bounds.east() - bounds.west())) {
        return Err(invalid(
            "longitude span must be between zero and 360 degrees",
        ));
    }
    let project = |mut point: GeoCoord| {
        if projection == CameraProjection::WebMercator {
            // Clamp latitude without wrapping the continuous longitude span.
            point.lat = point.clamped_mercator().lat;
        }
        point.alt = 0.0;
        projection.project(&point).position
    };
    let sw = project(bounds.sw());
    let ne = project(bounds.ne());
    let center = (sw + ne) * 0.5;
    let half = (ne - sw) * 0.5;
    if !center.is_finite() || !half.is_finite() {
        return Err(invalid("projected bounds must be finite"));
    }

    let mut fitted = camera.clone();
    fitted.set_target(GeoCoord::from_lat_lon(0.0, 0.0));
    fitted.try_set_distance(1.0)?;
    fitted.try_set_pitch(options.pitch.unwrap_or(camera.pitch()).min(pitch_ceiling))?;
    fitted.try_set_yaw(options.bearing.unwrap_or(camera.yaw()))?;
    let vp = fitted.projection_matrix() * fitted.view_matrix(DVec3::ZERO);
    let inverse = vp.inverse();
    if !inverse.is_finite() {
        return Err(invalid("camera projection must be invertible"));
    }
    let left = 2.0 * padding.left / width - 1.0;
    let right = 1.0 - 2.0 * padding.right / width;
    let bottom = 2.0 * padding.bottom / height - 1.0;
    let top = 1.0 - 2.0 * padding.top / height;
    let anchor = ground_point(inverse, (left + right) * 0.5, (bottom + top) * 0.5)?;

    let distance = match options.mode {
        FitBoundsMode::Contain => {
            let planes = [
                DVec4::new(1.0, 0.0, 0.0, -left),
                DVec4::new(-1.0, 0.0, 0.0, right),
                DVec4::new(0.0, 1.0, 0.0, -bottom),
                DVec4::new(0.0, -1.0, 0.0, top),
                DVec4::new(0.0, 0.0, 1.0, 0.0),
                DVec4::new(0.0, 0.0, -1.0, 1.0),
            ];
            let origin_clip = vp * anchor.extend(1.0);
            let mut distance: f64 = 0.0;
            // At distance d, each corner's homogeneous clip position is
            // origin_clip + corner_clip / d. Solve all six frustum inequalities.
            for x in [-half.x, half.x] {
                for y in [-half.y, half.y] {
                    let corner_clip = vp * DVec4::new(x, y, 0.0, 0.0);
                    for plane in planes {
                        let inside = plane.dot(origin_clip);
                        if inside <= 0.0 {
                            return Err(invalid("padded center is outside the camera frustum"));
                        }
                        distance = distance.max(-plane.dot(corner_clip) / inside);
                    }
                }
            }
            distance
        }
        FitBoundsMode::Cover => {
            if half.x <= 0.0 || half.y <= 0.0 {
                return Err(invalid("zero-area bounds cannot cover a viewport"));
            }
            let mut distance = f64::INFINITY;
            // Cover is the inverse containment problem: the padded screen's
            // ground footprint must lie inside the authored rectangle.
            for x in [left, right] {
                for y in [bottom, top] {
                    let offset = ground_point(inverse, x, y)? - anchor;
                    if offset.x != 0.0 {
                        distance = distance.min(half.x / offset.x.abs());
                    }
                    if offset.y != 0.0 {
                        distance = distance.min(half.y / offset.y.abs());
                    }
                }
            }
            distance
        }
    };
    let max_zoom = options
        .max_zoom
        .unwrap_or(f64::from(MAX_ZOOM))
        .min(f64::from(MAX_ZOOM));
    let min_mpp = WGS84_CIRCUMFERENCE / (2.0_f64.powf(max_zoom) * TILE_PX);
    require_positive("max_zoom meters per pixel", min_mpp)?;
    let distance = distance.max(min_mpp / fitted.meters_per_pixel());
    fitted.try_set_distance(distance)?;
    let target = center - anchor * distance;
    fitted.set_target(projection.unproject(&WorldCoord::new(target.x, target.y, 0.0)));
    if !fitted.target().lat.is_finite() || !fitted.target().lon.is_finite() {
        return Err(invalid("fitted camera target must be finite"));
    }
    Ok(fitted)
}
