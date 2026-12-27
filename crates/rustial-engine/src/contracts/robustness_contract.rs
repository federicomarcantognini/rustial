//! Robustness contract regression tests.

#[cfg(test)]
mod tests {
    use crate::async_data::{BoundedThreadDataTaskPool, ThreadDataTaskPool};
    use crate::contracts::robustness::RobustnessError;
    use crate::{Camera, FrameOutput, GeoBounds, GeoCoord, MapState, StyleDocument};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn public_core_types_are_send_sync() {
        assert_send_sync::<Camera>();
        assert_send_sync::<MapState>();
        assert_send_sync::<FrameOutput>();
        assert_send_sync::<StyleDocument>();
        assert_send_sync::<ThreadDataTaskPool>();
        assert_send_sync::<BoundedThreadDataTaskPool>();
    }

    #[test]
    fn fallible_camera_setters_reject_invalid_input_without_mutation() {
        let mut camera = Camera::default();
        let original_distance = camera.distance();
        let original_pitch = camera.pitch();
        let original_yaw = camera.yaw();
        let original_fov = camera.fov_y();

        assert_eq!(
            camera.try_set_distance(f64::NAN),
            Err(RobustnessError::NonFinite {
                parameter: "distance"
            })
        );
        assert_eq!(
            camera.try_set_distance(0.0),
            Err(RobustnessError::NonPositive {
                parameter: "distance"
            })
        );
        assert_eq!(
            camera.try_set_pitch(f64::INFINITY),
            Err(RobustnessError::NonFinite { parameter: "pitch" })
        );
        assert_eq!(
            camera.try_set_yaw(f64::NAN),
            Err(RobustnessError::NonFinite { parameter: "yaw" })
        );
        assert_eq!(
            camera.try_set_fov_y(-1.0),
            Err(RobustnessError::NonPositive { parameter: "fov_y" })
        );

        assert_eq!(camera.distance(), original_distance);
        assert_eq!(camera.pitch(), original_pitch);
        assert_eq!(camera.yaw(), original_yaw);
        assert_eq!(camera.fov_y(), original_fov);
    }

    #[test]
    fn fallible_map_state_apis_report_invalid_input() {
        let mut state = MapState::new();

        assert_eq!(
            state.try_set_viewport(0, 600),
            Err(RobustnessError::EmptyViewport)
        );
        assert_eq!(state.camera().viewport_width(), 800);

        assert_eq!(
            GeoCoord::try_from_lat_lon(f64::NAN, 0.0),
            Err(RobustnessError::NonFinite { parameter: "lat" })
        );
        assert_eq!(
            state.try_jump_to(GeoCoord::from_lat_lon(0.0, 0.0), -1.0, None, None),
            Err(RobustnessError::NonPositive {
                parameter: "distance"
            })
        );
        assert_eq!(
            state.try_fit_bounds(
                &GeoBounds::from_coords(-1.0, 5.0, 1.0, 4.0),
                &Default::default()
            ),
            Err(RobustnessError::InvalidBounds {
                reason: "south latitude must be less than or equal to north latitude"
            })
        );
    }
}
