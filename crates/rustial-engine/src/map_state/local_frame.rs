use super::*;
use crate::models::AltitudeMode;
use glam::{DAffine3, DMat3, DQuat, DVec3};

/// First-order ENU metre-to-projection mapping shared by geographic frames and models.
pub(crate) fn projected_metric_frame(
    projection: CameraProjection,
    anchor: GeoCoord,
    heading_rad: f64,
    origin: DVec3,
) -> DAffine3 {
    let scale = projection.scale_factor(&anchor);
    let basis = match projection {
        CameraProjection::Globe => {
            let (slat, clat) = anchor.lat.to_radians().sin_cos();
            let (slon, clon) = anchor.lon.to_radians().sin_cos();
            DMat3::from_cols(
                DVec3::new(-slon, clon, 0.0),
                DVec3::new(-slat * clon, -slat * slon, clat),
                DVec3::new(clat * clon, clat * slon, slat),
            )
        }
        CameraProjection::WebMercator => DMat3::from_diagonal(DVec3::new(scale, scale, 1.0)),
        CameraProjection::Equirectangular => DMat3::from_diagonal(DVec3::new(scale, 1.0, 1.0)),
        CameraProjection::VerticalPerspective { .. } => {
            let north_step = (1.0 / rustial_math::Ellipsoid::WGS84.a).to_degrees();
            let east_step = north_step / anchor.lat.to_radians().cos();
            let east = (projection
                .project(&GeoCoord {
                    lon: anchor.lon + east_step,
                    ..anchor
                })
                .position
                - projection
                    .project(&GeoCoord {
                        lon: anchor.lon - east_step,
                        ..anchor
                    })
                    .position)
                * 0.5;
            let north = (projection
                .project(&GeoCoord {
                    lat: anchor.lat + north_step,
                    ..anchor
                })
                .position
                - projection
                    .project(&GeoCoord {
                        lat: anchor.lat - north_step,
                        ..anchor
                    })
                    .position)
                * 0.5;
            DMat3::from_cols(east, north, DVec3::Z)
        }
    };
    DAffine3::from_mat3_translation(
        basis * DMat3::from_quat(DQuat::from_rotation_z(heading_rad)),
        projection.project(&anchor).position - origin,
    )
}

impl MapState {
    /// Map local east/north/up metres to the current camera-relative scene.
    ///
    /// Heading is a right-handed rotation about local up: zero maps X east
    /// and Y north; +PI/2 maps X north. The inverse is `frame.inverse()`.
    /// Recompute after camera movement, projection changes, or DEM updates.
    ///
    /// Planar altitude and vertical offsets remain physical metres, matching
    /// Rustial terrain; Mercator horizontal offsets use `sec(latitude)`.
    /// Unlike MapLibre's conformal Mercator Z, height is not multiplied by that
    /// factor. Equirectangular scales east only. Globe uses the ellipsoidal ENU
    /// tangent basis. This is a local, first-order frame, not a large-area CRS.
    ///
    /// Panics on invalid input or a singular projection. Use
    /// [`Self::try_local_frame`] for fallible host input.
    pub fn local_frame(
        &self,
        anchor: GeoCoord,
        heading_rad: f64,
        altitude_mode: AltitudeMode,
    ) -> DAffine3 {
        self.try_local_frame(anchor, heading_rad, altitude_mode)
            .expect("invalid geographic local frame")
    }

    /// Fallible version of [`Self::local_frame`].
    pub fn try_local_frame(
        &self,
        mut anchor: GeoCoord,
        heading_rad: f64,
        altitude_mode: AltitudeMode,
    ) -> Result<DAffine3, RobustnessError> {
        require_finite("anchor latitude", anchor.lat)?;
        require_finite("anchor longitude", anchor.lon)?;
        require_finite("anchor altitude", anchor.alt)?;
        require_finite("heading", heading_rad)?;
        if anchor.lat.abs() > 90.0
            || (anchor.lat.abs() == 90.0 && self.camera.projection() != CameraProjection::Globe)
        {
            return Err(RobustnessError::InvalidBounds {
                reason: "local frame latitude must be within -90 to 90 degrees; planar poles are singular",
            });
        }
        anchor.lon = wrap_lon_180(anchor.lon);
        anchor.alt = match altitude_mode {
            AltitudeMode::Absolute => anchor.alt,
            AltitudeMode::RelativeToGround => {
                self.elevation_at(&anchor).unwrap_or(0.0) + anchor.alt
            }
            AltitudeMode::ClampToGround => self.elevation_at(&anchor).unwrap_or(0.0),
        };
        let frame = projected_metric_frame(
            self.camera.projection(),
            anchor,
            heading_rad,
            self.scene_world_origin(),
        );
        if !frame.is_finite() || frame.matrix3.determinant().abs() < 1e-12 {
            return Err(RobustnessError::InvalidBounds {
                reason: "anchor has no finite, invertible local projection frame",
            });
        }
        Ok(frame)
    }

    /// Place the orbit camera from a host-side eye offset.
    ///
    /// `eye_offset_enu_m` is the eye relative to `target` in local
    /// east/north/up metres. It is mapped with the same projection scale as
    /// [`Self::local_frame`], then converted to Rustial's yaw, pitch and
    /// distance, so host orbit controls need not know those conventions.
    /// `target.alt` is an absolute altitude in metres.
    ///
    /// The eye must be above the target's horizon (pitch below 90°) unless
    /// [`CameraConstraints::allows_subsurface_orbit`](crate::CameraConstraints::allows_subsurface_orbit),
    /// in which case any direction is accepted, including straight below.
    /// A vertical offset keeps the current yaw. On error the camera is
    /// left unchanged.
    pub fn try_set_camera_orbit(
        &mut self,
        target: GeoCoord,
        eye_offset_enu_m: DVec3,
    ) -> Result<(), RobustnessError> {
        if !eye_offset_enu_m.is_finite() {
            return Err(RobustnessError::NonFinite {
                parameter: "eye_offset_enu_m",
            });
        }
        let previous_target = *self.camera.target();
        self.try_set_camera_target(target)?;
        let scene_offset = match self.try_local_frame(target, 0.0, AltitudeMode::Absolute) {
            Ok(frame) => frame.matrix3 * eye_offset_enu_m,
            Err(error) => {
                self.camera.set_target(previous_target);
                return Err(error);
            }
        };
        let (east, north, up) = self.camera.local_basis();
        let (e, n, u) = (
            scene_offset.dot(east),
            scene_offset.dot(north),
            scene_offset.dot(up),
        );
        let distance = scene_offset.length();
        let horizontal = e.hypot(n);
        let pitch = horizontal.atan2(u);
        if !(distance > 0.0 && distance.is_finite()) || pitch > self.constraints.pitch_ceiling() {
            self.camera.set_target(previous_target);
            return Err(RobustnessError::InvalidBounds {
                reason: "camera orbit eye must be a finite, nonzero offset within the allowed pitch range",
            });
        }
        // Inverse of `Camera::eye_offset`: east = -d·sin(p)·sin(yaw), north = -d·sin(p)·cos(yaw).
        let yaw = if horizontal > distance * 1e-12 {
            (-e).atan2(-n)
        } else {
            self.camera.yaw()
        };
        self.camera.try_set_distance(distance)?;
        self.camera.try_set_pitch(pitch)?;
        self.camera.try_set_yaw(yaw)?;
        self.stop_camera_animation();
        Ok(())
    }

    /// Infallible [`Self::try_set_camera_orbit`]; invalid input is logged and
    /// leaves the camera unchanged.
    pub fn set_camera_orbit(&mut self, target: GeoCoord, eye_offset_enu_m: DVec3) {
        if let Err(error) = self.try_set_camera_orbit(target, eye_offset_enu_m) {
            log::warn!("Could not set camera orbit: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hundred_metre_square_matches_mercator_before_and_after_pan() {
        let anchor = GeoCoord::new(51.0, 17.0, 25.0);
        let mut map = MapState::new();
        for target in [anchor, GeoCoord::new(51.002, 17.004, 12.0)] {
            map.set_camera_target(target);
            map.update();
            let frame = map.local_frame(anchor, 0.0, AltitudeMode::Absolute);
            let scale = 1.0 / anchor.lat.to_radians().cos();
            let east = frame.transform_vector3(DVec3::X * 100.0);
            let north = frame.transform_vector3(DVec3::Y * 100.0);
            assert!((east.length() - 100.0 * scale).abs() < 1e-9);
            assert!((north.length() - 100.0 * scale).abs() < 1e-9);
            let north_geo = GeoCoord::new(
                anchor.lat + (100.0 / rustial_math::Ellipsoid::WGS84.a).to_degrees(),
                anchor.lon,
                anchor.alt,
            );
            let basemap_edge = map.camera.projection().project(&north_geo).position
                - map.camera.projection().project(&anchor).position;
            assert!((basemap_edge.y - north.y).abs() < 0.003);
            let point = DVec3::new(100.0, 100.0, 10.0);
            assert!(
                (frame
                    .inverse()
                    .transform_point3(frame.transform_point3(point))
                    - point)
                    .length()
                    < 1e-9
            );
            assert!((frame.transform_vector3(DVec3::Z * 10.0).length() - 10.0).abs() < 1e-9);
        }
    }

    #[test]
    fn camera_orbit_places_eye_at_enu_metre_offset() {
        let target = GeoCoord::new(51.0, 17.0, 40.0);
        let offset = DVec3::new(-30.0, 40.0, 120.0);
        for projection in [CameraProjection::WebMercator, CameraProjection::Globe] {
            let mut map = MapState::new();
            map.set_camera_projection(projection);
            map.try_set_camera_orbit(target, offset).unwrap();
            assert_eq!(map.camera.target().alt, 40.0);
            let expected = map.local_frame(target, 0.0, AltitudeMode::Absolute).matrix3 * offset;
            assert!((map.camera.eye_offset() - expected).length() < 1e-6);
        }
        let mut map = MapState::new();
        let before = (*map.camera.target(), map.camera.eye_offset());
        assert!(map
            .try_set_camera_orbit(target, DVec3::new(10.0, 0.0, -5.0))
            .is_err());
        assert!(map.try_set_camera_orbit(target, DVec3::ZERO).is_err());
        assert_eq!((*map.camera.target(), map.camera.eye_offset()), before);
    }

    #[test]
    fn subsurface_orbit_places_eye_below_target_and_clamps_back_when_disabled() {
        let target = GeoCoord::new(51.0, 17.0, 300.0);
        let below = DVec3::new(10.0, -20.0, -50.0);
        let mut map = MapState::new();
        map.try_set_max_pitch(std::f64::consts::PI).unwrap();
        map.try_set_camera_orbit(target, below).unwrap();
        assert!(map.camera.is_below_target_horizon());
        assert_eq!(map.camera.target().alt, 300.0);
        let expected = map.local_frame(target, 0.0, AltitudeMode::Absolute).matrix3 * below;
        assert!((map.camera.eye_offset() - expected).length() < 1e-6);

        map.try_set_camera_orbit(target, DVec3::new(0.0, 0.0, -80.0))
            .unwrap();
        assert_eq!(map.camera.pitch(), std::f64::consts::PI);

        map.try_set_camera_pitch(2.5).unwrap();
        assert_eq!(map.camera.pitch(), 2.5);
        assert!(map.try_set_max_pitch(3.5).is_err());
        map.try_set_max_pitch(1.2).unwrap();
        assert_eq!(map.camera.pitch(), 1.2);
        map.try_set_camera_pitch(2.5).unwrap();
        assert_eq!(map.camera.pitch(), crate::camera::MAX_GROUND_PITCH);
    }

    #[test]
    fn heading_altitude_modes_and_nonconformal_projection_are_explicit() {
        let mut map = MapState::new();
        map.set_camera_target(GeoCoord::new(51.0, 17.0, 20.0));
        let anchor = GeoCoord::new(51.0, 17.0, 30.0);
        let frame = map.local_frame(anchor, std::f64::consts::FRAC_PI_2, AltitudeMode::Absolute);
        assert!((frame.translation.z - 10.0).abs() < 1e-9);
        assert!(frame.transform_vector3(DVec3::X).y > 1.5);
        assert!(
            (map.local_frame(anchor, 0.0, AltitudeMode::ClampToGround)
                .translation
                .z
                + 20.0)
                .abs()
                < 1e-9
        );
        map.set_camera_projection(CameraProjection::Equirectangular);
        let frame = map.local_frame(anchor, 0.0, AltitudeMode::Absolute);
        assert!((frame.transform_vector3(DVec3::Y).length() - 1.0).abs() < 1e-9);
        assert!(map
            .try_local_frame(anchor, f64::NAN, AltitudeMode::Absolute)
            .is_err());
    }

    #[test]
    fn elevated_target_and_floor_ray_share_scene_origin() {
        let mut map = MapState::new();
        let target = GeoCoord {
            lat: 51.0,
            lon: 377.0,
            alt: 35.0,
        };
        map.try_set_camera_target(target).unwrap();
        assert_eq!(map.camera.target().alt, 35.0);
        assert!((map.camera.target().lon - 17.0).abs() < 1e-9);
        let hit = map
            .ray_to_geo_at_altitude(DVec3::Z * 100.0, -DVec3::Z * 2.0, 50.0)
            .unwrap();
        assert!((hit.alt - 50.0).abs() < 1e-9);
        assert!((hit.lat - target.lat).abs() < 1e-9);
        assert!((hit.lon - 17.0).abs() < 1e-9);
        assert!(map
            .ray_to_geo_at_altitude(DVec3::Z, DVec3::X, 50.0)
            .is_none());
        assert!(map
            .ray_to_geo_at_altitude(DVec3::Z * 100.0, DVec3::Z, 50.0)
            .is_none());
        assert!(map
            .ray_to_geo_at_altitude(DVec3::NAN, -DVec3::Z, 50.0)
            .is_none());
        assert!(map
            .ray_to_geo_at_altitude(
                DVec3::new(f64::MAX, 0.0, 1.0),
                DVec3::new(f64::MAX, 0.0, -1.0),
                35.0,
            )
            .is_none());
        assert!(map
            .try_set_camera_target(GeoCoord::new(51.0, 17.0, f64::NAN))
            .is_err());
        assert_eq!(map.camera.target().alt, 35.0);
    }

    #[test]
    fn terrain_ray_is_invariant_to_direction_magnitude() {
        use std::sync::Mutex;

        #[derive(Default)]
        struct ConstantElevationSource(Mutex<Vec<rustial_math::TileId>>);

        impl crate::terrain::ElevationSource for ConstantElevationSource {
            fn request(&self, id: rustial_math::TileId) {
                self.0.lock().unwrap().push(id);
            }

            fn poll(
                &self,
            ) -> Vec<(
                rustial_math::TileId,
                Result<rustial_math::ElevationGrid, crate::terrain::TerrainError>,
            )> {
                self.0
                    .lock()
                    .unwrap()
                    .drain(..)
                    .map(|tile| {
                        (
                            tile,
                            Ok(
                                rustial_math::ElevationGrid::from_data(tile, 4, 4, vec![100.0; 16])
                                    .unwrap(),
                            ),
                        )
                    })
                    .collect()
            }
        }

        let tile = rustial_math::TileId::new(0, 0, 0);
        let mut terrain = crate::terrain::TerrainManager::new(
            crate::terrain::TerrainConfig {
                enabled: true,
                source: Box::new(ConstantElevationSource::default()),
                mesh_resolution: 4,
                ..Default::default()
            },
            16,
        );
        terrain.update_with_tiles(&[tile], 0, CameraProjection::WebMercator);
        terrain.update_with_tiles(&[tile], 0, CameraProjection::WebMercator);

        let mut map = MapState::new();
        map.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        map.set_camera_distance(1_000.0);
        map.set_terrain(terrain);

        let origin = DVec3::new(0.0, 0.0, 1_000.0);
        let unit = map.ray_to_geo_on_terrain(origin, -DVec3::Z).unwrap();
        let scaled = map.ray_to_geo_on_terrain(origin, -DVec3::Z * 0.1).unwrap();
        assert!((unit.alt - 100.0).abs() < 1e-6);
        assert!((scaled.alt - unit.alt).abs() < 1e-6);
    }

    #[test]
    fn globe_frame_and_scene_ray_use_ellipsoidal_ground() {
        let mut map = MapState::new();
        map.set_camera_projection(CameraProjection::Globe);
        for target in [
            GeoCoord::new(51.0, 17.0, 35.0),
            GeoCoord::new(90.0, 17.0, 35.0),
        ] {
            map.set_camera_target(target);
            let frame = map.local_frame(target, 0.0, AltitudeMode::Absolute);
            let up = frame.transform_vector3(DVec3::Z);
            let hit = map.ray_to_geo(up * 1000.0, -up).unwrap();
            assert!((hit.lat - target.lat).abs() < 1e-8);
            assert!(hit.alt.abs() < 1e-6);
            assert!((up.length() - 1.0).abs() < 1e-12);
            assert!(map.ray_to_geo(up * 1000.0, up).is_none());
            assert!(map.ray_to_geo_at_altitude(up * 1000.0, -up, 50.0).is_none());
        }
    }
}
