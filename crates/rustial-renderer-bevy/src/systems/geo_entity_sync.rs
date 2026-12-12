//! # Geographic entity positioning system
//!
//! Keeps user-spawned Bevy entities pinned to their geographic
//! coordinates as the map camera pans, zooms, and rotates.
//!
//! ## Usage
//!
//! Attach [`MapEntity`] + [`GeoTransform`] to any Bevy entity:
//!
//! ```rust,ignore
//! commands.spawn((
//!     MapEntity,
//!     GeoTransform::from_lat_lon(48.8566, 2.3522), // Paris
//!     Transform::default(),
//!     Visibility::default(),
//!     // ... mesh, sprite, etc.
//! ));
//! ```
//!
//! Each frame this system rewrites `Transform.translation` so the
//! entity stays at the correct screen position.  User-supplied
//! rotation and scale on the `Transform` are **preserved** -- only
//! the translation is overwritten.
//!
//! ## Coordinate pipeline
//!
//! ```text
//! GeoCoord (lat/lon/alt)
//!     |
//!     |  MapState::local_frame() (altitude, projection, scene origin)
//!     v
//! camera-relative frame (f64)
//!     |
//!     |  translation.as_vec3()
//!     v
//! camera-relative (f32)  -- small values, no jitter
//! ```
//!
//! The camera-relative model is shared by all sync systems (tiles,
//! terrain, vectors, models).  See the
//! [camera_sync](super::camera_sync) module docs for the full
//! explanation.
//!
//! ## Altitude modes
//!
//! | [`GeoAltitudeMode`](crate::GeoAltitudeMode) | Absolute altitude before subtracting scene origin |
//! |----------------------|---------|
//! | `ClampToGround` | terrain elevation (or 0 when unavailable) |
//! | `RelativeToGround` | terrain elevation + `GeoCoord.alt` |
//! | `Absolute` | `GeoCoord.alt` directly |
//!
//! Terrain elevation is queried via
//! [`MapState::elevation_at`](rustial_engine::MapState::elevation_at).
//! When terrain is disabled or the tile covering the coordinate has
//! not loaded yet, the query returns `None` and the system falls back
//! to ground = 0 m.
//!
//! ## Scheduling
//!
//! Registered in [`Update`](bevy::prelude::Update) so it runs after
//! the camera and engine state have been synchronised in `PreUpdate`.

use crate::components::{GeoFrame, GeoFrameAxes, GeoTransform, MapEntity};
use crate::plugin::MapStateResource;
use bevy::prelude::*;

/// Reposition every [`MapEntity`] to camera-relative coordinates each
/// frame.
///
/// Iterates all entities carrying both [`MapEntity`] and
/// [`GeoTransform`], using the engine's shared altitude/projection/scene-origin
/// mapping. [`GeoFrame`] roots instead receive a full metric transform in
/// `PreUpdate`, after camera synchronization.
///
/// Only `Transform.translation` is written -- rotation and scale set
/// by the user (or other systems) are left untouched.
#[allow(clippy::type_complexity)]
pub fn sync_geo_entities(
    state: Res<MapStateResource>,
    mut query: Query<(&GeoTransform, &mut Transform), (With<MapEntity>, Without<GeoFrame>)>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_geo_entities");
    for (geo, mut transform) in query.iter_mut() {
        let frame = match state.try_local_frame(geo.coord, 0.0, geo.altitude_mode.engine_mode()) {
            Ok(frame) => frame,
            Err(error) => {
                log::warn!("Could not position geographic entity: {error}");
                continue;
            }
        };
        transform.translation = frame.translation.as_vec3();
    }
}

/// Update root geographic frames from the engine-owned metric mapping.
pub fn sync_geo_frames(
    state: Res<MapStateResource>,
    mut query: Query<(Entity, &GeoFrame, &mut Transform, Option<&ChildOf>)>,
) {
    for (entity, geo, mut transform, parent) in &mut query {
        if parent.is_some() {
            log::warn!("GeoFrame {entity} must be a scene root");
            continue;
        }
        let mut frame = match state.try_local_frame(geo.anchor, geo.heading_rad, geo.altitude_mode)
        {
            Ok(frame) => frame,
            Err(error) => {
                log::warn!("Could not position GeoFrame {entity}: {error}");
                continue;
            }
        };
        if geo.axes == GeoFrameAxes::YUp {
            frame *= glam::DAffine3::from_quat(glam::DQuat::from_rotation_x(
                std::f64::consts::FRAC_PI_2,
            ));
        }
        let (scale, rotation, translation) = frame.to_scale_rotation_translation();
        let reconstructed =
            glam::DAffine3::from_scale_rotation_translation(scale, rotation, translation);
        if !reconstructed.is_finite()
            || frame
                .matrix3
                .to_cols_array()
                .into_iter()
                .zip(reconstructed.matrix3.to_cols_array())
                .any(|(a, b)| (a - b).abs() > 1e-6 * a.abs().max(1.0))
        {
            log::warn!("GeoFrame {entity} requires shear, which Bevy Transform cannot represent");
            continue;
        }
        let next = Transform {
            translation: translation.as_vec3(),
            rotation: rotation.as_quat(),
            scale: scale.as_vec3(),
        };
        if !next.translation.is_finite() || !next.scale.is_finite() || !next.rotation.is_finite() {
            log::warn!("GeoFrame {entity} exceeds Bevy transform precision");
            continue;
        }
        *transform = next;
    }
}
