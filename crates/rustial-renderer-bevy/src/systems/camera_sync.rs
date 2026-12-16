//! System that synchronises the engine camera to the Bevy camera entity.
//!
//! Bridges the engine's [`Camera`](rustial_engine::Camera) state to the
//! Bevy ECS every frame so the 3D scene matches the map view.
//!
//! ## What is synchronised
//!
//! | Engine field | Bevy component | Notes |
//! |-------------|----------------|-------|
//! | `eye_offset()` | `Transform` translation + `looking_at` | Camera-relative origin; eye Z is clamped above terrain when within `TERRAIN_CLEARANCE_METERS` of the surface (see below) |
//! | `pitch` / `yaw` | `Transform` orientation (via up-vector) | Smooth blend avoids gimbal flip |
//! | `mode` | `Projection` (Perspective / Orthographic) | Near/far planes scaled by distance |
//! | `fov_y` | `PerspectiveProjection::fov` | Only in perspective mode |
//! | `distance` | `OrthographicProjection` half-height | Only in orthographic mode |
//!
//! ## Camera-relative origin
//!
//! Web Mercator world coordinates (meters east/north of the origin) can
//! exceed millions of meters.  Storing these directly in Bevy's f32
//! `Transform` would cause severe jitter.  Instead, the engine uses a
//! **camera-relative** model:
//!
//! - The Bevy camera is placed at `eye_offset()` (the orbital offset
//!   from the target) and looks at `Vec3::ZERO`.
//! - When loaded terrain is renderable AND the eye drops within
//!   `TERRAIN_CLEARANCE_METERS` of the terrain elevation under the
//!   orbit target, the eye Z is clamped to `terrain_z + clearance`
//!   to prevent the camera from clipping into mountains.  At any
//!   other altitude the camera moves freely.
//! - All tile, terrain, vector, and model entities are positioned
//!   relative to `camera.target_world()`, not in absolute world space.
//! - This keeps all f32 values small (within a few km of the origin),
//!   eliminating jitter.
//!
//! ## Up-vector derivation
//!
//! The up-hint is computed from the orbital geometry in two regimes,
//! smoothly blended over a small pitch range:
//!
//! **Pitched** (`pitch > 0.15 rad`): the camera's "screen-right"
//! vector is the orbit-sphere tangent in the yaw direction:
//! `right = (cos(yaw), -sin(yaw), 0)`.  The up-hint is then
//! `right x look` (normalised), which is always perpendicular to the!
//! look direction and always points "above the horizon".
//!
//! **Top-down** (`pitch <= 0.15 rad`): the look direction is nearly
//! `-Z`, making the horizontal right vector degenerate.  Instead the
//! up-hint is `(sin(yaw), cos(yaw), 0)` so the yaw bearing controls
//! which map direction appears at the top of the screen.
//!
//! Key properties:
//!
//! - No north/south flip at any yaw (including yaw = PI).
//! - No gimbal-lock at any pitch.
//! - Smooth transition across the blend boundary.
//!
//! This mirrors the engine's
//! [`Camera::view_matrix`](rustial_engine::Camera::view_matrix) logic
//! exactly so the Bevy frustum matches the engine's CPU-side matrices.
//!
//! ## Projection sync
//!
//! Near and far clip planes are derived from `camera.distance` to
//! maximise depth-buffer precision:
//!
//! | Mode | Near | Far |
//! |------|------|-----|
//! | Perspective | `distance * 0.001` | `distance * 10 * pitch_factor` |
//! | Orthographic | `-distance * 100` | `+distance * 100` |
//!
//! `pitch_factor = min(1/cos(pitch), 100)` extends the far plane when
//! the camera pitches toward the horizon, preventing terrain and tiles
//! at the view's edge from being clipped.
//!
//! ## Scheduling
//!
//! Registered in [`PreUpdate`](bevy::prelude::PreUpdate) **after**
//! `update_map_state` so the camera reads the freshly ticked engine
//! state (post-animator, post-input).
//! Root cameras' `GlobalTransform` is also written here. For picking in
//! `Update`, prefer `MapStateResource::screen_ray`: it uses the current
//! transform and projection without waiting for Bevy's PostUpdate camera
//! computations. Nonzero target altitude is absolute and is not replaced
//! by terrain look-at smoothing.

use crate::components::MapCamera;
use crate::painter::terrain_has_renderable_meshes;
use crate::plugin::MapStateResource;
use bevy::prelude::*;
use rustial_engine::CameraMode;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Minimum near-plane distance to prevent depth-buffer collapse when
/// `cam.distance()` is extremely small.
const MIN_NEAR_PLANE: f32 = 0.01;

/// Vertical clearance (meters) maintained between the camera eye and
/// the terrain surface beneath it.
///
/// The camera otherwise moves freely.  Only when the orbital eye drops
/// within this clearance of the loaded terrain elevation does
/// [`sync_camera`] push the eye back up to `terrain_z + clearance`.
/// This prevents the camera from clipping into mountains during low
/// fly-throughs without "sticking" the orbit to the ground at any
/// other time.
const TERRAIN_CLEARANCE_METERS: f32 = 50.0;

/// Exponential smoothing time-constant (seconds) for the look-at
/// terrain height.
///
/// Lifting the look-at target to the terrain surface is necessary to
/// frame the rendered terrain correctly at steep pitch -- looking at
/// sea level when the ground sits hundreds of metres above leaves the
/// foreground clipped against the look ray.  The lift uses the
/// elevation under the orbit target, which jumps discontinuously when
/// new DEM tiles stream in; a short time-constant absorbs those jumps
/// so the framing settles smoothly instead of snapping per frame.
const LOOK_AT_SMOOTHING_TAU: f32 = 0.2;

/// Elevation (meters) at the camera target when terrain meshes are
/// renderable.
///
/// Returns `None` when no terrain is currently loaded under the
/// orbit target -- callers should treat that as "no clamp data".
pub(crate) fn terrain_elevation_at_target(state: &rustial_engine::MapState) -> Option<f32> {
    if !terrain_has_renderable_meshes(state) {
        return None;
    }
    state
        .elevation_at(state.camera().target())
        .filter(|elevation| elevation.is_finite())
        .map(|e| e as f32)
}

/// Compute the camera eye Z used by the Bevy render transform,
/// applying the terrain-proximity clamp.
///
/// Returns the raw orbital eye Z (`cam.eye_offset().z`) unless the
/// eye is within [`TERRAIN_CLEARANCE_METERS`] of the loaded terrain
/// elevation under the orbit target, in which case it is pushed up
/// to `terrain_z + clearance`.
/// Globe bypasses this planar clamp: ECEF Z is not geographic altitude.
/// Subsurface orbit (`max_pitch > π/2`) also bypasses it, so the eye can
/// pass through the surface to inspect content below the terrain.
pub(crate) fn clamped_eye_z(state: &rustial_engine::MapState) -> f32 {
    let raw_eye_z = state.camera().eye_offset().z as f32;
    if state.camera().projection() == rustial_engine::CameraProjection::Globe
        || state.constraints().allows_subsurface_orbit()
    {
        return raw_eye_z;
    }
    match terrain_elevation_at_target(state) {
        Some(terrain_z) => {
            let min_eye_z =
                terrain_z - state.scene_world_origin().z as f32 + TERRAIN_CLEARANCE_METERS;
            raw_eye_z.max(min_eye_z)
        }
        None => raw_eye_z,
    }
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

/// Sync the engine's [`Camera`](rustial_engine::Camera) to the Bevy
/// [`Camera3d`] + [`Transform`] + [`Projection`] each frame.
///
/// Operates on every entity carrying the [`MapCamera`] marker.  In
/// practice there is exactly one, spawned by `setup_from_config`.
///
/// See the [module-level documentation](self) for the full description
/// of what is synchronised, the camera-relative origin pattern, and
/// the up-vector derivation.
pub fn sync_camera(
    mut state: ResMut<MapStateResource>,
    time: Res<Time>,
    mut smoothed_look_at_z: Local<Option<f32>>,
    mut query: Query<
        (
            &mut Transform,
            &mut GlobalTransform,
            &mut Projection,
            Option<&ChildOf>,
        ),
        With<MapCamera>,
    >,
) {
    let cam = state.0.camera();

    let eye = cam.eye_offset();
    // Free orbital eye, with a vertical clamp that engages only when
    // the camera gets within `TERRAIN_CLEARANCE_METERS` of the loaded
    // terrain surface under the orbit target.
    let eye_z = clamped_eye_z(&state.0);

    // Look-at Z: lift to the terrain surface under the orbit target so
    // the rendered terrain is framed correctly at steep pitch.  Use a
    // short exponential smoothing to absorb DEM jumps as new tiles
    // stream in.  When no terrain elevation is available, decay back
    // to sea level rather than snapping.
    let explicit_altitude = cam.target().alt != 0.0;
    let raw_look_at_z =
        if explicit_altitude || cam.projection() == rustial_engine::CameraProjection::Globe {
            0.0
        } else {
            terrain_elevation_at_target(&state.0)
                .map(|elevation| elevation - state.scene_world_origin().z as f32)
                .unwrap_or(0.0)
        };
    let dt = time.delta_secs().max(0.0);
    let alpha = if LOOK_AT_SMOOTHING_TAU > 0.0 {
        1.0 - (-dt / LOOK_AT_SMOOTHING_TAU).exp()
    } else {
        1.0
    };
    let look_at_z = match *smoothed_look_at_z {
        _ if explicit_altitude => 0.0,
        Some(prev) => prev + (raw_look_at_z - prev) * alpha,
        None => raw_look_at_z,
    };
    *smoothed_look_at_z = Some(look_at_z);

    let mut scene_from_clip = None;
    for (mut transform, mut global, mut projection, parent) in query.iter_mut() {
        if parent.is_some() {
            log::warn!("MapCamera must be a scene root");
            continue;
        }
        // ------------------------------------------------------------------
        // Transform: position the camera at the orbital eye offset,
        // looking toward the (lifted) target.
        // ------------------------------------------------------------------
        let eye_f32 = Vec3::new(eye.x as f32, eye.y as f32, eye_z);
        let target = Vec3::new(0.0, 0.0, look_at_z);

        let up = cam.view_up_vector();
        let up = Vec3::new(up.x as f32, up.y as f32, up.z as f32).normalize_or_zero();
        let up = if up.length_squared() < 0.5 {
            Vec3::Z
        } else {
            up
        };

        *transform = Transform::from_translation(eye_f32).looking_at(target, up);
        *global = GlobalTransform::from(*transform);

        // ------------------------------------------------------------------
        // Projection
        // ------------------------------------------------------------------
        match cam.mode() {
            CameraMode::Perspective => {
                // Near plane: close enough to see objects at the target,
                // far enough to preserve depth precision.
                let near = ((cam.distance() * 0.001) as f32).max(MIN_NEAR_PLANE);

                // Far plane: extended when pitched toward the horizon so
                // the visible ground area is not clipped, but capped to
                // the engine's own pitch-adaptive horizon distance
                // (mirrors `compute_fog`'s `horizon_factor` in
                // rustial-engine's `style::fog`) rather than a blanket
                // `10 * 1/cos(pitch)` multiplier.  The old formula could
                // reach ~1000x `distance` at steep pitch, blowing the
                // near/far depth-buffer ratio out to ~10,000,000:1 and
                // causing visible z-fighting/flicker at the horizon.
                //
                // `horizon_factor * distance` is a *ground-plane* radius
                // measured from the orbit target, not an eye-to-point
                // distance. The eye sits above and behind the target, so
                // the eye-to-horizon-point distance is
                // `sqrt((eye_horizontal_offset + horizon_radius)^2 + eye_height^2)`.
                // Using the ground radius directly as the far-clip
                // distance under-shoots this and frustum-culls tiles
                // still within the selected horizon radius. With
                // `eye_horizontal_offset = distance * sin(pitch)` and
                // `eye_height = distance * cos(pitch)`, this simplifies
                // to `distance * sqrt(1 + 2*sin(pitch)*horizon_factor + horizon_factor^2)`.
                // Below the target horizon the footprint mirrors the
                // above-ground view, so the ground pitch is used.
                let ground_pitch = cam.ground_pitch();
                let normalized_pitch = (ground_pitch / std::f64::consts::FRAC_PI_2).clamp(0.0, 1.0);
                let horizon_factor = 1.6 + 12.5 * normalized_pitch * normalized_pitch;
                let eye_to_horizon_factor = (1.0
                    + 2.0 * ground_pitch.sin() * horizon_factor
                    + horizon_factor * horizon_factor)
                    .sqrt();
                let far = (cam.distance() * eye_to_horizon_factor * 1.15) as f32;

                // near_clip_plane must be consistent with `near` so that
                // Bevy's oblique-clip-plane adjustment is **not** applied.
                // The default near_clip_plane assumes near=0.1; if we set
                // a different near distance, the check
                //   near_clip_plane == vec4(0,0,-1,-near)
                // fails and the projection matrix gets distorted, breaking
                // the exact correspondence between engine mpp and rendered
                // pixels.
                *projection = Projection::Perspective(PerspectiveProjection {
                    fov: cam.fov_y() as f32,
                    aspect_ratio: cam.viewport_width() as f32 / cam.viewport_height().max(1) as f32,
                    near,
                    far,
                    near_clip_plane: Vec4::new(0.0, 0.0, -1.0, -near),
                });
            }
            CameraMode::Orthographic => {
                // Orthographic half-height equals camera distance, so
                // zoom works identically to perspective (increase
                // distance = see more ground).
                let half_h = cam.distance() as f32;

                // The wide near/far range (+/-distance*100) accommodates
                // terrain elevation and ensures geometry above and below
                // the ground plane is visible.
                let near = -(cam.distance() * 100.0) as f32;
                let far = (cam.distance() * 100.0) as f32;

                *projection = Projection::Orthographic(OrthographicProjection {
                    near,
                    far,
                    scaling_mode: bevy::camera::ScalingMode::FixedVertical {
                        viewport_height: half_h * 2.0,
                    },
                    ..OrthographicProjection::default_3d()
                });
            }
        }
        if state.1.rect.width() <= 0.0 || state.1.rect.height() <= 0.0 {
            continue;
        }
        projection.update(state.1.rect.width(), state.1.rect.height());
        let clip_from_view = glam::DMat4::from_cols_array(
            &projection
                .get_clip_from_view()
                .to_cols_array()
                .map(f64::from),
        );
        let scene_from_view =
            glam::DMat4::from_cols_array(&transform.to_matrix().to_cols_array().map(f64::from));
        let inverse = scene_from_view * clip_from_view.inverse();
        if inverse.is_finite() {
            scene_from_clip = Some(inverse);
        } else {
            log::warn!("MapCamera has no invertible view-projection matrix");
        }
    }
    state.1.scene_from_clip = scene_from_clip;
}
