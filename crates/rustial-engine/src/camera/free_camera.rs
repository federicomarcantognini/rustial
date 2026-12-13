//! Quaternion-based free camera for cinematic and arbitrary-orientation views.
//!
//! The main [`Camera`](crate::Camera) is an orbit camera (pitch / yaw /
//! distance around a geographic target) — the right model for interactive
//! panning and zooming. [`FreeCamera`] is its complement: an arbitrary
//! 6-DoF camera defined by a world-space position and a unit quaternion
//! orientation. It is the Rustial equivalent of Mapbox GL JS's
//! `FreeCameraOptions` API.
//!
//! Typical use cases:
//!
//! - cinematic fly-through cameras that bank and roll
//! - scripted tours following a path with arbitrary look-direction
//! - VR / first-person overlays where the host application owns the pose
//! - custom physics simulations driving the viewpoint
//!
//! # Coordinate conventions
//!
//! `FreeCamera` lives in the same **camera-relative projected world space**
//! as [`Camera`]. Positions are [`WorldCoord`] in meters, `+X` east,
//! `+Y` north, `+Z` altitude. The local camera basis (derived from the
//! orientation quaternion) follows OpenGL convention:
//!
//! | Local axis | Direction |
//! |------------|-----------|
//! | `+X` | camera-right |
//! | `+Y` | camera-up |
//! | `-Z` | camera-forward (look direction) |
//!
//! # Interop with the orbit [`Camera`]
//!
//! [`FreeCamera::from_orbit`] produces a free camera matching the current
//! state of an orbit camera, so applications can cut between the two
//! models without a visible jump. Going the other way is lossy (there is
//! no unique orbit target for an arbitrary 6-DoF pose), so we do not
//! provide a `to_orbit` inverse.

use glam::{DMat4, DQuat, DVec3};
use rustial_math::WorldCoord;

use crate::camera::{Camera, CameraMode};

/// A quaternion-oriented free camera in projected world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeCamera {
    /// World-space position (meters).
    position: WorldCoord,
    /// Unit quaternion describing the camera orientation.
    ///
    /// Identity ⇒ camera looks along `-Z` (down at the Z=0 plane from
    /// above) with `+Y` up.
    orientation: DQuat,
    /// Vertical field of view in radians.
    fov_y: f64,
    /// Viewport width in pixels.
    viewport_width: u32,
    /// Viewport height in pixels.
    viewport_height: u32,
    /// Near clip distance in meters.
    near: f64,
    /// Far clip distance in meters.
    far: f64,
    /// Projection mode.
    mode: CameraMode,
}

impl Default for FreeCamera {
    fn default() -> Self {
        Self {
            position: WorldCoord::new(0.0, 0.0, 1_000.0),
            orientation: DQuat::IDENTITY,
            fov_y: 45_f64.to_radians(),
            viewport_width: 1280,
            viewport_height: 720,
            near: 1.0,
            far: 100_000_000.0,
            mode: CameraMode::Perspective,
        }
    }
}

impl FreeCamera {
    /// Construct a free camera from a position and orientation.
    ///
    /// The orientation quaternion is normalised automatically.
    pub fn new(position: WorldCoord, orientation: DQuat) -> Self {
        Self {
            position,
            orientation: orientation.normalize(),
            ..Self::default()
        }
    }

    /// Build a [`FreeCamera`] that matches the current pose of an orbit
    /// [`Camera`].
    ///
    /// Uses the orbit eye / target / up basis to derive the equivalent
    /// quaternion. The resulting free camera renders the same scene at
    /// the same instant, allowing seamless mode transitions.
    pub fn from_orbit(orbit: &Camera) -> Self {
        let target = orbit.target_world();
        let eye = target + orbit.eye_offset();
        let up = orbit.view_up_vector();
        // Camera-forward is `target - eye` (we look toward the target).
        let forward = (target - eye).normalize_or_zero();
        let orientation = orientation_from_look(forward, up);

        Self {
            position: WorldCoord::new(eye.x, eye.y, eye.z),
            orientation,
            fov_y: orbit.fov_y(),
            viewport_width: orbit.viewport_width(),
            viewport_height: orbit.viewport_height(),
            near: (orbit.distance() * 0.001).max(1e-3),
            far: (orbit.distance() * 1_000.0).max(1.0),
            mode: orbit.mode(),
        }
    }

    // -- Setters ---------------------------------------------------------

    /// Move the camera to a new world-space position.
    pub fn set_position(&mut self, position: WorldCoord) {
        self.position = position;
    }

    /// Replace the orientation quaternion (auto-normalised).
    pub fn set_orientation(&mut self, orientation: DQuat) {
        self.orientation = orientation.normalize();
    }

    /// Orient the camera to look at `target` in world space, using `up`
    /// as the up-hint. Returns the resulting orientation.
    ///
    /// If `target == position` or `up` is parallel to the view direction,
    /// the orientation is left unchanged and `None` is returned.
    pub fn look_at(&mut self, target: WorldCoord, up: DVec3) -> Option<DQuat> {
        let eye = self.position.position;
        let target = target.position;
        let forward = target - eye;
        if forward.length_squared() < 1e-20 {
            return None;
        }
        let forward = forward.normalize();
        // Reject up projected onto forward to get a stable camera-up.
        let right = forward.cross(up);
        if right.length_squared() < 1e-20 {
            return None;
        }
        let q = orientation_from_look(forward, up);
        self.orientation = q;
        Some(q)
    }

    /// Set viewport dimensions (pixels).
    pub fn set_viewport(&mut self, width: u32, height: u32) {
        self.viewport_width = width.max(1);
        self.viewport_height = height.max(1);
    }

    /// Set vertical field of view in radians.
    pub fn set_fov_y(&mut self, fov_y: f64) {
        if fov_y.is_finite() && fov_y > 0.0 {
            self.fov_y = fov_y;
        }
    }

    /// Set near/far clip distances in meters.
    pub fn set_clip(&mut self, near: f64, far: f64) {
        if near.is_finite() && far.is_finite() && near > 0.0 && far > near {
            self.near = near;
            self.far = far;
        }
    }

    /// Set the projection mode.
    pub fn set_mode(&mut self, mode: CameraMode) {
        self.mode = mode;
    }

    // -- Getters ---------------------------------------------------------

    /// Current world-space position.
    pub fn position(&self) -> WorldCoord {
        self.position
    }

    /// Current orientation quaternion.
    pub fn orientation(&self) -> DQuat {
        self.orientation
    }

    /// Vertical field of view in radians.
    pub fn fov_y(&self) -> f64 {
        self.fov_y
    }

    /// Viewport width in pixels.
    pub fn viewport_width(&self) -> u32 {
        self.viewport_width
    }

    /// Viewport height in pixels.
    pub fn viewport_height(&self) -> u32 {
        self.viewport_height
    }

    /// Near clip distance (meters).
    pub fn near(&self) -> f64 {
        self.near
    }

    /// Far clip distance (meters).
    pub fn far(&self) -> f64 {
        self.far
    }

    /// Projection mode.
    pub fn mode(&self) -> CameraMode {
        self.mode
    }

    /// Forward (look) direction in world space (unit vector along `-Z`
    /// of the local camera basis).
    pub fn forward(&self) -> DVec3 {
        self.orientation * DVec3::NEG_Z
    }

    /// Camera-up direction in world space (`+Y` of the local basis).
    pub fn up(&self) -> DVec3 {
        self.orientation * DVec3::Y
    }

    /// Camera-right direction in world space (`+X` of the local basis).
    pub fn right(&self) -> DVec3 {
        self.orientation * DVec3::X
    }

    // -- Matrices --------------------------------------------------------

    /// Build the view matrix (world → camera) for a camera-relative
    /// origin at `target_world`.
    ///
    /// The engine renders in camera-relative space to avoid f32 jitter
    /// at large Web Mercator coordinates. Passing the same `target_world`
    /// used elsewhere (typically the current orbit target or the free
    /// camera's own position) yields a numerically stable view matrix.
    pub fn view_matrix(&self, target_world: DVec3) -> DMat4 {
        let eye = self.position.position - target_world;
        let forward = self.forward();
        let up = self.up();
        glam::dcamera::rh::view::look_at_mat4(eye, eye + forward, up)
    }

    /// Build an absolute-space view matrix (no camera-relative offset).
    pub fn absolute_view_matrix(&self) -> DMat4 {
        let eye = self.position.position;
        let forward = self.forward();
        let up = self.up();
        glam::dcamera::rh::view::look_at_mat4(eye, eye + forward, up)
    }

    /// Perspective projection matrix using the configured `fov_y`, viewport
    /// aspect, and near/far planes.
    pub fn perspective_matrix(&self) -> DMat4 {
        let aspect = self.viewport_width as f64 / self.viewport_height.max(1) as f64;
        glam::dcamera::rh::proj::directx::perspective(self.fov_y, aspect, self.near, self.far)
    }

    /// Orthographic projection matrix. Half-height equals
    /// `tan(fov_y / 2) * |position.z|` so the on-screen scale roughly
    /// matches the perspective mode at ground level.
    pub fn orthographic_matrix(&self) -> DMat4 {
        let half_h = (self.fov_y * 0.5).tan() * self.position.position.z.abs().max(1.0);
        let aspect = self.viewport_width as f64 / self.viewport_height.max(1) as f64;
        let half_w = half_h * aspect;
        glam::dcamera::rh::proj::directx::orthographic(
            -half_w, half_w, -half_h, half_h, self.near, self.far,
        )
    }

    /// Projection matrix for the current [`mode`](Self::mode).
    pub fn projection_matrix(&self) -> DMat4 {
        match self.mode {
            CameraMode::Perspective => self.perspective_matrix(),
            CameraMode::Orthographic => self.orthographic_matrix(),
        }
    }

    /// Combined view-projection matrix in camera-relative space.
    pub fn view_projection_matrix(&self, target_world: DVec3) -> DMat4 {
        self.projection_matrix() * self.view_matrix(target_world)
    }
}

/// Build a unit quaternion whose local `-Z` points along `forward` and
/// whose local `+Y` is the component of `up` orthogonal to `forward`.
///
/// Returns the identity quaternion if `forward` is zero or parallel to
/// `up` (gimbal cases).
fn orientation_from_look(forward: DVec3, up: DVec3) -> DQuat {
    let f = forward.normalize_or_zero();
    if f.length_squared() < 1e-20 {
        return DQuat::IDENTITY;
    }
    let right = f.cross(up);
    if right.length_squared() < 1e-20 {
        return DQuat::IDENTITY;
    }
    let right = right.normalize();
    let true_up = right.cross(f).normalize();
    // Construct the rotation matrix whose columns are (right, up, -forward)
    // and convert to a quaternion.
    let mat = glam::DMat3::from_cols(right, true_up, -f);
    DQuat::from_mat3(&mat).normalize()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_camera_is_above_origin_looking_down() {
        let cam = FreeCamera::default();
        assert_eq!(cam.position(), WorldCoord::new(0.0, 0.0, 1_000.0));
        let fwd = cam.forward();
        assert!((fwd - DVec3::NEG_Z).length() < 1e-9);
    }

    #[test]
    fn set_position_and_orientation_round_trip() {
        let mut cam = FreeCamera::default();
        let p = WorldCoord::new(1.0, 2.0, 3.0);
        cam.set_position(p);
        assert_eq!(cam.position(), p);
        let q = DQuat::from_rotation_y(0.5);
        cam.set_orientation(q);
        // Allow small floating tolerance for the auto-normalisation.
        assert!((cam.orientation().length() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn look_at_aligns_forward_with_target() {
        let mut cam = FreeCamera::default();
        cam.set_position(WorldCoord::new(0.0, 0.0, 100.0));
        let target = WorldCoord::new(50.0, 0.0, 0.0);
        cam.look_at(target, DVec3::Z).expect("look_at ok");
        let fwd = cam.forward();
        let expected = DVec3::new(50.0, 0.0, -100.0).normalize();
        assert!((fwd - expected).length() < 1e-9);
    }

    #[test]
    fn look_at_returns_none_for_degenerate_input() {
        let mut cam = FreeCamera::default();
        cam.set_position(WorldCoord::new(0.0, 0.0, 100.0));
        // Same point as position ⇒ no forward direction.
        assert!(cam
            .look_at(WorldCoord::new(0.0, 0.0, 100.0), DVec3::Z)
            .is_none());
        // Up parallel to forward ⇒ degenerate.
        assert!(cam
            .look_at(WorldCoord::new(0.0, 0.0, 0.0), DVec3::NEG_Z)
            .is_none());
    }

    #[test]
    fn view_matrix_places_eye_at_origin_relative() {
        let mut cam = FreeCamera::default();
        cam.set_position(WorldCoord::new(1000.0, 2000.0, 3000.0));
        let eye = DVec3::new(1000.0, 2000.0, 3000.0);
        let vm = cam.view_matrix(eye);
        // Eye at camera-relative origin ⇒ transforms (0,0,0) close to origin.
        let transformed = vm.transform_point3(DVec3::ZERO);
        assert!(transformed.length() < 1e-6);
    }

    #[test]
    fn perspective_matrix_matches_glam_reference() {
        let mut cam = FreeCamera::default();
        cam.set_viewport(1920, 1080);
        cam.set_fov_y(60_f64.to_radians());
        cam.set_clip(1.0, 10_000.0);
        let m = cam.perspective_matrix();
        let expected = glam::dcamera::rh::proj::directx::perspective(
            60_f64.to_radians(),
            1920.0 / 1080.0,
            1.0,
            10_000.0,
        );
        assert!((m.x_axis - expected.x_axis).length() < 1e-9);
        assert!((m.w_axis - expected.w_axis).length() < 1e-9);
    }

    #[test]
    fn orthographic_mode_selected_by_set_mode() {
        let mut cam = FreeCamera::default();
        cam.set_mode(CameraMode::Orthographic);
        assert_eq!(cam.mode(), CameraMode::Orthographic);
        let ortho = cam.projection_matrix();
        let persp = cam.perspective_matrix();
        // Different projections ⇒ differing matrices.
        assert!((ortho.x_axis - persp.x_axis).length() > 1e-6);
    }

    #[test]
    fn from_orbit_matches_orbit_view_direction() {
        let orbit = Camera::default();
        let free = FreeCamera::from_orbit(&orbit);
        let orbit_target = orbit.target_world();
        let orbit_eye = orbit_target + orbit.eye_offset();
        // Free camera's position should match orbit eye.
        let free_pos = free.position().position;
        assert!((free_pos - orbit_eye).length() < 1e-6);
        // Free camera's forward should point from eye toward orbit target.
        let expected_fwd = (orbit_target - orbit_eye).normalize_or_zero();
        assert!((free.forward() - expected_fwd).length() < 1e-6);
    }

    #[test]
    fn invalid_fov_and_clip_ignored() {
        let mut cam = FreeCamera::default();
        let fov0 = cam.fov_y();
        cam.set_fov_y(-1.0);
        cam.set_fov_y(f64::NAN);
        assert_eq!(cam.fov_y(), fov0);
        let (near0, far0) = (cam.near(), cam.far());
        cam.set_clip(-1.0, 100.0);
        cam.set_clip(10.0, 5.0); // far < near
        cam.set_clip(f64::NAN, 10.0);
        assert_eq!(cam.near(), near0);
        assert_eq!(cam.far(), far0);
    }

    #[test]
    fn forward_up_right_are_orthonormal_for_arbitrary_orientation() {
        let mut cam = FreeCamera::default();
        let q = DQuat::from_euler(glam::EulerRot::YXZ, 0.7, -0.4, 0.2);
        cam.set_orientation(q);
        let f = cam.forward();
        let u = cam.up();
        let r = cam.right();
        for v in [f, u, r] {
            assert!((v.length() - 1.0).abs() < 1e-9);
        }
        assert!(f.dot(u).abs() < 1e-9);
        assert!(f.dot(r).abs() < 1e-9);
        assert!(u.dot(r).abs() < 1e-9);
    }

    #[test]
    fn viewport_clamps_to_at_least_one() {
        let mut cam = FreeCamera::default();
        cam.set_viewport(0, 0);
        assert_eq!(cam.viewport_width(), 1);
        assert_eq!(cam.viewport_height(), 1);
    }
}
