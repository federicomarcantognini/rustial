//! Camera state, projection, and input controller for the 2.5D map view.
//!
//! # Coordinate conventions
//!
//! The engine uses a **camera-relative** rendering model to avoid f32
//! jitter at large Web Mercator coordinates.  All positions passed to
//! the GPU are expressed relative to `camera.target_world()`.
//!
//! ```text
//!        +Z  (up / altitude)
//!         |
//!         |   +Y  (north, Web Mercator)
//!         |  /
//!         | /
//!         O -----> +X  (east, Web Mercator)
//!
//!   Map tiles lie on the Z = 0 plane.
//! ```
//!
//! ## Spherical eye offset
//!
//! The camera orbits the target point using spherical coordinates:
//!
//! | Parameter | Range | Meaning |
//! |-----------|-------|---------|
//! | `pitch`   | `0` to `PI` | `0` = top-down (eye on +Z), `PI/2` = horizon, `PI` = bottom-up (eye on -Z) |
//! | `yaw`     | any | Clockwise bearing from north (+Y) when viewed from above |
//! | `distance`| > 0 | Radius of the orbit sphere (meters) |
//!
//! # Architecture
//!
//! | Type | Role |
//! |------|------|
//! | [`Camera`] | Immutable-style state struct (target, orbit params, projection). |
//! | [`CameraConstraints`] | Clamps applied every frame (distance, pitch limits). |
//! | [`CameraController`] | Stateless helper that maps [`InputEvent`]s to camera mutations. |
//! | [`CameraMode`] | Perspective vs. orthographic projection selection. |
//!
//! The [`CameraAnimator`](crate::CameraAnimator) (in its own module) wraps
//! smooth transitions and momentum on top of these primitives.

pub(crate) mod camera_animator;
pub(crate) mod camera_projection;
pub(crate) mod free_camera;

use crate::camera::camera_projection::CameraProjection;
use crate::contracts::robustness::{require_positive, RobustnessError};
use crate::interaction::input::InputEvent;
use glam::{DMat4, DVec3, DVec4};
use rustial_math::{Ellipsoid, GeoCoord, Globe, WorldCoord};

// ---------------------------------------------------------------------------
// CameraMode
// ---------------------------------------------------------------------------

/// Projection mode for the map camera.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraMode {
    /// Orthographic projection (2D-like, no perspective foreshortening).
    Orthographic,
    /// Perspective projection (3D depth).
    #[default]
    Perspective,
}

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

/// The map camera state.
///
/// Stores the geographic target, orbital parameters (pitch / yaw / distance),
/// projection mode, and viewport dimensions.  All derived matrices are
/// computed on demand -- the struct itself is plain data.
///
/// # Invariants (enforced by setters)
///
/// | Field | Guarantee |
/// |-------|-----------|
/// | `pitch` | Clamped to `[0, PI]` on every write |
/// | `yaw` | Normalized to `[-?, ?]` on every write |
/// | `distance` | Always positive and finite |
/// | `fov_y` | Always positive and finite |
///
/// # Thread safety
///
/// `Camera` is `Send + Sync` (all fields are `Copy` or trivially safe).
/// It is typically owned by [`MapState`](crate::MapState) and mutated from
/// a single thread per frame.
#[derive(Debug, Clone)]
pub struct Camera {
    /// Geographic center the camera is looking at.
    target: GeoCoord,
    /// Geographic projection used by camera/world coordinate helpers.
    projection: CameraProjection,
    /// Distance from the target point, in meters.
    distance: f64,
    /// Pitch angle in radians (0 = top-down, PI/2 = horizon, PI = bottom-up).
    pitch: f64,
    /// Yaw / bearing angle in radians (0 = north-up, clockwise positive).
    /// Always normalized to [-?, ?].
    yaw: f64,
    /// Projection mode.
    mode: CameraMode,
    /// Vertical field of view in radians (perspective mode only).
    fov_y: f64,
    /// Viewport width in pixels.
    viewport_width: u32,
    /// Viewport height in pixels.
    viewport_height: u32,
}

/// Hard upper limit for pitch: the eye directly below the target, looking up.
///
/// The view matrix has no singularity at the horizon because its up vector is
/// derived from the horizontal yaw tangent, so the orbit is continuous over
/// `[0, PI]`.
pub(crate) const MAX_PITCH: f64 = std::f64::consts::PI;

/// Largest pitch used by ground-footprint calculations and the largest pitch
/// reachable without opting into subsurface orbit
/// (see [`CameraConstraints::allows_subsurface_orbit`]).
///
/// Ground-plane intersections become singular at exactly `PI/2`.
pub const MAX_GROUND_PITCH: f64 = std::f64::consts::FRAC_PI_2 - 0.001;

/// Normalize an angle to `[-?, ?]`.
#[inline]
fn normalize_yaw(yaw: f64) -> f64 {
    let two_pi = std::f64::consts::TAU;
    let mut y = yaw % two_pi;
    if y > std::f64::consts::PI {
        y -= two_pi;
    }
    if y < -std::f64::consts::PI {
        y += two_pi;
    }
    y
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            target: GeoCoord::from_lat_lon(0.0, 0.0),
            projection: CameraProjection::default(),
            distance: 10_000_000.0,
            pitch: 0.0,
            yaw: 0.0,
            mode: CameraMode::default(),
            fov_y: std::f64::consts::FRAC_PI_4,
            viewport_width: 800,
            viewport_height: 600,
        }
    }
}

impl Camera {
    fn sync_projection_state(&mut self) {
        if matches!(
            self.projection,
            CameraProjection::VerticalPerspective { .. }
        ) {
            self.projection = CameraProjection::vertical_perspective(self.target, self.distance);
        }
    }

    pub(crate) fn local_basis(&self) -> (DVec3, DVec3, DVec3) {
        match self.projection {
            CameraProjection::Globe => {
                let lat = self.target.lat.to_radians();
                let lon = self.target.lon.to_radians();
                let (sin_lat, cos_lat) = lat.sin_cos();
                let (sin_lon, cos_lon) = lon.sin_cos();

                let east = DVec3::new(-sin_lon, cos_lon, 0.0);
                let north = DVec3::new(-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat);
                let up = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
                (east, north, up)
            }
            _ => (DVec3::X, DVec3::Y, DVec3::Z),
        }
    }

    fn view_up_from_eye(&self, eye: DVec3, target_world: DVec3) -> DVec3 {
        const BLEND_RAD: f64 = 0.15;
        let (sy, cy) = self.yaw.sin_cos();
        let (east, north, _) = self.local_basis();

        let yaw_up = east * sy + north * cy;
        let right = east * cy - north * sy;
        let look = (target_world - eye).normalize_or_zero();
        let pitched_up = right.cross(look).normalize_or_zero();

        let t = (self.pitch / BLEND_RAD).clamp(0.0, 1.0);
        let up = (pitched_up * t + yaw_up * (1.0 - t)).normalize_or_zero();
        if up.length_squared() < 0.5 {
            DVec3::Z
        } else {
            up
        }
    }

    fn screen_to_geo_on_globe(&self, px: f64, py: f64) -> Option<GeoCoord> {
        let (origin, dir) = self.screen_to_ray(px, py);
        let radius = Ellipsoid::WGS84.a;
        let a = dir.dot(dir);
        let b = 2.0 * origin.dot(dir);
        let c = origin.dot(origin) - radius * radius;
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            return None;
        }
        let sqrt_disc = disc.sqrt();
        let t0 = (-b - sqrt_disc) / (2.0 * a);
        let t1 = (-b + sqrt_disc) / (2.0 * a);
        let t = [t0, t1]
            .into_iter()
            .filter(|t| *t >= 0.0)
            .min_by(|a, b| a.total_cmp(b))?;
        let hit = origin + dir * t;
        Some(Globe::unproject(&WorldCoord::new(hit.x, hit.y, hit.z)))
    }

    /// Camera-relative up vector matching [`view_matrix`](Self::view_matrix).
    pub fn view_up_vector(&self) -> DVec3 {
        let eye = self.eye_offset();
        self.view_up_from_eye(eye, DVec3::ZERO)
    }

    // -- Getters -----------------------------------------------------------

    /// Geographic center the camera is looking at.
    #[inline]
    pub fn target(&self) -> &GeoCoord {
        &self.target
    }

    /// Distance from the target point, in meters.
    #[inline]
    pub fn distance(&self) -> f64 {
        self.distance
    }

    /// Geographic projection used by camera/world coordinate helpers.
    #[inline]
    pub fn projection(&self) -> CameraProjection {
        self.projection
    }

    /// Pitch angle in radians (0 = top-down, PI/2 = horizon, PI = looking
    /// straight up from below the target).
    #[inline]
    pub fn pitch(&self) -> f64 {
        self.pitch
    }

    /// Pitch of the line of sight against the ground plane, in
    /// `[0, MAX_GROUND_PITCH]`.
    ///
    /// A camera below the target's horizon (`pitch > PI/2`) sees the same
    /// ground footprint as the camera mirrored above it at `PI - pitch`: the
    /// mirror maps the view frustum onto itself. Footprint, tile-selection,
    /// level-of-detail, and fog calculations use this value; view matrices use
    /// [`pitch`](Self::pitch).
    #[inline]
    pub fn ground_pitch(&self) -> f64 {
        let mirrored = if self.pitch > std::f64::consts::FRAC_PI_2 {
            std::f64::consts::PI - self.pitch
        } else {
            self.pitch
        };
        mirrored.min(MAX_GROUND_PITCH)
    }

    /// Whether the eye is below the target's horizontal plane
    /// (`pitch > PI/2`).
    #[inline]
    pub fn is_below_target_horizon(&self) -> bool {
        self.pitch > std::f64::consts::FRAC_PI_2
    }

    /// Yaw / bearing angle in radians, normalized to `[-?, ?]`.
    #[inline]
    pub fn yaw(&self) -> f64 {
        self.yaw
    }

    /// Projection mode.
    #[inline]
    pub fn mode(&self) -> CameraMode {
        self.mode
    }

    /// Vertical field of view in radians (perspective mode only).
    #[inline]
    pub fn fov_y(&self) -> f64 {
        self.fov_y
    }

    /// Viewport width in pixels.
    #[inline]
    pub fn viewport_width(&self) -> u32 {
        self.viewport_width
    }

    /// Viewport height in pixels.
    #[inline]
    pub fn viewport_height(&self) -> u32 {
        self.viewport_height
    }

    // -- Setters (validated) ----------------------------------------------

    /// Set the camera target coordinate.
    #[inline]
    pub fn set_target(&mut self, target: GeoCoord) {
        self.target = target;
        self.sync_projection_state();
    }

    /// Set the camera's geographic projection.
    #[inline]
    pub fn set_projection(&mut self, projection: CameraProjection) {
        self.projection = projection;
        self.sync_projection_state();
    }

    /// Fallibly set camera distance in meters.
    pub fn try_set_distance(&mut self, d: f64) -> Result<(), RobustnessError> {
        require_positive("distance", d)?;
        self.distance = d;
        self.sync_projection_state();
        Ok(())
    }

    /// Set camera distance in meters. Invalid values are ignored.
    pub fn set_distance(&mut self, d: f64) {
        let _ = self.try_set_distance(d);
    }

    /// Fallibly set pitch in radians. Values are clamped to `[0, PI]`.
    pub fn try_set_pitch(&mut self, p: f64) -> Result<(), RobustnessError> {
        crate::contracts::robustness::require_finite("pitch", p)?;
        self.pitch = p.clamp(0.0, MAX_PITCH);
        Ok(())
    }

    /// Set pitch in radians.  Invalid values are ignored and finite values are
    /// clamped to `[0, PI]`.
    pub fn set_pitch(&mut self, p: f64) {
        let _ = self.try_set_pitch(p);
    }

    /// Fallibly set yaw / bearing in radians. Values are normalized to `[-?, ?]`.
    pub fn try_set_yaw(&mut self, y: f64) -> Result<(), RobustnessError> {
        crate::contracts::robustness::require_finite("yaw", y)?;
        self.yaw = normalize_yaw(y);
        Ok(())
    }

    /// Set yaw / bearing in radians. Invalid values are ignored and finite
    /// values are normalized to `[-?, ?]`.
    pub fn set_yaw(&mut self, y: f64) {
        let _ = self.try_set_yaw(y);
    }

    /// Set the projection mode.
    ///
    /// Adjusts `distance` so that
    /// [`meters_per_pixel`](Self::meters_per_pixel) (and therefore the
    /// displayed zoom level) stays constant across the transition.
    ///
    /// The visible ground height formulas are:
    ///
    /// - **Perspective**: `2 * distance * tan(fov_y / 2)`
    /// - **Orthographic**: `2 * distance`
    ///
    /// Equating the two gives the conversion factor `tan(fov_y / 2)`.
    pub fn set_mode(&mut self, mode: CameraMode) {
        if mode == self.mode {
            return;
        }
        let half_tan = (self.fov_y / 2.0).tan();
        match (self.mode, mode) {
            (CameraMode::Perspective, CameraMode::Orthographic) => {
                self.distance *= half_tan;
            }
            (CameraMode::Orthographic, CameraMode::Perspective) if half_tan.abs() > 1e-12 => {
                self.distance /= half_tan;
            }
            _ => {}
        }
        self.mode = mode;
    }

    /// Fallibly set vertical field-of-view in radians.
    pub fn try_set_fov_y(&mut self, fov: f64) -> Result<(), RobustnessError> {
        require_positive("fov_y", fov)?;
        self.fov_y = fov;
        Ok(())
    }

    /// Set vertical field-of-view in radians. Invalid values are ignored.
    pub fn set_fov_y(&mut self, fov: f64) {
        let _ = self.try_set_fov_y(fov);
    }

    /// Set the viewport dimensions in pixels.
    #[inline]
    pub fn set_viewport(&mut self, width: u32, height: u32) {
        self.viewport_width = width;
        self.viewport_height = height;
    }

    // -- Orbital geometry -------------------------------------------------

    /// Eye position relative to the target (camera-relative origin).
    ///
    /// Computed from spherical coordinates with the conventions documented
    /// in the module-level docs.
    ///
    /// ```text
    /// eye.x = d * sin(pitch) * sin(yaw)   -- east component
    /// eye.y = d * sin(pitch) * cos(yaw)   -- north component
    /// eye.z = d * cos(pitch)              -- altitude
    /// ```
    ///
    /// At `yaw = 0` the camera sits on the +Y (north) side of the target.
    pub fn eye_offset(&self) -> DVec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        let (east, north, up) = self.local_basis();
        east * (-self.distance * sp * sy)
            + north * (-self.distance * sp * cy)
            + up * (self.distance * cp)
    }

    // -- Matrix builders --------------------------------------------------

    /// Build a view matrix (world -> camera clip space, right-handed).
    ///
    /// # Up-vector derivation
    ///
    /// The up-hint is computed from the orbital geometry in two regimes:
    ///
    /// **Pitched** (`pitch > threshold`): the camera's "screen-right"
    /// vector is the orbit-sphere tangent in the yaw direction:
    ///
    /// ```text
    /// right = (cos(yaw), -sin(yaw), 0)
    /// ```
    ///
    /// This is always horizontal, always perpendicular to the look
    /// direction, and independent of pitch.  The up-hint is then
    /// `right x look` (normalised), which is guaranteed to point
    /// "above the horizon" from the camera's perspective and is never
    /// degenerate.
    ///
    /// **Top-down** (`pitch <= threshold`): the look direction is nearly
    /// `-Z`, and the horizontal right vector is degenerate (the orbit
    /// tangent's magnitude approaches zero).  Instead the up-hint is set
    /// to `(sin(yaw), cos(yaw), 0)` so the yaw bearing controls which
    /// map direction appears at the top of the screen.
    ///
    /// The two regimes are smoothly blended over `0..threshold` using
    /// `t = pitch / threshold` so there is no visible discontinuity.
    ///
    /// Key properties:
    ///
    /// - At any yaw and any pitch, the up-hint is never parallel to the
    ///   look direction (no gimbal-lock or north/south flip).
    /// - At `pitch = 0`, screen-up follows the yaw bearing.
    /// - At high pitch, screen-up is always world-Z (natural horizon).
    pub fn view_matrix(&self, target_world: DVec3) -> DMat4 {
        let eye = target_world + self.eye_offset();
        let up = self.view_up_from_eye(eye, target_world);

        glam::dcamera::rh::view::look_at_mat4(eye, target_world, up)
    }

    /// Build a perspective projection matrix (right-handed, depth [0, 1]).
    ///
    /// # Depth range
    ///
    /// - **Near plane**: `distance * 0.001` -- close enough for objects at
    ///   the camera target, far enough to preserve depth precision.
    /// - **Far plane**: `distance * 10 * pitch_factor` -- when pitched
    ///   toward the horizon the visible ground extends well beyond the
    ///   orbit distance.  `pitch_factor = min(1/cos(pitch), 100)` scales
    ///   the far plane to avoid clipping.
    pub fn perspective_matrix(&self) -> DMat4 {
        let aspect = self.viewport_width as f64 / self.viewport_height.max(1) as f64;
        let near = self.distance * 0.001;
        glam::dcamera::rh::proj::directx::perspective(
            self.fov_y,
            aspect,
            near,
            self.perspective_far_distance(),
        )
    }

    fn perspective_far_distance(&self) -> f64 {
        let ground_pitch = self.ground_pitch();
        let pitch_far_scale = if ground_pitch > 0.01 {
            (1.0 / ground_pitch.cos().abs().max(0.05)).min(100.0)
        } else {
            1.0
        };
        self.distance * 10.0 * pitch_far_scale
    }

    /// Distance from the eye to the far clipping plane in world units.
    ///
    /// Matches the far plane of [`projection_matrix`](Self::projection_matrix)
    /// for the current [`mode`](Self::mode).
    pub fn far_distance(&self) -> f64 {
        match self.mode {
            CameraMode::Perspective => self.perspective_far_distance(),
            CameraMode::Orthographic => self.distance * 100.0,
        }
    }

    /// Build an orthographic projection matrix (right-handed).
    ///
    /// Half-height equals `distance`, so zooming works identically to
    /// perspective mode (increase distance = see more ground).  The near /
    /// far range is `+/-distance * 100` to accommodate terrain elevation.
    pub fn orthographic_matrix(&self) -> DMat4 {
        let half_h = self.distance;
        let aspect = self.viewport_width as f64 / self.viewport_height.max(1) as f64;
        let half_w = half_h * aspect;
        let near = -self.distance * 100.0;
        let far = self.distance * 100.0;
        glam::dcamera::rh::proj::directx::orthographic(-half_w, half_w, -half_h, half_h, near, far)
    }

    /// Build the projection matrix based on the current [`mode`](Self::mode).
    pub fn projection_matrix(&self) -> DMat4 {
        match self.mode {
            CameraMode::Perspective => self.perspective_matrix(),
            CameraMode::Orthographic => self.orthographic_matrix(),
        }
    }

    // -- Coordinate helpers -----------------------------------------------

    /// Target position in projected world space (meters).
    pub fn target_world(&self) -> DVec3 {
        self.projection.project(&self.target).position
    }

    /// Combined view-projection matrix (camera-relative origin).
    pub fn view_projection_matrix(&self) -> DMat4 {
        let target_world = self.target_world();
        self.projection_matrix() * self.view_matrix(target_world)
    }

    /// Combined view-projection matrix in **absolute** world space.
    ///
    /// Unlike [`view_projection_matrix`](Self::view_projection_matrix),
    /// which places the target at the origin (camera-relative), this
    /// computes the VP with world coordinates left as-is.  The resulting
    /// frustum planes therefore live in the same coordinate space as
    /// [`tile_bounds_world`](rustial_math::tile_bounds_world) and can be
    /// used directly for frustum-based tile culling.
    pub fn absolute_view_projection_matrix(&self) -> DMat4 {
        let target_world = self.target_world();
        self.projection_matrix() * self.view_matrix(target_world)
    }

    /// Export the current camera as a [`CoveringCamera`](rustial_math::CoveringCamera)
    /// suitable for the MapLibre-equivalent covering-tiles traversal with
    /// per-tile variable zoom.
    ///
    /// Returns `None` for orthographic mode or non-Mercator projections.
    pub fn covering_camera(&self, fractional_zoom: f64) -> Option<rustial_math::CoveringCamera> {
        if self.projection != CameraProjection::WebMercator {
            return None;
        }
        if self.mode != CameraMode::Perspective {
            return None;
        }

        let world_size = rustial_math::WebMercator::world_size();
        let target_world = self.target_world();
        let eye = target_world + self.eye_offset();

        // Convert from Mercator meters to normalised [0..1] coords.
        let half = world_size * 0.5;
        let cam_x = (eye.x + half) / world_size;
        let cam_y = (half - eye.y) / world_size;
        let center_x = (target_world.x + half) / world_size;
        let center_y = (half - target_world.y) / world_size;

        let cam_to_center_z = eye.z / world_size;

        Some(rustial_math::CoveringCamera {
            camera_x: cam_x,
            camera_y: cam_y,
            camera_to_center_z: cam_to_center_z.abs(),
            center_x,
            center_y,
            pitch_rad: self.ground_pitch(),
            fov_deg: self.fov_y.to_degrees(),
            zoom: fractional_zoom,
            display_tile_size: 256,
        })
    }

    /// Export the current perspective camera as flat-tile selection parameters.
    ///
    /// Returns `None` for orthographic mode because footprint-aware flat-tile
    /// filtering is only needed for pitched perspective views.
    pub fn flat_tile_view(&self) -> Option<rustial_math::FlatTileView> {
        if self.projection != CameraProjection::WebMercator {
            return None;
        }

        match self.mode {
            CameraMode::Perspective => Some(rustial_math::FlatTileView::new(
                rustial_math::WorldCoord::new(
                    self.target_world().x,
                    self.target_world().y,
                    self.target_world().z,
                ),
                self.distance,
                self.ground_pitch(),
                self.yaw,
                self.fov_y,
                self.viewport_width,
                self.viewport_height,
            )),
            CameraMode::Orthographic => None,
        }
    }

    // -- Picking / unprojection -------------------------------------------

    /// Unproject a screen-space pixel coordinate to a world-space ray.
    ///
    /// Returns `(origin, direction)` in **absolute** world space
    /// (Web Mercator metres).  The direction is normalised.
    ///
    /// `px`, `py` are in logical pixels with `(0, 0)` at the top-left
    /// corner of the viewport.
    ///
    /// Returns `(DVec3::ZERO, -DVec3::Z)` for degenerate viewports
    /// (width or height of zero) to avoid NaN propagation.
    pub fn screen_to_ray(&self, px: f64, py: f64) -> (DVec3, DVec3) {
        let w = self.viewport_width.max(1) as f64;
        let h = self.viewport_height.max(1) as f64;

        let target_world = self.target_world();
        let view = self.view_matrix(target_world);
        let proj = self.projection_matrix();
        let vp_inv = (proj * view).inverse();

        // Convert pixel to NDC: x in [-1, 1], y in [-1, 1] (top = +1).
        let ndc_x = (2.0 * px / w) - 1.0;
        let ndc_y = 1.0 - (2.0 * py / h);

        let near_ndc = DVec4::new(ndc_x, ndc_y, -1.0, 1.0);
        let far_ndc = DVec4::new(ndc_x, ndc_y, 1.0, 1.0);

        let near_world = vp_inv * near_ndc;
        let far_world = vp_inv * far_ndc;

        // Guard against degenerate inverse (w ~= 0).
        if near_world.w.abs() < 1e-12 || far_world.w.abs() < 1e-12 {
            return (DVec3::ZERO, -DVec3::Z);
        }

        let near = DVec3::new(
            near_world.x / near_world.w,
            near_world.y / near_world.w,
            near_world.z / near_world.w,
        );
        let far = DVec3::new(
            far_world.x / far_world.w,
            far_world.y / far_world.w,
            far_world.z / far_world.w,
        );

        let dir = (far - near).normalize();
        if dir.is_nan() {
            return (DVec3::ZERO, -DVec3::Z);
        }
        (near, dir)
    }

    /// Intersect the unprojected ray with the ground plane (Z = 0) and
    /// return the geographic coordinate at the hit point.
    ///
    /// Returns `None` if the ray is parallel to the ground or points
    /// away from it (sky).
    pub fn screen_to_geo(&self, px: f64, py: f64) -> Option<GeoCoord> {
        if matches!(self.projection, CameraProjection::Globe) {
            return self.screen_to_geo_on_globe(px, py);
        }

        let (origin, dir) = self.screen_to_ray(px, py);

        // Ray-plane intersection: t = -origin.z / dir.z
        if dir.z.abs() < 1e-12 {
            return None; // Parallel to ground.
        }
        let t = -origin.z / dir.z;
        if t < 0.0 {
            return None; // Behind the camera.
        }

        let hit = origin + dir * t;
        let world = rustial_math::WorldCoord::new(hit.x, hit.y, 0.0);
        Some(self.projection.unproject(&world))
    }

    /// Intersect a screen ray with the current "ground" surface and return
    /// the hit in world coordinates.
    ///
    /// For flat projections this is the `z = 0` plane. For globe projection,
    /// this returns the corresponding projected world point on the sphere.
    pub fn screen_to_world_on_ground(&self, px: f64, py: f64) -> Option<rustial_math::WorldCoord> {
        if matches!(self.projection, CameraProjection::Globe) {
            let geo = self.screen_to_geo_on_globe(px, py)?;
            return Some(self.projection.project(&geo));
        }

        let (origin, dir) = self.screen_to_ray(px, py);
        if dir.z.abs() < 1e-12 {
            return None;
        }
        let t = -origin.z / dir.z;
        if t < 0.0 {
            return None;
        }
        let hit = origin + dir * t;
        Some(rustial_math::WorldCoord::new(hit.x, hit.y, 0.0))
    }

    /// Project a geographic coordinate to a screen-space pixel position.
    ///
    /// Returns `(px, py)` in logical pixels with `(0, 0)` at the
    /// top-left corner of the viewport, or `None` if the point is
    /// behind the camera.
    pub fn geo_to_screen(&self, geo: &GeoCoord) -> Option<(f64, f64)> {
        let w = self.viewport_width.max(1) as f64;
        let h = self.viewport_height.max(1) as f64;

        let world_pos = self.projection.project(geo);
        let target_world = self.target_world();
        let view = self.view_matrix(target_world);
        let proj = self.projection_matrix();
        let vp = proj * view;

        let clip = vp
            * DVec4::new(
                world_pos.position.x,
                world_pos.position.y,
                world_pos.position.z,
                1.0,
            );

        // Behind the camera.
        if clip.w <= 0.0 {
            return None;
        }

        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;

        // NDC to pixel: x in [0, w], y in [0, h] (top-left origin).
        let px = (ndc_x + 1.0) * 0.5 * w;
        let py = (1.0 - ndc_y) * 0.5 * h;

        Some((px, py))
    }

    // -- Resolution helpers -----------------------------------------------

    /// Approximate meters-per-pixel at the current zoom level (screen center).
    ///
    /// For perspective mode this is the ground-plane resolution at the
    /// target point (not at the edges, which varies with pitch).  For
    /// orthographic mode the resolution is uniform across the viewport.
    pub fn meters_per_pixel(&self) -> f64 {
        let visible_height = match self.mode {
            CameraMode::Perspective => 2.0 * self.distance * (self.fov_y / 2.0).tan(),
            CameraMode::Orthographic => 2.0 * self.distance,
        };
        visible_height / self.viewport_height.max(1) as f64
    }

    /// Approximate meters-per-pixel at the **near ground** (bottom of
    /// the screen).
    ///
    /// When the camera is pitched toward the horizon, the ground
    /// closest to the viewer (bottom of the viewport) has a much finer
    /// resolution than the target point.  Using this value for zoom
    /// selection ensures tiles near the camera are sharp.
    ///
    /// The result is clamped so the zoom level increases by at most
    /// three steps (factor of 8) relative to
    /// [`meters_per_pixel`](Self::meters_per_pixel).  When the covering-
    /// tiles variable-zoom path is active, the per-tile zoom heuristic
    /// automatically assigns lower zoom levels to distant tiles, so this
    /// generous ceiling does not cause excessive tile counts.
    ///
    /// Returns the same value as `meters_per_pixel` when `pitch` is
    /// below ~30 degrees or the camera is orthographic.
    pub fn near_meters_per_pixel(&self) -> f64 {
        let center_mpp = self.meters_per_pixel();
        let ground_pitch = self.ground_pitch();

        if ground_pitch < 0.01 {
            return center_mpp;
        }

        match self.mode {
            CameraMode::Orthographic => center_mpp,
            CameraMode::Perspective => {
                // Camera height above (or depth below) the ground plane.
                let h = self.distance * ground_pitch.cos();
                if h <= 0.0 {
                    return center_mpp;
                }

                // The nearest-ground ray's angle from vertical.
                // pitch = angle from vertical to look direction.
                // Nearest ground = pitch - fov_y/2  (closer to vertical).
                let half_fov = self.fov_y / 2.0;
                let near_angle = (ground_pitch - half_fov).max(0.01);

                // Ground-plane resolution per radian at angle theta from vertical:
                //   dr/rad = h / cos^2(theta)
                // One pixel subtends fov_y / viewport_height radians.
                let rad_per_px = self.fov_y / self.viewport_height.max(1) as f64;
                let cos_near = near_angle.cos();
                let near_mpp = h * rad_per_px / (cos_near * cos_near);

                // Clamp: at most three extra zoom levels (factor of 8).
                // The covering-tiles variable-zoom heuristic keeps distant
                // tiles at lower zoom, so this generous ceiling does not
                // cause excessive tile counts.
                near_mpp.clamp(center_mpp * 0.125, center_mpp)
            }
        }
    }

    // -- Test helper (not public API) -------------------------------------
}

// ---------------------------------------------------------------------------
// CameraConstraints
// ---------------------------------------------------------------------------

/// Per-frame clamps applied to the camera by [`CameraController`].
///
/// Prevents the user from zooming too close (sub-meter), too far
/// (beyond Earth's radius), or pitching past the allowed range.
///
/// `max_pitch` lies in `(0, PI]`. Values above `PI/2` opt into subsurface
/// orbit: the eye may pass below the target's horizon to inspect content
/// under the ground or terrain surface. Renderers then disable any terrain
/// collision of the eye. Pair it with
/// [`MapState::set_ground_translucency`](crate::MapState::set_ground_translucency)
/// to see buried content through the surface from above.
#[derive(Debug, Clone)]
pub struct CameraConstraints {
    /// Minimum camera distance in meters.
    pub min_distance: f64,
    /// Maximum camera distance in meters.
    pub max_distance: f64,
    /// Minimum pitch in radians (typically 0 = top-down).
    pub min_pitch: f64,
    /// Maximum pitch in radians, in `(0, PI]` (typically just below PI/2;
    /// above PI/2 allows subsurface orbit).
    pub max_pitch: f64,
}

impl CameraConstraints {
    /// Whether the camera may orbit below the target's horizon.
    #[inline]
    pub fn allows_subsurface_orbit(&self) -> bool {
        self.max_pitch > std::f64::consts::FRAC_PI_2
    }

    /// Largest pitch that programmatic camera placement may reach.
    ///
    /// Without subsurface orbit this is [`MAX_GROUND_PITCH`]; with it, `PI`.
    /// User input is additionally clamped to `[min_pitch, max_pitch]`.
    #[inline]
    pub fn pitch_ceiling(&self) -> f64 {
        if self.allows_subsurface_orbit() {
            MAX_PITCH
        } else {
            MAX_GROUND_PITCH
        }
    }

    /// Validate a maximum pitch for these constraints.
    pub fn validate_max_pitch(&self, max_pitch: f64) -> Result<(), RobustnessError> {
        crate::contracts::robustness::require_positive("max_pitch", max_pitch)?;
        if max_pitch > MAX_PITCH {
            return Err(RobustnessError::InvalidBounds {
                reason: "max_pitch must not exceed PI",
            });
        }
        if max_pitch < self.min_pitch {
            return Err(RobustnessError::InvalidBounds {
                reason: "max_pitch must not be below min_pitch",
            });
        }
        Ok(())
    }
}

impl Default for CameraConstraints {
    fn default() -> Self {
        Self {
            min_distance: 1.0,
            max_distance: 40_000_000.0,
            min_pitch: 0.0,
            max_pitch: std::f64::consts::FRAC_PI_2 - 0.01,
        }
    }
}

// ---------------------------------------------------------------------------
// CameraController
// ---------------------------------------------------------------------------

/// Stateless helper that maps [`InputEvent`]s to camera mutations.
///
/// All methods are associated functions (no `self`) because the
/// controller carries no state -- it is a pure function namespace.
/// The actual state lives in [`Camera`] and [`CameraConstraints`].
pub struct CameraController;

impl CameraController {
    fn retarget_for_screen_anchor(camera: &mut Camera, desired: GeoCoord, actual: GeoCoord) {
        if matches!(
            camera.projection(),
            CameraProjection::Globe | CameraProjection::VerticalPerspective { .. }
        ) {
            let mut target = *camera.target();
            target.lat = (target.lat + (desired.lat - actual.lat)).clamp(-90.0, 90.0);
            let lon_delta = desired.lon - actual.lon;
            let mut lon = target.lon + lon_delta;
            lon = ((lon + 180.0) % 360.0 + 360.0) % 360.0 - 180.0;
            target.lon = lon;
            camera.set_target(target);
            return;
        }

        let desired = camera.projection().project(&desired);
        let actual = camera.projection().project(&actual);
        let current = camera.projection().project(camera.target());

        let shift_x = actual.position.x - desired.position.x;
        let shift_y = actual.position.y - desired.position.y;

        let extent = camera.projection().max_extent();
        let full = camera.projection().world_size();
        let mut new_x = current.position.x - shift_x;
        let new_y = (current.position.y - shift_y).clamp(-extent, extent);
        new_x = ((new_x + extent) % full + full) % full - extent;

        camera.set_target(camera.projection().unproject(&WorldCoord::new(
            new_x,
            new_y,
            current.position.z,
        )));
    }

    /// Zoom by a multiplicative factor (>1 zooms in, <1 zooms out).
    ///
    /// Non-finite, zero, and negative factors are silently ignored.
    pub fn zoom(
        camera: &mut Camera,
        factor: f64,
        cursor_x: Option<f64>,
        cursor_y: Option<f64>,
        constraints: &CameraConstraints,
    ) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }

        let anchor = match (cursor_x, cursor_y) {
            (Some(x), Some(y)) => camera.screen_to_geo(x, y).map(|geo| (x, y, geo)),
            _ => None,
        };

        camera.set_distance(
            (camera.distance() / factor).clamp(constraints.min_distance, constraints.max_distance),
        );

        if let Some((x, y, desired)) = anchor {
            if let Some(actual) = camera.screen_to_geo(x, y) {
                Self::retarget_for_screen_anchor(camera, desired, actual);
            }
        }
    }

    /// Rotate the camera by delta yaw and delta pitch (radians).
    ///
    /// Pitch is clamped to [`CameraConstraints`]; yaw wraps freely
    /// (normalized to `[-?, ?]` by the setter).
    pub fn rotate(
        camera: &mut Camera,
        delta_yaw: f64,
        delta_pitch: f64,
        constraints: &CameraConstraints,
    ) {
        camera.set_yaw(camera.yaw() + delta_yaw);
        camera.set_pitch(
            (camera.pitch() + delta_pitch).clamp(constraints.min_pitch, constraints.max_pitch),
        );
    }

    /// Pan the camera by a screen-space pixel delta.
    pub fn pan(
        camera: &mut Camera,
        dx: f64,
        dy: f64,
        cursor_x: Option<f64>,
        cursor_y: Option<f64>,
    ) {
        let px = cursor_x.unwrap_or(camera.viewport_width() as f64 * 0.5);
        let py = cursor_y.unwrap_or(camera.viewport_height() as f64 * 0.5);

        if matches!(
            camera.projection(),
            CameraProjection::Globe | CameraProjection::VerticalPerspective { .. }
        ) {
            if let (Some(geo_a), Some(geo_b)) = (
                camera.screen_to_geo(px, py),
                camera.screen_to_geo(px + dx, py + dy),
            ) {
                Self::retarget_for_screen_anchor(camera, geo_a, geo_b);
                return;
            }
        }

        if let (Some(geo_a), Some(geo_b)) = (
            camera.screen_to_geo(px, py),
            camera.screen_to_geo(px + dx, py + dy),
        ) {
            Self::retarget_for_screen_anchor(camera, geo_a, geo_b);
            return;
        }

        // Fallback: center-based approximation.
        let mpp = camera.meters_per_pixel();
        let (sy, cy) = camera.yaw().sin_cos();

        let world_dx = (dx * cy + dy * sy) * mpp;
        let world_dy = (-dx * sy + dy * cy) * mpp;

        let current = camera.projection.project(camera.target());
        let mut new_x = current.position.x - world_dx;
        let mut new_y = current.position.y + world_dy;

        let extent = camera.projection.max_extent();
        let full = camera.projection.world_size();
        new_x = ((new_x + extent) % full + full) % full - extent;
        new_y = new_y.clamp(-extent, extent);

        camera.set_target(camera.projection.unproject(&WorldCoord::new(
            new_x,
            new_y,
            current.position.z,
        )));
    }

    /// Dispatch an [`InputEvent`] to the appropriate handler.
    ///
    /// [`Touch`](InputEvent::Touch) events are ignored here — they
    /// should be routed through the
    /// [`GestureRecognizer`](crate::interaction::gesture::GestureRecognizer) first,
    /// which produces derived Pan/Zoom/Rotate events.
    pub fn handle_event(camera: &mut Camera, event: InputEvent, constraints: &CameraConstraints) {
        match event {
            InputEvent::Pan { dx, dy, x, y } => Self::pan(camera, dx, dy, x, y),
            InputEvent::Zoom { factor, x, y } => Self::zoom(camera, factor, x, y, constraints),
            InputEvent::Rotate {
                delta_yaw,
                delta_pitch,
            } => Self::rotate(camera, delta_yaw, delta_pitch, constraints),
            InputEvent::Resize { width, height } => {
                camera.set_viewport(width, height);
            }
            InputEvent::Touch(_) => {
                // Raw touch events are handled by GestureRecognizer in
                // MapState::handle_input, not here.
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- Eye offset -------------------------------------------------------

    #[test]
    fn default_camera_top_down() {
        let cam = Camera::default();
        let offset = cam.eye_offset();
        assert!(offset.x.abs() < 1e-6);
        assert!(offset.y.abs() < 1e-6);
        assert!((offset.z - cam.distance()).abs() < 1e-6);
    }

    #[test]
    fn eye_offset_pitched_yaw_zero() {
        let mut cam = Camera::default();
        cam.set_pitch(std::f64::consts::FRAC_PI_4);
        cam.set_distance(100.0);
        let offset = cam.eye_offset();
        assert!(offset.x.abs() < 1e-6, "x should be ~0, got {}", offset.x);
        assert!(offset.y < -1.0, "y should be negative, got {}", offset.y);
        assert!(offset.z > 1.0, "z should be positive, got {}", offset.z);
    }

    #[test]
    fn eye_offset_pitched_yaw_90() {
        let mut cam = Camera::default();
        cam.set_pitch(std::f64::consts::FRAC_PI_4);
        cam.set_yaw(std::f64::consts::FRAC_PI_2);
        cam.set_distance(100.0);
        let offset = cam.eye_offset();
        assert!(offset.x < -1.0, "x should be negative for east-facing");
        assert!(offset.y.abs() < 1e-6, "y should be ~0");
        assert!(offset.z > 1.0, "z should be positive");
    }

    // -- View matrix stability --------------------------------------------

    #[test]
    fn view_matrix_no_flip_through_pitch_range() {
        let mut cam = Camera::default();
        cam.set_distance(1000.0);

        let target = DVec3::ZERO;
        let steps = 100;
        let max_pitch = std::f64::consts::FRAC_PI_2 - 0.02;

        for i in 0..=steps {
            cam.set_pitch(max_pitch * (i as f64 / steps as f64));
            let view = cam.view_matrix(target);
            let eye = target + cam.eye_offset();
            assert!(
                eye.z > 0.0,
                "eye should be above ground at pitch={:.3}",
                cam.pitch()
            );
            for col in 0..4 {
                let c = view.col(col);
                assert!(
                    c.x.is_finite() && c.y.is_finite() && c.z.is_finite() && c.w.is_finite(),
                    "non-finite view matrix at pitch={:.3}",
                    cam.pitch()
                );
            }
        }
    }

    #[test]
    fn view_matrix_stable_through_yaw_range() {
        let mut cam = Camera::default();
        cam.set_distance(1000.0);
        cam.set_pitch(0.5);

        let target = DVec3::ZERO;
        for i in 0..=36 {
            cam.set_yaw((i as f64 / 36.0) * std::f64::consts::TAU);
            let view = cam.view_matrix(target);
            for col in 0..4 {
                let c = view.col(col);
                assert!(
                    c.x.is_finite() && c.y.is_finite() && c.z.is_finite() && c.w.is_finite(),
                    "non-finite view matrix at yaw={:.3}",
                    cam.yaw()
                );
            }
        }
    }

    #[test]
    fn view_matrix_no_north_south_flip_at_yaw_pi() {
        let mut cam = Camera::default();
        cam.set_distance(1000.0);
        cam.set_yaw(std::f64::consts::PI);

        let target = DVec3::ZERO;
        let steps = 50;
        let max_pitch = std::f64::consts::FRAC_PI_2 - 0.05;
        let mut prev_right_x: Option<f64> = None;

        for i in 0..=steps {
            cam.set_pitch(max_pitch * (i as f64 / steps as f64));
            let view = cam.view_matrix(target);
            let right_x = view.col(0).x;
            if let Some(prev) = prev_right_x {
                assert!(
                    right_x * prev > -1e-6,
                    "screen-right flipped sign at pitch={:.3}: was {prev:.4}, now {right_x:.4}",
                    cam.pitch()
                );
            }
            prev_right_x = Some(right_x);
        }
    }

    // -- Zoom / constraints -----------------------------------------------

    #[test]
    fn zoom_clamp() {
        let mut cam = Camera::default();
        let constraints = CameraConstraints::default();
        CameraController::zoom(&mut cam, 1e20, None, None, &constraints);
        assert!(cam.distance() >= constraints.min_distance);
        CameraController::zoom(&mut cam, 1e-20, None, None, &constraints);
        assert!(cam.distance() <= constraints.max_distance);
    }

    #[test]
    fn zoom_nan_ignored() {
        let mut cam = Camera::default();
        let original = cam.distance();
        let constraints = CameraConstraints::default();
        CameraController::zoom(&mut cam, f64::NAN, None, None, &constraints);
        assert_eq!(cam.distance(), original);
    }

    #[test]
    fn zoom_zero_ignored() {
        let mut cam = Camera::default();
        let original = cam.distance();
        let constraints = CameraConstraints::default();
        CameraController::zoom(&mut cam, 0.0, None, None, &constraints);
        assert_eq!(cam.distance(), original);
    }

    #[test]
    fn zoom_negative_ignored() {
        let mut cam = Camera::default();
        let original = cam.distance();
        let constraints = CameraConstraints::default();
        CameraController::zoom(&mut cam, -2.0, None, None, &constraints);
        assert_eq!(cam.distance(), original);
    }

    #[test]
    fn zoom_infinity_ignored() {
        let mut cam = Camera::default();
        let original = cam.distance();
        let constraints = CameraConstraints::default();
        CameraController::zoom(&mut cam, f64::INFINITY, None, None, &constraints);
        assert_eq!(cam.distance(), original);
    }

    #[test]
    fn zoom_around_center_keeps_target_stable() {
        let mut cam = Camera::default();
        cam.set_target(GeoCoord::from_lat_lon(51.1, 17.0));
        cam.set_distance(100_000.0);
        cam.set_viewport(800, 600);
        let before = *cam.target();
        let constraints = CameraConstraints::default();

        CameraController::zoom(&mut cam, 1.1, Some(400.0), Some(300.0), &constraints);

        let after = *cam.target();
        assert!((after.lat - before.lat).abs() < 1e-6);
        assert!((after.lon - before.lon).abs() < 1e-6);
    }

    #[test]
    fn zoom_around_cursor_preserves_anchor_location() {
        let mut cam = Camera::default();
        cam.set_target(GeoCoord::from_lat_lon(51.1, 17.0));
        cam.set_distance(100_000.0);
        cam.set_viewport(800, 600);
        let constraints = CameraConstraints::default();
        let desired = cam.screen_to_geo(650.0, 420.0).expect("anchor before zoom");

        CameraController::zoom(&mut cam, 1.1, Some(650.0), Some(420.0), &constraints);

        let actual = cam.screen_to_geo(650.0, 420.0).expect("anchor after zoom");
        assert!((actual.lat - desired.lat).abs() < 1e-4);
        assert!((actual.lon - desired.lon).abs() < 1e-4);
        assert!((cam.target().lat - 51.1).abs() > 1e-5 || (cam.target().lon - 17.0).abs() > 1e-5);
    }

    // -- Projection matrices ----------------------------------------------

    #[test]
    fn perspective_matrix_not_zero() {
        let cam = Camera::default();
        let m = cam.perspective_matrix();
        assert!(m.col(0).x.abs() > 0.0);
    }

    #[test]
    fn orthographic_matrix_not_zero() {
        let mut cam = Camera::default();
        cam.set_mode(CameraMode::Orthographic);
        let m = cam.orthographic_matrix();
        assert!(m.col(0).x.abs() > 0.0);
    }

    #[test]
    fn projection_matrix_matches_mode() {
        let mut cam = Camera::default();
        cam.set_mode(CameraMode::Perspective);
        let p = cam.projection_matrix();
        assert_eq!(p, cam.perspective_matrix());

        cam.set_mode(CameraMode::Orthographic);
        let o = cam.projection_matrix();
        assert_eq!(o, cam.orthographic_matrix());
    }

    #[test]
    fn far_plane_grows_with_pitch() {
        let mut cam = Camera::default();
        cam.set_distance(10_000.0);
        let m0 = cam.perspective_matrix();

        cam.set_pitch(1.2);
        let m1 = cam.perspective_matrix();

        let depth0 = m0.col(2).z;
        let depth1 = m1.col(2).z;
        assert!(
            (depth1 - depth0).abs() > 1e-6,
            "far plane should differ with pitch"
        );
    }

    #[test]
    fn perspective_matrix_finite_at_max_pitch() {
        let mut cam = Camera::default();
        cam.set_pitch(std::f64::consts::FRAC_PI_2 - 0.01);
        cam.set_distance(10_000.0);
        let m = cam.perspective_matrix();
        for col in 0..4 {
            let c = m.col(col);
            assert!(
                c.x.is_finite() && c.y.is_finite() && c.z.is_finite() && c.w.is_finite(),
                "perspective matrix should be finite at max pitch"
            );
        }
    }

    // -- Screen-to-geo / screen-to-ray ------------------------------------

    #[test]
    fn screen_to_geo_center_returns_target() {
        let mut cam = Camera::default();
        cam.set_target(GeoCoord::from_lat_lon(51.1, 17.0));
        cam.set_distance(100_000.0);
        cam.set_viewport(800, 600);
        let geo = cam.screen_to_geo(400.0, 300.0);
        assert!(geo.is_some(), "center of screen should hit ground");
        let geo = geo.expect("center hit");
        assert!(
            (geo.lat - 51.1).abs() < 0.1,
            "lat should be near 51.1, got {}",
            geo.lat
        );
        assert!(
            (geo.lon - 17.0).abs() < 0.1,
            "lon should be near 17.0, got {}",
            geo.lon
        );
    }

    #[test]
    fn screen_to_geo_off_center_differs() {
        let mut cam = Camera::default();
        cam.set_distance(100_000.0);
        cam.set_viewport(800, 600);
        let center = cam.screen_to_geo(400.0, 300.0).expect("center");
        let corner = cam.screen_to_geo(0.0, 0.0).expect("corner");
        let dist = ((center.lat - corner.lat).powi(2) + (center.lon - corner.lon).powi(2)).sqrt();
        assert!(dist > 0.01, "corner and center should differ");
    }

    #[test]
    fn screen_to_ray_direction_is_normalized() {
        let cam = Camera::default();
        let (_, dir) = cam.screen_to_ray(400.0, 300.0);
        assert!(
            (dir.length() - 1.0).abs() < 1e-6,
            "direction should be unit length"
        );
    }

    #[test]
    fn screen_to_ray_degenerate_viewport() {
        let mut cam = Camera::default();
        cam.set_viewport(0, 0);
        let (origin, dir) = cam.screen_to_ray(0.0, 0.0);
        assert!(origin.x.is_finite());
        assert!(dir.z.is_finite());
    }

    #[test]
    fn screen_to_geo_horizon_returns_none() {
        let mut cam = Camera::default();
        cam.set_pitch(std::f64::consts::FRAC_PI_2 - 0.02);
        cam.set_distance(10_000.0);
        cam.set_viewport(800, 600);
        let result = cam.screen_to_geo(400.0, 0.0);
        if let Some(geo) = result {
            assert!(geo.lat.is_finite());
            assert!(geo.lon.is_finite());
        }
    }

    // -- Meters per pixel -------------------------------------------------

    #[test]
    fn meters_per_pixel_positive() {
        let cam = Camera::default();
        assert!(cam.meters_per_pixel() > 0.0);
    }

    #[test]
    fn meters_per_pixel_decreases_with_zoom() {
        let mut cam = Camera::default();
        let mpp_far = cam.meters_per_pixel();
        cam.set_distance(1_000.0);
        let mpp_close = cam.meters_per_pixel();
        assert!(mpp_close < mpp_far);
    }

    #[test]
    fn meters_per_pixel_ortho_vs_perspective() {
        let mut cam = Camera::default();
        cam.set_mode(CameraMode::Perspective);
        let mpp_persp = cam.meters_per_pixel();
        cam.set_mode(CameraMode::Orthographic);
        let mpp_ortho = cam.meters_per_pixel();
        assert!(mpp_persp > 0.0 && mpp_persp.is_finite());
        assert!(mpp_ortho > 0.0 && mpp_ortho.is_finite());
    }

    #[test]
    fn set_mode_preserves_meters_per_pixel() {
        let mut cam = Camera::default();
        cam.set_distance(100_000.0);
        cam.set_viewport(1280, 720);

        cam.set_mode(CameraMode::Perspective);
        let mpp_before = cam.meters_per_pixel();

        cam.set_mode(CameraMode::Orthographic);
        let mpp_after = cam.meters_per_pixel();

        assert!(
            (mpp_before - mpp_after).abs() / mpp_before < 1e-10,
            "meters_per_pixel should be preserved: perspective={mpp_before}, orthographic={mpp_after}"
        );

        // Round-trip back to perspective should also preserve.
        cam.set_mode(CameraMode::Perspective);
        let mpp_roundtrip = cam.meters_per_pixel();
        assert!(
            (mpp_before - mpp_roundtrip).abs() / mpp_before < 1e-10,
            "meters_per_pixel should survive round-trip: original={mpp_before}, roundtrip={mpp_roundtrip}"
        );
    }

    #[test]
    fn target_world_uses_selected_projection() {
        let mut cam = Camera::default();
        cam.set_target(GeoCoord::from_lat_lon(45.0, 10.0));

        let merc = cam.target_world();
        cam.set_projection(CameraProjection::Equirectangular);
        let eq = cam.target_world();

        assert!((merc.x - eq.x).abs() < 1e-6);
        assert!((merc.y - eq.y).abs() > 1_000.0);
    }

    #[test]
    fn screen_to_geo_center_respects_equirectangular_projection() {
        let mut cam = Camera::default();
        cam.set_projection(CameraProjection::Equirectangular);
        cam.set_target(GeoCoord::from_lat_lon(30.0, 20.0));
        cam.set_distance(100_000.0);
        cam.set_viewport(800, 600);

        let geo = cam.screen_to_geo(400.0, 300.0).expect("center hit");
        assert!((geo.lat - 30.0).abs() < 0.1);
        assert!((geo.lon - 20.0).abs() < 0.1);
    }

    #[test]
    fn screen_to_geo_center_respects_globe_projection() {
        let mut cam = Camera::default();
        cam.set_projection(CameraProjection::Globe);
        cam.set_target(GeoCoord::from_lat_lon(30.0, 20.0));
        cam.set_distance(3_000_000.0);
        cam.set_viewport(800, 600);

        let geo = cam.screen_to_geo(400.0, 300.0).expect("center hit");
        assert!((geo.lat - 30.0).abs() < 0.1);
        assert!((geo.lon - 20.0).abs() < 0.1);
    }

    #[test]
    fn screen_to_geo_center_respects_vertical_perspective_projection() {
        let mut cam = Camera::default();
        cam.set_target(GeoCoord::from_lat_lon(30.0, 20.0));
        cam.set_distance(3_000_000.0);
        cam.set_projection(CameraProjection::vertical_perspective(
            *cam.target(),
            cam.distance(),
        ));
        cam.set_viewport(800, 600);

        let geo = cam.screen_to_geo(400.0, 300.0).expect("center hit");
        assert!((geo.lat - 30.0).abs() < 0.1);
        assert!((geo.lon - 20.0).abs() < 0.1);
    }

    #[test]
    fn pan_moves_target_under_globe_projection() {
        let mut cam = Camera::default();
        cam.set_projection(CameraProjection::Globe);
        cam.set_target(GeoCoord::from_lat_lon(10.0, 10.0));
        cam.set_distance(3_000_000.0);
        cam.set_viewport(800, 600);

        let before = *cam.target();
        CameraController::pan(&mut cam, 100.0, 0.0, None, None);
        let after = *cam.target();

        assert!((after.lon - before.lon).abs() > 0.0 || (after.lat - before.lat).abs() > 0.0);
    }

    // -- Subsurface orbit -------------------------------------------------

    fn subsurface_camera(pitch: f64) -> Camera {
        let mut cam = Camera::default();
        cam.set_target(GeoCoord::from_lat_lon(48.0, 11.0));
        cam.set_distance(2_000.0);
        cam.set_viewport(800, 600);
        cam.set_yaw(0.7);
        cam.set_pitch(pitch);
        cam
    }

    #[test]
    fn below_horizon_camera_mirrors_ground_footprint() {
        let below = subsurface_camera(2.3);
        let above = subsurface_camera(std::f64::consts::PI - 2.3);
        assert!(below.is_below_target_horizon());
        assert!((below.ground_pitch() - above.pitch()).abs() < 1e-12);
        assert_eq!(below.flat_tile_view(), above.flat_tile_view());
        let (b, a) = (
            below.covering_camera(14.0).unwrap(),
            above.covering_camera(14.0).unwrap(),
        );
        assert!((b.camera_to_center_z - a.camera_to_center_z).abs() < 1e-15);
        assert_eq!(b.pitch_rad, a.pitch_rad);
        assert!((below.near_meters_per_pixel() - above.near_meters_per_pixel()).abs() < 1e-9);
        assert!(below.eye_offset().z < 0.0);
    }

    #[test]
    fn below_horizon_screen_center_hits_target_on_ground() {
        let cam = subsurface_camera(2.6);
        let geo = cam.screen_to_geo(400.0, 300.0).expect("ray up hits ground");
        assert!((geo.lat - 48.0).abs() < 1e-6 && (geo.lon - 11.0).abs() < 1e-6);
    }

    #[test]
    fn subsurface_orbit_crosses_horizon_without_flipping() {
        let constraints = CameraConstraints {
            max_pitch: std::f64::consts::PI,
            ..Default::default()
        };
        assert!(constraints.allows_subsurface_orbit());
        assert!(!CameraConstraints::default().allows_subsurface_orbit());
        assert_eq!(
            CameraConstraints::default().pitch_ceiling(),
            MAX_GROUND_PITCH
        );

        let mut cam = subsurface_camera(1.4);
        let target = cam.target_world();
        let mut prev_up = cam.view_up_from_eye(target + cam.eye_offset(), target);
        for _ in 0..40 {
            CameraController::rotate(&mut cam, 0.0, 0.02, &constraints);
            let up = cam.view_up_from_eye(target + cam.eye_offset(), target);
            assert!(up.dot(prev_up) > 0.99, "up vector must vary continuously");
            prev_up = up;
        }
        assert!(cam.pitch() > std::f64::consts::FRAC_PI_2 + 0.5);
        assert!(cam.view_matrix(target).is_finite());

        CameraController::rotate(&mut cam, 0.0, 10.0, &constraints);
        assert_eq!(cam.pitch(), std::f64::consts::PI);
        assert!(cam.view_matrix(target).is_finite());
    }

    #[test]
    fn max_pitch_validation_rejects_values_beyond_pi() {
        let constraints = CameraConstraints::default();
        assert!(constraints.validate_max_pitch(std::f64::consts::PI).is_ok());
        assert!(constraints.validate_max_pitch(3.2).is_err());
        assert!(constraints.validate_max_pitch(0.0).is_err());
    }
}
