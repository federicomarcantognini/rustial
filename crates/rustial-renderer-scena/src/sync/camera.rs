//! Synchronise the rustial engine camera into a scena camera node.

use glam::DVec3;
use rustial_engine::{CameraMode, MapState};
use scena::{
    Camera, CameraKey, DepthRange, LookupError, OrthographicCamera, PerspectiveCamera, Scene,
    Transform, Vec3,
};

const MIN_NEAR_PLANE: f32 = 0.01;

/// Update the scena camera transform and projection from `MapState`.
///
/// `sticky_origin` is the retained tile frame origin. The camera looks at
/// `scene_world_origin - sticky_origin` so tiles authored in sticky space stay
/// fixed while the view flies.
///
/// Returns the live [`CameraKey`] (unchanged unless projection parameters
/// required the camera node to be replaced).
pub(crate) fn sync_camera(
    scene: &mut Scene,
    camera: CameraKey,
    state: &MapState,
    sticky_origin: DVec3,
) -> Result<CameraKey, LookupError> {
    let cam = state.camera();
    let origin = state.scene_world_origin();
    let look = origin - sticky_origin;
    let eye_offset = cam.eye_offset();
    let eye = Vec3::new(
        (look.x + eye_offset.x) as f32,
        (look.y + eye_offset.y) as f32,
        (look.z + eye_offset.z) as f32,
    );
    let target = Vec3::new(look.x as f32, look.y as f32, look.z as f32);

    let up = cam.view_up_vector();
    let mut up = Vec3::new(up.x as f32, up.y as f32, up.z as f32);
    if up.length_squared() < 0.25 {
        up = Vec3::Z;
    } else {
        up = up.normalize();
    }

    let transform = Transform::at(eye).looking_at(target, up);

    let distance = cam.distance().max(1.0) as f32;
    // Fixed depth range: scena cannot mutate PerspectiveCamera in place, and
    // distance-driven near/far replacement bumps structure_revision every few
    // frames during fly_to — forcing a full GPU prepare (~seconds in debug).
    let depth = DepthRange::new(MIN_NEAR_PLANE.max(1.0), 50_000_000.0);
    let aspect = cam.viewport_width() as f32 / cam.viewport_height().max(1) as f32;

    // Only replace when projection *type* or FOV/aspect actually change.
    // FOV uses a wide epsilon: scena stores degrees→radians with f32, and a
    // tight compare was replacing the camera every frame (structure thrash →
    // full GPU prepare forever at ~1 FPS).
    let needs_replace = match scene.camera(camera) {
        Some(Camera::Perspective(existing)) => {
            cam.mode() != CameraMode::Perspective
                || (existing.vertical_fov.radians() - cam.fov_y() as f32).abs() > 0.05
                || (existing.aspect - aspect).abs() > 0.05
        }
        Some(Camera::Orthographic(_)) => cam.mode() != CameraMode::Orthographic,
        None => true,
    };

    if !needs_replace {
        let camera_node = scene
            .camera_node(camera)
            .ok_or(LookupError::CameraNotFound(camera))?;
        // `set_transform` no-ops when equal, so idle frames stay transform-clean.
        scene.set_transform(camera_node, transform)?;
        return Ok(camera);
    }

    if let Some(camera_node) = scene.camera_node(camera) {
        scene.remove_node(camera_node)?;
    }

    let new_camera = match cam.mode() {
        CameraMode::Perspective => {
            let perspective = PerspectiveCamera::default()
                .with_fov_degrees(cam.fov_y().to_degrees() as f32)
                .with_aspect(aspect)
                .with_depth_range(depth);
            scene.add_perspective_camera(scene.root(), perspective, transform)?
        }
        CameraMode::Orthographic => {
            let half_h = distance;
            let half_w = half_h * aspect;
            let ortho = OrthographicCamera {
                left: -half_w,
                right: half_w,
                bottom: -half_h,
                top: half_h,
                near: -distance * 100.0,
                far: distance * 100.0,
            };
            scene.add_orthographic_camera(scene.root(), ortho, transform)?
        }
    };
    scene.set_active_camera(new_camera)?;
    Ok(new_camera)
}
