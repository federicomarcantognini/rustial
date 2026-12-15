//! # Built-in viewport sync and input handling systems
//!
//! These two systems bridge Bevy's window and input events to the
//! engine's framework-agnostic [`InputEvent`] protocol, so the host
//! application gets working pan / rotate / zoom out of the box.
//!
//! ## Data flow
//!
//! ```text
//! Bevy Window              Bevy Input Events         Engine
//! -----------              -----------------         ------
//! MapCamera target/viewport -> sync_viewport ------> Camera.viewport_*
//!
//! CursorMoved (left)  --+
//! MouseMotion (right) --+--> handle_default_input --> MapState.handle_input()
//! MouseWheel         ---+                               |
//! KeyCode::Space     ---+                               v
//!                                                   CameraController
//! ```
//!
//! ## Input mapping
//!
//! | Bevy input | Engine event | Effect |
//! |------------|--------------|--------|
//! | Left-drag (`CursorMoved` delta) | `InputEvent::Pan` | Translate the map |
//! | Right-drag (`MouseMotion`) | `InputEvent::Rotate` | Yaw + pitch the camera |
//! | Mouse wheel (`MouseWheel`) | `InputEvent::Zoom` | Zoom in / out |
//! | Space (just pressed) | direct `camera.mode` toggle | Perspective / orthographic |
//!
//! ## Coordinate and unit conventions
//!
//! Viewport dimensions and pan deltas both use **logical** pixels.
//! This makes the pipeline DPI-independent:
//!
//! - `sync_viewport` reads the map camera's physical viewport, divided by
//!   its window/image target scale factor. Without a custom viewport it
//!   uses the full target size.
//! - Cursor positions are translated by the logical viewport offset.
//!   Window input outside the viewport or from other windows is ignored.
//!   Offscreen targets require host-provided input routing.
//! - Pan deltas are derived from `CursorMoved.position` differences,
//!   which Bevy reports in logical pixels.
//! - `Camera::meters_per_pixel()` divides the visible ground-plane
//!   height by the logical viewport height, giving logical meters per
//!   logical pixel.
//!
//! Rotation uses `MouseMotion.delta` (raw device motion) because
//! rotation sensitivity should be the same regardless of DPI -- one
//! physical centimetre of mouse travel should produce the same bearing
//! change on any display.
//!
//! ## Sensitivity constants
//!
//! The rotation and zoom sensitivities are tuned for a standard
//! desktop mouse.  They are exposed as module-level constants so
//! they can be adjusted centrally if the mapping needs recalibrating.
//!
//! ## Scheduling
//!
//! Both systems run in [`PreUpdate`](bevy::prelude::PreUpdate), before
//! `update_map_state`.  This ensures that input from the current frame
//! is applied before the engine ticks and before any `Update`-phase
//! sync system reads derived state.
// ---------------------------------------------------------------------------

use crate::components::MapCamera;
use crate::plugin::MapStateResource;
use bevy::camera::RenderTarget;
use bevy::ecs::message::MessageReader;
use bevy::input::mouse::{MouseMotion, MouseWheel};
use bevy::input::touch::TouchInput;
use bevy::prelude::*;
use bevy::render::texture::ManualTextureViews;
use bevy::window::{PrimaryWindow, WindowRef};
use rustial_engine::{CameraMode, InputEvent, TouchPhase as EngineTouchPhase};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Radians per physical pixel of mouse drag for rotation.
///
/// At 0.005 rad/px a full 1280 px sweep rotates the camera ~6.4 rad
/// (roughly one full turn), giving fine-grained control while still
/// allowing fast rotation with a flick.
const ROTATE_SENSITIVITY: f64 = 0.005;

/// Zoom speed factor per scroll-wheel notch.
///
/// A single notch (`wheel.y = 1.0`) produces a 10 % zoom step.
/// The formula is asymmetric by design:
///
/// - Scroll up:   `factor = 1 + y * ZOOM_SENSITIVITY`   (linear growth)
/// - Scroll down: `factor = 1 / (1 + |y| * ZOOM_SENSITIVITY)`   (reciprocal)
///
/// The reciprocal ensures that scrolling up and then down by the same
/// amount returns to *approximately* the same zoom level, while
/// preventing the factor from reaching zero or going negative.
const ZOOM_SENSITIVITY: f64 = 0.1;

/// Lower clamp for the computed zoom factor.
///
/// Prevents extreme zoom-out from a single high-velocity scroll event.
const ZOOM_FACTOR_MIN: f64 = 0.1;

/// Upper clamp for the computed zoom factor.
///
/// Prevents extreme zoom-in from a single high-velocity scroll event.
const ZOOM_FACTOR_MAX: f64 = 10.0;

// ---------------------------------------------------------------------------
// MapInputEnabled -- public gate for host applications
// ---------------------------------------------------------------------------

/// When set to `false`, [`handle_default_input`] is a no-op for that frame.
///
/// Host applications that own their own input routing (e.g. via an egui
/// scene widget) should insert this resource as `MapInputEnabled(false)` at
/// startup. The renderer plugin initialises it to `true` so existing
/// stand-alone users are unaffected.
#[derive(Resource)]
pub struct MapInputEnabled(pub bool);

impl Default for MapInputEnabled {
    fn default() -> Self {
        Self(true)
    }
}

/// Optional cooperative-gesture restrictions for embedded maps.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CooperativeGestures {
    /// Require Ctrl to zoom with the mouse wheel.
    pub ctrl_to_zoom: bool,
    /// Require a two-finger touch gesture to pan/zoom the map.
    pub two_finger_touch: bool,
}

/// Current cooperative-gesture prompt state for host interfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CooperativePromptKind {
    /// Ask the user to hold Ctrl while scrolling to zoom.
    CtrlToZoom,
    /// Ask the user to use two fingers for touch navigation.
    TwoFingerTouch,
}

/// State consumed by the renderer's prompt overlay and host UI integrations.
#[derive(Resource, Debug, Default)]
pub struct CooperativeGestureStatus(pub Option<CooperativePromptKind>);

#[derive(Component)]
pub(crate) struct CooperativePromptText;

// ---------------------------------------------------------------------------
// PrevCursorPos -- local resource for tracking cursor delta
// ---------------------------------------------------------------------------

/// Local resource that tracks the previous frame's cursor position in
/// logical pixels.
///
/// `CursorMoved` gives absolute positions, so we derive a delta by
/// subtracting the previous position.  Stored as an `Option` to handle
/// the first frame (and re-entry after the cursor leaves the window).
#[derive(Resource, Default)]
pub(crate) struct PrevCursorPos(
    pub Option<Vec2>,
    pub std::collections::HashSet<u64>,
    std::collections::HashMap<u64, Vec2>,
    std::collections::HashSet<u64>,
);

// ---------------------------------------------------------------------------
// sync_viewport
// ---------------------------------------------------------------------------

/// Sync the engine viewport to the current map camera's render target.
///
/// Reads the camera viewport's **logical** size and writes it to
/// [`Camera::viewport_width`](rustial_engine::Camera::viewport_width) /
/// [`Camera::viewport_height`](rustial_engine::Camera::viewport_height).
///
/// Logical pixels are used because:
///
/// - `CursorMoved.position` is in logical pixels.
/// - Bevy's `PerspectiveProjection::update()` internally handles the
///   physical-to-logical mapping for the actual GPU projection.
/// - Keeping viewport and pan deltas in the same unit system makes
///   `meters_per_pixel()` correct regardless of DPI scale factor.
///
/// Viewport dimensions are only written when changed. Missing or empty
/// targets invalidate screen helpers until a usable viewport is available.
pub(crate) fn sync_viewport(
    cameras: Query<(&Camera, &RenderTarget), With<MapCamera>>,
    windows: Query<(Entity, &Window)>,
    primary: Query<Entity, With<PrimaryWindow>>,
    images: Option<Res<Assets<Image>>>,
    manual_views: Option<Res<ManualTextureViews>>,
    mut state: ResMut<MapStateResource>,
) {
    let Ok((camera, target)) = cameras.single() else {
        state.invalidate_viewport();
        return;
    };
    let (target_size, scale, window) = match target {
        RenderTarget::Window(reference) => {
            let entity = match reference {
                WindowRef::Entity(entity) => Some(*entity),
                WindowRef::Primary => primary
                    .single()
                    .ok()
                    .or_else(|| windows.single().ok().map(|(entity, _)| entity)),
            };
            let Some((entity, window)) = entity.and_then(|entity| windows.get(entity).ok()) else {
                state.invalidate_viewport();
                return;
            };
            (
                window.resolution.physical_size(),
                window.resolution.scale_factor(),
                Some(entity),
            )
        }
        RenderTarget::Image(target) => {
            let Some(image) = images
                .as_ref()
                .and_then(|images| images.get(&target.handle))
            else {
                state.invalidate_viewport();
                return;
            };
            (image.size(), target.scale_factor, None)
        }
        RenderTarget::TextureView(handle) => {
            let Some(view) = manual_views.as_ref().and_then(|views| views.get(handle)) else {
                state.invalidate_viewport();
                return;
            };
            (view.size, 1.0, None)
        }
        RenderTarget::None { size } => (*size, 1.0, None),
    };
    if !scale.is_finite() || scale <= 0.0 {
        log::warn!("MapCamera render target has invalid scale factor");
        state.invalidate_viewport();
        return;
    }
    let (offset, size) = camera
        .viewport
        .as_ref()
        .map(|viewport| {
            (
                viewport.physical_position.as_vec2(),
                viewport.physical_size.as_vec2(),
            )
        })
        .unwrap_or((Vec2::ZERO, target_size.as_vec2()));
    let rect = Rect::from_corners(offset / scale, (offset + size) / scale);
    let w = rect.width().round() as u32;
    let h = rect.height().round() as u32;
    if w > 0 && h > 0 {
        if state.1.rect != rect || state.1.window != window {
            state.1.rect = rect;
            state.1.window = window;
        }
        if state.0.camera().viewport_width() != w || state.0.camera().viewport_height() != h {
            state.0.set_viewport(w, h);
        }
    } else {
        state.invalidate_viewport();
    }
}

// ---------------------------------------------------------------------------
// handle_default_input
// ---------------------------------------------------------------------------

/// Default map input handling: left-drag pan, right-drag rotate, wheel
/// zoom, Space toggles projection mode.
///
/// ## Pan (left-drag)
///
/// Pan deltas are derived from `CursorMoved` position differences
/// (logical pixels), not from `MouseMotion`.  `CursorMoved` is
/// reported in logical pixels on every platform, which matches the
/// logical viewport stored by [`sync_viewport`].  This makes
/// `meters_per_pixel * delta` produce the exact screen-space
/// displacement regardless of DPI, keeping the cursor locked to the
/// map point under it during drag.
///
#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_default_input(
    enabled: Res<MapInputEnabled>,
    cooperative: Option<Res<CooperativeGestures>>,
    mut cooperative_status: Option<ResMut<CooperativeGestureStatus>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cursor_events: MessageReader<CursorMoved>,
    mut mouse_motion: MessageReader<MouseMotion>,
    mut mouse_wheel: MessageReader<MouseWheel>,
    touch_events: Option<MessageReader<TouchInput>>,
    windows: Query<&Window>,
    mut state: ResMut<MapStateResource>,
    mut prev_cursor: ResMut<PrevCursorPos>,
) {
    if !enabled.0 || state.1.window.is_none() {
        // Drain all readers so message cursors stay current.
        for _ in cursor_events.read() {}
        for _ in mouse_motion.read() {}
        for _ in mouse_wheel.read() {}
        if let Some(mut touch) = touch_events {
            for _ in touch.read() {}
        }
        prev_cursor.0 = None;
        for id in prev_cursor.3.drain() {
            state
                .0
                .handle_input(InputEvent::touch(id, EngineTouchPhase::Cancelled, 0.0, 0.0));
        }
        prev_cursor.1.clear();
        prev_cursor.2.clear();
        return;
    }

    // -- Pan: derive delta from CursorMoved (logical pixels) --------------
    let viewport_offset = state.1.rect.min;
    let mut pan_delta = Vec2::ZERO;
    let mut current_prev = prev_cursor.0;

    for event in cursor_events.read() {
        let current = event.position;
        if state.1.window.is_some_and(|window| event.window != window) {
            continue;
        }
        if !state.1.rect.contains(current) {
            current_prev = None;
            continue;
        }
        if mouse_buttons.pressed(MouseButton::Left) {
            if let Some(prev) = current_prev {
                pan_delta += current - prev;
            }
        }

        current_prev = Some(current);
    }

    // Update the stored cursor position for the next frame.
    // If no CursorMoved events arrived this frame, keep the previous
    // value so the delta is correct on the next move.
    prev_cursor.0 = current_prev;
    let pointer = state
        .1
        .window
        .and_then(|entity| windows.get(entity).ok())
        .or_else(|| windows.single().ok())
        .and_then(Window::cursor_position)
        .or(current_prev);
    let pointer_inside = pointer.is_some_and(|position| state.1.rect.contains(position));

    // -- Rotation: accumulate from MouseMotion (raw device units) ---------
    let mut rotate_delta = Vec2::ZERO;

    for motion in mouse_motion.read() {
        if mouse_buttons.pressed(MouseButton::Right) && pointer_inside {
            rotate_delta += motion.delta;
        }
    }

    // -- Dispatch pan ------------------------------------------------------
    if pan_delta.length_squared() > 0.0 {
        if let Some(pos) = current_prev {
            // Note: we evaluate the pan origin at the *start* of the frame's drag
            // so `pos - pan_delta` is exactly the px position before the drag.
            let x = (pos.x - pan_delta.x - viewport_offset.x) as f64;
            let y = (pos.y - pan_delta.y - viewport_offset.y) as f64;
            state.0.handle_input(InputEvent::pan_at(
                pan_delta.x as f64,
                pan_delta.y as f64,
                x,
                y,
            ));
        } else {
            state
                .0
                .handle_input(InputEvent::pan(pan_delta.x as f64, pan_delta.y as f64));
        }
    }

    // -- Dispatch rotation ------------------------------------------------
    if rotate_delta.length_squared() > 0.0 {
        state.0.handle_input(InputEvent::Rotate {
            delta_yaw: -(rotate_delta.x as f64) * ROTATE_SENSITIVITY,
            // Dragging down (+Y) decreases pitch (moves towards top-down),
            // dragging up (-Y) increases pitch (moves towards horizon)
            // This is the standard MapBox/Google Earth behavior.
            delta_pitch: -(rotate_delta.y as f64) * ROTATE_SENSITIVITY,
        });
    }

    // -- Zoom (mouse wheel) -----------------------------------------------
    let zoom_cursor = pointer.filter(|position| state.1.rect.contains(*position));
    let ctrl_to_zoom = cooperative
        .as_ref()
        .is_some_and(|policy| policy.ctrl_to_zoom);
    let ctrl_pressed = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);

    for wheel in mouse_wheel.read() {
        if state.1.window.is_some_and(|window| wheel.window != window) || zoom_cursor.is_none() {
            continue;
        }
        if ctrl_to_zoom && !ctrl_pressed {
            if let Some(status) = cooperative_status.as_deref_mut() {
                status.0 = Some(CooperativePromptKind::CtrlToZoom);
            }
            continue;
        }
        if let Some(status) = cooperative_status.as_deref_mut() {
            if status.0 == Some(CooperativePromptKind::CtrlToZoom) {
                status.0 = None;
            }
        }
        let y = wheel.y as f64;
        if y.abs() > f64::EPSILON {
            let raw_factor = if y > 0.0 {
                1.0 + y * ZOOM_SENSITIVITY
            } else {
                1.0 / (1.0 + (-y) * ZOOM_SENSITIVITY)
            };
            if raw_factor.is_finite() && raw_factor > 0.0 {
                let factor = raw_factor.clamp(ZOOM_FACTOR_MIN, ZOOM_FACTOR_MAX);
                if let Some(pos) = zoom_cursor {
                    state.0.handle_input(InputEvent::Zoom {
                        factor,
                        x: Some((pos.x - viewport_offset.x) as f64),
                        y: Some((pos.y - viewport_offset.y) as f64),
                    });
                } else {
                    state.0.handle_input(InputEvent::Zoom {
                        factor,
                        x: None,
                        y: None,
                    });
                }
            }
        }
    }
    if let Some(status) = cooperative_status.as_deref_mut() {
        if status.0 == Some(CooperativePromptKind::CtrlToZoom) && (!ctrl_to_zoom || ctrl_pressed) {
            status.0 = None;
        }
    }

    // -- Touch input → engine gesture recognizer --------------------------
    if let Some(mut touch_reader) = touch_events {
        let two_finger_required = cooperative
            .as_ref()
            .is_some_and(|policy| policy.two_finger_touch);
        for touch in touch_reader.read() {
            if state.1.window.is_some_and(|window| touch.window != window) {
                continue;
            }
            if touch.phase == bevy::input::touch::TouchPhase::Started {
                if !state.1.rect.contains(touch.position) {
                    continue;
                }
                prev_cursor.1.insert(touch.id);
                prev_cursor.2.insert(touch.id, touch.position);
                if two_finger_required {
                    if prev_cursor.1.len() < 2 {
                        if let Some(status) = cooperative_status.as_deref_mut() {
                            status.0 = Some(CooperativePromptKind::TwoFingerTouch);
                        }
                        continue;
                    }
                    if let Some(status) = cooperative_status.as_deref_mut() {
                        if status.0 == Some(CooperativePromptKind::TwoFingerTouch) {
                            status.0 = None;
                        }
                    }
                    if prev_cursor.3.is_empty() {
                        let active_touches: Vec<_> = prev_cursor
                            .2
                            .iter()
                            .map(|(&id, &position)| (id, position))
                            .collect();
                        for (id, position) in active_touches {
                            state.0.handle_input(InputEvent::touch(
                                id,
                                EngineTouchPhase::Started,
                                (position.x - viewport_offset.x) as f64,
                                (position.y - viewport_offset.y) as f64,
                            ));
                            prev_cursor.3.insert(id);
                        }
                    } else if prev_cursor.3.insert(touch.id) {
                        state.0.handle_input(InputEvent::touch(
                            touch.id,
                            EngineTouchPhase::Started,
                            (touch.position.x - viewport_offset.x) as f64,
                            (touch.position.y - viewport_offset.y) as f64,
                        ));
                    }
                    continue;
                }
            } else if !prev_cursor.1.contains(&touch.id) {
                continue;
            }
            if two_finger_required {
                prev_cursor.2.insert(touch.id, touch.position);
                if !prev_cursor.3.contains(&touch.id) {
                    if matches!(
                        touch.phase,
                        bevy::input::touch::TouchPhase::Ended
                            | bevy::input::touch::TouchPhase::Canceled
                    ) {
                        prev_cursor.1.remove(&touch.id);
                        prev_cursor.2.remove(&touch.id);
                    }
                    continue;
                }
            }
            let phase = match touch.phase {
                bevy::input::touch::TouchPhase::Started => EngineTouchPhase::Started,
                bevy::input::touch::TouchPhase::Moved => EngineTouchPhase::Moved,
                bevy::input::touch::TouchPhase::Ended => EngineTouchPhase::Ended,
                bevy::input::touch::TouchPhase::Canceled => EngineTouchPhase::Cancelled,
            };
            state.0.handle_input(InputEvent::touch(
                touch.id,
                phase,
                (touch.position.x - viewport_offset.x) as f64,
                (touch.position.y - viewport_offset.y) as f64,
            ));
            if matches!(
                touch.phase,
                bevy::input::touch::TouchPhase::Ended | bevy::input::touch::TouchPhase::Canceled
            ) {
                prev_cursor.1.remove(&touch.id);
                prev_cursor.2.remove(&touch.id);
                prev_cursor.3.remove(&touch.id);
                if two_finger_required && prev_cursor.1.len() < 2 {
                    let cancelled_touches = std::mem::take(&mut prev_cursor.3);
                    for id in cancelled_touches {
                        let position = prev_cursor.2.get(&id).copied().unwrap_or(touch.position);
                        state.0.handle_input(InputEvent::touch(
                            id,
                            EngineTouchPhase::Cancelled,
                            (position.x - viewport_offset.x) as f64,
                            (position.y - viewport_offset.y) as f64,
                        ));
                    }
                }
            }
        }
    }

    if let Some(status) = cooperative_status.as_deref_mut() {
        if !cooperative
            .as_ref()
            .is_some_and(|policy| policy.two_finger_touch)
            && status.0 == Some(CooperativePromptKind::TwoFingerTouch)
        {
            status.0 = None;
        }
    }

    // -- Projection toggle (Space) ----------------------------------------
    if keys.just_pressed(KeyCode::Space) {
        let new_mode = match state.0.camera().mode() {
            CameraMode::Perspective => CameraMode::Orthographic,
            CameraMode::Orthographic => CameraMode::Perspective,
        };
        state.0.set_camera_mode(new_mode);
    }
}

/// Keeps the built-in cooperative-gesture hint in sync with the input policy.
pub(crate) fn sync_cooperative_prompt(
    mut commands: Commands,
    status: Option<Res<CooperativeGestureStatus>>,
    mut existing: Query<(Entity, &mut Text), With<CooperativePromptText>>,
    cameras: Query<Entity, With<MapCamera>>,
) {
    let prompt = status.and_then(|status| status.0).map(|kind| match kind {
        CooperativePromptKind::CtrlToZoom => "Hold Ctrl while scrolling to zoom",
        CooperativePromptKind::TwoFingerTouch => "Use two fingers to move the map",
    });
    let Ok((entity, mut text)) = existing.single_mut() else {
        if let (Some(prompt), Ok(camera)) = (prompt, cameras.single()) {
            commands.spawn((
                CooperativePromptText,
                UiTargetCamera(camera),
                Text::new(prompt),
                TextFont {
                    font_size: 14.0.into(),
                    ..default()
                },
                TextColor(Color::WHITE),
                BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.75)),
                Node {
                    position_type: PositionType::Absolute,
                    left: px(12.0),
                    bottom: px(12.0),
                    padding: UiRect::axes(px(10.0), px(6.0)),
                    ..default()
                },
                GlobalZIndex(101),
            ));
        }
        return;
    };
    if let Some(prompt) = prompt {
        text.0 = prompt.to_owned();
    } else {
        commands.entity(entity).despawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::camera::Viewport;
    use bevy::input::mouse::MouseScrollUnit;
    use bevy::input::touch::TouchPhase;
    use rustial_engine::{GeoCoord, MapState};

    #[test]
    fn offset_window_input_keeps_zoom_anchor_and_rejects_foreign_or_outside_gestures() {
        let mut app = App::new();
        app.init_resource::<MapInputEnabled>();
        app.init_resource::<PrevCursorPos>();
        app.init_resource::<ButtonInput<MouseButton>>();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.add_message::<CursorMoved>();
        app.add_message::<MouseMotion>();
        app.add_message::<MouseWheel>();
        app.add_message::<TouchInput>();
        let mut map = MapState::new();
        map.set_camera_target(GeoCoord::from_lat_lon(51.0, 17.0));
        map.set_camera_distance(100_000.0);
        app.insert_resource(MapStateResource::new(map));
        app.add_systems(Update, (sync_viewport, handle_default_input).chain());
        let mut window = Window::default();
        window.resolution.set_physical_resolution(1920, 1080);
        window.resolution.set_scale_factor_override(Some(2.0));
        window.set_cursor_position(Some(Vec2::new(650.0, 420.0)));
        let window = app.world_mut().spawn((window, PrimaryWindow)).id();
        let foreign = app.world_mut().spawn(Window::default()).id();
        app.world_mut().spawn((
            MapCamera,
            Camera {
                viewport: Some(Viewport {
                    physical_position: UVec2::new(400, 200),
                    physical_size: UVec2::new(1200, 800),
                    ..default()
                }),
                ..default()
            },
            RenderTarget::Window(WindowRef::Entity(window)),
        ));
        let wheel = |window| MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: 1.0,
            window,
            phase: TouchPhase::Moved,
        };
        app.update();
        let map = app.world().resource::<MapStateResource>();
        let before = map.camera().screen_to_geo(450.0, 320.0).unwrap();
        let initial_distance = map.camera().distance();
        app.world_mut().write_message(wheel(window));
        app.update();
        let map = app.world().resource::<MapStateResource>();
        let after = map.camera().screen_to_geo(450.0, 320.0).unwrap();
        assert!((before.lat - after.lat).abs() < 1e-4);
        assert!((before.lon - after.lon).abs() < 1e-4);
        assert!(map.camera().distance() < initial_distance);
        let distance = map.camera().distance();
        let target = *map.camera().target();
        app.world_mut().write_message(wheel(foreign));
        app.world_mut().write_message(TouchInput {
            phase: TouchPhase::Started,
            position: Vec2::new(650.0, 420.0),
            window: foreign,
            force: None,
            id: 1,
        });
        app.update();
        app.world_mut()
            .get_mut::<Window>(window)
            .unwrap()
            .set_cursor_position(Some(Vec2::new(850.0, 420.0)));
        app.world_mut().write_message(wheel(window));
        for (phase, position) in [
            (TouchPhase::Started, Vec2::new(850.0, 420.0)),
            (TouchPhase::Moved, Vec2::new(650.0, 420.0)),
        ] {
            app.world_mut().write_message(TouchInput {
                phase,
                position,
                window,
                force: None,
                id: 2,
            });
        }
        app.update();
        let map = app.world().resource::<MapStateResource>();
        assert_eq!(map.camera().distance(), distance);
        assert_eq!(*map.camera().target(), target);
        assert_eq!(map.logical_viewport_rect().size(), Vec2::new(600.0, 400.0));
        assert!(app.world().resource::<PrevCursorPos>().1.is_empty());
    }
}
