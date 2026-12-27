# Geographic host integration

## Local metre frames and model placement

For imported features and site coordinates independent of a live map, use
`rustial::math::LocalMetricFrame`; see the
[map-independent metre guide](../../crates/rustial-engine/README.md#map-independent-local-metres).
That WGS84 ECEF/ENU conversion does not produce a camera-relative scene
transform or apply terrain heights.

`MapState::local_frame(anchor, heading_rad, altitude_mode)` maps local
east/north/up metres into the current camera-relative scene. Its inverse is
`frame.inverse()`. Recompute after camera movement, projection changes, or
terrain updates; do not cache the scene translation across panning.

```rust
use rustial::{AltitudeMode, GeoCoord, MapState};

let map = MapState::new();
let frame = map.local_frame(
    GeoCoord::new(51.0, 17.0, 25.0),
    0.0,
    AltitudeMode::Absolute,
);
let scene_corner = frame.transform_point3(glam::DVec3::new(100.0, 100.0, 0.0));
let local_corner = frame.inverse().transform_point3(scene_corner);
```

Zero heading means X east, Y north, Z up. Positive heading rotates
right-handed about up; PI/2 maps X north. `try_local_frame` reports invalid
input or singular projections without panicking.

Mercator horizontal distances use `sec(latitude)`: a 100 m edge at latitude
51 degrees occupies about 158.9 projected metres. **Vertical offsets and
altitudes remain physical metres**, matching Rustial's terrain convention.
This differs from MapLibre's conformal Mercator Z. Equirectangular scales east
only; Globe uses the WGS84 ellipsoidal ENU tangent basis. Frames are local
first-order approximations, not a large-area coordinate reference system.
Engine model placement uses this same basis, followed by source rotation and
source-unit-to-metre scale, so a 1:1 model has the correct horizontal size.

## Bevy children authored in metres

```rust
use rustial::bevy::{GeoFrame, GeoFrameAxes};
use rustial::{AltitudeMode, GeoCoord};

let placement = GeoFrame {
    anchor: GeoCoord::new(51.0, 17.0, 25.0),
    heading_rad: 0.0,
    altitude_mode: AltitudeMode::Absolute,
    axes: GeoFrameAxes::ZUp,
};
// Spawn placement as a scene root, then attach metre-authored child meshes.
```

Rustial owns the root's entire `Transform` every frame. Do not parent that
root or write its transform from another system. `ZUp` children use
X east/Y north/Z up; `YUp` uses X east/Y up/Z south, before heading.
Existing `GeoTransform` entities still preserve host-authored rotation and
scale and only receive geographic translation.

Nonconformal projection plus heading may introduce shear. The engine's
`DAffine3` represents it, but Bevy's TRS `Transform` cannot: the renderer logs
and rejects such frames rather than silently distorting them.

## Camera viewport and same-frame picking

Rustial follows the `MapCamera`'s current `Camera.viewport`, including
physical position and size divided by the render target's scale factor.
Without a viewport it follows the whole target. Window, image, manual view,
and explicit-size targets are supported; unchanged dimensions do not call
`set_viewport` again.

`MapStateResource::logical_viewport_rect()` reports the rectangle in
**render-target logical pixels**. Its `screen_ray`, `screen_to_geo`,
`screen_to_geo_on_terrain`, `geo_to_screen`, screen picking, and rendered
feature query helpers use that same coordinate system, including offset.
Use `geo_to_viewport` when a projected point is needed in logical pixels
relative to the map viewport's top-left; `geo_to_screen` remains
render-target-relative. Engine-only `MapState` screen methods remain
viewport-local.

`screen_ray(position)` is available after `RustialSet::PostEngine`, including
in `Update`. It uses the current Bevy camera transform and projection, with
terrain clearance applied, rather than last frame's computed camera state.
The map camera must be a root entity. Its `GlobalTransform` is updated early,
but prefer `screen_ray` over `Camera::viewport_to_world` before Bevy finishes
its PostUpdate camera computations. Missing targets, empty viewports, and
positions outside the viewport return no ray.

Built-in pointer input only handles the target window and ignores positions
outside the viewport. Offscreen hosts should disable built-in input with
`MapInputEnabled(false)` and route their widget input explicitly.

## Host labels pinned to map coordinates

Use `MapLabel` for screen-sized text and an optional renderer-registered icon
anchored to a geographic coordinate. Host labels share Rustial's symbol
placement and collision handling with style labels in both update paths:

```rust
use rustial::engine::{MapLabel, MapLabelLayer};
use rustial::map::MapState;
use rustial::math::GeoCoord;

let mut map = MapState::new();
let mut label = MapLabel::new(
    "harbor-7",
    GeoCoord::from_lat_lon(51.5, -0.12),
    "Harbor",
);
label.icon_image = Some("harbor-icon".into());
label.size_px = 18.0;
label.occluded_opacity = 0.25;

let mut labels = MapLabelLayer::new("host-labels", vec![label])?;
labels.set_z_index(10);
map.push_layer(Box::new(labels));
```

The icon ID must be resolved by the active renderer. For routine updates,
`MapState::set_labels(name, labels)` replaces the labels in a named host-label
layer; a newly created layer has z-index 0. Use `MapLabelLayer` directly when
you need a custom z-index. `occluded_opacity` sets the dimmed opacity used when
3D geometry hides the label; zero disables that fallback.

## Camera animation and elevated targets

Use `MapState::try_ease_to(EaseToOptions { .. })` for a timed transition and
`MapState::try_fly_to(FlyToOptions { .. })` for a flight that can zoom out and
back in. Both animate absolute target altitude when `center` is provided. Omit
`center` to keep the current orbit target, including its altitude. A duration
of zero applies the requested pose immediately. Invalid options return an
error without interrupting an active animation.

For continuously retargeted controls, use
`MapState::animate_rotate(yaw_rad, pitch_rad)?`. It smooths rotation only,
takes the shorter yaw turn, and does not move the orbit target or change its
distance. Call it again to retarget from the current orientation. Use
`is_animating()` to decide whether to request another frame and
`stop_camera_animation()` to stop in place. A new animation replaces the
current one, and input that moves the camera interrupts it.

Standalone hosts call `update_with_dt(seconds)` once per frame. The Bevy
plugin already does this for `MapStateResource`; send it commands before
`RustialSet::Engine` (for example, in `RustialSet::Host`) to apply them that
frame. Do not call `update_camera(0.0)` after the engine tick: it only refreshes
camera geometry and does not run the rest of the map pipeline.

`try_set_camera_target(GeoCoord::new(lat, lon, alt))` preserves absolute
altitude. Nonzero target altitude is not replaced by Bevy's terrain look-at
lift; planar altitude-zero targets retain terrain-aware behavior.

Hosts with their own orbit controls can call
`MapState::set_camera_orbit(target, eye_offset_enu_m)` (or
`try_set_camera_orbit`). The eye offset is in east/north/up metres relative
to the target and is scaled like `local_frame`; Rustial derives yaw, pitch and
distance. The eye must stay above the target's horizon; on error the camera
is unchanged.

`MapState::ray_to_geo_at_altitude(origin, direction, alt_m)` intersects a
scene-relative ray with an absolute-altitude floor in a planar projection.
Direction need not be normalized. Parallel, away-facing, non-finite rays,
and Globe projection return `None`; constant altitude on Globe is not a
plane. Ordinary `ray_to_geo` intersects the WGS84 ellipsoid on Globe.

See [Attribution and tile sources](attribution-and-tile-sources.md) for
provider configuration and the opt-in viewport-aware attribution overlay.
