//! Host-facing map state resource.

use bevy::prelude::*;
use glam::{DMat4, DVec2, DVec3, DVec4};
use rustial_engine::{
    GeoCoord, MapState, PickOptions, PickQuery, PickResult, QueriedFeature, QueryOptions,
};

// ---------------------------------------------------------------------------
// MapStateResource
// ---------------------------------------------------------------------------

/// Bevy resource wrapping the engine's [`MapState`].
///
/// Sync systems read this each frame. Host apps should treat it as the
/// map handle: call [`MapState`] methods directly via `Deref`/`DerefMut`
/// (`map.fly_to(...)`, `map.push_layer(...)`, `map.camera()`, …).
///
/// The engine tick runs in [`crate::RustialSet::Engine`]; mutate the map
/// in [`crate::RustialSet::Host`] (or earlier) so changes land in the
/// same frame.
#[derive(Resource)]
pub struct MapStateResource(pub(crate) MapState, pub(crate) ViewportFrame);

pub(crate) struct ViewportFrame {
    pub rect: Rect,
    pub scene_from_clip: Option<DMat4>,
    pub window: Option<Entity>,
}

impl MapStateResource {
    /// Wrap an existing [`MapState`].
    #[inline]
    pub fn new(state: MapState) -> Self {
        let rect = Rect::from_corners(
            Vec2::ZERO,
            Vec2::new(
                state.camera().viewport_width() as f32,
                state.camera().viewport_height() as f32,
            ),
        );
        Self(
            state,
            ViewportFrame {
                rect,
                scene_from_clip: None,
                window: None,
            },
        )
    }

    /// Current map viewport in render-target logical pixels, including offset.
    pub fn logical_viewport_rect(&self) -> Rect {
        self.1.rect
    }

    pub(crate) fn invalidate_viewport(&mut self) {
        self.1.rect = Rect::from_corners(Vec2::ZERO, Vec2::ZERO);
        self.1.window = None;
        self.1.scene_from_clip = None;
    }

    /// Ray from a render-target logical pixel in current scene coordinates.
    ///
    /// Available after `RustialSet::PostEngine`, using this frame's synchronized
    /// Bevy camera, including terrain clearance and projection. This avoids
    /// depending on Bevy's PostUpdate camera/GlobalTransform propagation.
    /// Returns `None` before camera synchronization or outside the map viewport.
    pub fn screen_ray(&self, position: Vec2) -> Option<(DVec3, DVec3)> {
        if !position.is_finite()
            || self.1.rect.width() <= 0.0
            || self.1.rect.height() <= 0.0
            || !self.1.rect.contains(position)
        {
            return None;
        }
        let inverse = self.1.scene_from_clip?;
        let uv = (position - self.1.rect.min) / self.1.rect.size();
        let x = (2.0 * uv.x - 1.0) as f64;
        let y = (1.0 - 2.0 * uv.y) as f64;
        // Bevy uses reversed depth; a mid-depth point avoids infinite far W.
        let near = inverse * DVec4::new(x, y, 1.0, 1.0);
        let middle = inverse * DVec4::new(x, y, 0.5, 1.0);
        if near.w.abs() < 1e-12 || middle.w.abs() < 1e-12 {
            return None;
        }
        let origin = near.truncate() / near.w;
        let direction = (middle.truncate() / middle.w - origin).try_normalize()?;
        origin.is_finite().then_some((origin, direction))
    }

    /// Screen coordinates are render-target logical pixels, not viewport-local.
    pub fn screen_to_geo(&self, x: f64, y: f64) -> Option<GeoCoord> {
        let (origin, direction) = self.screen_ray(Vec2::new(x as f32, y as f32))?;
        self.0.ray_to_geo(origin, direction)
    }

    /// Terrain picking in render-target logical pixels.
    pub fn screen_to_geo_on_terrain(&self, x: f64, y: f64) -> Option<GeoCoord> {
        let (origin, direction) = self.screen_ray(Vec2::new(x as f32, y as f32))?;
        self.0.ray_to_geo_on_terrain(origin, direction)
    }

    /// Where the viewport pixel meets terrain (or flat ground when terrain is
    /// disabled or unavailable). Coordinates use render-target logical pixels.
    pub fn ground_point(&self, viewport: Vec2) -> Option<GeoCoord> {
        self.screen_to_geo_on_terrain(viewport.x as f64, viewport.y as f64)
    }

    /// Camera viewport pixels per local horizontal metre at a geographic point.
    ///
    /// Returns `None` when the point is behind the camera, the viewport has not
    /// been synchronized, or the local projection frame is invalid.
    pub fn pixels_per_metre(&self, at: GeoCoord) -> Option<f32> {
        let frame = self
            .0
            .try_local_frame(at, 0.0, rustial_engine::AltitudeMode::Absolute)
            .ok()?;
        let origin = frame.translation;
        let east = frame.transform_point3(DVec3::X);
        let north = frame.transform_point3(DVec3::Y);
        let screen_origin = self.project_scene_point(origin)?;
        let screen_east = self.project_scene_point(east)?;
        let screen_north = self.project_scene_point(north)?;
        let pixels = (screen_east - screen_origin)
            .length()
            .max((screen_north - screen_origin).length());
        let pixels = pixels as f32;
        (pixels.is_finite() && pixels > 0.0).then_some(pixels)
    }

    fn project_scene_point(&self, scene: DVec3) -> Option<DVec2> {
        let clip_from_scene = self.1.scene_from_clip?.inverse();
        let clip = clip_from_scene * scene.extend(1.0);
        if !clip.is_finite() || clip.w <= 0.0 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        let rect = self.1.rect;
        Some(DVec2::new(
            rect.min.x as f64 + (ndc.x + 1.0) * 0.5 * rect.width() as f64,
            rect.min.y as f64 + (1.0 - ndc.y) * 0.5 * rect.height() as f64,
        ))
    }

    /// Project to render-target logical pixels, including viewport offset.
    pub fn geo_to_screen(&self, geo: &GeoCoord) -> Option<(f64, f64)> {
        let relative =
            self.0.camera().projection().project(geo).position - self.0.scene_world_origin();
        let clip = self.1.scene_from_clip?.inverse() * relative.extend(1.0);
        if !clip.is_finite() || clip.w <= 0.0 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        let rect = self.1.rect;
        Some((
            rect.min.x as f64 + (ndc.x + 1.0) * 0.5 * rect.width() as f64,
            rect.min.y as f64 + (1.0 - ndc.y) * 0.5 * rect.height() as f64,
        ))
    }

    /// Project to logical pixels relative to the map viewport's top-left.
    ///
    /// Unlike [`Self::geo_to_screen`], the result does not include the
    /// viewport's offset within its render target.
    pub fn geo_to_viewport(&self, geo: &GeoCoord) -> Option<(f64, f64)> {
        let (screen_x, screen_y) = self.geo_to_screen(geo)?;
        Some((
            screen_x - self.1.rect.min.x as f64,
            screen_y - self.1.rect.min.y as f64,
        ))
    }

    /// Pick screen queries in render-target logical pixels using the current camera.
    pub fn pick(&self, query: PickQuery, options: PickOptions) -> PickResult {
        let query = match query {
            PickQuery::Screen { x, y } => {
                let Some((origin, direction)) = self.screen_ray(Vec2::new(x as f32, y as f32))
                else {
                    return PickResult {
                        hits: Vec::new(),
                        query_coord: None,
                        projection: Some(self.0.camera().projection()),
                    };
                };
                PickQuery::ray(origin, direction)
            }
            other => other,
        };
        self.0.pick(query, options)
    }

    /// Pick at a render-target logical pixel.
    pub fn pick_at_screen(&self, x: f64, y: f64, options: PickOptions) -> PickResult {
        self.pick(PickQuery::screen(x, y), options)
    }

    /// Query screen positions in render-target logical pixels.
    pub fn query_rendered_features(
        &self,
        query: PickQuery,
        options: QueryOptions,
    ) -> Vec<QueriedFeature> {
        let query = match query {
            PickQuery::Screen { x, y } => {
                let Some((origin, direction)) = self.screen_ray(Vec2::new(x as f32, y as f32))
                else {
                    return Vec::new();
                };
                PickQuery::ray(origin, direction)
            }
            other => other,
        };
        self.0.query_rendered_features(query, options)
    }

    /// Query a render-target logical pixel.
    pub fn query_rendered_features_at_screen(
        &self,
        x: f64,
        y: f64,
        options: QueryOptions,
    ) -> Vec<QueriedFeature> {
        self.query_rendered_features(PickQuery::screen(x, y), options)
    }

    /// Query a rectangle in render-target logical pixels.
    pub fn query_rendered_features_in_box(
        &self,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        options: QueryOptions,
    ) -> Vec<QueriedFeature> {
        let offset = self.1.rect.min;
        self.0.query_rendered_features_in_box(
            x1 - offset.x as f64,
            y1 - offset.y as f64,
            x2 - offset.x as f64,
            y2 - offset.y as f64,
            options,
        )
    }
}

impl std::ops::Deref for MapStateResource {
    type Target = MapState;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for MapStateResource {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_ground_and_metre_scale_helpers_use_synced_viewport() {
        let mut map = MapStateResource::new(MapState::new());
        map.0.set_viewport(64, 64);
        map.1.rect = Rect::from_corners(Vec2::ZERO, Vec2::splat(64.0));
        map.1.scene_from_clip = Some(DMat4::IDENTITY);

        let ground = map.ground_point(Vec2::splat(32.0)).expect("ground hit");
        assert!(ground.lat.abs() < 1e-8);
        assert!(ground.lon.abs() < 1e-8);
        let scale = map
            .pixels_per_metre(GeoCoord::from_lat_lon(0.0, 0.0))
            .expect("projected metre scale");
        assert!(scale.is_finite() && scale > 0.0);
    }
}
