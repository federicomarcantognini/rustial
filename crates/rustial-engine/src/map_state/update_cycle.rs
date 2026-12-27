//! Per-frame update instrumentation and idle gating for [`MapState`].

use super::MapState;
use crate::camera::camera_projection::CameraProjection;
use std::hash::{Hash, Hasher};
use std::mem::discriminant;
use web_time::Instant;

#[inline]
pub(super) fn stage_ms(start: Instant) -> f32 {
    start.elapsed().as_secs_f32() * 1000.0
}

impl MapState {
    /// Layer-stack or hosted overlay inputs changed since the last overlay collect.
    pub(super) fn touch_layers(&mut self) {
        self.layers_revision = self.layers_revision.wrapping_add(1);
        self.style = None;
        self.tile_reselection_requested = true;
    }

    pub(super) fn compute_view_fingerprint(&self) -> u64 {
        let target = self.camera.target();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        target.lat.to_bits().hash(&mut hasher);
        target.lon.to_bits().hash(&mut hasher);
        target.alt.to_bits().hash(&mut hasher);
        self.camera.distance().to_bits().hash(&mut hasher);
        self.camera.pitch().to_bits().hash(&mut hasher);
        self.camera.yaw().to_bits().hash(&mut hasher);
        self.camera.viewport_width().hash(&mut hasher);
        self.camera.viewport_height().hash(&mut hasher);
        discriminant(&self.camera.mode()).hash(&mut hasher);
        discriminant(&self.camera.projection()).hash(&mut hasher);
        if let CameraProjection::VerticalPerspective { center, .. } = self.camera.projection() {
            center.lat.to_bits().hash(&mut hasher);
            center.lon.to_bits().hash(&mut hasher);
        }
        self.zoom_level.hash(&mut hasher);
        hasher.finish()
    }

    pub(super) fn compute_atmosphere_fingerprint(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.compute_view_fingerprint().hash(&mut hasher);
        self.auto_fog_enabled.hash(&mut hasher);
        self.fog_config.is_some().hash(&mut hasher);
        Self::hash_light_config(self.light_config.as_ref(), &mut hasher);
        self.sky_config.is_some().hash(&mut hasher);
        self.rain_config.is_some().hash(&mut hasher);
        self.snow_config.is_some().hash(&mut hasher);
        self.raster_particle_config.is_some().hash(&mut hasher);
        self.flow_field.is_some().hash(&mut hasher);
        if let Some(style) = &self.style {
            std::ptr::from_ref(style).hash(&mut hasher);
            style.document().fog().is_some().hash(&mut hasher);
            Self::hash_light_config(style.document().lights(), &mut hasher);
            style.document().sky().is_some().hash(&mut hasher);
            style.document().rain().is_some().hash(&mut hasher);
            style.document().snow().is_some().hash(&mut hasher);
        }
        hasher.finish()
    }

    pub(super) fn overlay_inputs_changed(&self) -> bool {
        self.layers_revision != self.last_overlay_layers_revision
            || self.feature_state_generation != self.last_overlay_feature_state_generation
    }

    fn hash_light_config(config: Option<&crate::style::LightConfig>, hasher: &mut impl Hasher) {
        let Some(config) = config else {
            false.hash(hasher);
            return;
        };
        true.hash(hasher);
        config.mode.hash(hasher);
        for value in config.ambient.color {
            value.to_bits().hash(hasher);
        }
        config.ambient.intensity.to_bits().hash(hasher);
        Self::hash_directional_light(&config.directional, hasher);
        config.fills.len().hash(hasher);
        for fill in &config.fills {
            Self::hash_directional_light(fill, hasher);
        }
        config.shadow.cascade_count.hash(hasher);
        config.shadow.map_resolution.hash(hasher);
        config.shadow.intensity.to_bits().hash(hasher);
        config.shadow.normal_offset.to_bits().hash(hasher);
        config.shadow.maximum_distance_m.to_bits().hash(hasher);
    }

    fn hash_directional_light(light: &crate::style::DirectionalLight, hasher: &mut impl Hasher) {
        for value in light.direction {
            value.to_bits().hash(hasher);
        }
        for value in light.color {
            value.to_bits().hash(hasher);
        }
        light.intensity.to_bits().hash(hasher);
        light.cast_shadows.hash(hasher);
    }

    pub(super) fn style_runtime_needs_sync(&self) -> bool {
        let Some(style) = self.style.as_ref() else {
            return false;
        };
        if style.document().transition().is_active() {
            return true;
        }
        let now = self.style_time;
        self.layer_transitions
            .values()
            .any(|state| state.has_active_transitions(now))
    }

    pub(super) fn placeholders_need_refresh(&self) -> bool {
        if self.placeholder_style.animate {
            return true;
        }
        if self.visible_tiles.iter().any(|tile| tile.data.is_none()) {
            return true;
        }
        std::sync::Arc::as_ptr(&self.visible_tiles) as usize
            != self.last_placeholder_visible_tiles_ptr
    }
}
