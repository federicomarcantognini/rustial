//! Public MapState construction and accessor API.

use super::*;

impl MapState {
    /// Create a new map state with default camera and no terrain.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a map state with terrain support.
    ///
    /// # Arguments
    ///
    /// - `terrain_config` -- Terrain settings (enabled flag, mesh resolution,
    ///   elevation source, vertical exaggeration, skirt depth).
    /// - `terrain_cache_size` -- Maximum number of elevation grids to keep
    ///   in the LRU cache.
    pub fn with_terrain(terrain_config: TerrainConfig, terrain_cache_size: usize) -> Self {
        Self {
            terrain: TerrainManager::new(terrain_config, terrain_cache_size),
            ..Self::default()
        }
    }

    // -- Accessors (derived state) ----------------------------------------

    /// Current integer zoom level (0-22).
    ///
    /// Derived from [`Camera::meters_per_pixel`] during [`update`](Self::update).
    /// Returns `0` before the first update.
    #[inline]
    pub fn zoom_level(&self) -> u8 {
        self.zoom_level
    }

    /// Continuous fractional zoom level (e.g. `8.73`).
    ///
    /// Derived from [`Camera::near_meters_per_pixel`] using the same
    /// formula as [`zoom_level`](Self::zoom_level), but without rounding
    /// to an integer.  Useful for debug displays and smooth zoom
    /// interpolation.
    #[inline]
    pub fn fractional_zoom(&self) -> f64 {
        let mpp = self.camera.near_meters_per_pixel();
        if mpp <= 0.0 || !mpp.is_finite() {
            return MAX_ZOOM as f64;
        }
        (WGS84_CIRCUMFERENCE / (mpp * TILE_PX))
            .log2()
            .clamp(0.0, MAX_ZOOM as f64)
    }

    /// Current host-driven time for animated vector line flow, in seconds.
    #[inline]
    pub fn line_animation_time(&self) -> f64 {
        self.line_animation_time
    }

    /// Set the host-driven animation time used by line-flow styles.
    ///
    /// Rustial does not advance this clock. Hosts can pause or scrub playback
    /// by setting the requested timeline position directly.
    pub fn try_set_line_animation_time(
        &mut self,
        seconds: f64,
    ) -> Result<(), crate::contracts::robustness::RobustnessError> {
        crate::contracts::robustness::require_finite("line_animation_time", seconds)?;
        if seconds.abs() > f64::from(f32::MAX) {
            return Err(
                crate::contracts::robustness::RobustnessError::InvalidBounds {
                    reason: "line_animation_time exceeds the GPU uniform's supported range",
                },
            );
        }
        self.line_animation_time = seconds;
        Ok(())
    }

    /// Viewport bounding box in Web Mercator world space from the last
    /// [`update`](Self::update).
    ///
    /// Includes an overscan margin for tile prefetching.
    #[inline]
    pub fn viewport_bounds(&self) -> &WorldBounds {
        &self.viewport_bounds
    }

    /// Read-only access to the camera-motion prediction configuration.
    #[inline]
    pub fn camera_velocity_config(&self) -> &CameraVelocityConfig {
        &self.camera_velocity_config
    }

    /// Replace the camera-motion prediction configuration.
    pub fn set_camera_velocity_config(&mut self, config: CameraVelocityConfig) {
        self.camera_velocity_config = config;
        self.trim_camera_motion_samples();
        self.recompute_camera_motion_state();
    }

    /// Smoothed camera pan velocity and translated viewport prediction.
    #[inline]
    pub fn camera_motion_state(&self) -> &CameraMotionState {
        &self.camera_motion_state
    }

    /// Predicted viewport bounds after the configured look-ahead interval.
    #[inline]
    pub fn predicted_viewport_bounds(&self) -> &WorldBounds {
        &self.camera_motion_state.predicted_viewport_bounds
    }

    /// Viewport bounding box in the active planar scene projection.
    #[inline]
    pub fn scene_viewport_bounds(&self) -> &WorldBounds {
        &self.scene_viewport_bounds
    }

    /// View frustum from the last [`update`](Self::update).
    ///
    /// `None` only before the first `update()` call.
    #[inline]
    pub fn frustum(&self) -> Option<&Frustum> {
        self.frustum.as_ref()
    }

    /// Renderer/world origin used by the current raster/terrain render path.
    ///
    /// This remains Web Mercator backed for the current raster/terrain stack,
    /// even when the camera itself uses a different planar projection.
    #[inline]
    pub fn renderer_world_origin(&self) -> glam::DVec3 {
        let (x, y) = self.mercator_camera_world();
        glam::DVec3::new(x, y, 0.0)
    }

    /// Active scene origin in the camera's currently selected planar
    /// projection.
    ///
    /// Projection-specialized geometry paths such as terrain, vectors,
    /// symbols, models, and Bevy geo-entities should use this origin so
    /// their world coordinates remain aligned under non-Mercator planar
    /// projections.
    #[inline]
    pub fn scene_world_origin(&self) -> glam::DVec3 {
        self.camera.target_world()
    }

    /// Return an [`OriginShifted`] describing the change between the
    /// last sampled `scene_world_origin` and the current one, if it
    /// crossed the `threshold_meters` (squared) distance.
    ///
    /// Embedders that maintain scene-relative geometry can use this to
    /// incrementally translate their data instead of rebuilding it from
    /// scratch every time the origin moves.
    pub fn origin_shift_since(
        &self,
        last_origin: glam::DVec3,
        threshold_meters: f64,
    ) -> Option<OriginShifted> {
        let now = self.scene_world_origin();
        let delta = now - last_origin;
        if delta.length_squared() >= threshold_meters * threshold_meters {
            Some(OriginShifted {
                old: last_origin,
                new: now,
                delta,
            })
        } else {
            None
        }
    }

    /// Terrain meshes produced during the last [`update`](Self::update).
    ///
    /// Empty when terrain is disabled or no elevation data is cached.
    #[inline]
    pub fn terrain_meshes(&self) -> &[TerrainMeshData] {
        &self.terrain_meshes
    }

    /// Prepared DEM-derived hillshade rasters from the last update.
    #[inline]
    pub fn hillshade_rasters(&self) -> &[PreparedHillshadeRaster] {
        &self.hillshade_rasters
    }

    /// Visible raster tiles from the last update, composited in layer-stack order.
    #[inline]
    pub fn visible_tiles(&self) -> &[VisibleTile] {
        &self.visible_tiles
    }

    /// Loading placeholders from the last [`update`](Self::update).
    ///
    /// One entry per visible tile that has no data yet.  Empty when all
    /// visible tiles are loaded.
    #[inline]
    pub fn loading_placeholders(&self) -> &[LoadingPlaceholder] {
        &self.loading_placeholders
    }

    /// Active placeholder style.
    #[inline]
    pub fn placeholder_style(&self) -> &PlaceholderStyle {
        &self.placeholder_style
    }

    /// Replace the placeholder style.
    pub fn set_placeholder_style(&mut self, style: PlaceholderStyle) {
        self.placeholder_style = style;
    }

    /// Read-only access to the cross-source tile request coordinator's
    /// most recent diagnostics.
    pub fn coordinator_stats(&self) -> &CoordinatorStats {
        self.request_coordinator.stats()
    }

    /// Read-only access to the cross-source coordinator configuration.
    pub fn coordinator_config(&self) -> &CoordinatorConfig {
        self.request_coordinator.config()
    }

    /// Replace the cross-source coordinator configuration.
    ///
    /// Takes effect on the next frame.  Set `global_request_budget` to
    /// 0 to disable coordination entirely.
    pub fn set_coordinator_config(&mut self, config: CoordinatorConfig) {
        self.request_coordinator.set_config(config);
    }

    /// Set an optional navigation route for route-aware tile prefetch.
    ///
    /// When set, the tile update loop will speculatively prefetch tiles
    /// along the route ahead of the current camera position, spending
    /// remaining speculative budget after viewport-prediction and
    /// zoom-direction prefetch.
    ///
    /// The route should be a polyline of geographic coordinates ordered
    /// from origin to destination.  Pass an empty slice or call
    /// [`clear_prefetch_route`](Self::clear_prefetch_route) to disable.
    pub fn set_prefetch_route(&mut self, route: Vec<GeoCoord>) {
        if route.len() < 2 {
            self.prefetch_route = None;
        } else {
            self.prefetch_route = Some(route);
        }
        // User-initiated installation; engine must not auto-clear it.
        self.prefetch_route_auto = false;
    }

    /// Clear the navigation route used for route-aware tile prefetch.
    pub fn clear_prefetch_route(&mut self) {
        self.prefetch_route = None;
        self.prefetch_route_auto = false;
    }

    /// Read-only access to the active prefetch route, if any.
    #[inline]
    pub fn prefetch_route(&self) -> Option<&[GeoCoord]> {
        self.prefetch_route.as_deref()
    }

    /// Return a diagnostics snapshot for the first visible tile layer, if any.
    pub fn tile_pipeline_diagnostics(&self) -> Option<TilePipelineDiagnostics> {
        use crate::layers::TileLayer;

        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            let Some(tile_layer) = layer.as_any().downcast_ref::<TileLayer>() else {
                continue;
            };

            let visible = tile_layer.visible_tiles();
            let visible_loaded_tiles = visible
                .tiles
                .iter()
                .filter(|tile| tile.data.is_some())
                .count();
            let visible_fallback_tiles = visible
                .tiles
                .iter()
                .filter(|tile| tile.is_fallback() && tile.data.is_some())
                .count();
            let visible_missing_tiles = visible
                .tiles
                .iter()
                .filter(|tile| tile.data.is_none())
                .count();
            let visible_overzoomed_tiles = visible
                .tiles
                .iter()
                .filter(|tile| tile.is_overzoomed())
                .count();

            let cache_stats = tile_layer.cache_stats();
            let counters = tile_layer.counters().clone();
            let cache_capacity = tile_layer.cache_capacity();
            let visible_to_cache_ratio = if cache_capacity > 0 {
                visible.len() as f64 / cache_capacity as f64
            } else {
                0.0
            };
            let pending_pressure = {
                let cap = (cache_capacity / 4).max(1) as f64;
                (cache_stats.pending_entries as f64 / cap).min(1.0)
            };
            let request_churn_rate = self.churn_rate_per_second();
            let thrash_detected = visible_to_cache_ratio >= 0.90
                || request_churn_rate > 32.0
                || cache_stats.evicted_desired > 0;

            // Effective screen coverage: Σ(tile_pixel_area) / viewport_area.
            // Uses the camera's flat tile view when available so the figure
            // tracks projected on-screen tile footprints.
            let (effective_screen_coverage, recommended_visible_tiles) =
                if let Some(view) = self.camera.flat_tile_view() {
                    let vw = view.viewport_width.max(1);
                    let vh = view.viewport_height.max(1);
                    let viewport_area = (vw as f32) * (vh as f32);
                    let coverage = if viewport_area > 0.0 {
                        let total: f32 = visible
                            .tiles
                            .iter()
                            .map(|t| view.tile_screen_pixel_area(&t.target))
                            .sum();
                        total / viewport_area
                    } else {
                        0.0
                    };
                    // Pitch-aware horizon fill factor: steeper pitch = more
                    // tiles fanning toward the horizon.
                    let pitch = self.camera.ground_pitch().abs();
                    let fill = if pitch > 0.7 {
                        1.6
                    } else if pitch > 0.4 {
                        1.3
                    } else {
                        1.0
                    };
                    let rec = crate::tiles::tile_manager::recommended_expected_visible_tiles(
                        vw, vh, 192.0, fill,
                    );
                    (coverage, rec)
                } else {
                    (0.0, 0usize)
                };

            let visible_tile_budget_undersized = self.budget_undersized_recent_frames >= 15;

            return Some(TilePipelineDiagnostics {
                layer_name: tile_layer.name().to_owned(),
                visible_tiles: visible.len(),
                visible_loaded_tiles,
                visible_fallback_tiles,
                visible_missing_tiles,
                visible_overzoomed_tiles,
                selection_stats: tile_layer.last_selection_stats().clone(),
                counters,
                cache_stats,
                source_diagnostics: tile_layer.source_diagnostics(),
                visible_to_cache_ratio,
                pending_pressure,
                request_churn_rate,
                thrash_detected,
                engine_update_breakdown_ms: self
                    .frame_budget_diagnostics
                    .engine_update_breakdown_ms,
                effective_screen_coverage,
                recommended_visible_tiles,
                visible_tile_budget_undersized,
            });
        }

        None
    }

    /// Return recent tile lifecycle diagnostics for the first visible tile layer, if any.
    pub fn tile_lifecycle_diagnostics(&self) -> Option<TileLifecycleDiagnostics> {
        use crate::layers::TileLayer;

        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            let Some(tile_layer) = layer.as_any().downcast_ref::<TileLayer>() else {
                continue;
            };
            return Some(tile_layer.lifecycle_diagnostics());
        }

        None
    }

    /// Return the effective background Colour from the top-most visible
    /// [`BackgroundLayer`](crate::layers::BackgroundLayer), if any.
    ///
    /// This gives renderers a backend-owned clear colour similar to
    /// MapLibre's background layer instead of relying only on hard-coded
    /// renderer defaults.
    pub fn background_color(&self) -> Option<[f32; 4]> {
        use crate::layers::BackgroundLayer;

        let mut color = None;
        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            if let Some(background) = layer.as_any().downcast_ref::<BackgroundLayer>() {
                color = Some(background.effective_color());
            }
        }
        color
    }

    /// Return the effective hillshade parameters from the top-most visible
    /// [`HillshadeLayer`](crate::layers::HillshadeLayer), if any.
    pub fn hillshade(&self) -> Option<crate::layers::HillshadeParams> {
        use crate::layers::HillshadeLayer;

        let mut params = None;
        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            if let Some(hillshade) = layer.as_any().downcast_ref::<HillshadeLayer>() {
                params = Some(hillshade.effective_params());
            }
        }
        params
    }

    /// Set the fog/atmosphere configuration override.
    ///
    /// When set, the provided [`FogConfig`](crate::style::FogConfig) values
    /// override the automatic pitch-based fog computation.  `None` fields
    /// in the config fall back to the auto-computed defaults.
    ///
    /// Pass `None` to revert to fully automatic fog.
    pub fn set_fog(&mut self, config: Option<crate::style::FogConfig>) {
        self.fog_config = config;
    }

    /// Return the current fog configuration override, if any.
    pub fn fog(&self) -> Option<&crate::style::FogConfig> {
        self.fog_config.as_ref()
    }

    /// Set the ground-surface translucency used for subsurface inspection.
    ///
    /// With `Some`, renderers blend raster tiles and draped terrain over the
    /// opaque 3D content beneath them, so models that extend below the
    /// ground or terrain are visible through it. Combine with a maximum pitch
    /// above `PI/2` ([`Self::set_max_pitch`]) to orbit below the surface.
    /// `None` (the default) draws the ground opaque.
    pub fn set_ground_translucency(
        &mut self,
        translucency: Option<crate::style::GroundTranslucency>,
    ) {
        self.ground_translucency = translucency;
    }

    /// Return the ground-surface translucency, if enabled.
    pub fn ground_translucency(&self) -> Option<crate::style::GroundTranslucency> {
        self.ground_translucency
    }

    /// Enable or disable atmospheric fog entirely.
    ///
    /// When `false`, [`Self::computed_fog`] is forced to a zero-density
    /// result every frame, suppressing the pitch-based auto fog ramp,
    /// any [`FogConfig`](crate::style::FogConfig) override, and any
    /// style-document fog. Defaults to `true`.
    pub fn set_auto_fog_enabled(&mut self, enabled: bool) {
        self.auto_fog_enabled = enabled;
    }

    /// Return `true` if atmospheric fog is currently enabled.
    pub fn auto_fog_enabled(&self) -> bool {
        self.auto_fog_enabled
    }

    /// Return the pre-computed fog parameters for the current frame.
    ///
    /// These are recomputed each frame during [`update()`](Self::update)
    /// from camera state, the optional [`FogConfig`](crate::style::FogConfig),
    /// and the background colour.  Renderers should read these values
    /// directly instead of duplicating the fog math.
    pub fn computed_fog(&self) -> &crate::style::ComputedFog {
        &self.computed_fog
    }

    /// Set the lighting configuration override.
    ///
    /// When set, the provided [`LightConfig`](crate::style::LightConfig)
    /// values override the style document's `"lights"` configuration and
    /// the engine defaults.
    ///
    /// Pass `None` to revert to the style document's or default lighting.
    pub fn set_lights(&mut self, config: Option<crate::style::LightConfig>) {
        self.light_config = config;
    }

    /// Return the current lighting configuration override, if any.
    pub fn lights(&self) -> Option<&crate::style::LightConfig> {
        self.light_config.as_ref()
    }

    /// Return the pre-computed lighting parameters for the current frame.
    ///
    /// Recomputed each frame during [`update()`](Self::update).
    /// Renderers should read these values directly instead of hardcoding
    /// light directions.
    pub fn computed_lighting(&self) -> &crate::style::ComputedLighting {
        &self.computed_lighting
    }

    /// Return the pre-computed shadow cascade parameters for the current frame.
    ///
    /// [`ComputedShadow::enabled`](crate::style::ComputedShadow::enabled) is
    /// `true` only when the directional light has `cast_shadows = true` and
    /// lighting is not in flat mode.
    pub fn computed_shadow(&self) -> &crate::style::ComputedShadow {
        &self.computed_shadow
    }

    /// Set the sky / atmosphere configuration override.
    ///
    /// When set, the provided [`SkyConfig`](crate::style::SkyConfig)
    /// enables a procedural sky background.  Pass `None` to disable.
    pub fn set_sky(&mut self, config: Option<crate::style::SkyConfig>) {
        self.sky_config = config;
    }

    /// Return the current sky configuration override, if any.
    pub fn sky(&self) -> Option<&crate::style::SkyConfig> {
        self.sky_config.as_ref()
    }

    /// Return the pre-computed sky parameters for the current frame.
    ///
    /// Recomputed each frame during [`update()`](Self::update).
    pub fn computed_sky(&self) -> &crate::style::ComputedSky {
        &self.computed_sky
    }

    /// Set the rain precipitation configuration.
    ///
    /// Pass `None` to disable rain.
    pub fn set_rain(&mut self, config: Option<crate::style::PrecipitationConfig>) {
        self.rain_config = config;
    }

    /// Return the current rain configuration, if any.
    pub fn rain(&self) -> Option<&crate::style::PrecipitationConfig> {
        self.rain_config.as_ref()
    }

    /// Return the pre-computed rain parameters for the current frame.
    pub fn computed_rain(&self) -> &crate::style::ComputedPrecipitation {
        &self.computed_rain
    }

    /// Set the snow precipitation configuration.
    ///
    /// Pass `None` to disable snow.
    pub fn set_snow(&mut self, config: Option<crate::style::PrecipitationConfig>) {
        self.snow_config = config;
    }

    /// Return the current snow configuration, if any.
    pub fn snow(&self) -> Option<&crate::style::PrecipitationConfig> {
        self.snow_config.as_ref()
    }

    /// Return the pre-computed snow parameters for the current frame.
    pub fn computed_snow(&self) -> &crate::style::ComputedPrecipitation {
        &self.computed_snow
    }

    /// Return the accumulated precipitation animation time (seconds).
    pub fn precipitation_time(&self) -> f64 {
        self.precipitation_time
    }

    // -- Raster-particle flow field accessors ---------------------------------

    /// Set the raster-particle flow configuration.
    ///
    /// Pass `None` to disable.
    pub fn set_raster_particle(&mut self, config: Option<crate::style::RasterParticleConfig>) {
        self.raster_particle_config = config;
    }

    /// Return the current raster-particle configuration, if any.
    pub fn raster_particle(&self) -> Option<&crate::style::RasterParticleConfig> {
        self.raster_particle_config.as_ref()
    }

    /// Set the flow field data.
    ///
    /// Pass `None` to remove the flow field.
    pub fn set_flow_field(&mut self, flow: Option<std::sync::Arc<crate::style::FlowField>>) {
        self.flow_field = flow;
    }

    /// Return the current flow field, if any.
    pub fn flow_field(&self) -> Option<&std::sync::Arc<crate::style::FlowField>> {
        self.flow_field.as_ref()
    }

    /// Return the pre-computed raster-particle parameters for the current frame.
    pub fn computed_raster_particle(&self) -> &crate::style::ComputedRasterParticle {
        &self.computed_raster_particle
    }

    /// Return the accumulated raster-particle animation time (seconds).
    pub fn raster_particle_time(&self) -> f64 {
        self.raster_particle_time
    }

    /// Current monotonic style time (seconds), used for transition
    /// interpolation.
    pub fn style_time(&self) -> f64 {
        self.style_time
    }

    /// Per-layer transition state map.
    pub fn layer_transitions(
        &self,
    ) -> &std::collections::HashMap<crate::style::StyleLayerId, crate::style::LayerTransitionState>
    {
        &self.layer_transitions
    }

    /// Resolve current transitioned property values for a layer.
    ///
    /// Returns `None` if no transition state has been recorded for the
    /// given layer yet.
    pub fn resolved_transitions(
        &self,
        layer_id: &str,
    ) -> Option<crate::style::ResolvedTransitions> {
        self.layer_transitions
            .get(layer_id)
            .map(|ts| ts.resolve(self.style_time))
    }

    /// Override the visible tile set for this frame.
    pub fn set_visible_tiles(&mut self, tiles: Vec<VisibleTile>) {
        self.raster_composer = raster::RasterComposer::default();
        self.visible_tiles = Arc::new(tiles);
    }

    /// Request a one-shot tile-selection pass on the next [`update`](Self::update),
    /// even when the camera view is unchanged.
    ///
    /// Idle-gating normally skips tile selection when the camera has not
    /// moved. Hosts that swap the tile source (e.g. a light/dark basemap
    /// theme change) should call this so the new imagery is re-selected
    /// immediately instead of only after the next camera movement.
    pub fn request_tile_reselection(&mut self) {
        self.tile_reselection_requested = true;
    }

    /// Override the terrain meshes for this frame (useful for testing).
    pub fn set_terrain_meshes(&mut self, meshes: Vec<TerrainMeshData>) {
        let meshes = Arc::new(meshes);
        self.pending_terrain_meshes = Some(meshes.clone());
        self.terrain_meshes = meshes;
    }

    /// Override the prepared hillshade rasters for this frame (useful for testing).
    pub fn set_hillshade_rasters(&mut self, rasters: Vec<PreparedHillshadeRaster>) {
        self.hillshade_rasters = Arc::new(rasters);
    }

    // -- Camera accessors -------------------------------------------------

    /// Immutable reference to the camera.
    #[inline]
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Fallibly set the camera viewport dimensions (logical pixels).
    pub fn try_set_viewport(&mut self, width: u32, height: u32) -> Result<(), RobustnessError> {
        require_viewport(width, height)?;
        self.camera.set_viewport(width, height);
        Ok(())
    }

    /// Set the camera viewport dimensions (logical pixels).
    ///
    /// Invalid zero-sized viewports are ignored; use
    /// [`try_set_viewport`](Self::try_set_viewport) to surface them as errors.
    pub fn set_viewport(&mut self, width: u32, height: u32) {
        let _ = self.try_set_viewport(width, height);
    }

    /// Set the camera target geographic coordinate.
    ///
    /// Absolute altitude is preserved. Longitude is normalized to `[-180, 180)` to prevent the camera
    /// from drifting into a different world copy, which would cause
    /// tile selection to diverge and tiles to stop rendering.
    pub fn try_set_camera_target(&mut self, target: GeoCoord) -> Result<(), RobustnessError> {
        self.camera
            .set_target(crate::camera::camera_animator::normalize_target(target)?);
        Ok(())
    }

    /// Set the camera target geographic coordinate.
    ///
    /// Invalid coordinates leave the camera unchanged and log a warning; use
    /// [`try_set_camera_target`](Self::try_set_camera_target) for explicit
    /// error reporting.
    pub fn set_camera_target(&mut self, target: GeoCoord) {
        if let Err(error) = self.try_set_camera_target(target) {
            log::warn!("Could not set camera target: {error}");
        }
    }

    /// Fallibly set the camera distance from the target in meters.
    pub fn try_set_camera_distance(&mut self, distance: f64) -> Result<(), RobustnessError> {
        self.camera.try_set_distance(distance)
    }

    /// Set the camera distance from the target in meters. Invalid distances
    /// are ignored.
    pub fn set_camera_distance(&mut self, distance: f64) {
        let _ = self.try_set_camera_distance(distance);
    }

    /// Fallibly set the camera pitch in radians.
    ///
    /// Pitch is clamped to `[0, constraints().pitch_ceiling()]`: just below
    /// the horizon by default, or up to `PI` (looking straight up from below
    /// the target) when [`CameraConstraints::allows_subsurface_orbit`].
    pub fn try_set_camera_pitch(&mut self, pitch: f64) -> Result<(), RobustnessError> {
        crate::contracts::robustness::require_finite("pitch", pitch)?;
        self.camera
            .try_set_pitch(pitch.min(self.constraints.pitch_ceiling()))
    }

    /// Set the camera pitch in radians. Invalid values are ignored.
    pub fn set_camera_pitch(&mut self, pitch: f64) {
        let _ = self.try_set_camera_pitch(pitch);
    }

    /// Fallibly set the camera yaw / bearing in radians.
    pub fn try_set_camera_yaw(&mut self, yaw: f64) -> Result<(), RobustnessError> {
        self.camera.try_set_yaw(yaw)
    }

    /// Set the camera yaw / bearing in radians. Invalid values are ignored.
    pub fn set_camera_yaw(&mut self, yaw: f64) {
        let _ = self.try_set_camera_yaw(yaw);
    }

    /// Set the camera projection mode (perspective / orthographic).
    pub fn set_camera_mode(&mut self, mode: CameraMode) {
        self.camera.set_mode(mode);
    }

    /// Set the camera geographic projection used by camera/world helpers.
    pub fn set_camera_projection(&mut self, projection: CameraProjection) {
        self.camera.set_projection(projection);
    }

    /// Fallibly set the vertical field-of-view in radians (perspective mode).
    pub fn try_set_camera_fov_y(&mut self, fov_y: f64) -> Result<(), RobustnessError> {
        self.camera.try_set_fov_y(fov_y)
    }

    /// Set the vertical field-of-view in radians (perspective mode). Invalid
    /// values are ignored.
    pub fn set_camera_fov_y(&mut self, fov_y: f64) {
        let _ = self.try_set_camera_fov_y(fov_y);
    }

    // -- Constraint accessors ---------------------------------------------

    /// Immutable reference to the camera constraints.
    #[inline]
    pub fn constraints(&self) -> &CameraConstraints {
        &self.constraints
    }

    /// Fallibly set the maximum camera pitch in radians.
    ///
    /// `max_pitch` must lie in `(0, PI]` and not below the minimum pitch.
    /// Values above `PI/2` enable subsurface orbit (see
    /// [`CameraConstraints::allows_subsurface_orbit`]). A camera currently
    /// pitched beyond the new ceiling is brought back within it.
    pub fn try_set_max_pitch(&mut self, max_pitch: f64) -> Result<(), RobustnessError> {
        self.constraints.validate_max_pitch(max_pitch)?;
        self.constraints.max_pitch = max_pitch;
        let ceiling = max_pitch.min(self.constraints.pitch_ceiling());
        if self.camera.pitch() > ceiling {
            self.camera.try_set_pitch(ceiling)?;
        }
        Ok(())
    }

    /// Set the maximum camera pitch in radians. Invalid values are ignored.
    pub fn set_max_pitch(&mut self, max_pitch: f64) {
        let _ = self.try_set_max_pitch(max_pitch);
    }

    /// Fallibly set the minimum camera distance in meters.
    pub fn try_set_min_distance(&mut self, min_distance: f64) -> Result<(), RobustnessError> {
        require_positive("min_distance", min_distance)?;
        if min_distance > self.constraints.max_distance {
            return Err(RobustnessError::InconsistentRange {
                min_parameter: "min_distance",
                max_parameter: "max_distance",
            });
        }
        self.constraints.min_distance = min_distance;
        Ok(())
    }

    /// Set the minimum camera distance in meters. Invalid values are ignored.
    pub fn set_min_distance(&mut self, min_distance: f64) {
        let _ = self.try_set_min_distance(min_distance);
    }

    /// Fallibly set the maximum camera distance in meters.
    pub fn try_set_max_distance(&mut self, max_distance: f64) -> Result<(), RobustnessError> {
        require_positive("max_distance", max_distance)?;
        if self.constraints.min_distance > max_distance {
            return Err(RobustnessError::InconsistentRange {
                min_parameter: "min_distance",
                max_parameter: "max_distance",
            });
        }
        self.constraints.max_distance = max_distance;
        Ok(())
    }

    /// Set the maximum camera distance in meters. Invalid values are ignored.
    pub fn set_max_distance(&mut self, max_distance: f64) {
        let _ = self.try_set_max_distance(max_distance);
    }

    // -- Layer accessors---------------------------------------------------

    /// Immutable reference to the layer stack.
    #[inline]
    pub fn layers(&self) -> &LayerStack {
        &self.layers
    }

    /// Mutable reference to the layer stack.
    ///
    /// Allows renderers to look up and mutate a specific layer (e.g.
    /// re-applying [`crate::TileSelectionConfig`] to the engine-owned
    /// built-in HTTP tile layer when the viewport size changes).
    #[inline]
    pub fn layers_mut(&mut self) -> &mut LayerStack {
        self.touch_layers();
        &mut self.layers
    }

    /// Add a layer to the top of the stack.
    pub fn push_layer(&mut self, layer: Box<dyn crate::layer::Layer>) {
        self.layers.push(layer);
        self.touch_layers();
    }

    /// Insert or update a named background layer without rebuilding the
    /// rest of the layer stack.
    pub fn set_background_layer_color(&mut self, name: impl Into<String>, color: [f32; 4]) {
        use crate::layers::BackgroundLayer;

        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(background) = layer.as_any_mut().downcast_mut::<BackgroundLayer>() {
                    background.set_color(color);
                    self.touch_layers();
                    return;
                }
            }
            let _ = self.layers.remove(index);
            self.layers
                .insert(index, Box::new(BackgroundLayer::new(name, color)));
            self.touch_layers();
            return;
        }

        self.layers
            .insert(0, Box::new(BackgroundLayer::new(name, color)));
        self.touch_layers();
    }

    /// Insert or replace a named grid-scalar visualization layer.
    pub fn set_grid_scalar(
        &mut self,
        name: impl Into<String>,
        grid: crate::visualization::GeoGrid,
        field: crate::visualization::ScalarField2D,
        ramp: crate::visualization::ColorRamp,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::GridScalarLayer>()
                {
                    existing.grid = grid;
                    existing.field = field;
                    existing.ramp = ramp;
                    self.touch_layers();
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::GridScalarLayer::new(
            name.clone(),
            grid,
            field,
            ramp,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named grid-extrusion visualization layer.
    pub fn set_grid_extrusion(
        &mut self,
        name: impl Into<String>,
        grid: crate::visualization::GeoGrid,
        field: crate::visualization::ScalarField2D,
        ramp: crate::visualization::ColorRamp,
        params: crate::visualization::ExtrusionParams,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::GridExtrusionLayer>()
                {
                    existing.grid = grid;
                    existing.field = field;
                    existing.ramp = ramp;
                    existing.params = params;
                    self.touch_layers();
                    return;
                }
            }
        }
        let layer = Box::new(
            crate::visualization::GridExtrusionLayer::new(name.clone(), grid, field, ramp)
                .with_params(params),
        );
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named instanced-column visualization layer.
    pub fn set_instanced_columns(
        &mut self,
        name: impl Into<String>,
        columns: crate::visualization::ColumnInstanceSet,
        ramp: crate::visualization::ColorRamp,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::InstancedColumnLayer>()
                {
                    existing.columns = columns;
                    existing.ramp = ramp;
                    self.touch_layers();
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::InstancedColumnLayer::new(
            name.clone(),
            columns,
            ramp,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named point-cloud visualization layer.
    pub fn set_point_cloud(
        &mut self,
        name: impl Into<String>,
        points: crate::visualization::PointInstanceSet,
        ramp: crate::visualization::ColorRamp,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::PointCloudLayer>()
                {
                    existing.points = points;
                    existing.ramp = ramp;
                    self.touch_layers();
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::PointCloudLayer::new(
            name.clone(),
            points,
            ramp,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named marker visualization layer.
    pub fn set_markers(
        &mut self,
        name: impl Into<String>,
        markers: crate::visualization::MapMarkerInstanceSet,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::MapMarkerLayer>()
                {
                    existing.markers = markers;
                    self.touch_layers();
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::MapMarkerLayer::new(
            name.clone(),
            markers,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named layer of host-submitted map-anchored labels.
    ///
    /// Labels are validated atomically before an existing layer is changed.
    /// Their `priority` controls collision placement order within the layer;
    /// use [`MapLabelLayer::set_z_index`](crate::MapLabelLayer::set_z_index)
    /// when constructing a layer directly to order it relative to other
    /// hosted labels and style symbols.
    pub fn set_labels(
        &mut self,
        name: impl Into<String>,
        labels: Vec<crate::layers::MapLabel>,
    ) -> Result<(), crate::layers::MapLabelError> {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::layers::MapLabelLayer>()
                {
                    existing.set_labels(labels)?;
                    self.touch_layers();
                    return Ok(());
                }
            }
        }
        let layer = Box::new(crate::layers::MapLabelLayer::new(name.clone(), labels)?);
        self.replace_or_push_named_layer(&name, layer);
        Ok(())
    }

    /// Insert or replace a named camera-facing halo visualization layer.
    pub fn set_halos(
        &mut self,
        name: impl Into<String>,
        halos: crate::visualization::HaloInstanceSet,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::HaloLayer>()
                {
                    existing.set_halos(halos);
                    self.touch_layers();
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::HaloLayer::new(name.clone(), halos));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named construction grid layer.
    ///
    /// The grid is validated first; on error the layer stack is unchanged.
    /// Hosts decide which floor, colours, and visibility the grid has; use
    /// [`Self::construction_grid_spacing_at`] to snap to the visible spacing.
    pub fn try_set_construction_grid(
        &mut self,
        name: impl Into<String>,
        grid: crate::visualization::ConstructionGrid,
    ) -> Result<(), RobustnessError> {
        grid.validate()?;
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::ConstructionGridLayer>(
                ) {
                    existing.set_grid(grid);
                    self.touch_layers();
                    return Ok(());
                }
            }
        }
        let layer = Box::new(crate::visualization::ConstructionGridLayer::new(
            name.clone(),
            grid,
        ));
        self.replace_or_push_named_layer(&name, layer);
        Ok(())
    }

    /// Insert or replace a named mobile-agent visualization layer.
    ///
    /// Designed for per-tick simulation updates at very large instance
    /// counts (hundreds of thousands to low millions): [`AgentInstanceSet`]
    /// stores its instances behind an `Arc`, so a host that builds a fresh
    /// `Arc<Vec<AgentInstance>>` each tick and calls this every frame pays
    /// only an `Arc` clone here, not a deep copy of the instance data.
    ///
    /// [`AgentInstanceSet`]: crate::visualization::AgentInstanceSet
    pub fn set_agents(
        &mut self,
        name: impl Into<String>,
        agents: crate::visualization::AgentInstanceSet,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::AgentInstanceLayer>()
                {
                    existing.agents = agents;
                    self.touch_layers();
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::AgentInstanceLayer::new(
            name.clone(),
            agents,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named vector layer, updating features and style in-place.
    ///
    /// If a [`VectorLayer`] with the same name already exists, its features and
    /// style are updated without removing or re-inserting the layer, so the
    /// existing tessellation cache entry can be reused when the data has not
    /// changed.  If no layer with that name exists, a new one is pushed to the
    /// top of the layer stack.
    ///
    /// [`VectorLayer`]: crate::layers::VectorLayer
    pub fn set_vector_layer(
        &mut self,
        name: impl Into<String>,
        features: crate::geometry::FeatureCollection,
        style: crate::layers::VectorStyle,
    ) {
        use crate::layers::VectorLayer;
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer.as_any_mut().downcast_mut::<VectorLayer>() {
                    existing.set_features_with_provenance(features, vec![]);
                    existing.set_style(style);
                    self.touch_layers();
                    return;
                }
            }
        }
        let layer = Box::new(VectorLayer::new(name.clone(), features, style));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Apply an atomic batch of feature edits to a named vector layer.
    ///
    /// The entire batch is validated before the layer is changed. A failed
    /// edit leaves the layer, generation, and renderer caches untouched.
    pub fn apply_vector_feature_edits(
        &mut self,
        layer_name: &str,
        edits: &[crate::layers::VectorFeatureEdit],
    ) -> Result<crate::layers::VectorFeatureEditSummary, crate::layers::VectorFeatureEditError>
    {
        let index = self.layers.index_of(layer_name).ok_or_else(|| {
            crate::layers::VectorFeatureEditError::NotFound {
                id: layer_name.to_owned(),
            }
        })?;
        let layer = self
            .layers
            .get_mut(index)
            .and_then(|layer| {
                layer
                    .as_any_mut()
                    .downcast_mut::<crate::layers::VectorLayer>()
            })
            .ok_or_else(|| crate::layers::VectorFeatureEditError::NotFound {
                id: layer_name.to_owned(),
            })?;
        let summary = layer.apply_feature_edits(edits)?;
        self.touch_layers();
        Ok(summary)
    }

    /// Atomically apply edits across multiple vector layers.
    ///
    /// Every target layer and every edit batch is prepared before any layer
    /// is changed. A validation or lookup error therefore leaves all layers,
    /// generations, and renderer invalidation state untouched. Successful
    /// transactions commit each changed layer once and touch the layer stack
    /// exactly once.
    pub fn apply_vector_edits_transaction(
        &mut self,
        batches: &[crate::layers::VectorEditBatch],
    ) -> Result<crate::layers::VectorEditTransactionResult, crate::layers::VectorFeatureEditError>
    {
        use std::collections::HashSet;

        let mut seen_layers = HashSet::with_capacity(batches.len());
        let mut prepared = Vec::with_capacity(batches.len());
        for batch in batches {
            if !seen_layers.insert(batch.layer_name.as_str()) {
                return Err(crate::layers::VectorFeatureEditError::DuplicateLayer {
                    layer_name: batch.layer_name.clone(),
                });
            }
            let index = self.layers.index_of(&batch.layer_name).ok_or_else(|| {
                crate::layers::VectorFeatureEditError::LayerNotFound {
                    layer_name: batch.layer_name.clone(),
                }
            })?;
            let layer = self
                .layers
                .get(index)
                .and_then(|layer| layer.as_any().downcast_ref::<crate::layers::VectorLayer>())
                .ok_or_else(
                    || crate::layers::VectorFeatureEditError::LayerTypeMismatch {
                        layer_name: batch.layer_name.clone(),
                    },
                )?;
            prepared.push((
                index,
                batch.layer_name.clone(),
                layer.prepare_feature_edits(&batch.edits)?,
            ));
        }

        if prepared.is_empty() {
            return Ok(crate::layers::VectorEditTransactionResult {
                layers: Vec::new(),
                layers_revision_after: self.layers_revision,
            });
        }

        let mut results = Vec::with_capacity(prepared.len());
        for (index, layer_name, prepared_edits) in prepared {
            let layer = self
                .layers
                .get_mut(index)
                .and_then(|layer| {
                    layer
                        .as_any_mut()
                        .downcast_mut::<crate::layers::VectorLayer>()
                })
                .expect("transaction layer was validated as a vector layer");
            let summary = layer.commit_prepared_feature_edits(prepared_edits);
            results.push(crate::layers::VectorEditBatchResult {
                layer_name,
                summary,
            });
        }
        self.touch_layers();
        Ok(crate::layers::VectorEditTransactionResult {
            layers: results,
            layers_revision_after: self.layers_revision,
        })
    }

    /// Capture a named vector layer's authoritative feature payload.
    pub fn snapshot_vector_layer(
        &self,
        layer_name: &str,
    ) -> Result<crate::layers::VectorLayerSnapshot, crate::layers::VectorLayerSnapshotError> {
        let index = self.layers.index_of(layer_name).ok_or_else(|| {
            crate::layers::VectorLayerSnapshotError::LayerNotFound {
                layer_name: layer_name.to_owned(),
            }
        })?;
        let layer = self
            .layers
            .get(index)
            .and_then(|layer| layer.as_any().downcast_ref::<crate::layers::VectorLayer>())
            .ok_or_else(
                || crate::layers::VectorLayerSnapshotError::LayerTypeMismatch {
                    layer_name: layer_name.to_owned(),
                },
            )?;
        Ok(layer.snapshot())
    }

    /// Restore a named vector layer snapshot and invalidate renderer state once.
    pub fn restore_vector_layer(
        &mut self,
        layer_name: &str,
        snapshot: &crate::layers::VectorLayerSnapshot,
    ) -> Result<(), crate::layers::VectorLayerSnapshotError> {
        let index = self.layers.index_of(layer_name).ok_or_else(|| {
            crate::layers::VectorLayerSnapshotError::LayerNotFound {
                layer_name: layer_name.to_owned(),
            }
        })?;
        let layer = self
            .layers
            .get_mut(index)
            .and_then(|layer| {
                layer
                    .as_any_mut()
                    .downcast_mut::<crate::layers::VectorLayer>()
            })
            .ok_or_else(
                || crate::layers::VectorLayerSnapshotError::LayerTypeMismatch {
                    layer_name: layer_name.to_owned(),
                },
            )?;
        layer.restore_snapshot(snapshot)?;
        self.touch_layers();
        Ok(())
    }

    /// Return the currently attached style, if any.
    #[inline]
    pub fn style(&self) -> Option<&MapStyle> {
        self.style.as_ref()
    }

    /// Return the currently attached style document, if any.
    #[inline]
    pub fn style_document(&self) -> Option<&StyleDocument> {
        self.style.as_ref().map(MapStyle::document)
    }

    /// Replace the current style runtime and re-evaluate terrain + layer state.
    pub fn set_style(&mut self, style: MapStyle) -> Result<(), StyleError> {
        self.apply_style_document(style.document())?;
        self.style = Some(style);
        Ok(())
    }

    /// Replace the current style document and re-evaluate terrain + layer state.
    pub fn set_style_document(&mut self, document: StyleDocument) -> Result<(), StyleError> {
        self.set_style(MapStyle::from_document(document))
    }

    /// Mutate the current style document in place and then re-apply it.
    pub fn with_style_mut<R>(
        &mut self,
        mutate: impl FnOnce(&mut StyleDocument) -> R,
    ) -> Result<Option<R>, StyleError> {
        let mut style: MapStyle = match self.style.take() {
            Some(s) => s,
            None => return Ok(None),
        };
        let result = mutate(style.document_mut());
        self.apply_style_document(style.document())?;
        self.style = Some(style);
        Ok(Some(result))
    }

    /// Re-evaluate the currently attached style document, if any.
    pub fn reapply_style(&mut self) -> Result<bool, StyleError> {
        let style: MapStyle = match self.style.take() {
            Some(s) => s,
            None => return Ok(false),
        };
        self.apply_style_document(style.document())?;
        self.style = Some(style);
        Ok(true)
    }

    // -- Terrain accessors ------------------------------------------------

    /// Immutable reference to the terrain manager.
    #[inline]
    pub fn terrain(&self) -> &TerrainManager {
        &self.terrain
    }

    /// Mutable reference to the terrain manager.
    #[inline]
    pub fn terrain_mut(&mut self) -> &mut TerrainManager {
        &mut self.terrain
    }

    /// Replace the terrain manager with a new configuration.
    pub fn set_terrain(&mut self, terrain: TerrainManager) {
        self.terrain = terrain;
        if self.style.is_some() {
            self.touch_layers();
        }
    }

    // -- Animator accessor ------------------------------------------------

    /// Immutable reference to the camera animator.
    #[inline]
    pub fn animator(&self) -> &CameraAnimator {
        &self.animator
    }

    /// Whether any camera animation is currently active.
    #[inline]
    pub fn is_animating(&self) -> bool {
        self.animator.is_active()
    }

    // -- Data update throttle during animation ----------------------------

    /// Set the minimum interval (seconds) between full terrain + layer
    /// updates while a coordinated camera animation is active.
    pub fn set_data_update_interval(&mut self, interval: f64) {
        self.data_update_interval = interval.max(0.0);
    }

    /// Current data-update throttle interval in seconds.
    #[inline]
    pub fn data_update_interval(&self) -> f64 {
        self.data_update_interval
    }

    /// Set the minimum interval (seconds) between tile-layer selection
    /// updates while a coordinated camera animation is active.
    ///
    /// Set to `0.0` (default) to disable the throttle and run selection
    /// every frame.  A non-zero value reduces per-frame CPU cost during
    /// long fly-to arcs at the expense of slightly delayed tile requests.
    /// A full selection runs on the frame the animation ends regardless
    /// of this setting.
    pub fn set_selection_update_interval(&mut self, interval: f64) {
        self.selection_update_interval = interval.max(0.0);
    }

    /// Current selection-update throttle interval in seconds.
    #[inline]
    pub fn selection_update_interval(&self) -> f64 {
        self.selection_update_interval
    }

    // -- Async task pool --------------------------------------------------

    /// Inject an async task pool for offloading heavy data pipeline work.
    pub fn set_task_pool(&mut self, pool: Arc<dyn DataTaskPool>) {
        self.async_pipeline = Some(AsyncDataPipeline::new(pool));
    }

    /// Remove the async task pool, reverting to synchronous execution.
    pub fn clear_task_pool(&mut self) {
        self.async_pipeline = None;
    }

    /// Whether an async task pool is currently active.
    #[inline]
    pub fn has_async_pipeline(&self) -> bool {
        self.async_pipeline.is_some()
    }

    // -- Frame budget ----------------------------------------------------

    /// Return the active core-engine frame-budget policy.
    #[inline]
    pub fn frame_budget_config(&self) -> &FrameBudgetConfig {
        &self.frame_budget_config
    }

    /// Replace the core-engine frame-budget policy.
    pub fn set_frame_budget_config(&mut self, config: FrameBudgetConfig) {
        self.frame_budget_config = FrameBudgetConfig {
            target_frame_seconds: config.target_frame_seconds.max(f64::EPSILON),
            engine_update_budget_seconds: config.engine_update_budget_seconds.max(0.0),
            max_async_tasks_per_frame: config.max_async_tasks_per_frame.max(1),
            max_pending_terrain_tasks: config.max_pending_terrain_tasks.max(1),
            max_pending_vector_tasks: config.max_pending_vector_tasks.max(1),
            max_pending_vector_bucket_tasks: config.max_pending_vector_bucket_tasks.max(1),
            max_pending_decode_tasks: config.max_pending_decode_tasks.max(1),
            selection_budget_seconds: config.selection_budget_seconds.max(0.0),
            request_budget_seconds: config.request_budget_seconds.max(0.0),
            cache_budget_seconds: config.cache_budget_seconds.max(0.0),
            terrain_budget_seconds: config.terrain_budget_seconds.max(0.0),
            vector_budget_seconds: config.vector_budget_seconds.max(0.0),
        };
    }

    /// Return diagnostics from the most recent engine update.
    #[inline]
    pub fn frame_budget_diagnostics(&self) -> &FrameBudgetDiagnostics {
        &self.frame_budget_diagnostics
    }

    pub(crate) fn record_async_dispatch_budget(&mut self, budget: &AsyncDispatchBudget) {
        self.frame_budget_diagnostics.async_tasks_admitted = budget.admitted_total();
        self.frame_budget_diagnostics.async_tasks_deferred = budget.deferred_total();
        self.frame_budget_diagnostics.terrain_tasks_admitted = budget.admitted_terrain();
        self.frame_budget_diagnostics.vector_tasks_admitted = budget.admitted_vectors();
        self.frame_budget_diagnostics.vector_bucket_tasks_admitted = budget.admitted_buckets();
        self.frame_budget_diagnostics.decode_tasks_admitted = budget.admitted_decodes();
        self.frame_budget_diagnostics.terrain_tasks_deferred = budget.deferred_terrain();
        self.frame_budget_diagnostics.vector_tasks_deferred = budget.deferred_vectors();
        self.frame_budget_diagnostics.vector_bucket_tasks_deferred = budget.deferred_buckets();
        self.frame_budget_diagnostics.decode_tasks_deferred = budget.deferred_decodes();
    }

    pub(crate) fn refresh_async_pending_budget_counts(&mut self) {
        let Some(pipeline) = self.async_pipeline.as_ref() else {
            self.frame_budget_diagnostics.pending_terrain_tasks = 0;
            self.frame_budget_diagnostics.pending_vector_tasks = 0;
            self.frame_budget_diagnostics.pending_vector_bucket_tasks = 0;
            self.frame_budget_diagnostics.pending_decode_tasks = 0;
            return;
        };
        let pending = pipeline.pending_counts();
        self.frame_budget_diagnostics.pending_terrain_tasks = pending.terrain;
        self.frame_budget_diagnostics.pending_vector_tasks = pending.vectors;
        self.frame_budget_diagnostics.pending_vector_bucket_tasks = pending.buckets;
        self.frame_budget_diagnostics.pending_decode_tasks = pending.decodes;
    }

    pub(crate) fn begin_frame_budget_diagnostics(&mut self) {
        self.frame_budget_diagnostics = FrameBudgetDiagnostics {
            target_frame_seconds: self.frame_budget_config.target_frame_seconds,
            engine_update_budget_seconds: self.frame_budget_config.engine_update_budget_seconds,
            ..FrameBudgetDiagnostics::default()
        };
    }

    pub(crate) fn finish_frame_budget_diagnostics(&mut self, elapsed_seconds: f64) {
        self.frame_budget_diagnostics.engine_update_seconds = elapsed_seconds;
        self.frame_budget_diagnostics.engine_update_over_budget =
            elapsed_seconds > self.frame_budget_config.engine_update_budget_seconds;
        self.frame_budget_diagnostics.engine_update_breakdown_ms =
            self.pending_engine_update_breakdown_ms;
        if self.frame_budget_diagnostics.engine_update_over_budget
            && elapsed_seconds >= self.engine_update_warn_threshold_seconds()
        {
            // Require sustained over-budget activity before emitting a WARN.
            // Isolated single-frame hitches (GC, OS scheduling jitter, async
            // drop cascades, first-frame setup) are expected and not
            // actionable; the user's diagnostics still capture them.
            // We only warn when at least `OVER_BUDGET_SUSTAINED_THRESHOLD`
            // over-budget frames occur within `OVER_BUDGET_WINDOW`.
            const OVER_BUDGET_WINDOW: std::time::Duration = std::time::Duration::from_secs(5);
            const OVER_BUDGET_SUSTAINED_THRESHOLD: usize = 3;

            let now = web_time::Instant::now();
            // Trim events older than the window.
            while let Some(&front) = self.recent_over_budget_events.front() {
                if now.duration_since(front) > OVER_BUDGET_WINDOW {
                    self.recent_over_budget_events.pop_front();
                } else {
                    break;
                }
            }
            self.recent_over_budget_events.push_back(now);

            let sustained = self.recent_over_budget_events.len() >= OVER_BUDGET_SUSTAINED_THRESHOLD;
            // Throttle warn-level log to ~1 Hz so persistent over-budget
            // frames don't flood the terminal.  Engine-slice budget misses that
            // stay inside the frame target remain visible through diagnostics.
            let throttle_ok = match self.last_over_budget_log_instant {
                None => true,
                Some(prev) => now.duration_since(prev).as_millis() >= 1000,
            };
            let should_log = sustained && throttle_ok;
            if should_log {
                let b = self.pending_engine_update_breakdown_ms;
                let total_ms = (elapsed_seconds * 1000.0) as f32;
                let unaccounted = b.unaccounted(total_ms);
                let suppressed = self.suppressed_over_budget_frames;
                let recent = self.recent_over_budget_events.len();
                let suppressed_suffix = if suppressed > 0 {
                    format!(
                        " (+{} similar frames suppressed; {} over-budget frames in last {}s)",
                        suppressed,
                        recent,
                        OVER_BUDGET_WINDOW.as_secs(),
                    )
                } else {
                    format!(
                        " ({} over-budget frames in last {}s)",
                        recent,
                        OVER_BUDGET_WINDOW.as_secs(),
                    )
                };
                log::warn!(
                    "engine update over budget: {:.3}ms (limit {:.3}ms) — breakdown: camera={:.2} selection={:.2} (tile={:.2} terrain_dispatch={:.2} [desired={:.2} sources={:.2} filter={:.2} prune={:.2}; tiles {}/{} dispatched] vector_dispatch={:.2} [refresh={:.2} flatten={:.2} dispatch={:.2}]) request={:.2} cache={:.2} [poll={:.2} promote={:.2} terr={:.2} vec={:.2} sym={:.2}] terrain={:.2} vector={:.2} overlays={:.2} placeholders={:.2} style={:.2} atmosphere={:.2} finalize={:.2} unaccounted={:.2}{}",
                    elapsed_seconds * 1000.0,
                    self.frame_budget_config.engine_update_budget_seconds * 1000.0,
                    b.camera,
                    b.selection, b.sel_tile, b.sel_terrain,
                    b.terr_desired, b.terr_sources, b.terr_filter, b.terr_prune,
                    b.terr_tiles_dispatched, b.terr_tiles_total,
                    b.sel_vector, b.vec_refresh, b.vec_flatten, b.vec_dispatch,
                    b.request, b.cache,
                    b.cache_poll, b.cache_decode_promote, b.cache_terrain, b.cache_vector, b.cache_symbol,
                    b.terrain, b.vector,
                    b.overlays, b.placeholders, b.style, b.atmosphere, b.finalize,
                    unaccounted,
                    suppressed_suffix,
                );
                self.last_over_budget_log_instant = Some(now);
                self.suppressed_over_budget_frames = 0;
            } else {
                self.suppressed_over_budget_frames =
                    self.suppressed_over_budget_frames.saturating_add(1);
            }
        }
        // Reset so the next frame starts clean.
        self.pending_engine_update_breakdown_ms = EngineUpdateBreakdownMs::default();
        self.refresh_async_pending_budget_counts();
    }

    pub(crate) fn engine_update_warn_threshold_seconds(&self) -> f64 {
        self.frame_budget_config
            .target_frame_seconds
            .max(self.frame_budget_config.engine_update_budget_seconds)
    }

    /// Update the rolling "visible-tile budget undersized" indicator over a
    /// short window of recent frames, so a single spike does not flag the
    /// budget as undersized.
    pub(crate) fn sample_budget_undersized(&mut self) {
        let mut tripped = self.frame_budget_diagnostics.engine_update_over_budget;
        if !tripped {
            if let Some((thrash, dropped)) = self.tile_pipeline_undersized_signals() {
                tripped = thrash || dropped > 0;
            }
        }
        const WINDOW: u32 = 30;
        if tripped {
            self.budget_undersized_recent_frames =
                (self.budget_undersized_recent_frames + 1).min(WINDOW);
        } else if self.budget_undersized_recent_frames > 0 {
            self.budget_undersized_recent_frames -= 1;
        }
    }

    /// Lightweight version of [`Self::tile_pipeline_diagnostics`] returning
    /// only `(thrash_detected, dropped_by_draw_budget)`.
    pub(crate) fn tile_pipeline_undersized_signals(&self) -> Option<(bool, usize)> {
        use crate::layers::TileLayer;
        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            let Some(tile_layer) = layer.as_any().downcast_ref::<TileLayer>() else {
                continue;
            };
            let visible = tile_layer.visible_tiles();
            let cache_stats = tile_layer.cache_stats();
            let cache_capacity = tile_layer.cache_capacity();
            let visible_to_cache_ratio = if cache_capacity > 0 {
                visible.len() as f64 / cache_capacity as f64
            } else {
                0.0
            };
            let request_churn_rate = self.churn_rate_per_second();
            let thrash_detected = visible_to_cache_ratio >= 0.90
                || request_churn_rate > 32.0
                || cache_stats.evicted_desired > 0;
            return Some((
                thrash_detected,
                tile_layer.last_selection_stats().dropped_by_draw_budget,
            ));
        }
        None
    }

    /// Append one churn sample to the rolling window and trim old samples.
    pub(crate) fn sample_churn(&mut self) {
        let evicted = self
            .tile_pipeline_diagnostics_inner_evicted_count()
            .unwrap_or(0);
        let now = self.churn_clock_seconds;
        self.churn_samples.push_back((now, evicted));
        // Retain ~2 seconds of samples.
        while let Some(&(t, _)) = self.churn_samples.front() {
            if now - t > 2.0 {
                self.churn_samples.pop_front();
            } else {
                break;
            }
        }
    }

    /// Cumulative `cancelled_evicted_pending` across all tile layers, or `None`
    /// if no tile layer is present.
    pub(crate) fn tile_pipeline_diagnostics_inner_evicted_count(&self) -> Option<u64> {
        use crate::layers::TileLayer;
        for layer in self.layers.iter() {
            if let Some(tl) = layer.as_any().downcast_ref::<TileLayer>() {
                return Some(tl.counters().cancelled_evicted_pending);
            }
        }
        None
    }

    /// Whether any visible tile layer still has queued or in-flight source
    /// requests. Used by the update loop to keep the tile pipeline polling
    /// while raster downloads are outstanding — otherwise idle-gating stops
    /// polling before the network responds and the basemap stays blank after a
    /// stationary reselection (e.g. a theme swap that rebuilds the source).
    pub(crate) fn has_tiles_in_flight(&self) -> bool {
        use crate::layers::TileLayer;
        self.layers.iter().any(|layer| {
            if !layer.visible() {
                return false;
            }
            let Some(tile_layer) = layer.as_any().downcast_ref::<TileLayer>() else {
                return false;
            };
            tile_layer
                .source_diagnostics()
                .is_some_and(|d| d.queued_requests > 0 || d.in_flight_requests > 0)
        })
    }

    /// Whether any visible tile layer has a failed tile of its current view
    /// whose retry backoff has elapsed. Nothing is in flight while a backoff
    /// runs, so without this the update loop would go idle on a stationary
    /// camera and never re-request a tile that failed once.
    pub(crate) fn has_due_tile_retries(&self, now: web_time::Instant) -> bool {
        use crate::layers::TileLayer;
        self.layers.iter().any(|layer| {
            layer.visible()
                && layer
                    .as_any()
                    .downcast_ref::<TileLayer>()
                    .is_some_and(|tile_layer| tile_layer.has_due_retries(now))
        })
    }

    /// Compute the rolling request-churn rate (pending evictions per second)
    /// across the sample window.
    pub(crate) fn churn_rate_per_second(&self) -> f64 {
        if self.churn_samples.len() < 2 {
            return 0.0;
        }
        let &(t0, v0) = self
            .churn_samples
            .front()
            .expect("non-empty after len check");
        let &(t1, v1) = self
            .churn_samples
            .back()
            .expect("non-empty after len check");
        let dt = (t1 - t0).max(1e-3);
        let dv = v1.saturating_sub(v0) as f64;
        dv / dt
    }

    // -- Frame output accessors -------------------------------------------

    /// Tessellated vector meshes from the last update.
    #[inline]
    pub fn vector_meshes(&self) -> &[VectorMeshData] {
        &self.vector_meshes
    }

    /// 3D model placements from the last update.
    #[inline]
    pub fn model_placements(&self) -> &[ModelPlacement] {
        &self.model_placements
    }

    /// Prepared camera-relative model primitive draws from the last update.
    #[inline]
    pub fn model_draws(&self) -> &[PreparedModelDraw] {
        &self.prepared_model_draws
    }

    /// Placed symbols from the last update.
    #[inline]
    pub fn placed_symbols(&self) -> &[PlacedSymbol] {
        &self.placed_symbols
    }

    /// Symbol asset dependency state for the last update.
    #[inline]
    pub fn symbol_assets(&self) -> &SymbolAssetRegistry {
        &self.symbol_assets
    }

    /// Look up feature state for a source-local feature id.
    pub fn feature_state(&self, source_id: &str, feature_id: &str) -> Option<&FeatureState> {
        self.feature_state
            .get(&FeatureStateId::new(source_id, feature_id))
    }

    /// Replace feature state for a source-local feature id.
    pub fn set_feature_state(
        &mut self,
        source_id: impl Into<String>,
        feature_id: impl Into<String>,
        state: FeatureState,
    ) {
        let source_id = source_id.into();
        let id = FeatureStateId::new(source_id.clone(), feature_id);
        if self.feature_state.get(&id) == Some(&state) {
            return;
        }
        self.feature_state.insert(id, state);
        self.bump_feature_state_generation_for_source(&source_id);
    }

    /// Set a single feature-state property.
    pub fn set_feature_state_property(
        &mut self,
        source_id: impl Into<String>,
        feature_id: impl Into<String>,
        key: impl Into<String>,
        value: crate::geometry::PropertyValue,
    ) {
        let source_id = source_id.into();
        let key = key.into();
        let id = FeatureStateId::new(source_id.clone(), feature_id);
        if self
            .feature_state
            .get(&id)
            .and_then(|state| state.get(&key))
            == Some(&value)
        {
            return;
        }
        self.feature_state.entry(id).or_default().insert(key, value);
        self.bump_feature_state_generation_for_source(&source_id);
    }

    /// Remove feature state for a source-local feature id.
    pub fn remove_feature_state(
        &mut self,
        source_id: &str,
        feature_id: &str,
    ) -> Option<FeatureState> {
        let removed = self
            .feature_state
            .remove(&FeatureStateId::new(source_id, feature_id));
        if removed.is_some() {
            self.bump_feature_state_generation_for_source(source_id);
        }
        removed
    }

    /// Clear all stored feature state.
    pub fn clear_feature_state(&mut self) {
        if !self.feature_state.is_empty() {
            self.feature_state.clear();
            self.feature_state_generation = self.feature_state_generation.wrapping_add(1);
            self.feature_state_source_generations.clear();
        }
    }

    pub(crate) fn bump_feature_state_generation_for_source(&mut self, source_id: &str) {
        self.feature_state_generation = self.feature_state_generation.wrapping_add(1);
        let generation = self
            .feature_state_source_generations
            .entry(source_id.to_owned())
            .or_insert(0);
        *generation = generation.wrapping_add(1);
    }

    pub(super) fn feature_state_generation_for_source(&self, source_id: Option<&str>) -> u64 {
        source_id
            .and_then(|source_id| {
                self.feature_state_source_generations
                    .get(source_id)
                    .copied()
            })
            .unwrap_or(0)
    }

    /// Resolve a style layer's paint properties for a specific feature's
    /// current state.
    ///
    /// This is the primary convenience method for hover/selection restyling:
    /// it looks up the named style layer, retrieves the feature's current
    /// state from the internal store, and evaluates all paint properties
    /// through the [`StyleEvalContextFull`](crate::StyleEvalContextFull) path.
    ///
    /// Returns `None` when:
    /// - no style document is attached
    /// - the layer id does not exist in the style document
    /// - the layer type does not produce a [`VectorStyle`] (background,
    ///   hillshade, raster, model)
    ///
    /// # Example
    ///
    /// ```ignore
    /// map.set_feature_state_property("source", "feat-42", "hover", PropertyValue::Bool(true));
    /// if let Some(style) = map.resolve_feature_style("buildings", "source", "feat-42") {
    ///     // `style` has paint values resolved with hover=true.
    /// }
    /// ```
    pub fn resolve_feature_style(
        &self,
        style_layer_id: &str,
        source_id: &str,
        feature_id: &str,
    ) -> Option<VectorStyle> {
        use crate::style::StyleEvalContextFull;

        let document = self.style_document()?;
        let style_layer = document.layer(style_layer_id)?;
        let empty_state: FeatureState = HashMap::new();
        let state = self
            .feature_state
            .get(&FeatureStateId::new(source_id, feature_id))
            .unwrap_or(&empty_state);
        let ctx = StyleEvalContextFull::new(self.fractional_zoom() as f32, state);
        style_layer.resolve_style_with_feature_state(&ctx)
    }

    /// Attach an interaction manager for automatic hover/leave/click lifecycle.
    ///
    /// Once set, the host feeds raw pointer events into the manager (via
    /// [`interaction_manager_mut`](Self::interaction_manager_mut)) and drains
    /// high-level [`InteractionEvent`](crate::InteractionEvent)s each frame.
    pub fn set_interaction_manager(
        &mut self,
        manager: crate::interaction::interaction_manager::InteractionManager,
    ) {
        self.interaction_manager = Some(manager);
    }

    /// Remove the attached interaction manager, returning it if present.
    pub fn take_interaction_manager(
        &mut self,
    ) -> Option<crate::interaction::interaction_manager::InteractionManager> {
        self.interaction_manager.take()
    }

    /// Read-only access to the attached interaction manager.
    pub fn interaction_manager(
        &self,
    ) -> Option<&crate::interaction::interaction_manager::InteractionManager> {
        self.interaction_manager.as_ref()
    }

    /// Mutable access to the attached interaction manager.
    ///
    /// Use this to feed pointer events and drain emitted interaction events.
    pub fn interaction_manager_mut(
        &mut self,
    ) -> Option<&mut crate::interaction::interaction_manager::InteractionManager> {
        self.interaction_manager.as_mut()
    }

    // -- Event subscription (callback-based) ------------------------------

    /// Subscribe to interaction events of a given kind.
    ///
    /// Returns a [`ListenerId`](crate::event_emitter::ListenerId) for
    /// later removal via [`off`](Self::off).
    pub fn on<F>(
        &mut self,
        kind: crate::interaction::InteractionEventKind,
        callback: F,
    ) -> crate::event_emitter::ListenerId
    where
        F: Fn(&crate::interaction::InteractionEvent) + Send + Sync + 'static,
    {
        self.event_emitter.on(kind, callback)
    }

    /// Subscribe to a single occurrence of an interaction event kind.
    ///
    /// The listener is automatically removed after the first dispatch.
    pub fn once<F>(
        &mut self,
        kind: crate::interaction::InteractionEventKind,
        callback: F,
    ) -> crate::event_emitter::ListenerId
    where
        F: Fn(&crate::interaction::InteractionEvent) + Send + Sync + 'static,
    {
        self.event_emitter.once(kind, callback)
    }

    /// Unsubscribe a previously registered event listener.
    pub fn off(&mut self, id: crate::event_emitter::ListenerId) -> bool {
        self.event_emitter.off(id)
    }

    /// Dispatch interaction events to registered listeners.
    ///
    /// Call this after draining events from the interaction manager.
    /// Events are forwarded to all matching `on` / `once` callbacks.
    pub fn dispatch_events(&mut self, events: &[crate::interaction::InteractionEvent]) {
        self.event_emitter.dispatch(events);
    }

    /// Mutable access to the event emitter for advanced use cases.
    pub fn event_emitter_mut(&mut self) -> &mut crate::event_emitter::EventEmitter {
        &mut self.event_emitter
    }

    /// Invalidate placed-symbol tiles that depend on the given image id.
    pub fn invalidate_symbol_image_dependency(&mut self, image_id: &str) -> usize {
        self.invalidate_symbol_dependency_tiles(|deps| deps.images.contains(image_id))
    }

    /// Invalidate placed-symbol tiles that depend on the given glyph.
    pub fn invalidate_symbol_glyph_dependency(
        &mut self,
        font_stack: &str,
        codepoint: char,
    ) -> usize {
        let glyph = crate::symbols::GlyphKey {
            font_stack: font_stack.to_owned(),
            codepoint,
        };
        self.invalidate_symbol_dependency_tiles(|deps| deps.glyphs.contains(&glyph))
    }

    /// Override the vector meshes for this frame (useful for testing).
    pub fn set_vector_meshes(&mut self, meshes: Vec<VectorMeshData>) {
        let meshes = Arc::new(meshes);
        self.pending_vector_meshes = Some(meshes.clone());
        self.vector_meshes = meshes;
    }

    /// Override the model placements for this frame (useful for testing).
    pub fn set_model_placements(&mut self, placements: Vec<ModelPlacement>) {
        let placements = Arc::new(placements);
        self.pending_model_placements = Some(placements.clone());
        self.model_placements = placements;
    }

    /// Override the placed symbols for this frame (useful for testing).
    pub fn set_placed_symbols(&mut self, symbols: Vec<PlacedSymbol>) {
        self.placed_symbols = Arc::new(symbols);
        self.symbol_assets
            .rebuild_from_symbols(&self.placed_symbols);
    }
}
