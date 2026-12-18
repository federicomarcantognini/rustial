//! # Whole-frame change detection for Bevy sync systems
//!
//! Provides [`FrameChangeDetection`], a lightweight per-frame fingerprint
//! resource that allows all Bevy `Update` sync systems to skip work when
//! the engine state has not materially changed since the previous frame.
//!
//! ## Motivation
//!
//! Even with per-system dirty tracking (fingerprints in model_sync,
//! quantised origins in vector_sync, diff-based tile/terrain sync, and
//! fog parameter caching), every Bevy sync system still pays the cost of
//! running its ECS queries, reading `MapStateResource`, and computing
//! per-system fingerprints on every frame.  For a typical steady-state
//! frame where the camera is stationary and no data has arrived, this
//! work produces no visible effect but still contributes to Bevy's
//! frame-time overhead.
//!
//! `FrameChangeDetection` moves the "has anything changed?" check to a
//! single early system that runs before the `Update` sync stage.  When
//! the whole-frame fingerprint is unchanged, individual sync systems
//! can return immediately without touching any queries or assets.
//!
//! ## Fingerprint composition
//!
//! The fingerprint is a rolling hash of the engine state aspects that
//! drive Bevy entity sync:
//!
//! - camera origin (exact)
//! - camera pitch / yaw / distance (quantised)
//! - camera projection + mode
//! - visible tile count + every target tile ID
//! - terrain mesh count + first/last tile IDs + generations
//! - vector mesh count + first/last vertex/index counts
//! - model draw identities, IDs, and transforms
//! - placed symbol count
//! - visualization overlay identities and generations
//! - background colour
//! - hillshade parameters
//! - terrain enabled flag
//!
//! This is intentionally coarse: it is designed to detect "nothing at
//! all changed" rather than to replace per-system fine-grained caches.
//! The per-system caches remain authoritative for partial-change cases
//! (e.g. camera moved but tile set is unchanged).

use bevy::prelude::*;

use crate::plugin::MapStateResource;

/// Whole-frame change detection resource.
///
/// Updated once per frame in `PreUpdate` (after `update_map_state`).
/// Sync systems read [`changed()`](Self::changed) to decide whether
/// to proceed or short-circuit.
#[derive(Resource)]
pub struct FrameChangeDetection {
    /// Fingerprint from the previous frame (or sentinel on first frame).
    prev_fingerprint: u64,
    /// Whether the engine state changed this frame (set once in `PreUpdate`).
    frame_changed: bool,
}

impl Default for FrameChangeDetection {
    fn default() -> Self {
        // Start with a sentinel that guarantees the first frame is
        // always treated as changed.
        Self {
            prev_fingerprint: u64::MAX,
            frame_changed: true,
        }
    }
}

impl FrameChangeDetection {
    /// Whether the engine state has changed since the last
    /// [`update_frame_change_detection`] call.
    ///
    /// Returns `true` on the first frame or after any material engine
    /// state change.  Returns `false` on steady-state frames where the
    /// camera, tile set, terrain, vectors, models, and style parameters
    /// are all unchanged.
    pub fn changed(&self) -> bool {
        self.frame_changed
    }
}

/// Bevy system that recomputes the whole-frame fingerprint from
/// `MapStateResource` and updates [`FrameChangeDetection`].
///
/// Runs in `PreUpdate` after the engine tick. Sync systems read
/// [`FrameChangeDetection::changed`] and skip when false.
pub fn update_frame_change_detection(
    state: Res<MapStateResource>,
    mut detection: ResMut<FrameChangeDetection>,
) {
    let fp = compute_frame_fingerprint(&state.0);
    detection.frame_changed = fp != detection.prev_fingerprint;
    detection.prev_fingerprint = fp;
}

fn compute_frame_fingerprint(state: &rustial_engine::MapState) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325; // FNV offset basis

    let cam = state.camera();
    let origin = state.scene_world_origin();

    // Camera origin is hashed exactly. A sub-centimetre origin shift must still
    // invalidate camera-relative model transforms.
    hash_u64(&mut h, origin.x.to_bits());
    hash_u64(&mut h, origin.y.to_bits());
    hash_u64(&mut h, origin.z.to_bits());

    // Camera orientation (quantised to milliradians).
    hash_i64(&mut h, (cam.pitch() * 1000.0) as i64);
    hash_i64(&mut h, (cam.yaw() * 1000.0) as i64);
    hash_i64(&mut h, (cam.distance() * 10.0) as i64);

    // Camera projection + mode.
    let proj_discriminant = match cam.projection() {
        rustial_engine::CameraProjection::WebMercator => 0u64,
        rustial_engine::CameraProjection::Equirectangular => 1,
        rustial_engine::CameraProjection::Globe => 2,
        rustial_engine::CameraProjection::VerticalPerspective { .. } => 3,
    };
    hash_u64(&mut h, proj_discriminant);
    hash_u64(&mut h, cam.mode() as u64);

    // Ground translucency changes the tile material blend path with no
    // other engine state change.
    for value in rustial_engine::GroundTranslucency::shader_params(state.ground_translucency()) {
        hash_u64(&mut h, value.to_bits() as u64);
    }
    // Visible tiles. Hash every target/actual pair, not just count and
    // edges: tile selection can slide in the middle while preserving the
    // same length and first/last IDs, and child fallback can swap render
    // geometry while preserving the same coarse target.
    let tiles = state.visible_tiles();
    hash_u64(&mut h, tiles.len() as u64);
    for tile in tiles.iter() {
        hash_u64(&mut h, tile.target.zoom as u64);
        hash_u64(&mut h, tile.target.x as u64);
        hash_u64(&mut h, tile.target.y as u64);
        hash_u64(&mut h, tile.actual.zoom as u64);
        hash_u64(&mut h, tile.actual.x as u64);
        hash_u64(&mut h, tile.actual.y as u64);
    }

    // Terrain meshes.
    let terrain = state.terrain_meshes();
    hash_u64(&mut h, terrain.len() as u64);
    for mesh in terrain {
        hash_u64(&mut h, mesh.tile.zoom as u64);
        hash_u64(&mut h, mesh.tile.x as u64);
        hash_u64(&mut h, mesh.tile.y as u64);
        hash_u64(&mut h, mesh.generation);
    }

    // Vector meshes.
    let vectors = state.vector_meshes();
    hash_u64(&mut h, vectors.len() as u64);
    for vmesh in vectors {
        hash_u64(&mut h, vmesh.positions.len() as u64);
        hash_u64(&mut h, vmesh.indices.len() as u64);
    }

    // Engine-prepared model draws. Asset identity is the immutable revision;
    // IDs preserve the selected source primitive and the exact transform
    // captures camera-origin changes without quantisation.
    let model_draws = state.model_draws();
    hash_u64(&mut h, model_draws.len() as u64);
    for draw in model_draws {
        hash_u64(&mut h, draw.asset.identity().as_usize() as u64);
        hash_u64(&mut h, draw.placement as u64);
        hash_u64(&mut h, draw.scene.index() as u64);
        hash_u64(&mut h, draw.geometry.index() as u64);
        hash_u64(&mut h, draw.primitive as u64);
        for value in draw.transform.to_cols_array() {
            hash_u64(&mut h, value.to_bits() as u64);
        }
    }

    // Symbols.
    hash_u64(&mut h, state.placed_symbols().len() as u64);

    // Visualization overlays.
    let frame = state.frame_output();
    hash_u64(&mut h, frame.visualization.len() as u64);
    for overlay in frame.visualization.iter() {
        match overlay {
            rustial_engine::VisualizationOverlay::GridScalar {
                layer_id,
                field,
                ramp,
                ..
            } => {
                hash_u64(&mut h, 10);
                hash_u64(&mut h, layer_id.as_u64());
                hash_u64(&mut h, field.generation);
                hash_u64(&mut h, field.value_generation);
                hash_u64(&mut h, ramp.stops.len() as u64);
            }
            rustial_engine::VisualizationOverlay::GridExtrusion {
                layer_id,
                field,
                params,
                ramp,
                ..
            } => {
                hash_u64(&mut h, 11);
                hash_u64(&mut h, layer_id.as_u64());
                hash_u64(&mut h, field.generation);
                hash_u64(&mut h, field.value_generation);
                hash_u64(&mut h, params.height_scale.to_bits());
                hash_u64(&mut h, params.base_meters.to_bits());
                hash_u64(&mut h, ramp.stops.len() as u64);
            }
            rustial_engine::VisualizationOverlay::Columns {
                layer_id,
                columns,
                ramp,
            } => {
                hash_u64(&mut h, 12);
                hash_u64(&mut h, layer_id.as_u64());
                hash_u64(&mut h, columns.generation);
                hash_u64(&mut h, columns.columns.len() as u64);
                hash_u64(&mut h, column_set_fingerprint(columns));
                hash_u64(&mut h, ramp.stops.len() as u64);
            }
            rustial_engine::VisualizationOverlay::Points {
                layer_id,
                points,
                ramp,
            } => {
                hash_u64(&mut h, 13);
                hash_u64(&mut h, layer_id.as_u64());
                hash_u64(&mut h, points.generation);
                hash_u64(&mut h, points.points.len() as u64);
                hash_u64(&mut h, point_set_fingerprint(points));
                hash_u64(&mut h, ramp.stops.len() as u64);
            }
            rustial_engine::VisualizationOverlay::Markers { layer_id, markers } => {
                hash_u64(&mut h, 14);
                hash_u64(&mut h, layer_id.as_u64());
                hash_u64(&mut h, markers.generation);
                hash_u64(&mut h, markers.markers.len() as u64);
                hash_u64(&mut h, marker_set_fingerprint(markers));
            }
            rustial_engine::VisualizationOverlay::Agents { layer_id, agents } => {
                hash_u64(&mut h, 15);
                hash_u64(&mut h, layer_id.as_u64());
                hash_u64(&mut h, agents.generation);
                hash_u64(&mut h, agents.agents.len() as u64);
                hash_u64(&mut h, std::sync::Arc::as_ptr(&agents.agents) as u64);
            }
            rustial_engine::VisualizationOverlay::Halos { layer_id, halos } => {
                hash_u64(&mut h, 16);
                hash_u64(&mut h, layer_id.as_u64());
                hash_u64(&mut h, halos.generation);
                hash_u64(&mut h, halos.halos.len() as u64);
                hash_u64(&mut h, halo_set_fingerprint(halos));
            }
            // Grid sync compares its exact uniforms every frame instead.
            rustial_engine::VisualizationOverlay::ConstructionGrid { layer_id, .. } => {
                hash_u64(&mut h, 17);
                hash_u64(&mut h, layer_id.as_u64());
            }
        }
    }

    // Image overlays (count + data pointer identity for dynamic sources).
    let overlays = &frame.image_overlays;
    hash_u64(&mut h, overlays.len() as u64);
    for overlay in overlays.iter() {
        hash_u64(&mut h, overlay.layer_id.as_u64());
        hash_u64(&mut h, overlay.width as u64);
        hash_u64(&mut h, overlay.height as u64);
        // Use Arc data pointer as a proxy for content identity.
        hash_u64(&mut h, std::sync::Arc::as_ptr(&overlay.data) as u64);
    }

    // Background colour.
    if let Some(bg) = state.background_color() {
        hash_u64(&mut h, bg[0].to_bits() as u64);
        hash_u64(&mut h, bg[1].to_bits() as u64);
    }

    // Hillshade.
    if let Some(hs) = state.hillshade() {
        hash_u64(&mut h, hs.exaggeration.to_bits() as u64);
        hash_u64(&mut h, hs.opacity.to_bits() as u64);
    }

    // Terrain enabled.
    hash_u64(&mut h, state.terrain().enabled() as u64);

    h
}

fn point_set_fingerprint(points: &rustial_engine::PointInstanceSet) -> u64 {
    let mut h = points.points.len() as u64;
    for point in &points.points {
        hash_u64(&mut h, point.position.lat.to_bits());
        hash_u64(&mut h, point.position.lon.to_bits());
        hash_u64(&mut h, point.position.alt.to_bits());
        hash_u64(&mut h, point.radius.to_bits());
        hash_u64(&mut h, point.intensity.to_bits() as u64);
        hash_u64(&mut h, point.pick_id);
        hash_u64(
            &mut h,
            match point.altitude_mode {
                rustial_engine::AltitudeMode::ClampToGround => 0,
                rustial_engine::AltitudeMode::RelativeToGround => 1,
                rustial_engine::AltitudeMode::Absolute => 2,
            },
        );
        if let Some(color) = point.color {
            hash_u64(&mut h, color[0].to_bits() as u64);
            hash_u64(&mut h, color[1].to_bits() as u64);
            hash_u64(&mut h, color[2].to_bits() as u64);
            hash_u64(&mut h, color[3].to_bits() as u64);
        }
    }
    h
}

fn marker_set_fingerprint(markers: &rustial_engine::MapMarkerInstanceSet) -> u64 {
    let mut h = markers.markers.len() as u64;
    for marker in &markers.markers {
        hash_u64(&mut h, marker.position.lat.to_bits());
        hash_u64(&mut h, marker.position.lon.to_bits());
        hash_u64(&mut h, marker.position.alt.to_bits());
        hash_u64(&mut h, marker.clearance_meters.to_bits());
        hash_u64(&mut h, marker.pick_id);
        hash_u64(
            &mut h,
            match marker.altitude_mode {
                rustial_engine::AltitudeMode::ClampToGround => 0,
                rustial_engine::AltitudeMode::RelativeToGround => 1,
                rustial_engine::AltitudeMode::Absolute => 2,
            },
        );
        hash_u64(
            &mut h,
            match marker.alignment {
                rustial_engine::MarkerAlignment::LocalUp => 0,
                rustial_engine::MarkerAlignment::ScreenAligned => 1,
            },
        );
        hash_u64(
            &mut h,
            match marker.depth_policy {
                rustial_engine::OverlayDepthPolicy::DepthTest => 0,
                rustial_engine::OverlayDepthPolicy::DepthTestWithBias => 1,
                rustial_engine::OverlayDepthPolicy::AlwaysOnTop => 2,
            },
        );
        hash_u64(
            &mut h,
            match marker.glyph {
                rustial_engine::MarkerGlyph::Circle => 0,
                rustial_engine::MarkerGlyph::Square => 1,
                rustial_engine::MarkerGlyph::Diamond => 2,
            },
        );
        match marker.size {
            rustial_engine::MarkerSizeMode::Meters { width, height } => {
                hash_u64(&mut h, 0);
                hash_u64(&mut h, width.to_bits());
                hash_u64(&mut h, height.to_bits());
            }
            rustial_engine::MarkerSizeMode::Pixels { width, height } => {
                hash_u64(&mut h, 1);
                hash_u64(&mut h, width.to_bits() as u64);
                hash_u64(&mut h, height.to_bits() as u64);
            }
            rustial_engine::MarkerSizeMode::Hybrid {
                pixels_width,
                pixels_height,
                min_width_meters,
                min_height_meters,
            } => {
                hash_u64(&mut h, 2);
                hash_u64(&mut h, pixels_width.to_bits() as u64);
                hash_u64(&mut h, pixels_height.to_bits() as u64);
                hash_u64(&mut h, min_width_meters.to_bits());
                hash_u64(&mut h, min_height_meters.to_bits());
            }
        }
        for component in marker.color {
            hash_u64(&mut h, component.to_bits() as u64);
        }
    }
    h
}

fn halo_set_fingerprint(halos: &rustial_engine::HaloInstanceSet) -> u64 {
    let mut h = halos.halos.len() as u64;
    for halo in &halos.halos {
        hash_u64(&mut h, halo.position.lat.to_bits());
        hash_u64(&mut h, halo.position.lon.to_bits());
        hash_u64(&mut h, halo.position.alt.to_bits());
        hash_u64(&mut h, halo.clearance_meters.to_bits());
        hash_u64(&mut h, halo.thickness_pixels.to_bits() as u64);
        hash_u64(&mut h, halo.feather_pixels.to_bits() as u64);
        hash_u64(&mut h, halo.pick_id);
        hash_u64(
            &mut h,
            match halo.altitude_mode {
                rustial_engine::AltitudeMode::ClampToGround => 0,
                rustial_engine::AltitudeMode::RelativeToGround => 1,
                rustial_engine::AltitudeMode::Absolute => 2,
            },
        );
        hash_u64(
            &mut h,
            match halo.depth_policy {
                rustial_engine::OverlayDepthPolicy::DepthTest => 0,
                rustial_engine::OverlayDepthPolicy::DepthTestWithBias => 1,
                rustial_engine::OverlayDepthPolicy::AlwaysOnTop => 2,
            },
        );
        match halo.size {
            rustial_engine::MarkerSizeMode::Meters { width, height } => {
                hash_u64(&mut h, 0);
                hash_u64(&mut h, width.to_bits());
                hash_u64(&mut h, height.to_bits());
            }
            rustial_engine::MarkerSizeMode::Pixels { width, height } => {
                hash_u64(&mut h, 1);
                hash_u64(&mut h, width.to_bits() as u64);
                hash_u64(&mut h, height.to_bits() as u64);
            }
            rustial_engine::MarkerSizeMode::Hybrid {
                pixels_width,
                pixels_height,
                min_width_meters,
                min_height_meters,
            } => {
                hash_u64(&mut h, 2);
                hash_u64(&mut h, pixels_width.to_bits() as u64);
                hash_u64(&mut h, pixels_height.to_bits() as u64);
                hash_u64(&mut h, min_width_meters.to_bits());
                hash_u64(&mut h, min_height_meters.to_bits());
            }
        }
        for component in halo.color {
            hash_u64(&mut h, component.to_bits() as u64);
        }
    }
    h
}

#[inline(always)]
fn hash_u64(state: &mut u64, value: u64) {
    *state ^= value;
    *state = state.wrapping_mul(0x0100_0000_01b3);
}

#[inline(always)]
fn hash_i64(state: &mut u64, value: i64) {
    hash_u64(state, value as u64);
}

fn column_set_fingerprint(columns: &rustial_engine::ColumnInstanceSet) -> u64 {
    let mut h = columns.columns.len() as u64;
    for column in &columns.columns {
        hash_u64(&mut h, column.position.lat.to_bits());
        hash_u64(&mut h, column.position.lon.to_bits());
        hash_u64(&mut h, column.position.alt.to_bits());
        hash_u64(&mut h, column.height.to_bits());
        hash_u64(&mut h, column.base.to_bits());
        hash_u64(&mut h, column.width.to_bits());
        hash_u64(&mut h, column.pick_id);
        hash_u64(
            &mut h,
            match column.altitude_mode {
                rustial_engine::AltitudeMode::ClampToGround => 0,
                rustial_engine::AltitudeMode::RelativeToGround => 1,
                rustial_engine::AltitudeMode::Absolute => 2,
            },
        );
        if let Some(color) = column.color {
            hash_u64(&mut h, color[0].to_bits() as u64);
            hash_u64(&mut h, color[1].to_bits() as u64);
            hash_u64(&mut h, color[2].to_bits() as u64);
            hash_u64(&mut h, color[3].to_bits() as u64);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustial_engine::{GeoCoord, MapState, TileId, VisibleTile};

    #[test]
    fn identical_state_produces_identical_fingerprint() {
        let state = MapState::new();
        let fp1 = compute_frame_fingerprint(&state);
        let fp2 = compute_frame_fingerprint(&state);
        assert_eq!(fp1, fp2);
    }

    #[test]
    fn moved_camera_produces_different_fingerprint() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.update();
        let fp1 = compute_frame_fingerprint(&state);

        state.set_camera_distance(5_000_000.0);
        state.update();
        let fp2 = compute_frame_fingerprint(&state);

        assert_ne!(fp1, fp2);
    }

    #[test]
    fn middle_visible_tile_change_produces_different_fingerprint() {
        fn visible_tile(tile: TileId) -> VisibleTile {
            VisibleTile {
                target: tile,
                actual: tile,
                data: None,
                fade_opacity: 1.0,
            }
        }

        let first = TileId::new(4, 5, 6);
        let old_middle = TileId::new(4, 6, 6);
        let new_middle = TileId::new(4, 6, 7);
        let last = TileId::new(4, 7, 6);

        let mut state = MapState::new();
        state.set_visible_tiles(vec![
            visible_tile(first),
            visible_tile(old_middle),
            visible_tile(last),
        ]);
        let fp1 = compute_frame_fingerprint(&state);

        state.set_visible_tiles(vec![
            visible_tile(first),
            visible_tile(new_middle),
            visible_tile(last),
        ]);
        let fp2 = compute_frame_fingerprint(&state);

        assert_ne!(fp1, fp2);
    }

    #[test]
    fn child_fallback_actual_change_produces_different_fingerprint() {
        let target = TileId::new(3, 4, 2);
        let first_child = TileId::new(4, 8, 4);
        let second_child = TileId::new(4, 9, 4);

        let mut state = MapState::new();
        state.set_visible_tiles(vec![VisibleTile {
            target,
            actual: first_child,
            data: None,
            fade_opacity: 1.0,
        }]);
        let fp1 = compute_frame_fingerprint(&state);

        state.set_visible_tiles(vec![VisibleTile {
            target,
            actual: second_child,
            data: None,
            fade_opacity: 1.0,
        }]);
        let fp2 = compute_frame_fingerprint(&state);

        assert_ne!(fp1, fp2);
    }

    #[test]
    fn steady_state_reports_unchanged() {
        let state = MapState::new();
        let mut detection = FrameChangeDetection::default();
        // First frame: always changed.
        assert!(detection.changed());

        // Simulate PreUpdate computing the fingerprint.
        let fp = compute_frame_fingerprint(&state);
        detection.frame_changed = fp != detection.prev_fingerprint;
        detection.prev_fingerprint = fp;

        // First real frame: changed (sentinel -> real fingerprint).
        assert!(detection.changed());

        // Second frame with same state: unchanged.
        let fp2 = compute_frame_fingerprint(&state);
        detection.frame_changed = fp2 != detection.prev_fingerprint;
        detection.prev_fingerprint = fp2;

        assert!(!detection.changed());
    }

    #[test]
    fn visualization_value_update_changes_fingerprint() {
        let mut state = MapState::new();
        state.set_grid_extrusion(
            "surface",
            rustial_engine::GeoGrid::new(GeoCoord::from_lat_lon(0.0, 0.0), 1, 1, 10.0, 10.0),
            rustial_engine::ScalarField2D::from_data(1, 1, vec![1.0]),
            rustial_engine::ColorRamp::new(vec![
                rustial_engine::ColorStop {
                    value: 0.0,
                    color: [0.0, 0.0, 1.0, 0.5],
                },
                rustial_engine::ColorStop {
                    value: 1.0,
                    color: [1.0, 0.0, 0.0, 0.8],
                },
            ]),
            rustial_engine::ExtrusionParams {
                height_scale: 2.0,
                base_meters: 1.0,
            },
        );
        state.update();
        let fp1 = compute_frame_fingerprint(&state);

        let mut field = rustial_engine::ScalarField2D::from_data(1, 1, vec![1.0]);
        field.update_values(vec![3.0]);
        state.set_grid_extrusion(
            "surface",
            rustial_engine::GeoGrid::new(GeoCoord::from_lat_lon(0.0, 0.0), 1, 1, 10.0, 10.0),
            field,
            rustial_engine::ColorRamp::new(vec![
                rustial_engine::ColorStop {
                    value: 0.0,
                    color: [0.0, 0.0, 1.0, 0.5],
                },
                rustial_engine::ColorStop {
                    value: 1.0,
                    color: [1.0, 0.0, 0.0, 0.8],
                },
            ]),
            rustial_engine::ExtrusionParams {
                height_scale: 2.0,
                base_meters: 1.0,
            },
        );
        state.update();
        let fp2 = compute_frame_fingerprint(&state);

        assert_ne!(fp1, fp2);
    }

    #[test]
    fn column_overlay_value_update_changes_fingerprint() {
        let mut state = MapState::new();
        state.set_instanced_columns(
            "columns",
            rustial_engine::ColumnInstanceSet::new(vec![rustial_engine::ColumnInstance::new(
                GeoCoord::from_lat_lon(0.0, 0.0),
                10.0,
                5.0,
            )
            .with_pick_id(7)]),
            rustial_engine::ColorRamp::new(vec![
                rustial_engine::ColorStop {
                    value: 0.0,
                    color: [0.0, 0.0, 1.0, 0.5],
                },
                rustial_engine::ColorStop {
                    value: 1.0,
                    color: [1.0, 0.0, 0.0, 0.8],
                },
            ]),
        );
        state.update();
        let fp1 = compute_frame_fingerprint(&state);

        state.set_instanced_columns(
            "columns",
            rustial_engine::ColumnInstanceSet::new(vec![rustial_engine::ColumnInstance::new(
                GeoCoord::from_lat_lon(0.0, 0.0),
                25.0,
                5.0,
            )
            .with_pick_id(7)]),
            rustial_engine::ColorRamp::new(vec![
                rustial_engine::ColorStop {
                    value: 0.0,
                    color: [0.0, 0.0, 1.0, 0.5],
                },
                rustial_engine::ColorStop {
                    value: 1.0,
                    color: [1.0, 0.0, 0.0, 0.8],
                },
            ]),
        );
        state.update();
        let fp2 = compute_frame_fingerprint(&state);

        assert_ne!(fp1, fp2);
    }
}
