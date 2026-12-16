//! Pitch-adaptive horizon fade system.
//!
//! When the camera is pitched toward the horizon, distant tiles fade
//! smoothly per-pixel -- matching the WGPU renderer's tile.wgsl fog.
//!
//! This system updates the fog uniform parameters on
//! [`TileFogMaterial`] and [`HillshadeMaterial`] instances only when
//! the underlying camera or hillshade state has changed, rather than
//! unconditionally every frame.  The actual per-fragment distance fade
//! is computed in the GPU shader, eliminating the visible per-tile
//! boundaries that occur with uniform-alpha approaches.

use bevy::prelude::*;
use std::collections::HashSet;

use crate::components::{HillshadeEntity, TerrainEntity, TileEntity};
use crate::hillshade_material::HillshadeMaterial;
use crate::plugin::MapStateResource;
use crate::systems::camera_sync::clamped_eye_z;
use crate::systems::frame_change_detection::FrameChangeDetection;
use crate::tile_fog_material::TileFogMaterial;

/// Tracks the last fog parameters written to materials so the system
/// can skip redundant writes when the camera and hillshade state are
/// unchanged.
#[derive(Resource, Default)]
pub struct FogDirtyState {
    last_eye_pos: [i32; 3],
    last_fog_params: [i32; 4],
    last_fog_color: [i32; 4],
    last_loading_color: [i32; 4],
    last_hillshade_highlight: [i32; 4],
    last_hillshade_shadow: [i32; 4],
    last_hillshade_accent: [i32; 4],
    last_hillshade_light: [i32; 4],
    last_ground_translucency: [i32; 4],
    /// Number of materials present last time we wrote.  When new
    /// materials are added (entity spawn) we must write even if the
    /// camera hasn't moved.
    last_tile_material_count: usize,
    last_hillshade_material_count: usize,
}

impl FogDirtyState {
    fn quantise_vec4(v: Vec4) -> [i32; 4] {
        [
            (v.x * 1000.0) as i32,
            (v.y * 1000.0) as i32,
            (v.z * 1000.0) as i32,
            (v.w * 1000.0) as i32,
        ]
    }

    fn quantise_vec3(x: f32, y: f32, z: f32) -> [i32; 3] {
        [
            (x * 1000.0) as i32,
            (y * 1000.0) as i32,
            (z * 1000.0) as i32,
        ]
    }
}

/// Write the current engine atmosphere state into one tile material.
///
/// Spawn and pool-revival paths call this immediately so a material can never
/// become renderable with default or stale fog uniforms before the scheduled
/// bulk synchronization pass runs.
pub(crate) fn apply_current_fog_to_tile_material(
    material: &mut TileFogMaterial,
    state: &rustial_engine::MapState,
) {
    let cam = state.camera();
    let fog = state.computed_fog();
    let hillshade = state.hillshade().unwrap_or_default();
    let eye = cam.eye_offset();
    let eye_z = clamped_eye_z(state);

    material.fog.eye_pos = Vec4::new(eye.x as f32, eye.y as f32, eye_z, 0.0);
    material.fog.fog_params = Vec4::new(
        fog.fog_start,
        fog.fog_end,
        fog.fog_density,
        fog.theme_darkness,
    );
    material.fog.fog_color = Vec4::from_array(fog.fog_color);
    material.fog.loading_color = Vec4::from_array(state.placeholder_style().background_color);
    material.fog.hillshade_highlight = Vec4::from_array(hillshade.highlight_color);
    material.fog.hillshade_shadow = Vec4::from_array(hillshade.shadow_color);
    material.fog.hillshade_accent = Vec4::from_array(hillshade.accent_color);
    material.fog.hillshade_light = Vec4::new(
        hillshade.illumination_direction,
        hillshade.illumination_altitude,
        hillshade.exaggeration,
        hillshade.opacity,
    );
    material.fog.ground_translucency = ground_translucency_params(state);
}

fn ground_translucency_params(state: &rustial_engine::MapState) -> Vec4 {
    Vec4::from_array(rustial_engine::GroundTranslucency::shader_params(
        state.ground_translucency(),
    ))
}

/// Update fog parameters on all tile materials when camera or
/// hillshade state has changed.
///
/// Runs each frame after texture upload. Computes the same pitch-based
/// fog ramp used in the WGPU renderer and writes `eye_pos`, `fog_start`,
/// `fog_end`, and `density` into each [`TileFogMaterial`] uniform.
/// The fragment shader then uses these to fade pixels smoothly based on
/// their ground-plane distance to the camera eye.
///
/// Skips the write pass entirely when fog parameters are unchanged from
/// the previous frame AND no new materials have been added (avoiding
/// O(n_materials) iteration on steady-state frames).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_horizon_fade(
    state: Res<MapStateResource>,
    mut materials: ResMut<Assets<TileFogMaterial>>,
    mut hillshade_materials: ResMut<Assets<HillshadeMaterial>>,
    mut dirty: ResMut<FogDirtyState>,
    detection: Res<FrameChangeDetection>,
    tile_q: Query<&MeshMaterial3d<TileFogMaterial>, With<TileEntity>>,
    terrain_q: Query<&MeshMaterial3d<TileFogMaterial>, With<TerrainEntity>>,
    hillshade_q: Query<&MeshMaterial3d<HillshadeMaterial>, With<HillshadeEntity>>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_horizon_fade");
    // Whole-frame skip: if nothing in the engine changed AND no new
    // materials have been added, fog writes are unnecessary.
    // Note: we still need to check material counts because new entities
    // may have been spawned by other systems on the same frame.
    let tile_count = materials.len();
    let hillshade_count = hillshade_materials.len();
    if !detection.changed()
        && tile_count == dirty.last_tile_material_count
        && hillshade_count == dirty.last_hillshade_material_count
    {
        return;
    }

    let cam = state.0.camera();
    let fog = state.0.computed_fog();
    let hillshade = state.0.hillshade().unwrap_or_default();

    let eye = cam.eye_offset();
    // Eye Z must match the Bevy render transform produced by
    // `sync_camera` (terrain-proximity clamp applied) so the fog
    // shader computes distances in the same space as the terrain
    // meshes it shades.
    let eye_z = clamped_eye_z(&state.0);

    let eye_pos = Vec4::new(eye.x as f32, eye.y as f32, eye_z, 0.0);
    let fog_params = Vec4::new(
        fog.fog_start,
        fog.fog_end,
        fog.fog_density,
        fog.theme_darkness,
    );
    let fog_color = Vec4::new(
        fog.fog_color[0],
        fog.fog_color[1],
        fog.fog_color[2],
        fog.fog_color[3],
    );
    let loading_color = Vec4::from_array(state.0.placeholder_style().background_color);
    let hs_highlight = Vec4::from_array(hillshade.highlight_color);
    let hs_shadow = Vec4::from_array(hillshade.shadow_color);
    let hs_accent = Vec4::from_array(hillshade.accent_color);
    let hs_light = Vec4::new(
        hillshade.illumination_direction,
        hillshade.illumination_altitude,
        hillshade.exaggeration,
        hillshade.opacity,
    );
    let ground_translucency = ground_translucency_params(&state.0);

    // Check whether any parameter has changed since the last write.
    let q_eye = FogDirtyState::quantise_vec3(eye.x as f32, eye.y as f32, eye_z);
    let q_fog = FogDirtyState::quantise_vec4(fog_params);
    let q_color = FogDirtyState::quantise_vec4(fog_color);
    let q_loading = FogDirtyState::quantise_vec4(loading_color);
    let q_highlight = FogDirtyState::quantise_vec4(hs_highlight);
    let q_shadow = FogDirtyState::quantise_vec4(hs_shadow);
    let q_accent = FogDirtyState::quantise_vec4(hs_accent);
    let q_light = FogDirtyState::quantise_vec4(hs_light);
    let q_ground = FogDirtyState::quantise_vec4(ground_translucency);

    let params_changed = q_eye != dirty.last_eye_pos
        || q_fog != dirty.last_fog_params
        || q_color != dirty.last_fog_color
        || q_loading != dirty.last_loading_color
        || q_highlight != dirty.last_hillshade_highlight
        || q_shadow != dirty.last_hillshade_shadow
        || q_accent != dirty.last_hillshade_accent
        || q_light != dirty.last_hillshade_light
        || q_ground != dirty.last_ground_translucency;

    let tile_materials_added = tile_count != dirty.last_tile_material_count;
    let hillshade_materials_added = hillshade_count != dirty.last_hillshade_material_count;

    if !params_changed && !tile_materials_added && !hillshade_materials_added {
        return;
    }

    if params_changed || tile_materials_added {
        // IMPORTANT: iterate over LIVE tile/terrain entities and look up
        // their materials by handle, not `materials.iter_mut()`. The
        // latter would mark *every* cached material as Modified (even
        // off-screen ones in the asset cache), causing Bevy to re-extract
        // and re-upload uniform buffers for hundreds of materials each
        // frame -- a primary cause of the <5 FPS regression observed
        // during `fly_to` animations when the eye position changes every
        // frame and the tile cache has grown to 200-400 entries.
        let mut visited: HashSet<AssetId<TileFogMaterial>> = HashSet::new();
        for handle in tile_q.iter().chain(terrain_q.iter()) {
            let id = handle.0.id();
            if !visited.insert(id) {
                continue;
            }
            if let Some(mut mat) = materials.get_mut(id) {
                mat.fog.eye_pos = eye_pos;
                mat.fog.fog_params = fog_params;
                mat.fog.fog_color = fog_color;
                mat.fog.loading_color = loading_color;
                mat.fog.hillshade_highlight = hs_highlight;
                mat.fog.hillshade_shadow = hs_shadow;
                mat.fog.hillshade_accent = hs_accent;
                mat.fog.hillshade_light = hs_light;
                mat.fog.ground_translucency = ground_translucency;
            }
        }
    }

    if params_changed || hillshade_materials_added {
        let mut visited: HashSet<AssetId<HillshadeMaterial>> = HashSet::new();
        for handle in hillshade_q.iter() {
            let id = handle.0.id();
            if !visited.insert(id) {
                continue;
            }
            if let Some(mut mat) = hillshade_materials.get_mut(id) {
                mat.fog.eye_pos = eye_pos;
                mat.fog.fog_params = fog_params;
                mat.fog.fog_color = fog_color;
                mat.fog.loading_color = loading_color;
                mat.fog.hillshade_highlight = hs_highlight;
                mat.fog.hillshade_shadow = hs_shadow;
                mat.fog.hillshade_accent = hs_accent;
                mat.fog.hillshade_light = hs_light;
                mat.fog.ground_translucency = ground_translucency;
            }
        }
    }

    dirty.last_eye_pos = q_eye;
    dirty.last_fog_params = q_fog;
    dirty.last_fog_color = q_color;
    dirty.last_loading_color = q_loading;
    dirty.last_hillshade_highlight = q_highlight;
    dirty.last_hillshade_shadow = q_shadow;
    dirty.last_hillshade_accent = q_accent;
    dirty.last_hillshade_light = q_light;
    dirty.last_ground_translucency = q_ground;
    dirty.last_tile_material_count = tile_count;
    dirty.last_hillshade_material_count = hillshade_count;
}
