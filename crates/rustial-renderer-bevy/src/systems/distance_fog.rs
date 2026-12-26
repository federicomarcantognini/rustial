//! One frame uniform shared by flat tiles, terrain and hillshade.

use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};

use crate::drape::DrapeAtlas;
use crate::hillshade_material::HillshadeMaterial;
use crate::plugin::MapStateResource;
use crate::systems::camera_sync::clamped_eye_z;
use crate::tile_fog_material::{
    FogUniforms, GroundAtlas, GroundBuffer, GroundInstance, GroundInstanceTexture, GroundInstances,
    TileFogMaterial,
};

pub(crate) fn register(app: &mut App) {
    app.init_resource::<GroundInstances>().add_systems(
        PostUpdate,
        sync_instances
            .after(super::texture_upload::upload_textures)
            .before(bevy::asset::AssetEventSystems),
    );
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .init_resource::<GroundAtlas>()
            .init_resource::<FogUniforms>()
            .add_systems(RenderStartup, |mut commands: Commands| {
                commands.insert_resource(GroundBuffer::default());
                commands.insert_resource(GroundInstanceTexture::default());
            })
            .add_systems(ExtractSchedule, extract_ground)
            .add_systems(Render, upload_ground.before(RenderSystems::PrepareAssets));
    }
}

fn extract_ground(
    source: Extract<Res<FogUniforms>>,
    mut frame: ResMut<FogUniforms>,
    atlas: Extract<Res<DrapeAtlas>>,
    mut texture: ResMut<GroundAtlas>,
    instances: Extract<Res<GroundInstances>>,
    mut instance_texture: ResMut<GroundInstanceTexture>,
) {
    frame.set_if_neq(**source);
    if texture.0 != atlas.texture {
        texture.0 = atlas.texture.clone();
    }
    instance_texture.extract(&instances);
}

// Publish tags and their rows together, after texture selection and before
// asset extraction. Ground bind groups hold the instance texture view, so a
// texture growth must re-prepare every ground material.
fn sync_instances(
    changed: Query<(), Changed<GroundInstance>>,
    mut meshes: Query<(&GroundInstance, &mut MeshTag)>,
    mut instances: ResMut<GroundInstances>,
    tile_materials: Option<ResMut<Assets<TileFogMaterial>>>,
    hillshade_materials: Option<ResMut<Assets<HillshadeMaterial>>>,
) {
    if changed.is_empty() {
        return;
    }
    let grew = instances.set_rows(
        meshes
            .iter_mut()
            .enumerate()
            .map(|(i, (instance, mut tag))| {
                tag.set_if_neq(MeshTag::with_type::<GroundInstance>(i as u32));
                *instance
            }),
    );
    if grew {
        // Iterating mutably emits `AssetEvent::Modified` for every material.
        if let Some(mut materials) = tile_materials {
            for (_, _material) in materials.iter_mut() {}
        }
        if let Some(mut materials) = hillshade_materials {
            for (_, _material) in materials.iter_mut() {}
        }
    }
}

pub(crate) fn sync_tile_phases(
    state: Res<MapStateResource>,
    mut previous: Local<bool>,
    tiles: Query<(Ref<GroundInstance>, &MeshMaterial3d<TileFogMaterial>)>,
    mut materials: ResMut<Assets<TileFogMaterial>>,
) {
    let translucent = state.0.ground_translucency().is_some();
    for (instance, handle) in &tiles {
        if translucent == *previous && !instance.is_changed() {
            continue;
        }
        if let Some(mut material) = materials.get_mut(&handle.0) {
            if let Some(next) = material.phase_change(&instance, translucent) {
                *material = next;
            }
        }
    }
    *previous = translucent;
}

fn upload_ground(
    frame: Res<FogUniforms>,
    mut buffer: ResMut<GroundBuffer>,
    mut instances: ResMut<GroundInstanceTexture>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    if buffer.0.buffer().is_none() || buffer.0.get() != &*frame {
        buffer.0.set(*frame);
        buffer.0.write_buffer(&device, &queue);
    }
    instances.upload(&device, &queue);
}

pub(crate) fn sync_horizon_fade(
    state: Res<MapStateResource>,
    atlas: Res<DrapeAtlas>,
    mut frame: ResMut<FogUniforms>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_horizon_fade");
    let state = &state.0;
    let fog = state.computed_fog();
    let light = state.hillshade().unwrap_or_default();
    let eye = state.camera().eye_offset();
    let translucency = state.ground_translucency();

    let origin = state.scene_world_origin();
    let high = origin.as_vec3();
    frame.set_if_neq(FogUniforms {
        origin: high.extend(0.0),
        origin_low: (origin - high.as_dvec3()).as_vec3().extend(0.0),
        eye_pos: Vec4::new(eye.x as f32, eye.y as f32, clamped_eye_z(state), 0.0),
        fog_params: Vec4::new(
            fog.fog_start,
            fog.fog_end,
            fog.fog_density,
            fog.theme_darkness,
        ),
        fog_color: Vec4::from_array(fog.fog_color),
        loading_color: Vec4::from_array(state.placeholder_style().background_color),
        hillshade_highlight: Vec4::from_array(light.highlight_color),
        hillshade_shadow: Vec4::from_array(light.shadow_color),
        hillshade_accent: Vec4::from_array(light.accent_color),
        hillshade_light: Vec4::new(
            light.illumination_direction,
            light.illumination_altitude,
            light.exaggeration,
            light.opacity,
        ),
        ground_translucency: Vec4::from_array(rustial_engine::GroundTranslucency::shader_params(
            translucency,
        )),
        drape_bounds: atlas.world_bounds,
        drape_options: Vec4::new(if atlas.active { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0),
    });
}
