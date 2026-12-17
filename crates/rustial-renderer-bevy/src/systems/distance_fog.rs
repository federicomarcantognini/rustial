//! One frame uniform shared by flat tiles, terrain and hillshade.

use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::storage::ShaderBuffer;
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};

use crate::drape::DrapeAtlas;
use crate::plugin::MapStateResource;
use crate::systems::camera_sync::clamped_eye_z;
use crate::tile_fog_material::{
    FogUniforms, GroundAtlas, GroundBuffer, GroundInstance, GroundInstances, TileFogMaterial,
};

pub(crate) fn register(app: &mut App) {
    let instances = GroundInstances(
        app.world_mut()
            .resource_mut::<Assets<ShaderBuffer>>()
            .add(ShaderBuffer::from(vec![GroundInstance::default()])),
    );
    app.insert_resource(instances.clone()).add_systems(
        PostUpdate,
        sync_instances
            .after(super::texture_upload::upload_textures)
            .before(bevy::asset::AssetEventSystems),
    );
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .insert_resource(instances)
            .init_resource::<GroundAtlas>()
            .init_resource::<FogUniforms>()
            .add_systems(RenderStartup, |mut commands: Commands| {
                commands.insert_resource(GroundBuffer::default());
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
) {
    frame.set_if_neq(**source);
    if texture.0 != atlas.texture {
        texture.0 = atlas.texture.clone();
    }
}

// Publish tags and their rows together, after texture selection and before
// asset extraction. Grow geometrically so streaming doesn't churn bind groups.
fn sync_instances(
    changed: Query<(), Changed<GroundInstance>>,
    mut meshes: Query<(&GroundInstance, &mut MeshTag)>,
    instances: Res<GroundInstances>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
) {
    if changed.is_empty() {
        return;
    }
    let mut buffer = buffers
        .get_mut(&instances.0)
        .expect("ground instance buffer");
    let capacity = buffer.buffer_size();
    buffer.clear();
    buffer.extend(
        meshes
            .iter_mut()
            .enumerate()
            .map(|(i, (instance, mut tag))| {
                tag.set_if_neq(MeshTag::with_type::<GroundInstance>(i as u32));
                *instance
            }),
    );
    let stride = size_of::<GroundInstance>() as u64;
    let count = buffer.buffer_size() / stride;
    buffer.resize_buffer(capacity.max(count.next_power_of_two() * stride));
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
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    if buffer.0.buffer().is_none() || buffer.0.get() != &*frame {
        buffer.0.set(*frame);
        buffer.0.write_buffer(&device, &queue);
    }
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
