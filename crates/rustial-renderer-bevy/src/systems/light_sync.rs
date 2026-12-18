//! Synchronise engine lighting configuration to Bevy light entities.

use bevy::light::{
    CascadeShadowConfig, CascadeShadowConfigBuilder, DirectionalLightShadowMap, GlobalAmbientLight,
};
use bevy::prelude::*;

use crate::MapStateResource;

const AMBIENT_REFERENCE_BRIGHTNESS_CD_M2: f32 = 800.0;
const SUN_REFERENCE_ILLUMINANCE_LUX: f32 = 2_400.0;

/// Marker component for Rustial's sun light.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct RustialDirectionalLight;

/// Marker component for a Rustial-configured fill light.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct RustialFillLight {
    /// Index in [`LightConfig::fills`](rustial_engine::LightConfig::fills).
    pub index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ShadowSyncValues {
    cascade_count: u32,
    map_resolution: u32,
    normal_offset: f32,
    maximum_distance_m: f32,
}

/// Last values applied to Bevy. Host edits to the light entities are preserved
/// until the engine's corresponding configuration changes.
#[derive(Resource, Default)]
pub struct LightSyncState {
    lighting: Option<rustial_engine::ComputedLighting>,
    shadow: Option<ShadowSyncValues>,
}

/// Synchronise engine lighting to Bevy light entities only when its values change.
pub fn sync_lights(
    mut commands: Commands,
    map: Res<MapStateResource>,
    mut ambient: ResMut<GlobalAmbientLight>,
    mut shadow_map: Option<ResMut<DirectionalLightShadowMap>>,
    mut state: ResMut<LightSyncState>,
    mut q_sun: Query<
        (
            Entity,
            &mut DirectionalLight,
            &mut Transform,
            &mut CascadeShadowConfig,
        ),
        With<RustialDirectionalLight>,
    >,
    mut q_fills: Query<
        (
            Entity,
            &RustialFillLight,
            &mut DirectionalLight,
            &mut Transform,
        ),
        Without<RustialDirectionalLight>,
    >,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_lights");
    let lighting = map.0.computed_lighting().clone();
    let computed_shadow = map.0.computed_shadow();
    let shadow = ShadowSyncValues {
        cascade_count: computed_shadow.cascade_count.clamp(1, 4),
        map_resolution: computed_shadow.map_resolution.max(256),
        normal_offset: computed_shadow.normal_offset.max(0.0),
        maximum_distance_m: if computed_shadow.maximum_distance_m.is_finite() {
            computed_shadow.maximum_distance_m.max(1.0)
        } else {
            10_000.0
        },
    };

    let has_sun = q_sun.iter().next().is_some();
    let fills_are_complete = {
        let mut indices: Vec<_> = q_fills
            .iter()
            .map(|(_, marker, _, _)| marker.index)
            .collect();
        indices.sort_unstable();
        indices == (0..lighting.fills.len()).collect::<Vec<_>>()
    };
    if state.lighting.as_ref() == Some(&lighting)
        && state.shadow == Some(shadow)
        && has_sun
        && fills_are_complete
    {
        return;
    }

    ambient.color = Color::linear_rgb(
        lighting.ambient_color[0],
        lighting.ambient_color[1],
        lighting.ambient_color[2],
    );
    // The style intensity is a multiplier; defaults map to 400 cd/m² ambient
    // and 1,200 lux direct light, preserving visible shaded faces without clipping.
    ambient.brightness = AMBIENT_REFERENCE_BRIGHTNESS_CD_M2 * lighting.lighting_enabled;

    let sun_direction = if map.0.computed_sky().sky_enabled > 0.5 {
        map.0.computed_sky().sun_direction
    } else {
        lighting.directional_dir
    };
    let (sun_color, sun_illuminance, sun_rotation) = bevy_light_values(
        lighting.directional_base_color,
        sun_direction,
        lighting.lighting_enabled,
        SUN_REFERENCE_ILLUMINANCE_LUX,
        lighting.directional_intensity,
    );
    let cascade_count = shadow.cascade_count as usize;
    let maximum_distance = shadow.maximum_distance_m;
    let cascades = CascadeShadowConfigBuilder {
        num_cascades: cascade_count,
        minimum_distance: 0.1,
        maximum_distance,
        first_cascade_far_bound: if cascade_count == 1 {
            maximum_distance
        } else {
            (maximum_distance / 10.0).clamp(0.2, maximum_distance * 0.9)
        },
        overlap_proportion: 0.1,
    }
    .build();

    if let Some(ref mut shadow_map) = shadow_map {
        let resolution = shadow.map_resolution.clamp(256, 16_384).next_power_of_two();
        if shadow_map.size != resolution as usize {
            shadow_map.size = resolution as usize;
        }
    }

    let mut sun_entities = q_sun.iter_mut();
    if let Some((_entity, mut light, mut transform, mut cascade_config)) = sun_entities.next() {
        light.color = sun_color;
        light.illuminance = sun_illuminance;
        light.shadow_maps_enabled = lighting.shadows_enabled && computed_shadow.intensity > 0.0;
        light.shadow_normal_bias = shadow.normal_offset;
        transform.rotation = sun_rotation;
        *cascade_config = cascades.clone();
        for (duplicate, _, _, _) in sun_entities {
            commands.entity(duplicate).despawn();
        }
    } else {
        commands.spawn((
            DirectionalLight {
                color: sun_color,
                illuminance: sun_illuminance,
                shadow_maps_enabled: lighting.shadows_enabled && computed_shadow.intensity > 0.0,
                shadow_normal_bias: shadow.normal_offset,
                ..Default::default()
            },
            Transform::from_rotation(sun_rotation),
            cascades,
            RustialDirectionalLight,
        ));
    }

    let desired_fill_count = lighting.fills.len();
    let mut seen_fill_indices = std::collections::HashSet::new();
    for (entity, marker, mut light, mut transform) in &mut q_fills {
        if marker.index >= desired_fill_count || !seen_fill_indices.insert(marker.index) {
            commands.entity(entity).despawn();
            continue;
        }
        let fill = lighting.fills[marker.index];
        let (color, illuminance, rotation) = bevy_light_values(
            fill.base_color,
            fill.direction,
            lighting.lighting_enabled,
            SUN_REFERENCE_ILLUMINANCE_LUX,
            fill.intensity,
        );
        light.color = color;
        light.illuminance = illuminance;
        light.shadow_maps_enabled = fill.cast_shadows;
        light.shadow_normal_bias = shadow.normal_offset;
        transform.rotation = rotation;
    }

    for (index, fill) in lighting.fills.iter().enumerate() {
        if seen_fill_indices.contains(&index) {
            continue;
        }
        let (color, illuminance, rotation) = bevy_light_values(
            fill.base_color,
            fill.direction,
            lighting.lighting_enabled,
            SUN_REFERENCE_ILLUMINANCE_LUX,
            fill.intensity,
        );
        commands.spawn((
            DirectionalLight {
                color,
                illuminance,
                shadow_maps_enabled: fill.cast_shadows,
                shadow_normal_bias: shadow.normal_offset,
                ..Default::default()
            },
            Transform::from_rotation(rotation),
            RustialFillLight { index },
        ));
    }

    state.lighting = Some(lighting);
    state.shadow = Some(shadow);
}

fn bevy_light_values(
    color: [f32; 3],
    direction: [f32; 3],
    enabled: f32,
    reference_illuminance_lux: f32,
    intensity: f32,
) -> (Color, f32, Quat) {
    let color = Color::linear_rgb(color[0], color[1], color[2]);
    let dir = Vec3::from_array(direction);
    let incoming = -dir;
    let rotation = if incoming.length_squared() > 1e-6 {
        Transform::default().looking_to(incoming, Vec3::Z).rotation
    } else {
        Quat::IDENTITY
    };
    (
        color,
        reference_illuminance_lux * enabled * intensity,
        rotation,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ecs::system::RunSystemOnce;

    #[test]
    fn sync_uses_photometric_defaults_and_preserves_host_edits_until_config_changes() {
        let mut app = App::new();
        app.init_resource::<GlobalAmbientLight>();
        app.init_resource::<DirectionalLightShadowMap>();
        app.init_resource::<LightSyncState>();
        let mut map = rustial_engine::MapState::new();
        let mut config = rustial_engine::LightConfig::default();
        config.directional.cast_shadows = true;
        config.shadow.cascade_count = 2;
        config.shadow.maximum_distance_m = 300.0;
        config.fills.push(rustial_engine::DirectionalLight {
            direction: [40.0, 20.0],
            ..Default::default()
        });
        map.set_lights(Some(config));
        map.update();
        app.insert_resource(MapStateResource::new(map));

        app.world_mut()
            .run_system_once(sync_lights)
            .expect("initial light sync");
        let sun = {
            let world = app.world_mut();
            *world
                .query_filtered::<&DirectionalLight, With<RustialDirectionalLight>>()
                .single(world)
                .expect("Rustial sun")
        };
        assert!((sun.illuminance - 1_200.0).abs() < 0.01);
        assert!(sun.shadow_maps_enabled);
        let cascade_config = {
            let world = app.world_mut();
            world
                .query_filtered::<&CascadeShadowConfig, With<RustialDirectionalLight>>()
                .single(world)
                .expect("sun cascades")
                .clone()
        };
        assert_eq!(cascade_config.bounds.len(), 2);
        assert!((cascade_config.bounds[1] - 300.0).abs() < 0.01);
        assert_eq!(
            app.world().resource::<DirectionalLightShadowMap>().size,
            2048
        );
        let fill = {
            let world = app.world_mut();
            world
                .query_filtered::<&RustialFillLight, With<DirectionalLight>>()
                .single(world)
                .expect("fill light")
                .index
        };
        assert_eq!(fill, 0);
        let ambient = app.world().resource::<GlobalAmbientLight>();
        let configured_ambient = app
            .world()
            .resource::<MapStateResource>()
            .computed_lighting()
            .ambient_color[0];
        assert!((ambient.brightness * configured_ambient - 400.0).abs() < 0.01);

        {
            let mut ambient = app.world_mut().resource_mut::<GlobalAmbientLight>();
            ambient.brightness = 123.0;
        }
        app.world_mut()
            .run_system_once(sync_lights)
            .expect("unchanged light sync");
        assert_eq!(
            app.world().resource::<GlobalAmbientLight>().brightness,
            123.0
        );

        {
            let mut map = app.world_mut().resource_mut::<MapStateResource>();
            let mut config = map.lights().cloned().expect("light config");
            config.directional.intensity = 0.25;
            map.set_lights(Some(config));
            map.update();
        }
        app.world_mut()
            .run_system_once(sync_lights)
            .expect("changed light sync");
        let sun = {
            let world = app.world_mut();
            *world
                .query_filtered::<&DirectionalLight, With<RustialDirectionalLight>>()
                .single(world)
                .expect("updated Rustial sun")
        };
        assert!(
            (sun.illuminance - 600.0).abs() < 0.01,
            "expected 600 lux after config change, got {} lux",
            sun.illuminance
        );
        assert_eq!(
            app.world().resource::<GlobalAmbientLight>().brightness,
            AMBIENT_REFERENCE_BRIGHTNESS_CD_M2
        );
    }
}
