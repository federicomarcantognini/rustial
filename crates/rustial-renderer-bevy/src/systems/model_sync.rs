// ---------------------------------------------------------------------------
//! # Prepared model draw sync
//!
//! Mirrors [`MapState::model_draws`](rustial_engine::MapState::model_draws)
//! into Bevy entities. The engine owns scene traversal, placement,
//! projection, terrain altitude resolution, and camera-relative transform
//! preparation; this adapter only uploads immutable geometry and material
//! assets and mirrors the resulting primitive draws.
//!
//! There is exactly one entity per prepared draw. Meshes, materials, and
//! decoded images are cached per immutable [`ModelAsset`](rustial_engine::ModelAsset)
//! identity and then by the engine IDs within that asset.
// ---------------------------------------------------------------------------

use crate::components::ModelEntity;
use crate::plugin::MapStateResource;
use crate::systems::frame_change_detection::FrameChangeDetection;
use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology, UvChannel};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use rustial_engine::{
    AlphaMode as EngineAlphaMode, ModelAsset, ModelAssetIdentity, ModelGeometryId, ModelImageId,
    ModelMaterialId, ModelTexture, PbrMaterial, PreparedModelDraw,
};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ModelImageColorSpace {
    Srgb,
    Linear,
}

struct CachedModelAsset {
    source: ModelAsset,
    meshes: HashMap<(ModelGeometryId, usize), Handle<Mesh>>,
    materials: HashMap<ModelMaterialId, Handle<StandardMaterial>>,
    images: HashMap<(ModelImageId, ModelImageColorSpace), Handle<Image>>,
}

impl CachedModelAsset {
    fn new(source: ModelAsset) -> Self {
        Self {
            source,
            meshes: HashMap::new(),
            materials: HashMap::new(),
            images: HashMap::new(),
        }
    }
}

/// Bevy assets uploaded for the engine's immutable model assets.
///
/// The cached source handle keeps every keyed allocation alive, so the exact
/// pointer identity cannot be reused while its renderer cache entry exists.
#[derive(Resource, Default)]
pub struct CachedModelAssets {
    assets: HashMap<ModelAssetIdentity, CachedModelAsset>,
}

/// Mirror engine-prepared primitive draws into the Bevy ECS.
#[allow(clippy::too_many_arguments)]
pub fn sync_models(
    mut commands: Commands,
    state: Res<MapStateResource>,
    mut existing: Query<(
        Entity,
        &mut ModelEntity,
        &mut Transform,
        &mut Mesh3d,
        &mut MeshMaterial3d<StandardMaterial>,
    )>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut cache: ResMut<CachedModelAssets>,
    detection: Res<FrameChangeDetection>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_models");
    if !detection.changed() {
        return;
    }

    let draws = state.0.model_draws();
    if draws.is_empty() {
        for (entity, _, _, _, _) in existing.iter_mut() {
            commands.entity(entity).despawn();
        }
        return;
    }

    let mut entities_by_draw = HashMap::new();
    for (entity, marker, _, _, _) in existing.iter_mut() {
        entities_by_draw.insert(marker.draw_index, entity);
    }

    for (draw_index, draw) in draws.iter().enumerate() {
        let marker = marker_for_draw(draw_index, draw);
        let transform = Transform::from_matrix(draw.transform);
        let material_id = draw.primitive().material;
        let identity = draw.asset.identity();
        let mesh_key = (draw.geometry, draw.primitive);

        if let Some(entity) = entities_by_draw.remove(&draw_index) {
            let Ok((_, mut current_marker, mut current_transform, mut mesh, mut material)) =
                existing.get_mut(entity)
            else {
                continue;
            };

            let mesh_changed = current_marker.asset_identity != identity
                || current_marker.geometry != draw.geometry
                || current_marker.primitive != draw.primitive;
            let material_changed =
                current_marker.asset_identity != identity || current_marker.material != material_id;

            if mesh_changed {
                mesh.0 = cached_mesh_handle(&mut cache, &mut meshes, draw, mesh_key);
            }
            if material_changed {
                material.0 = cached_material_handle(
                    &mut cache,
                    &mut materials,
                    &mut images,
                    draw,
                    material_id,
                );
            }
            if current_marker.transform != draw.transform {
                *current_transform = transform;
            }
            if mesh_changed
                || material_changed
                || current_marker.placement != marker.placement
                || current_marker.scene != marker.scene
                || current_marker.transform != marker.transform
            {
                *current_marker = marker;
            }
            continue;
        }

        let mesh_handle = cached_mesh_handle(&mut cache, &mut meshes, draw, mesh_key);
        let material_handle =
            cached_material_handle(&mut cache, &mut materials, &mut images, draw, material_id);
        commands.spawn((
            Mesh3d(mesh_handle),
            MeshMaterial3d(material_handle),
            transform,
            Visibility::default(),
            marker,
        ));
    }

    for entity in entities_by_draw.into_values() {
        commands.entity(entity).despawn();
    }
}

/// Reapply exact affine engine transforms after Bevy transform propagation.
///
/// A Bevy [`Transform`] stores translation, rotation, and scale and therefore
/// cannot represent a matrix containing shear. The engine's prepared draw is
/// authoritative, so overwrite the render-facing [`GlobalTransform`] with it
/// after Bevy has propagated the decomposed compatibility transform.
pub fn finalize_model_transforms(mut draws: Query<(&ModelEntity, &mut GlobalTransform)>) {
    for (marker, mut global) in &mut draws {
        let exact = GlobalTransform::from(marker.transform);
        if *global != exact {
            *global = exact;
        }
    }
}

fn marker_for_draw(draw_index: usize, draw: &PreparedModelDraw) -> ModelEntity {
    ModelEntity {
        draw_index,
        asset_identity: draw.asset.identity(),
        placement: draw.placement,
        scene: draw.scene,
        geometry: draw.geometry,
        primitive: draw.primitive,
        material: draw.primitive().material,
        transform: draw.transform,
    }
}

fn cached_mesh_handle(
    cache: &mut CachedModelAssets,
    meshes: &mut Assets<Mesh>,
    draw: &PreparedModelDraw,
    key: (ModelGeometryId, usize),
) -> Handle<Mesh> {
    let identity = draw.asset.identity();
    let cached = cache
        .assets
        .entry(identity)
        .or_insert_with(|| CachedModelAsset::new(draw.asset.clone()));
    debug_assert!(cached.source.ptr_eq(&draw.asset));
    cached
        .meshes
        .entry(key)
        .or_insert_with(|| meshes.add(model_primitive_mesh(draw)))
        .clone()
}

fn cached_material_handle(
    cache: &mut CachedModelAssets,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
    draw: &PreparedModelDraw,
    material_id: ModelMaterialId,
) -> Handle<StandardMaterial> {
    let identity = draw.asset.identity();
    let cached = cache
        .assets
        .entry(identity)
        .or_insert_with(|| CachedModelAsset::new(draw.asset.clone()));
    debug_assert!(cached.source.ptr_eq(&draw.asset));
    if let Some(handle) = cached.materials.get(&material_id) {
        return handle.clone();
    }

    let material = &draw.asset.materials()[material_id.index()];
    let base = cached.texture_binding(
        material.base_color_texture,
        ModelImageColorSpace::Srgb,
        images,
    );
    let normal = cached.texture_binding(
        material.normal_texture,
        ModelImageColorSpace::Linear,
        images,
    );
    let metallic_roughness = cached.texture_binding(
        material.metallic_roughness_texture,
        ModelImageColorSpace::Linear,
        images,
    );
    let occlusion = cached.texture_binding(
        material.occlusion_texture,
        ModelImageColorSpace::Linear,
        images,
    );
    let emissive = cached.texture_binding(
        material.emissive_texture,
        ModelImageColorSpace::Srgb,
        images,
    );

    let handle = materials.add(pbr_to_standard_material(
        material,
        base,
        normal,
        metallic_roughness,
        occlusion,
        emissive,
    ));
    cached.materials.insert(material_id, handle.clone());
    handle
}

impl CachedModelAsset {
    fn texture_binding(
        &mut self,
        texture: Option<ModelTexture>,
        color_space: ModelImageColorSpace,
        images: &mut Assets<Image>,
    ) -> Option<(Handle<Image>, UvChannel)> {
        let texture = texture?;
        let channel = match texture.texcoord_set {
            0 => UvChannel::Uv0,
            1 => UvChannel::Uv1,
            unsupported => {
                log::warn!(
                    "model texture uses UV set {unsupported}, but Bevy StandardMaterial only supports UV0 and UV1"
                );
                return None;
            }
        };
        let key = (texture.image, color_space);
        if let Some(handle) = self.images.get(&key) {
            return Some((handle.clone(), channel));
        }

        let source = self.source.images()[texture.image.index()].clone();
        let format = match color_space {
            ModelImageColorSpace::Srgb => TextureFormat::Rgba8UnormSrgb,
            ModelImageColorSpace::Linear => TextureFormat::Rgba8Unorm,
        };
        let image = Image::new(
            Extent3d {
                width: source.width,
                height: source.height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            source.data.to_vec(),
            format,
            RenderAssetUsages::default(),
        );
        let handle = images.add(image);
        self.images.insert(key, handle.clone());
        Some((handle, channel))
    }
}

fn model_primitive_mesh(draw: &PreparedModelDraw) -> Mesh {
    let primitive = draw.primitive();
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, primitive.positions.clone());
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, primitive.normals.clone());

    if let Some(tangents) = &primitive.tangents {
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents.clone());
    }
    if let Some(uvs) = primitive.texcoords.first() {
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs.clone());
    }
    if let Some(uvs) = primitive.texcoords.get(1) {
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, uvs.clone());
    }
    if let Some(colors) = primitive.colors.first() {
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors.clone());
    }
    mesh.insert_indices(Indices::U32(primitive.indices.clone()));

    let normal_texture_uses_uv0 = draw
        .material()
        .normal_texture
        .is_some_and(|texture| texture.texcoord_set == 0);
    if primitive.tangents.is_none() && normal_texture_uses_uv0 {
        if let Err(error) = mesh.generate_tangents() {
            log::warn!("could not generate model tangents: {error}");
        }
    }

    mesh
}

type TextureBinding = Option<(Handle<Image>, UvChannel)>;

fn pbr_to_standard_material(
    material: &PbrMaterial,
    base_color_texture: TextureBinding,
    normal_map_texture: TextureBinding,
    metallic_roughness_texture: TextureBinding,
    occlusion_texture: TextureBinding,
    emissive_texture: TextureBinding,
) -> StandardMaterial {
    let [r, g, b, a] = material.base_color_factor;
    let [er, eg, eb] = material.emissive_factor;
    let mut output = StandardMaterial {
        base_color: Color::linear_rgba(r, g, b, a),
        metallic: material.metallic_factor,
        perceptual_roughness: material.roughness_factor,
        emissive: LinearRgba::new(
            er * material.emissive_strength,
            eg * material.emissive_strength,
            eb * material.emissive_strength,
            1.0,
        ),
        double_sided: material.double_sided,
        cull_mode: if material.double_sided {
            None
        } else {
            Some(bevy::render::render_resource::Face::Back)
        },
        alpha_mode: match material.alpha_mode {
            EngineAlphaMode::Opaque => AlphaMode::Opaque,
            EngineAlphaMode::Mask => AlphaMode::Mask(material.alpha_cutoff),
            EngineAlphaMode::Blend => AlphaMode::Blend,
        },
        ..Default::default()
    };

    if let Some((handle, channel)) = base_color_texture {
        output.base_color_texture = Some(handle);
        output.base_color_channel = channel;
    }
    if let Some((handle, channel)) = normal_map_texture {
        output.normal_map_texture = Some(handle);
        output.normal_map_channel = channel;
    }
    if let Some((handle, channel)) = metallic_roughness_texture {
        output.metallic_roughness_texture = Some(handle);
        output.metallic_roughness_channel = channel;
    }
    if let Some((handle, channel)) = occlusion_texture {
        output.occlusion_texture = Some(handle);
        output.occlusion_channel = channel;
    }
    if let Some((handle, channel)) = emissive_texture {
        output.emissive_texture = Some(handle);
        output.emissive_channel = channel;
    }

    output
}
