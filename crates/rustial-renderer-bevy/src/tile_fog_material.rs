//! Custom Bevy material for per-pixel horizon fog on tile quads.
//!
//! [`TileFogMaterial`] replaces `StandardMaterial` for tile entities.
//! Materials own textures only. Ground shaders share a frame uniform and
//! index a separate instance buffer via Bevy's mesh tag.
//!
//! This eliminates the visible per-tile fade boundaries that occur
//! when fog is applied by modifying `base_color.alpha` uniformly
//! across each tile quad.

use bevy::ecs::system::{lifetimeless::SRes, SystemParamItem};
use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::{
    AsBindGroup, AsBindGroupError, BindGroupBuilder, BindGroupLayout, BindGroupLayoutEntry,
    BindingType, BufferBindingType, BufferSize, SamplerBindingType, ShaderStages, ShaderType,
    TextureSampleType, TextureViewDimension, UniformBuffer, UnpreparedBindingResource,
};
use bevy::render::renderer::RenderDevice;
use bevy::render::storage::ShaderBuffer;
use bevy::render::texture::GpuImage;
use bevy::shader::ShaderRef;
use bytemuck::{Pod, Zeroable};

const OPAQUE_FADE_THRESHOLD: f32 = 0.999;

/// Transparent-phase sort bias for translucent ground.
///
/// Bevy sorts `Transparent3d` items ascending by view-space depth plus
/// `depth_bias`, so a large negative bias draws the ground before every
/// other blended item (vector overlays, hillshade, labels) regardless of
/// camera distance. It only affects ordering; pipeline depth bias stays 0.
const TRANSLUCENT_GROUND_SORT_BIAS: f32 = -1.0e8;

/// GPU-side fog uniform block.
///
/// Layout matches the WGSL `TileFogUniforms` struct exactly:
/// consecutive `vec4<f32>` values shared by all ground draws.
#[derive(Resource, Debug, Clone, Copy, PartialEq, ShaderType)]
pub struct FogUniforms {
    /// Background / clear colour (linear sRGB, RGBA).
    pub fog_color: Vec4,
    /// Camera eye world-space position (xyz, w unused).
    pub eye_pos: Vec4,
    /// Fog parameters: `(start, end, density, theme_darkness)`.
    pub fog_params: Vec4,
    /// Loading-placeholder color used before imagery is uploaded.
    pub loading_color: Vec4,
    /// Hillshade highlight colour.
    pub hillshade_highlight: Vec4,
    /// Hillshade shadow colour.
    pub hillshade_shadow: Vec4,
    /// Hillshade accent colour.
    pub hillshade_accent: Vec4,
    /// `(illumination_direction_rad, illumination_altitude_rad, exaggeration, opacity)`.
    pub hillshade_light: Vec4,
    /// `(front_opacity, back_opacity, enabled, 0)` from
    /// [`GroundTranslucency::shader_params`](rustial_engine::GroundTranslucency::shader_params).
    pub ground_translucency: Vec4,
    pub drape_bounds: Vec4,
    pub drape_options: Vec4,
    pub origin: Vec4,
    pub origin_low: Vec4,
}

impl Default for FogUniforms {
    fn default() -> Self {
        Self {
            fog_color: Vec4::ONE,
            eye_pos: Vec4::ZERO,
            fog_params: Vec4::new(0.0, 1.0, 0.0, 0.0),
            loading_color: Vec4::new(0.9, 0.9, 0.9, 1.0),
            hillshade_highlight: Vec4::ONE,
            hillshade_shadow: Vec4::new(0.0, 0.0, 0.0, 1.0),
            hillshade_accent: Vec4::new(0.42, 0.48, 0.42, 1.0),
            hillshade_light: Vec4::new(335.0f32.to_radians(), 45.0f32.to_radians(), 1.0, 0.0),
            ground_translucency: Vec4::from_array(
                rustial_engine::GroundTranslucency::shader_params(None),
            ),
            drape_bounds: Vec4::ZERO,
            drape_options: Vec4::ZERO,
            origin: Vec4::ZERO,
            origin_low: Vec4::ZERO,
        }
    }
}

#[derive(Component, Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[require(MeshTag)]
#[repr(C)]
pub struct GroundInstance {
    pub terrain: TerrainParams,
    pub texture_region: Vec4,
    pub fade_opacity: f32,
    pub has_texture: f32,
    pub opaque: f32,
    pub _pad: f32,
}

impl Default for GroundInstance {
    fn default() -> Self {
        Self {
            terrain: TerrainParams::default(),
            texture_region: Vec4::new(0.0, 0.0, 1.0, 1.0),
            fade_opacity: 1.0,
            has_texture: 0.0,
            opaque: 0.0,
            _pad: 0.0,
        }
    }
}

/// Split projected corners retain sub-metre precision without recomputing
/// every instance when the camera-relative origin moves.
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct TerrainParams {
    pub bounds: Vec4,
    pub bounds_low: Vec4,
    /// `(exaggeration, skirt_depth_meters, scene_floor_z, max_elev)`.
    pub elev_params: Vec4,
    /// `(u_min, v_min, u_max, v_max)` in the source DEM texture.
    pub elev_region: Vec4,
    /// `.x = 1.0` when GPU terrain displacement is enabled for this mesh.
    /// `.y` packs a 4-bit skirt mask (bit0 = north, bit1 = south,
    ///   bit2 = west, bit3 = east); a bit set means "draw the skirt at
    ///   this edge".  Bits clear suppress whole-edge skirts; until the
    ///   renderer has per-span skirt masks, the Bevy terrain sync keeps
    ///   these bits clear to avoid exposed wall panels at partial LOD edges.
    pub options: Vec4,
}

#[derive(Resource, Default)]
pub struct GroundBuffer(pub UniformBuffer<FogUniforms>);

#[derive(Resource, Clone)]
pub struct GroundInstances(pub Handle<ShaderBuffer>);

#[derive(Resource, Default)]
pub struct GroundAtlas(pub Handle<Image>);

pub trait GroundTextures: AsBindGroup + TypePath + Send + Sync + 'static {
    const DRAPED: bool;
}

/// Bevy selects the depth-writing and sorting paths at material preparation.
/// Each phase carries only the textures; fades within a phase are instance data.
#[derive(Asset, TypePath, Debug, Clone)]
pub enum GroundMaterial<T: GroundTextures> {
    Opaque(T),
    Blend(T),
    Translucent(T),
}

impl<T: GroundTextures + Default> Default for GroundMaterial<T> {
    fn default() -> Self {
        Self::Blend(T::default())
    }
}

impl<T: GroundTextures> std::ops::Deref for GroundMaterial<T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Self::Opaque(t) | Self::Blend(t) | Self::Translucent(t) => t,
        }
    }
}

impl<T: GroundTextures> std::ops::DerefMut for GroundMaterial<T> {
    fn deref_mut(&mut self) -> &mut T {
        match self {
            Self::Opaque(t) | Self::Blend(t) | Self::Translucent(t) => t,
        }
    }
}

impl<T: GroundTextures> AsBindGroup for GroundMaterial<T> {
    type Data = T::Data;
    type Param = (
        T::Param,
        SRes<GroundBuffer>,
        SRes<GroundInstances>,
        SRes<GroundAtlas>,
        SRes<RenderAssets<GpuImage>>,
    );

    fn label() -> &'static str {
        T::label()
    }

    fn bind_group_data(&self) -> Self::Data {
        T::bind_group_data(self)
    }

    fn bind_group_layout_entries(device: &RenderDevice, force: bool) -> Vec<BindGroupLayoutEntry> {
        let mut entries = T::bind_group_layout_entries(device, force);
        entries.push(BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: Some(FogUniforms::min_size()),
            },
            count: None,
        });
        entries.push(BindGroupLayoutEntry {
            binding: 3,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: BufferSize::new(size_of::<GroundInstance>() as u64),
            },
            count: None,
        });
        if T::DRAPED {
            entries.extend([
                BindGroupLayoutEntry {
                    binding: 6,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 7,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ]);
        }
        entries
    }

    fn build_bind_group(
        &self,
        layout: &BindGroupLayout,
        device: &RenderDevice,
        param: &mut SystemParamItem<'_, '_, Self::Param>,
        force: bool,
        output: &mut BindGroupBuilder,
    ) -> Result<(), AsBindGroupError> {
        let (textures, frame, instances, atlas, images) = param;
        T::build_bind_group(self, layout, device, textures, force, output)?;
        let Some(buffer) = frame.0.buffer() else {
            return Err(AsBindGroupError::RetryNextUpdate);
        };
        let bindings = &mut output.binding_resources.0;
        bindings.push((0, UnpreparedBindingResource::Buffer(buffer.clone())));
        bindings.push((
            3,
            UnpreparedBindingResource::ShaderBuffer(instances.0.clone()),
        ));
        if T::DRAPED {
            let image = images
                .get(&atlas.0)
                .ok_or(AsBindGroupError::RetryNextUpdate)?;
            bindings.push((
                6,
                UnpreparedBindingResource::TextureView(
                    TextureViewDimension::D2,
                    image.texture_view.clone(),
                ),
            ));
            bindings.push((
                7,
                UnpreparedBindingResource::Sampler(
                    SamplerBindingType::Filtering,
                    image.sampler.clone(),
                ),
            ));
        }
        Ok(())
    }
}

pub type TileFogMaterial = GroundMaterial<TileBindings>;

impl TileFogMaterial {
    pub fn phase_change(&self, instance: &GroundInstance, translucent: bool) -> Option<Self> {
        let opaque = instance.opaque > 0.5 && instance.fade_opacity >= OPAQUE_FADE_THRESHOLD;
        match (translucent, opaque, self) {
            (true, _, Self::Translucent(_))
            | (false, true, Self::Opaque(_))
            | (false, false, Self::Blend(_)) => None,
            (true, _, _) => Some(Self::Translucent((**self).clone())),
            (false, true, _) => Some(Self::Opaque((**self).clone())),
            (false, false, _) => Some(Self::Blend((**self).clone())),
        }
    }
}

impl GroundTextures for TileBindings {
    const DRAPED: bool = true;
}

/// Per-pixel fog material for map tile quads and shared-grid terrain.
#[derive(AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct TileBindings {
    /// Tile imagery (assigned after decode by `upload_textures`).
    #[texture(1)]
    #[sampler(2)]
    pub tile_texture: Option<Handle<Image>>,

    /// GPU height texture used by the shared-grid terrain path.
    #[texture(
        5,
        sample_type = "float",
        filterable = false,
        visibility(vertex, fragment)
    )]
    pub height_texture: Handle<Image>,
}

impl Material for TileFogMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/tile_fog.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/tile_fog.wesl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        // Fully faded raster tiles are visually opaque and must write depth.
        // Keeping them in Bevy's transparent phase lets camera-distance sorting
        // reorder basemap tiles over flat vector overlays as yaw/pitch changes.
        if matches!(self, Self::Opaque(_)) {
            AlphaMode::Opaque
        } else {
            AlphaMode::Blend
        }
    }

    fn depth_bias(&self) -> f32 {
        if matches!(self, Self::Translucent(_)) {
            TRANSLUCENT_GROUND_SORT_BIAS
        } else {
            0.0
        }
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _pipeline: &bevy::pbr::MaterialPipeline,
        descriptor: &mut bevy::render::render_resource::RenderPipelineDescriptor,
        _layout: &bevy::mesh::MeshVertexBufferLayoutRef,
        _key: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), bevy::render::render_resource::SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_material_uses_opaque_depth_writing_path() {
        let mut instance = GroundInstance::default();
        instance.terrain.options.x = 1.0;
        instance.opaque = 1.0;
        let material = TileFogMaterial::default()
            .phase_change(&instance, false)
            .unwrap();

        assert_eq!(material.alpha_mode(), AlphaMode::Opaque);
    }

    #[test]
    fn flat_tile_material_keeps_blended_fade_path() {
        let material = TileFogMaterial::default();

        assert_eq!(material.alpha_mode(), AlphaMode::Blend);
    }

    #[test]
    fn fully_faded_textured_flat_tile_uses_opaque_depth_path() {
        let instance = GroundInstance {
            opaque: 1.0,
            has_texture: 1.0,
            ..default()
        };
        let material = TileFogMaterial::default()
            .phase_change(&instance, false)
            .unwrap();

        assert_eq!(material.alpha_mode(), AlphaMode::Opaque);
    }

    #[test]
    fn fading_textured_flat_tile_keeps_blended_path() {
        let instance = GroundInstance {
            opaque: 1.0,
            has_texture: 1.0,
            fade_opacity: 0.5,
            ..default()
        };
        let material = TileFogMaterial::Opaque(default())
            .phase_change(&instance, false)
            .unwrap();

        assert_eq!(material.alpha_mode(), AlphaMode::Blend);
    }

    #[test]
    fn translucent_ground_blends_and_sorts_before_overlays() {
        let instance = GroundInstance {
            opaque: 1.0,
            ..default()
        };
        let material = TileFogMaterial::default()
            .phase_change(&instance, true)
            .unwrap();

        assert_eq!(material.alpha_mode(), AlphaMode::Blend);
        assert!(material.depth_bias() < 0.0);
    }
}
