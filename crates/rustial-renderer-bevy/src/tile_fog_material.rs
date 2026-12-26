//! Custom Bevy material for per-pixel horizon fog on tile quads.
//!
//! [`TileFogMaterial`] replaces `StandardMaterial` for tile entities.
//! Materials own textures only. Ground shaders share a frame uniform and
//! index a shared instance texture via Bevy's mesh tag.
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
    BindingType, BufferBindingType, Extent3d, SamplerBindingType, ShaderStages, ShaderType,
    TexelCopyBufferLayout, Texture, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
    UniformBuffer, UnpreparedBindingResource,
};
use bevy::render::renderer::{RenderDevice, RenderQueue};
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

/// Ground instances per texture row. Must match `GROUND_INSTANCES_PER_ROW`
/// in `tile_fog.wesl` and `hillshade_overlay.wesl`.
pub const GROUND_INSTANCES_PER_ROW: u32 = 256;
const GROUND_INSTANCE_TEXELS: u32 = (size_of::<GroundInstance>() / 16) as u32;
const _: () =
    assert!(size_of::<GroundInstance>().is_multiple_of(16) && GROUND_INSTANCE_TEXELS == 7);

/// Ground instance rows, indexed by each ground mesh's [`MeshTag`].
#[derive(Resource, Debug, Clone, PartialEq)]
pub struct GroundInstances {
    pub rows: Vec<GroundInstance>,
    /// Allocated texture rows. Grows by powers of two and never shrinks, so
    /// streaming does not recreate the texture that ground bind groups hold.
    pub texture_rows: u32,
}

impl Default for GroundInstances {
    fn default() -> Self {
        Self {
            rows: vec![GroundInstance::default()],
            texture_rows: 1,
        }
    }
}

impl GroundInstances {
    /// Replaces the rows and returns whether the texture must grow.
    pub fn set_rows(&mut self, rows: impl IntoIterator<Item = GroundInstance>) -> bool {
        self.rows.clear();
        self.rows.extend(rows);
        let needed = (self.rows.len().max(1) as u32)
            .div_ceil(GROUND_INSTANCES_PER_ROW)
            .next_power_of_two();
        let grew = needed > self.texture_rows;
        self.texture_rows = self.texture_rows.max(needed);
        grew
    }
}

/// Render-world `Rgba32Float` texture holding [`GroundInstances`].
///
/// WebGL2 has no storage buffers and its 16 KiB uniform blocks cannot hold
/// every ground instance, so the shaders read rows with `textureLoad`.
#[derive(Resource, Default)]
pub struct GroundInstanceTexture {
    instances: GroundInstances,
    gpu: Option<(u32, Texture, TextureView)>,
    dirty: bool,
}

impl GroundInstanceTexture {
    pub(crate) fn extract(&mut self, source: &GroundInstances) {
        if self.instances != *source {
            self.instances.clone_from(source);
            self.dirty = true;
        }
    }

    pub(crate) fn upload(&mut self, device: &RenderDevice, queue: &RenderQueue) {
        let rows = self.instances.texture_rows;
        let width = GROUND_INSTANCES_PER_ROW * GROUND_INSTANCE_TEXELS;
        if self
            .gpu
            .as_ref()
            .is_none_or(|(allocated, ..)| *allocated != rows)
        {
            let texture = device.create_texture(&TextureDescriptor {
                label: Some("rustial_ground_instances"),
                size: Extent3d {
                    width,
                    height: rows,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba32Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&TextureViewDescriptor::default());
            self.gpu = Some((rows, texture, view));
            self.dirty = true;
        }
        if !self.dirty {
            return;
        }
        let (_, texture, _) = self.gpu.as_ref().expect("ground instance texture");
        let used_rows =
            (self.instances.rows.len().max(1) as u32).div_ceil(GROUND_INSTANCES_PER_ROW);
        let row_bytes = width * 16;
        let mut data = bytemuck::cast_slice::<_, u8>(&self.instances.rows).to_vec();
        data.resize((used_rows * row_bytes) as usize, 0);
        queue.write_texture(
            texture.as_image_copy(),
            &data,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(used_rows),
            },
            Extent3d {
                width,
                height: used_rows,
                depth_or_array_layers: 1,
            },
        );
        self.dirty = false;
    }

    fn view(&self) -> Option<&TextureView> {
        self.gpu.as_ref().map(|(_, _, view)| view)
    }
}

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
        SRes<GroundInstanceTexture>,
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
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: false },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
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
        let (Some(buffer), Some(instances)) = (frame.0.buffer(), instances.view()) else {
            return Err(AsBindGroupError::RetryNextUpdate);
        };
        let bindings = &mut output.binding_resources.0;
        bindings.push((0, UnpreparedBindingResource::Buffer(buffer.clone())));
        bindings.push((
            3,
            UnpreparedBindingResource::TextureView(TextureViewDimension::D2, instances.clone()),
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
