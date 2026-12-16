//! Custom Bevy material for per-pixel horizon fog on tile quads.
//!
//! [`TileFogMaterial`] replaces `StandardMaterial` for tile entities.
//! It carries fog uniforms (eye position, fog start/end, density, fog
//! colour) and a tile texture, applying the fog ramp per-fragment in
//! the GPU shader -- identical to the WGPU renderer's `tile.wgsl`.
//!
//! This eliminates the visible per-tile fade boundaries that occur
//! when fog is applied by modifying `base_color.alpha` uniformly
//! across each tile quad.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;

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
/// nine consecutive `vec4<f32>` values (144 bytes, 16-byte aligned).
#[derive(Debug, Clone, Copy, ShaderType)]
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
}

impl FogUniforms {
    /// Whether the ground surface is rendered translucently.
    pub fn ground_translucent(&self) -> bool {
        self.ground_translucency.z > 0.5
    }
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
        }
    }
}

/// Per-material render flags.
#[derive(Debug, Clone, Copy, ShaderType)]
pub struct MaterialFlags {
    /// 1.0 when `tile_texture` is a real map texture, 0.0 otherwise.
    pub has_texture: f32,
    /// Per-tile fade-in opacity (0.0 = transparent, 1.0 = fully opaque).
    ///
    /// Set by the texture upload system from [`VisibleTile::fade_opacity`].
    pub fade_opacity: f32,
    /// Padding to 16-byte alignment for uniform buffers.
    pub _pad: Vec2,
    /// `(u_min, v_min, u_max, v_max)` in the bound tile texture.
    pub texture_region: Vec4,
}

impl Default for MaterialFlags {
    fn default() -> Self {
        Self {
            has_texture: 0.0,
            fade_opacity: 1.0,
            _pad: Vec2::ZERO,
            texture_region: Vec4::new(0.0, 0.0, 1.0, 1.0),
        }
    }
}

/// Per-material terrain reconstruction uniforms.
#[derive(Debug, Clone, Copy, ShaderType)]
pub struct TerrainUniforms {
    /// `(nw_x, nw_y, se_x, se_y)` planar-projected tile corners, expressed
    /// in scene-relative meters (i.e. already pre-subtracted by the active
    /// camera origin).  Pre-subtracting on the CPU in `f64` and then
    /// downcasting keeps vertex math precise even at high mercator
    /// latitudes where absolute world coordinates are millions of meters
    /// and would otherwise quantise to ~1 m steps in `f32`, producing
    /// visible vertical shake during camera animation.
    pub local_bounds: Vec4,
    /// `(scene_origin_x, scene_origin_y, scene_origin_z, projection_kind)`.
    pub scene_origin: Vec4,
    /// `(exaggeration, skirt_depth_meters, scene_floor_z, max_elev)`.
    pub elev_params: Vec4,
    /// `(u_min, v_min, u_max, v_max)` in the source DEM texture.
    pub elev_region: Vec4,
    /// `.x = 1.0` when GPU terrain displacement is enabled for this material.
    /// `.y` packs a 4-bit skirt mask (bit0 = north, bit1 = south,
    ///   bit2 = west, bit3 = east); a bit set means "draw the skirt at
    ///   this edge".  Bits clear suppress whole-edge skirts; until the
    ///   renderer has per-span skirt masks, the Bevy terrain sync keeps
    ///   these bits clear to avoid exposed wall panels at partial LOD edges.
    pub options: Vec4,
}

impl TerrainUniforms {
    /// Flat / disabled terrain settings for ordinary tile quads.
    pub fn disabled() -> Self {
        Self {
            local_bounds: Vec4::ZERO,
            scene_origin: Vec4::ZERO,
            elev_params: Vec4::ZERO,
            elev_region: Vec4::ZERO,
            options: Vec4::ZERO,
        }
    }
}

impl Default for TerrainUniforms {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Drape-atlas sampling uniforms (scene-relative world bounds).
#[derive(Debug, Clone, Copy, ShaderType)]
pub struct DrapeUniforms {
    /// `(min_x, min_y, max_x, max_y)` scene-relative meters covered by the atlas.
    pub world_bounds: Vec4,
    /// `.x = 1.0` when the drape atlas is active this frame.
    pub options: Vec4,
}

impl Default for DrapeUniforms {
    fn default() -> Self {
        Self {
            world_bounds: Vec4::ZERO,
            options: Vec4::ZERO,
        }
    }
}

/// Per-pixel fog material for map tile quads and shared-grid terrain.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct TileFogMaterial {
    /// Fog uniform block uploaded as a single `var<uniform>` at binding 0.
    #[uniform(0)]
    pub fog: FogUniforms,

    /// Tile imagery (assigned after decode by `upload_textures`).
    #[texture(1)]
    #[sampler(2)]
    pub tile_texture: Option<Handle<Image>>,

    /// Render flags (e.g. whether a real texture is bound).
    #[uniform(3)]
    pub flags: MaterialFlags,

    /// Terrain reconstruction uniforms. Disabled for ordinary flat tile quads.
    #[uniform(4)]
    pub terrain: TerrainUniforms,

    /// GPU height texture used by the shared-grid terrain path.
    #[texture(
        5,
        sample_type = "float",
        filterable = false,
        visibility(vertex, fragment)
    )]
    pub height_texture: Handle<Image>,

    /// Drape atlas (vector fill/line composited onto terrain).
    #[texture(6, visibility(fragment))]
    #[sampler(7, visibility(fragment))]
    pub drape_texture: Handle<Image>,

    /// Drape atlas bounds + active flag.
    #[uniform(8)]
    pub drape: DrapeUniforms,

    /// Whether current raster imagery contains transparent pixels.
    pub imagery_has_alpha: bool,
}

impl Material for TileFogMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/tile_fog.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/tile_fog.wesl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        // Translucent ground blends over opaque subsurface content and must
        // not write depth, so it always takes the blended path.
        if self.fog.ground_translucent() {
            return AlphaMode::Blend;
        }
        // Fully faded raster tiles are visually opaque and must write depth.
        // Keeping them in Bevy's transparent phase lets camera-distance sorting
        // reorder basemap tiles over flat vector overlays as yaw/pitch changes.
        let fully_visible_flat_tile =
            self.flags.has_texture > 0.5 && self.flags.fade_opacity >= OPAQUE_FADE_THRESHOLD;
        if !self.imagery_has_alpha && (self.terrain.options.x > 0.5 || fully_visible_flat_tile) {
            AlphaMode::Opaque
        } else {
            AlphaMode::Blend
        }
    }

    fn depth_bias(&self) -> f32 {
        if self.fog.ground_translucent() {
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
        let mut material = TileFogMaterial::default();
        material.terrain.options.x = 1.0;

        assert_eq!(material.alpha_mode(), AlphaMode::Opaque);
    }

    #[test]
    fn flat_tile_material_keeps_blended_fade_path() {
        let material = TileFogMaterial::default();

        assert_eq!(material.alpha_mode(), AlphaMode::Blend);
    }

    #[test]
    fn fully_faded_textured_flat_tile_uses_opaque_depth_path() {
        let mut material = TileFogMaterial::default();
        material.flags.has_texture = 1.0;
        material.flags.fade_opacity = 1.0;

        assert_eq!(material.alpha_mode(), AlphaMode::Opaque);
    }

    #[test]
    fn fading_textured_flat_tile_keeps_blended_path() {
        let mut material = TileFogMaterial::default();
        material.flags.has_texture = 1.0;
        material.flags.fade_opacity = 0.5;

        assert_eq!(material.alpha_mode(), AlphaMode::Blend);
    }

    #[test]
    fn translucent_ground_blends_and_sorts_before_overlays() {
        let mut material = TileFogMaterial::default();
        material.terrain.options.x = 1.0;
        let translucency = rustial_engine::GroundTranslucency::try_new(0.4, 0.8).unwrap();
        material.fog.ground_translucency = Vec4::from_array(
            rustial_engine::GroundTranslucency::shader_params(Some(translucency)),
        );

        assert_eq!(material.alpha_mode(), AlphaMode::Blend);
        assert!(material.depth_bias() < 0.0);
    }
}
