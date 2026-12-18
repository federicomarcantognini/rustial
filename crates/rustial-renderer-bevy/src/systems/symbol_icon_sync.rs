//! Sync sprite-backed placed symbols to textured Bevy meshes.

use crate::components::{
    DeferredAssetDrop, MapCamera, SymbolIconEntity, SymbolIconOcclusionEntity,
};
use crate::materials::{VectorSymbolIconMaterial, VectorSymbolIconOcclusionMaterial};
use crate::plugin::MapStateResource;
use bevy::asset::AssetId;
use bevy::asset::RenderAssetUsages;
use bevy::image::ImageSampler;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use rustial_engine::{PlacedSymbol, SYMBOL_ICON_EM_PX};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};

const SYMBOL_Z_BIAS: f32 = 0.1;

/// Sprite texture and crop rectangle used to render a placed icon.
#[derive(Debug, Clone)]
pub struct SymbolIconTexture {
    /// Full color or SDF sprite sheet.
    pub texture: Handle<Image>,
    /// Full texture dimensions in pixels.
    pub texture_size: UVec2,
    /// Sprite origin in pixels.
    pub origin: UVec2,
    /// Sprite dimensions in pixels.
    pub size: UVec2,
    /// Whether the sprite stores a signed-distance field in its red channel.
    ///
    /// SDF textures must use a linear format such as `R8Unorm` or
    /// `Rgba8Unorm`; sRGB sampling distorts the encoded distance values.
    pub sdf: bool,
}

impl SymbolIconTexture {
    /// Create a texture entry after validating its crop rectangle.
    pub fn new(
        texture: Handle<Image>,
        texture_size: UVec2,
        origin: UVec2,
        size: UVec2,
        sdf: bool,
    ) -> Result<Self, SymbolIconTextureError> {
        if size.x == 0 || size.y == 0 {
            return Err(SymbolIconTextureError::EmptySprite);
        }
        let Some(right) = origin.x.checked_add(size.x) else {
            return Err(SymbolIconTextureError::SpriteOutsideTexture);
        };
        let Some(bottom) = origin.y.checked_add(size.y) else {
            return Err(SymbolIconTextureError::SpriteOutsideTexture);
        };
        if right > texture_size.x || bottom > texture_size.y {
            return Err(SymbolIconTextureError::SpriteOutsideTexture);
        }
        Ok(Self {
            texture,
            texture_size,
            origin,
            size,
            sdf,
        })
    }

    /// Create an entry for a standalone image that occupies the whole texture.
    pub fn standalone(
        texture: Handle<Image>,
        size: UVec2,
        sdf: bool,
    ) -> Result<Self, SymbolIconTextureError> {
        Self::new(texture, size, UVec2::ZERO, size, sdf)
    }

    /// Create an entry from engine sprite-sheet metadata.
    pub fn from_sprite(
        texture: Handle<Image>,
        texture_size: UVec2,
        sprite: &rustial_engine::SpriteImage,
        sdf: bool,
    ) -> Result<Self, SymbolIconTextureError> {
        Self::new(
            texture,
            texture_size,
            UVec2::new(sprite.origin[0], sprite.origin[1]),
            UVec2::new(sprite.pixel_size[0], sprite.pixel_size[1]),
            sdf,
        )
    }
}

/// Invalid symbol icon texture or sprite metadata.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SymbolIconTextureError {
    /// Sprite rectangles must have non-zero dimensions.
    #[error("symbol sprite dimensions must be non-zero")]
    EmptySprite,
    /// The sprite rectangle is outside its source texture.
    #[error("symbol sprite rectangle lies outside its source texture")]
    SpriteOutsideTexture,
    /// The SVG source could not be parsed or rasterized.
    #[error("SVG icon could not be rasterized: {0}")]
    Svg(String),
    /// SVG icon output dimensions were invalid or exceeded the supported cap.
    #[error("SVG icon size must be between 1 and 2048 pixels")]
    InvalidSvgSize,
    /// SVG view box has no finite positive dimensions.
    #[error("SVG icon must have finite, positive dimensions")]
    InvalidSvgDimensions,
}

/// Host-provided images used to resolve placed-symbol `icon-image` ids.
///
/// Rustial owns symbol placement, while the host owns image loading. Register
/// each style sprite or standalone icon after its texture has been loaded.
#[derive(Resource, Default)]
pub struct SymbolIconProvider {
    icons: HashMap<String, SymbolIconTexture>,
}

impl SymbolIconProvider {
    /// Register or replace a loaded icon by its style `icon-image` id.
    pub fn register(&mut self, id: impl Into<String>, icon: SymbolIconTexture) {
        self.icons.insert(id.into(), icon);
    }

    /// Register every crop in an engine sprite sheet against one loaded Bevy
    /// texture. Validation is completed before the provider is changed, so an
    /// invalid crop cannot leave a partially registered sheet.
    pub fn register_sprite_sheet(
        &mut self,
        texture: Handle<Image>,
        texture_size: UVec2,
        sheet: &rustial_engine::SpriteSheet,
        sdf: bool,
    ) -> Result<(), SymbolIconTextureError> {
        let entries = sheet
            .iter()
            .map(|sprite| {
                SymbolIconTexture::from_sprite(texture.clone(), texture_size, sprite, sdf)
                    .map(|icon| (sprite.id.clone(), icon))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.icons.extend(entries);
        Ok(())
    }

    /// Rasterize and register an SVG icon.
    ///
    /// `max_dimension` is the output's longest edge in pixels. When `sdf` is
    /// true, the SVG is rasterized to alpha and converted to a linear R8
    /// signed-distance texture; otherwise it is stored as linear RGBA8.
    /// Existing sprite-sheet registration can be used to bind several vector
    /// icons to a shared texture atlas.
    pub fn register_svg(
        &mut self,
        images: &mut Assets<Image>,
        id: impl Into<String>,
        svg: &[u8],
        max_dimension: u32,
        sdf: bool,
    ) -> Result<(), SymbolIconTextureError> {
        if !(1..=2048).contains(&max_dimension) {
            return Err(SymbolIconTextureError::InvalidSvgSize);
        }
        let tree = resvg::usvg::Tree::from_data(svg, &resvg::usvg::Options::default())
            .map_err(|error| SymbolIconTextureError::Svg(error.to_string()))?;
        let size = tree.size();
        let (source_width, source_height) = (size.width(), size.height());
        if !source_width.is_finite()
            || !source_height.is_finite()
            || source_width <= 0.0
            || source_height <= 0.0
        {
            return Err(SymbolIconTextureError::InvalidSvgDimensions);
        }
        let scale = max_dimension as f32 / source_width.max(source_height);
        let width = (source_width * scale).round().max(1.0) as u32;
        let height = (source_height * scale).round().max(1.0) as u32;
        let mut pixmap = resvg::tiny_skia::Pixmap::new(width, height)
            .ok_or(SymbolIconTextureError::InvalidSvgSize)?;
        resvg::render(
            &tree,
            resvg::tiny_skia::Transform::from_scale(
                width as f32 / source_width,
                height as f32 / source_height,
            ),
            &mut pixmap.as_mut(),
        );

        let (format, pixels) = if sdf {
            (
                TextureFormat::R8Unorm,
                alpha_to_sdf(pixmap.data(), width, height),
            )
        } else {
            (
                TextureFormat::Rgba8UnormSrgb,
                unpremultiply_rgba(pixmap.data()),
            )
        };
        let mut image = Image::new(
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            pixels,
            format,
            RenderAssetUsages::default(),
        );
        image.sampler = ImageSampler::linear();
        let texture = images.add(image);
        let icon = SymbolIconTexture::standalone(texture, UVec2::new(width, height), sdf)?;
        self.register(id, icon);
        Ok(())
    }

    /// Remove an icon image registration.
    pub fn remove(&mut self, id: &str) -> Option<SymbolIconTexture> {
        self.icons.remove(id)
    }

    /// Look up a registered icon.
    pub fn get(&self, id: &str) -> Option<&SymbolIconTexture> {
        self.icons.get(id)
    }
}

fn unpremultiply_rgba(pixels: &[u8]) -> Vec<u8> {
    let mut output = pixels.to_vec();
    for pixel in output.chunks_exact_mut(4) {
        let alpha = u16::from(pixel[3]);
        for channel in &mut pixel[..3] {
            *channel = (u16::from(*channel) * 255 + alpha / 2)
                .checked_div(alpha)
                .map_or(0, |value| value.min(255) as u8);
        }
    }
    output
}

fn alpha_to_sdf(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mask: Vec<bool> = rgba.chunks_exact(4).map(|pixel| pixel[3] >= 128).collect();
    let inside = chamfer_distance(&mask, width as usize, height as usize, false);
    let outside = chamfer_distance(&mask, width as usize, height as usize, true);
    inside
        .iter()
        .zip(outside.iter())
        .map(|(to_inside, to_outside)| {
            let signed_distance = (to_inside - to_outside).clamp(-8.0, 8.0);
            ((0.5 + signed_distance / 16.0) * 255.0).round() as u8
        })
        .collect()
}

fn chamfer_distance(mask: &[bool], width: usize, height: usize, target: bool) -> Vec<f32> {
    const FAR: f32 = 1.0e6;
    const DIAGONAL: f32 = std::f32::consts::SQRT_2;
    let mut distance: Vec<f32> = mask
        .iter()
        .map(|&pixel| if pixel == target { 0.0 } else { FAR })
        .collect();

    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            if x > 0 {
                distance[i] = distance[i].min(distance[i - 1] + 1.0);
            }
            if y > 0 {
                distance[i] = distance[i].min(distance[i - width] + 1.0);
                if x > 0 {
                    distance[i] = distance[i].min(distance[i - width - 1] + DIAGONAL);
                }
                if x + 1 < width {
                    distance[i] = distance[i].min(distance[i - width + 1] + DIAGONAL);
                }
            }
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let i = y * width + x;
            if x + 1 < width {
                distance[i] = distance[i].min(distance[i + 1] + 1.0);
            }
            if y + 1 < height {
                distance[i] = distance[i].min(distance[i + width] + 1.0);
                if x > 0 {
                    distance[i] = distance[i].min(distance[i + width - 1] + DIAGONAL);
                }
                if x + 1 < width {
                    distance[i] = distance[i].min(distance[i + width + 1] + DIAGONAL);
                }
            }
        }
    }
    distance
}

/// Cached icon entities and the last icon input fingerprint.
#[derive(Resource, Default)]
pub struct SymbolIconSyncState {
    entities: HashMap<String, Entity>,
    occlusion_entities: HashMap<String, Entity>,
    fingerprint: Option<u64>,
    missing_icon_ids: HashSet<String>,
}

/// Rebuild placed symbol icons when symbols or registered sprite assets change.
#[allow(clippy::too_many_arguments)]
pub fn sync_symbol_icons(
    mut commands: Commands,
    state: Res<MapStateResource>,
    provider: Res<SymbolIconProvider>,
    mut sync: ResMut<SymbolIconSyncState>,
    mut deferred: ResMut<DeferredAssetDrop>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<VectorSymbolIconMaterial>>,
    mut occlusion_materials: ResMut<Assets<VectorSymbolIconOcclusionMaterial>>,
    camera: Query<&Transform, (With<MapCamera>, Without<SymbolIconEntity>)>,
    mut existing: Query<
        (
            &SymbolIconEntity,
            &Mesh3d,
            &MeshMaterial3d<VectorSymbolIconMaterial>,
            &mut Transform,
        ),
        Without<SymbolIconOcclusionEntity>,
    >,
    mut occlusion_existing: Query<
        (
            &SymbolIconEntity,
            &Mesh3d,
            &MeshMaterial3d<VectorSymbolIconOcclusionMaterial>,
            &mut Transform,
        ),
        With<SymbolIconOcclusionEntity>,
    >,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_symbol_icons");
    let symbols = state.0.frame_output().symbols;
    let camera_origin = state.0.scene_world_origin();
    let backward = camera
        .iter()
        .next()
        .map(|transform| transform.rotation * Vec3::Z * 0.01)
        .unwrap_or_default();
    let fingerprint = icon_fingerprint(&symbols, &provider);

    if sync.fingerprint != Some(fingerprint) {
        for (icon, mesh, material, _) in &mut existing {
            if sync.entities.contains_key(&icon.image_id) {
                deferred.keep_mesh(mesh.0.clone());
                deferred.keep_symbol_icon_material(material.0.clone());
            }
        }
        for (icon, mesh, material, _) in &mut occlusion_existing {
            if sync.occlusion_entities.contains_key(&icon.image_id) {
                deferred.keep_mesh(mesh.0.clone());
                deferred.keep_symbol_icon_occlusion_material(material.0.clone());
            }
        }
        for entity in sync.entities.drain().map(|(_, entity)| entity) {
            commands.entity(entity).despawn();
        }
        for entity in sync.occlusion_entities.drain().map(|(_, entity)| entity) {
            commands.entity(entity).despawn();
        }

        let mut symbols_by_icon = BTreeMap::<String, Vec<&PlacedSymbol>>::new();
        let mut occlusion_symbols_by_icon = BTreeMap::<String, Vec<&PlacedSymbol>>::new();
        for symbol in symbols.iter() {
            if !symbol.visible || symbol.opacity <= 0.0 {
                continue;
            }
            let Some(icon_id) = symbol.icon_image.as_deref() else {
                continue;
            };
            if provider.get(icon_id).is_some() {
                sync.missing_icon_ids.remove(icon_id);
                symbols_by_icon
                    .entry(icon_id.to_owned())
                    .or_default()
                    .push(symbol);
                if symbol.occluded_opacity > 0.0 {
                    occlusion_symbols_by_icon
                        .entry(icon_id.to_owned())
                        .or_default()
                        .push(symbol);
                }
            } else if sync.missing_icon_ids.insert(icon_id.to_owned()) {
                log::warn!(
                    "Placed symbol references unregistered icon image `{icon_id}`; register it with `SymbolIconProvider`"
                );
            }
        }

        for (icon_id, icon_symbols) in symbols_by_icon {
            let icon = provider
                .get(&icon_id)
                .expect("icon was checked before grouping");
            let Some(mesh) = build_icon_mesh(&icon_symbols, icon, camera_origin, false) else {
                continue;
            };
            let material = materials.add(VectorSymbolIconMaterial {
                texture: icon.texture.clone(),
                params: Vec4::new(if icon.sdf { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0),
            });
            let entity = commands
                .spawn((
                    Mesh3d(meshes.add(mesh)),
                    MeshMaterial3d(material),
                    Transform::from_xyz(0.0, 0.0, SYMBOL_Z_BIAS),
                    Visibility::default(),
                    SymbolIconEntity {
                        spawn_origin: camera_origin,
                        image_id: icon_id.clone(),
                    },
                ))
                .id();
            sync.entities.insert(icon_id, entity);
        }
        for (icon_id, icon_symbols) in occlusion_symbols_by_icon {
            let icon = provider
                .get(&icon_id)
                .expect("icon was checked before grouping");
            let Some(mesh) = build_icon_mesh(&icon_symbols, icon, camera_origin, true) else {
                continue;
            };
            let material = occlusion_materials.add(VectorSymbolIconOcclusionMaterial {
                texture: icon.texture.clone(),
                params: Vec4::new(if icon.sdf { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0),
            });
            let entity = commands
                .spawn((
                    Mesh3d(meshes.add(mesh)),
                    MeshMaterial3d(material),
                    Transform::from_translation(backward + Vec3::Z * SYMBOL_Z_BIAS),
                    Visibility::default(),
                    SymbolIconEntity {
                        spawn_origin: camera_origin,
                        image_id: icon_id.clone(),
                    },
                    SymbolIconOcclusionEntity,
                ))
                .id();
            sync.occlusion_entities.insert(icon_id, entity);
        }
        sync.fingerprint = Some(fingerprint);
    }

    for (icon, _, _, mut transform) in &mut existing {
        let offset = icon.spawn_origin - camera_origin;
        transform.translation = Vec3::new(
            offset.x as f32,
            offset.y as f32,
            offset.z as f32 + SYMBOL_Z_BIAS,
        );
    }
    for (icon, _, _, mut transform) in &mut occlusion_existing {
        let offset = icon.spawn_origin - camera_origin;
        transform.translation = Vec3::new(
            offset.x as f32,
            offset.y as f32,
            offset.z as f32 + SYMBOL_Z_BIAS,
        ) + backward;
    }
}

fn icon_fingerprint(symbols: &[PlacedSymbol], provider: &SymbolIconProvider) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for symbol in symbols {
        symbol.icon_image.hash(&mut hasher);
        symbol.visible.hash(&mut hasher);
        symbol.opacity.to_bits().hash(&mut hasher);
        symbol.occluded_opacity.to_bits().hash(&mut hasher);
        symbol.size_px.to_bits().hash(&mut hasher);
        symbol.placement.hash(&mut hasher);
        symbol.rotation_rad.to_bits().hash(&mut hasher);
        symbol.offset_px.map(f32::to_bits).hash(&mut hasher);
        symbol.anchor_mode.hash(&mut hasher);
        symbol.writing_mode.hash(&mut hasher);
        symbol.text.hash(&mut hasher);
        symbol.text_max_width.map(f32::to_bits).hash(&mut hasher);
        symbol.text_line_height.map(f32::to_bits).hash(&mut hasher);
        symbol
            .text_letter_spacing
            .map(f32::to_bits)
            .hash(&mut hasher);
        symbol.icon_text_fit.hash(&mut hasher);
        symbol
            .icon_text_fit_padding
            .map(f32::to_bits)
            .hash(&mut hasher);
        for value in symbol.world_anchor {
            value.to_bits().hash(&mut hasher);
        }
        for value in symbol.fill_color {
            value.to_bits().hash(&mut hasher);
        }
    }
    let mut registered: Vec<_> = provider.icons.iter().collect();
    registered.sort_unstable_by(|a, b| a.0.cmp(b.0));
    for (id, icon) in registered {
        id.hash(&mut hasher);
        image_asset_id(&icon.texture).hash(&mut hasher);
        icon.texture_size.hash(&mut hasher);
        icon.origin.hash(&mut hasher);
        icon.size.hash(&mut hasher);
        icon.sdf.hash(&mut hasher);
    }
    hasher.finish()
}

fn image_asset_id(handle: &Handle<Image>) -> AssetId<Image> {
    handle.id()
}

fn build_icon_mesh(
    symbols: &[&PlacedSymbol],
    icon: &SymbolIconTexture,
    camera_origin: glam::DVec3,
    occlusion_fallback: bool,
) -> Option<Mesh> {
    let [u0, v0, u1, v1] = icon_uv_rect(icon);
    let mut positions = Vec::<[f32; 3]>::new();
    let mut uvs = Vec::<[f32; 2]>::new();
    let mut colors = Vec::<[f32; 4]>::new();
    let mut indices = Vec::<u32>::new();

    for symbol in symbols {
        let [width, height] =
            symbol.estimated_icon_dimensions([icon.size.x, icon.size.y], SYMBOL_ICON_EM_PX);
        if width <= 0.0 || height <= 0.0 {
            continue;
        }

        let scale = symbol.size_px.max(1.0) / SYMBOL_ICON_EM_PX;
        let offset_x = symbol.offset_px[0] * scale;
        let offset_y = symbol.offset_px[1] * scale;
        let (sin, cos) = symbol.rotation_rad.sin_cos();
        let (anchor_x, anchor_y) = symbol_anchor_offset(symbol.anchor_mode, width, height);
        let anchor = [
            (symbol.world_anchor[0] - camera_origin.x) as f32 + anchor_x,
            (symbol.world_anchor[1] - camera_origin.y) as f32 + anchor_y,
            (symbol.world_anchor[2] - camera_origin.z) as f32,
        ];
        let opacity = symbol.opacity
            * if occlusion_fallback {
                symbol.occluded_opacity
            } else {
                1.0
            };
        let tint = if icon.sdf {
            [
                symbol.fill_color[0],
                symbol.fill_color[1],
                symbol.fill_color[2],
                symbol.fill_color[3] * opacity,
            ]
        } else {
            [1.0, 1.0, 1.0, opacity]
        };
        let base = positions.len() as u32;
        for (x, y, uv) in [
            (-width * 0.5, height * 0.5, [u0, v0]),
            (width * 0.5, height * 0.5, [u1, v0]),
            (-width * 0.5, -height * 0.5, [u0, v1]),
            (width * 0.5, -height * 0.5, [u1, v1]),
        ] {
            let x = x + offset_x;
            let y = y + offset_y;
            positions.push([
                anchor[0] + x * cos - y * sin,
                anchor[1] + x * sin + y * cos,
                anchor[2],
            ]);
            uvs.push(uv);
            colors.push(tint);
        }
        indices.extend([base, base + 2, base + 1, base + 1, base + 2, base + 3]);
    }

    if indices.is_empty() {
        return None;
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    Some(mesh)
}

fn symbol_anchor_offset(
    anchor: rustial_engine::SymbolAnchor,
    width: f32,
    height: f32,
) -> (f32, f32) {
    let (x, y) = match anchor {
        rustial_engine::SymbolAnchor::Center => (0.0, 0.0),
        rustial_engine::SymbolAnchor::Top => (0.0, 1.0),
        rustial_engine::SymbolAnchor::Bottom => (0.0, -1.0),
        rustial_engine::SymbolAnchor::Left => (-1.0, 0.0),
        rustial_engine::SymbolAnchor::Right => (1.0, 0.0),
        rustial_engine::SymbolAnchor::TopLeft => (-1.0, 1.0),
        rustial_engine::SymbolAnchor::TopRight => (1.0, 1.0),
        rustial_engine::SymbolAnchor::BottomLeft => (-1.0, -1.0),
        rustial_engine::SymbolAnchor::BottomRight => (1.0, -1.0),
    };
    (x * width * 0.5, y * height * 0.5)
}

fn icon_uv_rect(icon: &SymbolIconTexture) -> [f32; 4] {
    let width = icon.texture_size.x as f32;
    let height = icon.texture_size.y as f32;
    [
        icon.origin.x as f32 / width,
        icon.origin.y as f32 / height,
        (icon.origin.x + icon.size.x) as f32 / width,
        (icon.origin.y + icon.size.y) as f32 / height,
    ]
}
