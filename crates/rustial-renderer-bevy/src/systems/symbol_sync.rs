//! # Placed-symbol text label sync system
//!
//! Draws the engine's collision-placed text labels
//! ([`MapState::placed_symbols`](rustial_engine::MapState::placed_symbols))
//! the same way the WGPU renderer does:
//!
//! ```text
//! placed symbols ──► GlyphAtlas (request + load via SymbolGlyphProvider)
//!                         │  rebuilt only when the (font, codepoint) set
//!                         │  or the provider changes; uploaded as R8 SDF
//!                         ▼
//!                layout_symbol_glyphs ──► build_symbol_vertices
//!                         │  rebuilt only when symbol content changes
//!                         ▼
//!       one SymbolTextEntity (Mesh3d + VectorSymbolTextMaterial)
//! ```
//!
//! The glyph mesh is baked camera-relative at build time and repositioned
//! through its `Transform` when the scene origin moves (see
//! [`SymbolTextEntity`]).

use crate::components::{MapCamera, SymbolTextEntity, SymbolTextOcclusionEntity};
use crate::materials::symbol::{ATTRIBUTE_SYMBOL_HALO_COLOR, ATTRIBUTE_SYMBOL_PARAMS};
use crate::materials::{VectorSymbolTextMaterial, VectorSymbolTextOcclusionMaterial};
use crate::plugin::MapStateResource;
use bevy::asset::RenderAssetUsages;
use bevy::image::ImageSampler;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use glam::DVec3;
use rustial_engine::gpu_vertex::SymbolBuild;
use rustial_engine::symbols::{
    layout_symbol_glyphs, GlyphAtlas, GlyphProvider, PlacedSymbol, ProceduralGlyphProvider,
};
use std::collections::hash_map::DefaultHasher;
use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Same camera-relative lift as non-draped vector batches.
const SYMBOL_Z_BIAS: f32 = 0.1;

/// Glyph source used to rasterize the symbol text atlas.
///
/// Defaults to the engine's [`ProceduralGlyphProvider`], matching the WGPU
/// renderer. Replace the resource (e.g. with a
/// `rustial_engine::symbols::text_shaper::ShapedGlyphProvider`) to render
/// real fonts; the atlas and label mesh are rebuilt on the next frame.
#[derive(Resource, Clone)]
pub struct SymbolGlyphProvider(pub Arc<dyn GlyphProvider>);

impl Default for SymbolGlyphProvider {
    fn default() -> Self {
        Self(Arc::new(ProceduralGlyphProvider::new()))
    }
}

/// Cached atlas / label mesh state for [`sync_symbol_text`].
#[derive(Resource, Default)]
pub struct SymbolSyncState {
    atlas: GlyphAtlas,
    /// `(font_stack, codepoint)` set the current atlas was built from.
    atlas_glyphs: Option<Vec<(String, char)>>,
    material: Option<Handle<VectorSymbolTextMaterial>>,
    occlusion_material: Option<Handle<VectorSymbolTextOcclusionMaterial>>,
    /// Last symbol list seen; held so `Arc::ptr_eq` cannot alias a freed one.
    last_symbols: Option<Arc<Vec<PlacedSymbol>>>,
    symbols_fingerprint: Option<u64>,
    entity: Option<Entity>,
    occlusion_entity: Option<Entity>,
}

/// Synchronise placed text labels and their optional occlusion-fade copies.
#[allow(clippy::too_many_arguments)]
pub fn sync_symbol_text(
    mut commands: Commands,
    state: Res<MapStateResource>,
    provider: Res<SymbolGlyphProvider>,
    mut sync: ResMut<SymbolSyncState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<VectorSymbolTextMaterial>>,
    mut occlusion_materials: ResMut<Assets<VectorSymbolTextOcclusionMaterial>>,
    camera: Query<&Transform, (With<MapCamera>, Without<SymbolTextEntity>)>,
    mut existing: Query<(
        &SymbolTextEntity,
        Option<&SymbolTextOcclusionEntity>,
        &mut Transform,
    )>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_symbol_text");
    let symbols = state.0.frame_output().symbols;
    let camera_origin = state.0.scene_world_origin();

    let symbols_unchanged = !provider.is_changed()
        && sync
            .last_symbols
            .as_ref()
            .is_some_and(|last| Arc::ptr_eq(last, &symbols));

    if !symbols_unchanged {
        let glyphs = requested_glyphs(&symbols);
        if provider.is_changed() || sync.atlas_glyphs.as_ref() != Some(&glyphs) {
            let mut atlas = GlyphAtlas::new();
            for (font_stack, codepoint) in &glyphs {
                atlas.request_text(font_stack, &codepoint.to_string());
            }
            atlas.load_requested(&*provider.0);
            if let Some(image) = atlas_image(&atlas) {
                let atlas = images.add(image);
                sync.occlusion_material =
                    Some(occlusion_materials.add(VectorSymbolTextOcclusionMaterial {
                        atlas: atlas.clone(),
                    }));
                sync.material = Some(materials.add(VectorSymbolTextMaterial { atlas }));
            } else {
                sync.occlusion_material = None;
                sync.material = None;
            }
            sync.atlas = atlas;
            sync.atlas_glyphs = Some(glyphs);
            // Glyph metrics feed layout, so the mesh must be rebuilt.
            sync.symbols_fingerprint = None;
        }

        let fingerprint = symbols_fingerprint(&symbols);
        if sync.symbols_fingerprint != Some(fingerprint) {
            if let Some(entity) = sync.entity.take() {
                commands.entity(entity).despawn();
            }
            if let Some(entity) = sync.occlusion_entity.take() {
                commands.entity(entity).despawn();
            }
            let occlusion_symbols = symbols_for_occlusion(&symbols);
            let occlusion_build = sync
                .occlusion_material
                .is_some()
                .then(|| build_symbol_text(&occlusion_symbols, &sync.atlas, camera_origin))
                .flatten();
            if let (Some(build), Some(material)) =
                (occlusion_build, sync.occlusion_material.clone())
            {
                let backward = camera
                    .iter()
                    .next()
                    .map(|transform| transform.rotation * Vec3::Z * 0.01)
                    .unwrap_or_default();
                let entity = commands
                    .spawn((
                        Mesh3d(meshes.add(symbol_text_mesh(build))),
                        MeshMaterial3d(material),
                        Transform::from_translation(backward + Vec3::Z * SYMBOL_Z_BIAS),
                        Visibility::default(),
                        SymbolTextEntity {
                            spawn_origin: camera_origin,
                        },
                        SymbolTextOcclusionEntity,
                    ))
                    .id();
                sync.occlusion_entity = Some(entity);
            }
            let build = sync
                .material
                .is_some()
                .then(|| build_symbol_text(&symbols, &sync.atlas, camera_origin))
                .flatten();
            if let (Some(build), Some(material)) = (build, sync.material.clone()) {
                let entity = commands
                    .spawn((
                        Mesh3d(meshes.add(symbol_text_mesh(build))),
                        MeshMaterial3d(material),
                        Transform::from_xyz(0.0, 0.0, SYMBOL_Z_BIAS),
                        Visibility::default(),
                        SymbolTextEntity {
                            spawn_origin: camera_origin,
                        },
                    ))
                    .id();
                sync.entity = Some(entity);
            }
            sync.symbols_fingerprint = Some(fingerprint);
            sync.last_symbols = Some(symbols);
            return;
        }
        sync.last_symbols = Some(symbols);
    }

    let backward = camera
        .iter()
        .next()
        .map(|transform| transform.rotation * Vec3::Z * 0.01)
        .unwrap_or_default();
    for (label, occlusion_fallback, mut transform) in existing.iter_mut() {
        let offset = label.spawn_origin - camera_origin;
        transform.translation = Vec3::new(
            offset.x as f32,
            offset.y as f32,
            offset.z as f32 + SYMBOL_Z_BIAS,
        ) + if occlusion_fallback.is_some() {
            backward
        } else {
            Vec3::ZERO
        };
    }
}

fn is_drawable_text(symbol: &PlacedSymbol) -> Option<&str> {
    if !symbol.visible || symbol.opacity <= 0.0 {
        return None;
    }
    symbol.text.as_deref().filter(|text| !text.is_empty())
}

/// Sorted `(font_stack, codepoint)` set of every drawable label.
fn requested_glyphs(symbols: &[PlacedSymbol]) -> Vec<(String, char)> {
    let mut glyphs = BTreeSet::new();
    for symbol in symbols {
        if let Some(text) = is_drawable_text(symbol) {
            for codepoint in text.chars() {
                glyphs.insert((symbol.font_stack.clone(), codepoint));
            }
        }
    }
    glyphs.into_iter().collect()
}

/// Hash every placed-symbol input that affects glyph layout or vertex data.
fn symbols_fingerprint(symbols: &[PlacedSymbol]) -> u64 {
    let mut hasher = DefaultHasher::new();
    symbols.len().hash(&mut hasher);
    for symbol in symbols {
        let Some(text) = is_drawable_text(symbol) else {
            continue;
        };
        text.hash(&mut hasher);
        symbol.font_stack.hash(&mut hasher);
        symbol.placement.hash(&mut hasher);
        symbol.anchor_mode.hash(&mut hasher);
        for value in symbol.world_anchor {
            value.to_bits().hash(&mut hasher);
        }
        for value in symbol
            .fill_color
            .iter()
            .chain(&symbol.halo_color)
            .chain([&symbol.size_px, &symbol.opacity])
        {
            value.to_bits().hash(&mut hasher);
        }
        for value in [
            symbol.text_max_width,
            symbol.text_line_height,
            symbol.text_letter_spacing,
        ] {
            value.map(f32::to_bits).hash(&mut hasher);
        }
        symbol.occluded_opacity.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

fn symbols_for_occlusion(symbols: &[PlacedSymbol]) -> Vec<PlacedSymbol> {
    symbols
        .iter()
        .filter(|symbol| symbol.visible && symbol.opacity > 0.0 && symbol.occluded_opacity > 0.0)
        .cloned()
        .map(|mut symbol| {
            symbol.opacity *= symbol.occluded_opacity;
            symbol.halo_color[3] *= symbol.occluded_opacity;
            symbol
        })
        .collect()
}

/// Lay out the labels against `atlas` and build camera-relative glyph quads.
fn build_symbol_text(
    symbols: &[PlacedSymbol],
    atlas: &GlyphAtlas,
    camera_origin: DVec3,
) -> Option<SymbolBuild> {
    let mut laid_out = symbols.to_vec();
    layout_symbol_glyphs(&mut laid_out, atlas);
    rustial_engine::gpu_vertex::build_symbol_vertices(
        &laid_out,
        atlas,
        camera_origin,
        atlas.render_em_px(),
    )
}

/// Upload the atlas' SDF alpha as a linear-filtered `R8Unorm` texture.
fn atlas_image(atlas: &GlyphAtlas) -> Option<Image> {
    let [width, height] = atlas.dimensions();
    if width == 0 || height == 0 {
        return None;
    }
    let mut image = Image::new(
        Extent3d {
            width: u32::from(width),
            height: u32::from(height),
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        atlas.alpha().to_vec(),
        TextureFormat::R8Unorm,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::linear();
    Some(image)
}

/// Convert engine glyph quads into a Bevy mesh.
///
/// The WGPU shader adds `glyph_offset` to the anchor in the vertex stage;
/// baking it here keeps one position attribute and a correct culling AABB.
fn symbol_text_mesh(build: SymbolBuild) -> Mesh {
    let positions: Vec<[f32; 3]> = build
        .vertices
        .iter()
        .map(|v| {
            [
                v.position[0] + v.glyph_offset[0],
                v.position[1] + v.glyph_offset[1],
                v.position[2],
            ]
        })
        .collect();
    let uvs: Vec<[f32; 2]> = build.vertices.iter().map(|v| v.tex_coord).collect();
    let colors: Vec<[f32; 4]> = build.vertices.iter().map(|v| v.color).collect();
    let halo_colors: Vec<[f32; 4]> = build.vertices.iter().map(|v| v.halo_color).collect();
    let params: Vec<[f32; 4]> = build.vertices.iter().map(|v| v.params).collect();

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(ATTRIBUTE_SYMBOL_HALO_COLOR, halo_colors);
    mesh.insert_attribute(ATTRIBUTE_SYMBOL_PARAMS, params);
    mesh.insert_indices(Indices::U32(build.indices));
    mesh
}
