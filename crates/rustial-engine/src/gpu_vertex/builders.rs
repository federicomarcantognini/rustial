// ---------------------------------------------------------------------------
//! # Camera-relative CPU vertex builders
//!
//! Pure CPU functions that turn the engine's tessellated
//! [`VectorMeshData`] (and the symbol/heatmap/circle side-channel data
//! already attached to it) into ready-to-upload vertex / index streams.
//!
//! These builders are the single source of truth for **camera-relative
//! `f64 -> f32` conversion**, **attribute packing**, and **degenerate
//! mesh rejection**, and are consumed identically by the WGPU and Bevy
//! renderers.  Renderers must not duplicate the per-vertex math
//! locally; they simply upload the output of these functions into
//! whatever GPU buffer type their backend prefers.
//!
//! Each builder returns `Option<Build>` and yields `None` when the
//! input contains no renderable geometry, matching the previous WGPU
//! batch builders' early-exit contract.
// ---------------------------------------------------------------------------

use super::vertex::{
    CircleVertex, FillExtrusionVertex, FillPatternVertex, FillVertex, HeatmapVertex,
    LinePatternVertex, LineVertex, SymbolVertex,
};
use crate::layers::VectorMeshData;
use crate::symbols::{GlyphAtlas, PlacedSymbol};
use glam::DVec3;

// ---------------------------------------------------------------------------
// Output records
// ---------------------------------------------------------------------------

/// CPU output of [`build_fill_vertices`]: ready-to-upload vertex +
/// index streams plus the `fill_params` uniform payload.
pub struct SolidFillBuild {
    /// `FillVertex` vertices in camera-relative meters.
    pub vertices: Vec<FillVertex>,
    /// `u32` index buffer.
    pub indices: Vec<u32>,
    /// Pixel-space translate `[tx, ty]`.
    pub fill_translate: [f32; 2],
    /// Layer opacity multiplier.
    pub fill_opacity: f32,
    /// `true` when `fill-antialias` is enabled.
    pub fill_antialias: bool,
    /// Outline colour RGBA (all-zero means "use fill colour").
    pub outline_color: [f32; 4],
}

/// CPU output of [`build_fill_pattern_vertices`].
pub struct FillPatternBuild {
    /// `FillPatternVertex` vertices in camera-relative meters.
    pub vertices: Vec<FillPatternVertex>,
    /// `u32` index buffer.
    pub indices: Vec<u32>,
    /// Pixel-space translate `[tx, ty]`.
    pub fill_translate: [f32; 2],
    /// Layer opacity multiplier.
    pub fill_opacity: f32,
    /// `true` when `fill-antialias` is enabled.
    pub fill_antialias: bool,
    /// Outline colour RGBA.
    pub outline_color: [f32; 4],
    /// RGBA8 pattern image width in pixels.
    pub pattern_width: u32,
    /// RGBA8 pattern image height in pixels.
    pub pattern_height: u32,
    /// RGBA8 pattern pixel data (length = `width * height * 4`).
    pub pattern_data: Vec<u8>,
}

/// CPU output of [`build_line_vertices`].
pub struct LineSolidBuild {
    /// `LineVertex` vertices in camera-relative meters.
    pub vertices: Vec<LineVertex>,
    /// `u32` index buffer.
    pub indices: Vec<u32>,
    /// Line style packed parameters `[dash_length, gap_length, cap_round, 0]`.
    pub line_params: [f32; 4],
    /// Up to eight projected-metre dash/gap lengths.
    pub line_dash_pattern: [f32; 8],
    /// Number of active entries in `line_dash_pattern`.
    pub line_dash_count: u32,
    /// Signed line-flow speed in projected metres per second.
    pub line_flow_speed_mps: f32,
}

/// CPU output of [`build_line_pattern_vertices`].
pub struct LinePatternBuild {
    /// `LinePatternVertex` vertices in camera-relative meters.
    pub vertices: Vec<LinePatternVertex>,
    /// `u32` index buffer.
    pub indices: Vec<u32>,
    /// Line style packed parameters `[dash_length, gap_length, cap_round, 0]`.
    pub line_params: [f32; 4],
    /// Up to eight projected-metre dash/gap lengths.
    pub line_dash_pattern: [f32; 8],
    /// Number of active entries in `line_dash_pattern`.
    pub line_dash_count: u32,
    /// Signed line-flow speed in projected metres per second.
    pub line_flow_speed_mps: f32,
    /// RGBA8 pattern image width in pixels.
    pub pattern_width: u32,
    /// RGBA8 pattern image height in pixels.
    pub pattern_height: u32,
    /// RGBA8 pattern pixel data.
    pub pattern_data: Vec<u8>,
}

/// CPU output of [`build_circle_vertices`].
pub struct CircleBuild {
    /// `CircleVertex` quad vertices (4 per circle).
    pub vertices: Vec<CircleVertex>,
    /// `u32` index buffer (6 per circle).
    pub indices: Vec<u32>,
}

/// CPU output of [`build_heatmap_vertices`].
pub struct HeatmapBuild {
    /// `HeatmapVertex` quad vertices (4 per point).
    pub vertices: Vec<HeatmapVertex>,
    /// `u32` index buffer (6 per point).
    pub indices: Vec<u32>,
    /// Per-layer heatmap intensity multiplier.
    pub intensity: f32,
}

/// CPU output of [`build_symbol_vertices`].
pub struct SymbolBuild {
    /// `SymbolVertex` quad vertices (4 per glyph).
    pub vertices: Vec<SymbolVertex>,
    /// `u32` index buffer (6 per glyph).
    pub indices: Vec<u32>,
}

/// CPU output of [`build_fill_extrusion_vertices`].
pub struct FillExtrusionBuild {
    /// `FillExtrusionVertex` vertices in camera-relative meters.
    pub vertices: Vec<FillExtrusionVertex>,
    /// `u32` index buffer.
    pub indices: Vec<u32>,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[inline]
fn relative_position(pos: &[f64; 3], origin: DVec3) -> [f32; 3] {
    [
        (pos[0] - origin.x) as f32,
        (pos[1] - origin.y) as f32,
        (pos[2] - origin.z) as f32,
    ]
}

/// Standard CCW quad index pattern relative to `base`: `(0, 2, 1, 1, 2, 3)`.
const QUAD_INDICES: [u32; 6] = [0, 2, 1, 1, 2, 3];

/// Quad corner offsets used by the SDF circle and heatmap pipelines.
const QUAD_CORNERS: [[f32; 2]; 4] = [[-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];

// ---------------------------------------------------------------------------
// Fill
// ---------------------------------------------------------------------------

/// Build a [`SolidFillBuild`] from a tessellated vector mesh.
///
/// Returns `None` when the mesh has no indices.
pub fn build_fill_vertices(mesh: &VectorMeshData, camera_origin: DVec3) -> Option<SolidFillBuild> {
    if mesh.indices.is_empty() {
        return None;
    }
    debug_assert_eq!(mesh.positions.len(), mesh.colors.len());

    let vertices = mesh
        .positions
        .iter()
        .zip(mesh.colors.iter())
        .map(|(pos, color)| FillVertex {
            position: relative_position(pos, camera_origin),
            color: *color,
        })
        .collect();

    Some(SolidFillBuild {
        vertices,
        indices: mesh.indices.clone(),
        fill_translate: mesh.fill_translate,
        fill_opacity: mesh.fill_opacity,
        fill_antialias: mesh.fill_antialias,
        outline_color: mesh.fill_outline_color,
    })
}

/// Build a [`FillPatternBuild`].  Returns `None` when there are no
/// indices, no pattern UVs, or no attached pattern image.
pub fn build_fill_pattern_vertices(
    mesh: &VectorMeshData,
    camera_origin: DVec3,
) -> Option<FillPatternBuild> {
    let pattern = mesh.fill_pattern.as_ref()?;
    if mesh.indices.is_empty() || mesh.fill_pattern_uvs.is_empty() {
        return None;
    }

    let count = mesh.positions.len();
    let mut vertices = Vec::with_capacity(count);
    for i in 0..count {
        let pos = &mesh.positions[i];
        let color = mesh.colors.get(i).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]);
        let uv = mesh.fill_pattern_uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        vertices.push(FillPatternVertex {
            position: relative_position(pos, camera_origin),
            color,
            uv,
        });
    }

    Some(FillPatternBuild {
        vertices,
        indices: mesh.indices.clone(),
        fill_translate: mesh.fill_translate,
        fill_opacity: mesh.fill_opacity,
        fill_antialias: mesh.fill_antialias,
        outline_color: mesh.fill_outline_color,
        pattern_width: pattern.width,
        pattern_height: pattern.height,
        pattern_data: pattern.data.clone(),
    })
}

// ---------------------------------------------------------------------------
// Line
// ---------------------------------------------------------------------------

/// Build a [`LineSolidBuild`].  Returns `None` when there are no
/// indices or no line-distance attributes.
pub fn build_line_vertices(mesh: &VectorMeshData, camera_origin: DVec3) -> Option<LineSolidBuild> {
    if mesh.indices.is_empty() || mesh.line_distances.is_empty() {
        return None;
    }

    let count = mesh.positions.len();
    let mut vertices = Vec::with_capacity(count);
    for i in 0..count {
        let pos = &mesh.positions[i];
        vertices.push(LineVertex {
            position: relative_position(pos, camera_origin),
            color: mesh.colors[i],
            line_normal: mesh.line_normals[i],
            line_distance: mesh.line_distances[i],
            cap_join: mesh.line_cap_joins.get(i).copied().unwrap_or(0.0),
            arrow_direction_z: mesh.line_arrow_direction_z.get(i).copied().unwrap_or(0.0),
        });
    }

    Some(LineSolidBuild {
        vertices,
        indices: mesh.indices.clone(),
        line_params: mesh.line_params,
        line_dash_pattern: mesh.line_dash_pattern,
        line_dash_count: mesh.line_dash_count,
        line_flow_speed_mps: mesh.line_flow_speed_mps,
    })
}

/// Build a [`LinePatternBuild`].  Returns `None` when there are no
/// indices, no pattern UVs, or no attached pattern image.
pub fn build_line_pattern_vertices(
    mesh: &VectorMeshData,
    camera_origin: DVec3,
) -> Option<LinePatternBuild> {
    let pattern = mesh.line_pattern.as_ref()?;
    if mesh.indices.is_empty() || mesh.line_pattern_uvs.is_empty() {
        return None;
    }

    let count = mesh.positions.len();
    let mut vertices = Vec::with_capacity(count);
    for i in 0..count {
        let pos = &mesh.positions[i];
        vertices.push(LinePatternVertex {
            position: relative_position(pos, camera_origin),
            color: mesh.colors[i],
            line_normal: mesh.line_normals.get(i).copied().unwrap_or([0.0, 0.0]),
            line_distance: mesh.line_distances.get(i).copied().unwrap_or(0.0),
            cap_join: mesh.line_cap_joins.get(i).copied().unwrap_or(0.0),
            uv: mesh.line_pattern_uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            arrow_direction_z: mesh.line_arrow_direction_z.get(i).copied().unwrap_or(0.0),
        });
    }

    Some(LinePatternBuild {
        vertices,
        indices: mesh.indices.clone(),
        line_params: mesh.line_params,
        line_dash_pattern: mesh.line_dash_pattern,
        line_dash_count: mesh.line_dash_count,
        line_flow_speed_mps: mesh.line_flow_speed_mps,
        pattern_width: pattern.width,
        pattern_height: pattern.height,
        pattern_data: pattern.data.clone(),
    })
}

// ---------------------------------------------------------------------------
// Circle
// ---------------------------------------------------------------------------

/// Build a [`CircleBuild`] from `mesh.circle_instances`.  Each circle
/// expands to a four-vertex SDF quad.  Returns `None` when the mesh
/// carries no circle instances.
pub fn build_circle_vertices(mesh: &VectorMeshData, camera_origin: DVec3) -> Option<CircleBuild> {
    if mesh.circle_instances.is_empty() {
        return None;
    }

    let count = mesh.circle_instances.len();
    let mut vertices = Vec::with_capacity(count * 4);
    let mut indices = Vec::with_capacity(count * 6);

    for (i, ci) in mesh.circle_instances.iter().enumerate() {
        let position = relative_position(&ci.center, camera_origin);
        let params = [ci.radius, ci.stroke_width, ci.blur, 0.0];
        for offset in &QUAD_CORNERS {
            vertices.push(CircleVertex {
                position,
                quad_offset: *offset,
                color: ci.color,
                stroke_color: ci.stroke_color,
                params,
            });
        }
        let base = (i as u32) * 4;
        indices.extend(QUAD_INDICES.iter().map(|o| base + o));
    }

    Some(CircleBuild { vertices, indices })
}

// ---------------------------------------------------------------------------
// Heatmap
// ---------------------------------------------------------------------------

/// Build a [`HeatmapBuild`] from `mesh.heatmap_points`.  Returns `None`
/// when there are no points.
pub fn build_heatmap_vertices(mesh: &VectorMeshData, camera_origin: DVec3) -> Option<HeatmapBuild> {
    if mesh.heatmap_points.is_empty() {
        return None;
    }

    let count = mesh.heatmap_points.len();
    let mut vertices = Vec::with_capacity(count * 4);
    let mut indices = Vec::with_capacity(count * 6);

    for (i, pt) in mesh.heatmap_points.iter().enumerate() {
        let position = [
            (pt[0] - camera_origin.x) as f32,
            (pt[1] - camera_origin.y) as f32,
            0.0,
        ];
        let weight = pt[2] as f32;
        let radius = pt[3] as f32;
        let params = [weight, radius, mesh.heatmap_intensity, 0.0];
        for offset in &QUAD_CORNERS {
            vertices.push(HeatmapVertex {
                position,
                quad_offset: *offset,
                params,
            });
        }
        let base = (i as u32) * 4;
        indices.extend(QUAD_INDICES.iter().map(|o| base + o));
    }

    Some(HeatmapBuild {
        vertices,
        indices,
        intensity: mesh.heatmap_intensity,
    })
}

// ---------------------------------------------------------------------------
// Symbol
// ---------------------------------------------------------------------------

/// Build a [`SymbolBuild`] from the placed-symbol list and the active
/// glyph atlas.
///
/// `render_em_px` is the atlas's nominal em size, used to convert the
/// per-symbol `size_px` into a vertex-space scale factor.  Returns
/// `None` when the atlas is empty or when no visible glyphs survive
/// the per-symbol opacity / text filters.
pub fn build_symbol_vertices(
    symbols: &[PlacedSymbol],
    atlas: &GlyphAtlas,
    camera_origin: DVec3,
    render_em_px: f32,
) -> Option<SymbolBuild> {
    let atlas_dims = atlas.dimensions();
    if atlas_dims[0] == 0 || atlas_dims[1] == 0 {
        return None;
    }
    let atlas_w = atlas_dims[0] as f32;
    let atlas_h = atlas_dims[1] as f32;

    let mut vertices: Vec<SymbolVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for symbol in symbols {
        if !symbol.visible || symbol.opacity <= 0.0 {
            continue;
        }
        let Some(text) = symbol.text.as_deref() else {
            continue;
        };
        if text.is_empty() {
            continue;
        }

        let position = relative_position(&symbol.world_anchor, camera_origin);
        let scale = symbol.size_px / render_em_px.max(1.0);
        let color = [
            symbol.fill_color[0],
            symbol.fill_color[1],
            symbol.fill_color[2],
            symbol.fill_color[3] * symbol.opacity,
        ];
        let halo_color = symbol.halo_color;
        let params = [1.0, 1.0, 0.0, 0.0];

        let push_glyph = |vertices: &mut Vec<SymbolVertex>,
                          indices: &mut Vec<u32>,
                          x0: f32,
                          y0: f32,
                          x1: f32,
                          y1: f32,
                          u0: f32,
                          v0: f32,
                          u1: f32,
                          v1: f32| {
            let base = vertices.len() as u32;
            for (offset, uv) in [
                ([x0, y0], [u0, v0]),
                ([x1, y0], [u1, v0]),
                ([x0, y1], [u0, v1]),
                ([x1, y1], [u1, v1]),
            ] {
                vertices.push(SymbolVertex {
                    position,
                    glyph_offset: offset,
                    tex_coord: uv,
                    color,
                    halo_color,
                    params,
                });
            }
            indices.extend(QUAD_INDICES.iter().map(|o| base + o));
        };

        if !symbol.glyph_quads.is_empty() {
            // Pre-computed glyph layout.
            for quad in &symbol.glyph_quads {
                let Some(entry) = atlas.get(&symbol.font_stack, quad.codepoint) else {
                    continue;
                };
                let gw = entry.size[0] as f32 * scale;
                let gh = entry.size[1] as f32 * scale;
                let bx = entry.bearing_x as f32 * scale;
                let by = entry.bearing_y as f32 * scale;
                let x0 = quad.x + bx;
                let y0 = quad.y + by;
                let x1 = x0 + gw;
                let y1 = y0 - gh;
                let u0 = entry.origin[0] as f32 / atlas_w;
                let v0 = entry.origin[1] as f32 / atlas_h;
                let u1 = (entry.origin[0] + entry.size[0]) as f32 / atlas_w;
                let v1 = (entry.origin[1] + entry.size[1]) as f32 / atlas_h;
                push_glyph(&mut vertices, &mut indices, x0, y0, x1, y1, u0, v0, u1, v1);
            }
        } else {
            // Naive horizontal layout fallback.
            let mut cursor_x: f32 = 0.0;
            for codepoint in text.chars() {
                let Some(entry) = atlas.get(&symbol.font_stack, codepoint) else {
                    continue;
                };
                let gw = entry.size[0] as f32 * scale;
                let gh = entry.size[1] as f32 * scale;
                let bx = entry.bearing_x as f32 * scale;
                let by = entry.bearing_y as f32 * scale;
                let x0 = cursor_x + bx;
                let y0 = by;
                let x1 = x0 + gw;
                let y1 = y0 - gh;
                let u0 = entry.origin[0] as f32 / atlas_w;
                let v0 = entry.origin[1] as f32 / atlas_h;
                let u1 = (entry.origin[0] + entry.size[0]) as f32 / atlas_w;
                let v1 = (entry.origin[1] + entry.size[1]) as f32 / atlas_h;
                push_glyph(&mut vertices, &mut indices, x0, y0, x1, y1, u0, v0, u1, v1);
                cursor_x += entry.advance_x * scale;
            }
        }
    }

    if vertices.is_empty() {
        return None;
    }

    Some(SymbolBuild { vertices, indices })
}

// ---------------------------------------------------------------------------
// Fill-extrusion
// ---------------------------------------------------------------------------

/// Build a [`FillExtrusionBuild`].  Returns `None` when the mesh has
/// no indices or no per-vertex normals.
pub fn build_fill_extrusion_vertices(
    mesh: &VectorMeshData,
    camera_origin: DVec3,
) -> Option<FillExtrusionBuild> {
    if mesh.indices.is_empty() || mesh.normals.is_empty() {
        return None;
    }
    debug_assert_eq!(mesh.positions.len(), mesh.normals.len());

    let vertices = mesh
        .positions
        .iter()
        .zip(mesh.normals.iter())
        .zip(mesh.colors.iter())
        .map(|((pos, normal), color)| FillExtrusionVertex {
            position: relative_position(pos, camera_origin),
            normal: *normal,
            color: *color,
        })
        .collect();

    Some(FillExtrusionBuild {
        vertices,
        indices: mesh.indices.clone(),
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{CircleInstanceData, VectorMeshData, VectorRenderMode};
    use glam::DVec3;

    fn empty_mesh() -> VectorMeshData {
        VectorMeshData {
            render_mode: VectorRenderMode::Fill,
            heatmap_intensity: 1.0,
            ..Default::default()
        }
    }

    #[test]
    fn empty_inputs_return_none() {
        let mesh = empty_mesh();
        assert!(build_fill_vertices(&mesh, DVec3::ZERO).is_none());
        assert!(build_fill_pattern_vertices(&mesh, DVec3::ZERO).is_none());
        assert!(build_line_vertices(&mesh, DVec3::ZERO).is_none());
        assert!(build_line_pattern_vertices(&mesh, DVec3::ZERO).is_none());
        assert!(build_circle_vertices(&mesh, DVec3::ZERO).is_none());
        assert!(build_heatmap_vertices(&mesh, DVec3::ZERO).is_none());
        assert!(build_fill_extrusion_vertices(&mesh, DVec3::ZERO).is_none());
    }

    #[test]
    fn fill_builder_subtracts_camera_origin() {
        let mut mesh = empty_mesh();
        mesh.positions = vec![[1_000.0, 2_000.0, 0.0], [1_010.0, 2_000.0, 0.0]];
        mesh.colors = vec![[1.0, 0.0, 0.0, 1.0]; 2];
        mesh.indices = vec![0, 1, 0];
        let build =
            build_fill_vertices(&mesh, DVec3::new(1_000.0, 2_000.0, 0.0)).expect("fill build");
        assert_eq!(build.vertices.len(), 2);
        assert_eq!(build.vertices[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(build.vertices[1].position, [10.0, 0.0, 0.0]);
        assert_eq!(build.indices, vec![0, 1, 0]);
    }

    #[test]
    fn circle_builder_emits_one_quad_per_instance() {
        let mut mesh = empty_mesh();
        mesh.circle_instances = vec![
            CircleInstanceData {
                center: [0.0, 0.0, 0.0],
                color: [1.0, 0.0, 0.0, 1.0],
                stroke_color: [0.0, 0.0, 0.0, 1.0],
                radius: 8.0,
                stroke_width: 1.0,
                blur: 0.0,
            },
            CircleInstanceData {
                center: [100.0, 200.0, 0.0],
                color: [0.0, 1.0, 0.0, 1.0],
                stroke_color: [0.0, 0.0, 0.0, 1.0],
                radius: 4.0,
                stroke_width: 0.5,
                blur: 0.0,
            },
        ];
        let build = build_circle_vertices(&mesh, DVec3::ZERO).expect("circle build");
        assert_eq!(build.vertices.len(), 8);
        assert_eq!(build.indices.len(), 12);
        // Second circle's first vertex should sit at (100, 200, 0).
        assert_eq!(build.vertices[4].position, [100.0, 200.0, 0.0]);
        assert_eq!(build.vertices[4].params, [4.0, 0.5, 0.0, 0.0]);
    }

    #[test]
    fn heatmap_builder_packs_intensity_into_params() {
        let mut mesh = empty_mesh();
        mesh.heatmap_points = vec![[5.0, 10.0, 0.75, 32.0]];
        mesh.heatmap_intensity = 1.5;
        let build = build_heatmap_vertices(&mesh, DVec3::ZERO).expect("heatmap build");
        assert_eq!(build.vertices.len(), 4);
        assert_eq!(build.indices.len(), 6);
        assert_eq!(build.vertices[0].params, [0.75, 32.0, 1.5, 0.0]);
        assert!((build.intensity - 1.5).abs() < f32::EPSILON);
    }
}
