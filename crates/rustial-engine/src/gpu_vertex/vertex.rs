//! POD vertex structs shared across all Rustial renderers.
//!
//! Every type here is `#[repr(C)]` with explicit field ordering so the
//! WGSL `@location(N)` mapping is identical regardless of which
//! renderer issues the draw.  The shader-location contract is captured
//! in module-level docs below.

use bytemuck::{Pod, Zeroable};

// ---------------------------------------------------------------------------
// Fill (solid)
// ---------------------------------------------------------------------------

/// Vertex for the dedicated **solid fill** pipeline.
///
/// Shader locations:
/// - `0`: `position` (`vec3<f32>`)
/// - `1`: `color`    (`vec4<f32>`)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FillVertex {
    /// Position `[x, y, z]` in camera-relative meters.
    pub position: [f32; 3],
    /// Per-vertex linear RGBA.
    pub color: [f32; 4],
}

// ---------------------------------------------------------------------------
// Fill (pattern)
// ---------------------------------------------------------------------------

/// Vertex for the dedicated **patterned fill** pipeline.
///
/// Shader locations:
/// - `0`: `position` (`vec3<f32>`)
/// - `1`: `color`    (`vec4<f32>`)
/// - `2`: `uv`       (`vec2<f32>`)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FillPatternVertex {
    /// Position `[x, y, z]` in camera-relative meters.
    pub position: [f32; 3],
    /// Per-vertex linear RGBA (used as tint fallback).
    pub color: [f32; 4],
    /// Pattern UV; values outside `[0, 1]` repeat via sampler.
    pub uv: [f32; 2],
}

// ---------------------------------------------------------------------------
// Line (solid)
// ---------------------------------------------------------------------------

/// Vertex for the dedicated **solid line** pipeline.
///
/// Shader locations:
/// - `0`: `position`      (`vec3<f32>`)
/// - `1`: `color`         (`vec4<f32>`)
/// - `2`: `line_normal`   (`vec2<f32>`)
/// - `3`: `line_distance` (`f32`)
/// - `4`: `cap_join`      (`f32`)
/// - `5`: `arrow_direction_z` (`f32`)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LineVertex {
    /// Position `[x, y, z]` in camera-relative meters.
    pub position: [f32; 3],
    /// Per-vertex linear RGBA.
    pub color: [f32; 4],
    /// Extrusion normal `[nx, ny]` perpendicular to the centreline; billboard
    /// arrow vertices instead carry the route tangent's XY components.
    pub line_normal: [f32; 2],
    /// Distance along centreline (world-space meters).
    pub line_distance: f32,
    /// Cap/join flag: `1.0` for SDF round cap/join fan vertices,
    /// `0.0` for ribbon body.
    pub cap_join: f32,
    /// Billboard arrow direction's Z component.
    pub arrow_direction_z: f32,
}

// ---------------------------------------------------------------------------
// Line (pattern)
// ---------------------------------------------------------------------------

/// Vertex for the dedicated **patterned line** pipeline.
///
/// Shader locations:
/// - `0`: `position`      (`vec3<f32>`)
/// - `1`: `color`         (`vec4<f32>`)
/// - `2`: `line_normal`   (`vec2<f32>`)
/// - `3`: `line_distance` (`f32`)
/// - `4`: `cap_join`      (`f32`)
/// - `5`: `uv`            (`vec2<f32>`)
/// - `6`: `arrow_direction_z` (`f32`)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LinePatternVertex {
    /// Position `[x, y, z]` in camera-relative meters.
    pub position: [f32; 3],
    /// Per-vertex linear RGBA (tint fallback).
    pub color: [f32; 4],
    /// Extrusion normal perpendicular to the centreline, or route tangent XY
    /// for billboard arrow vertices.
    pub line_normal: [f32; 2],
    /// Distance along centreline (world-space meters).
    pub line_distance: f32,
    /// Cap/join flag (see [`LineVertex::cap_join`]).
    pub cap_join: f32,
    /// Pattern UV.  `u` = distance / pattern width, `v` = 0..1 across width.
    pub uv: [f32; 2],
    /// Billboard arrow direction's Z component.
    pub arrow_direction_z: f32,
}

// ---------------------------------------------------------------------------
// Circle (SDF quads)
// ---------------------------------------------------------------------------

/// Vertex for the dedicated **SDF circle** pipeline.
///
/// Shader locations:
/// - `0`: `position`     (`vec3<f32>`)
/// - `1`: `quad_offset`  (`vec2<f32>`, signed `[-1, 1]`)
/// - `2`: `color`        (`vec4<f32>`)
/// - `3`: `stroke_color` (`vec4<f32>`)
/// - `4`: `params`       (`vec4<f32>` = `(radius, stroke_width, blur, 0)`)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CircleVertex {
    /// Circle centre in camera-relative meters.
    pub position: [f32; 3],
    /// Quad corner offset in signed `[-1, 1]` units.
    pub quad_offset: [f32; 2],
    /// Fill colour (linear RGBA).
    pub color: [f32; 4],
    /// Stroke colour (linear RGBA).
    pub stroke_color: [f32; 4],
    /// Packed parameters: `[radius_px, stroke_px, blur_px, 0]`.
    pub params: [f32; 4],
}

// ---------------------------------------------------------------------------
// Heatmap (Gaussian quads)
// ---------------------------------------------------------------------------

/// Vertex for the **heatmap accumulation** pipeline.
///
/// Shader locations:
/// - `0`: `position`    (`vec3<f32>`)
/// - `1`: `quad_offset` (`vec2<f32>`)
/// - `2`: `params`      (`vec4<f32>` = `(weight, radius, intensity, 0)`)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct HeatmapVertex {
    /// Point centre in camera-relative meters.
    pub position: [f32; 3],
    /// Quad corner offset in signed `[-1, 1]` units.
    pub quad_offset: [f32; 2],
    /// `[weight, radius_world, intensity, 0]`.
    pub params: [f32; 4],
}

// ---------------------------------------------------------------------------
// Symbol (SDF glyph quads)
// ---------------------------------------------------------------------------

/// Vertex for the dedicated **SDF symbol / text** pipeline.
///
/// Shader locations:
/// - `0`: `position`     (`vec3<f32>`, anchor in world meters)
/// - `1`: `glyph_offset` (`vec2<f32>`, pixel-space offset from anchor)
/// - `2`: `tex_coord`    (`vec2<f32>`, normalized atlas UV)
/// - `3`: `color`        (`vec4<f32>`)
/// - `4`: `halo_color`   (`vec4<f32>`)
/// - `5`: `params`       (`vec4<f32>` = `(halo_width, gamma_scale, 0, 0)`)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SymbolVertex {
    /// Glyph anchor in camera-relative meters.
    pub position: [f32; 3],
    /// Pixel-space offset from anchor `(dx, dy)`.
    pub glyph_offset: [f32; 2],
    /// Atlas UV.
    pub tex_coord: [f32; 2],
    /// Glyph fill colour (linear RGBA, premultiplied by symbol opacity).
    pub color: [f32; 4],
    /// Halo colour (linear RGBA).
    pub halo_color: [f32; 4],
    /// `[halo_width, gamma_scale, 0, 0]`.
    pub params: [f32; 4],
}

// ---------------------------------------------------------------------------
// Fill-extrusion (3-D prisms)
// ---------------------------------------------------------------------------

/// Vertex for the dedicated **fill-extrusion** pipeline.
///
/// Shader locations:
/// - `0`: `position` (`vec3<f32>`)
/// - `1`: `normal`   (`vec3<f32>`)
/// - `2`: `color`    (`vec4<f32>`)
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FillExtrusionVertex {
    /// Position `[x, y, z]` in camera-relative meters.
    pub position: [f32; 3],
    /// Per-face surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Per-vertex linear RGBA.
    pub color: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_sizes_match_documented_layouts() {
        assert_eq!(std::mem::size_of::<FillVertex>(), 12 + 16);
        assert_eq!(std::mem::size_of::<FillPatternVertex>(), 12 + 16 + 8);
        assert_eq!(std::mem::size_of::<LineVertex>(), 12 + 16 + 8 + 4 + 4 + 4);
        assert_eq!(
            std::mem::size_of::<LinePatternVertex>(),
            12 + 16 + 8 + 4 + 4 + 8 + 4
        );
        assert_eq!(std::mem::size_of::<CircleVertex>(), 12 + 8 + 16 + 16 + 16);
        assert_eq!(std::mem::size_of::<HeatmapVertex>(), 12 + 8 + 16);
        assert_eq!(
            std::mem::size_of::<SymbolVertex>(),
            12 + 8 + 8 + 16 + 16 + 16
        );
        assert_eq!(std::mem::size_of::<FillExtrusionVertex>(), 12 + 12 + 16);
    }
}
