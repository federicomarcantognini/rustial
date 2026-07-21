//! POD uniform structs shared across renderers.
//!
//! Renderer-specific uniforms that have **no shared layout contract**
//! (for example WGPU's view-projection block uses `mat4x4<f32>` which
//! is renderer-private) intentionally do **not** live here.

use bytemuck::{Pod, Zeroable};

/// Fill-layer parameters block bound alongside the view-projection
/// uniform on the fill (solid + pattern) pipelines.
///
/// WGSL layout (`std140`-compatible):
///
/// ```wgsl
/// struct FillParamsUniform {
///     fill_translate: vec2<f32>,
///     fill_opacity:   f32,
///     fill_antialias: f32,
///     outline_color:  vec4<f32>,
/// };
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FillParamsUniform {
    /// Pixel-space translate `[tx, ty]`.
    pub fill_translate: [f32; 2],
    /// Layer opacity multiplier.
    pub fill_opacity: f32,
    /// `1.0` when `fill-antialias` is enabled, `0.0` otherwise.
    pub fill_antialias: f32,
    /// Outline RGBA.  All-zero means "use fill colour".
    pub outline_color: [f32; 4],
}

impl FillParamsUniform {
    /// Build the uniform from an engine `VectorMeshData`-style record.
    #[inline]
    pub fn new(
        fill_translate: [f32; 2],
        fill_opacity: f32,
        fill_antialias: bool,
        outline_color: [f32; 4],
    ) -> Self {
        Self {
            fill_translate,
            fill_opacity,
            fill_antialias: if fill_antialias { 1.0 } else { 0.0 },
            outline_color,
        }
    }
}
