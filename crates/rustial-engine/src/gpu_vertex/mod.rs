// ---------------------------------------------------------------------------
//! # Renderer-agnostic GPU vertex and uniform layout
//!
//! This module is the **shared CPU contract** between every Rustial
//! renderer (currently `rustial-renderer-wgpu` and `rustial-renderer-bevy`).
//!
//! It owns:
//!
//! - the POD (`bytemuck::Pod + Zeroable`) vertex structs for each
//!   dedicated layer kind (fill, fill-pattern, line, line-pattern,
//!   circle, heatmap, symbol, fill-extrusion);
//! - the POD uniform structs that accompany those vertices
//!   (`FillParamsUniform`);
//! - the pure CPU builders that turn engine [`VectorMeshData`](crate::VectorMeshData) into
//!   per-kind vertex / index streams in camera-relative `f32` space.
//!
//! Each renderer wraps the resulting `Vec<XxxVertex>` and `Vec<u32>`
//! into its own GPU buffers, pipelines, and bind groups.  This keeps
//! all camera-relative math, attribute packing, and per-feature
//! attribute logic in one place and guarantees byte-for-byte vertex
//! layout parity across backends.
//!
//! ## Invariants
//!
//! - Every vertex struct is `#[repr(C)]` and implements
//!   `bytemuck::Pod + bytemuck::Zeroable`.
//! - Positions are always `[f32; 3]` in **camera-relative meters**.
//!   The CPU builders perform the `f64 -> f32` cast after subtracting
//!   the scene world origin.
//! - Colours are linear-space `[f32; 4]`.  Renderers must not apply
//!   gamma conversion at the vertex stage.
//! - The vertex attribute ordering (shader location 0..N) is part of
//!   the public contract: any change requires updating every renderer.
//!
//! ## Why a separate module
//!
//! Earlier revisions kept POD structs and builders inside
//! `rustial-renderer-wgpu`, which made the Bevy renderer impossible to
//! bring to parity without copy-paste.  Promoting them to the engine
//! satisfies the project goal of "two behaviour-identical
//! implementations" by giving both backends the same source of truth
//! for vertex packing.
// ---------------------------------------------------------------------------

mod builders;
mod uniforms;
mod vertex;

pub use builders::{
    build_circle_vertices, build_fill_extrusion_vertices, build_fill_pattern_vertices,
    build_fill_vertices, build_heatmap_vertices, build_line_pattern_vertices, build_line_vertices,
    build_symbol_vertices, CircleBuild, FillExtrusionBuild, FillPatternBuild, HeatmapBuild,
    LinePatternBuild, LineSolidBuild, SolidFillBuild, SymbolBuild,
};
pub use uniforms::FillParamsUniform;
pub use vertex::{
    CircleVertex, FillExtrusionVertex, FillPatternVertex, FillVertex, HeatmapVertex,
    LinePatternVertex, LineVertex, SymbolVertex,
};
