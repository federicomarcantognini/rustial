//! GPU resource types.

/// Vendor-supplied vertex types provide their WGPU
/// [`wgpu::VertexBufferLayout`] via this trait.
///
/// Internal renderer-owned vertex types use an inherent
/// `layout()` associated function instead; the engine-owned vertex
/// types (re-exported here) implement this trait because Rust forbids
/// inherent impls on foreign types (E0116).
pub trait VertexLayout {
    /// Vertex buffer layout descriptor for the corresponding GPU pipeline.
    fn layout() -> wgpu::VertexBufferLayout<'static>;
}

pub mod agent_vertex;
pub mod batch;
pub(crate) mod buffer_init;
pub mod circle_vertex;
pub mod column_vertex;
pub mod depth;
pub mod fill_extrusion_vertex;
pub mod fill_pattern_vertex;
pub mod fill_vertex;
pub mod grid_extrusion_vertex;
pub mod grid_scalar_vertex;
pub mod halo_vertex;
pub mod heatmap_vertex;
pub mod image_overlay_vertex;
pub mod line_pattern_vertex;
pub mod line_vertex;
pub mod mesh;
pub mod model_vertex;
pub mod symbol_icon_vertex;
pub mod symbol_vertex;
pub mod terrain_buffers;
pub mod terrain_grid_vertex;
pub mod terrain_vertex;
pub mod tile_atlas;
pub mod vector_vertex;
pub mod vertex;
