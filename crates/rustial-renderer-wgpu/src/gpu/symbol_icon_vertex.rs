//! Vertex data and CPU layout for WGPU symbol icons.

use crate::symbol_icons::SymbolIconTexture;
use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use rustial_engine::{PlacedSymbol, SymbolAnchor, SYMBOL_ICON_EM_PX};

/// GPU vertex for a sprite-backed symbol icon.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SymbolIconVertex {
    /// Camera-relative icon position in world metres.
    pub position: [f32; 3],
    /// Source texture UV.
    pub uv: [f32; 2],
    /// Linear tint and opacity.
    pub color: [f32; 4],
    /// `x` is `1.0` for an SDF icon and `0.0` for a color image.
    pub params: [f32; 4],
}

impl SymbolIconVertex {
    /// Vertex buffer layout for the symbol-icon pipeline.
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 20,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 36,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

/// CPU-generated icon mesh data.
pub struct SymbolIconBuild {
    /// Per-vertex icon data.
    pub vertices: Vec<SymbolIconVertex>,
    /// Triangle indices.
    pub indices: Vec<u32>,
}

/// Build icon quads for symbols registered against one source texture.
pub fn build_symbol_icon_vertices(
    symbols: &[(&PlacedSymbol, &SymbolIconTexture)],
    camera_origin: DVec3,
) -> Option<SymbolIconBuild> {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for (symbol, icon) in symbols {
        if !symbol.visible || symbol.opacity <= 0.0 {
            continue;
        }

        let [width, height] =
            symbol.estimated_icon_dimensions(icon.sprite.pixel_size, SYMBOL_ICON_EM_PX);
        if width <= 0.0 || height <= 0.0 {
            continue;
        }

        let scale = symbol.size_px.max(1.0) / SYMBOL_ICON_EM_PX;
        let offset_x = symbol.offset_px[0] * scale;
        let offset_y = symbol.offset_px[1] * scale;
        let (anchor_x, anchor_y) = anchor_offset(symbol.anchor_mode, width, height);
        let (sin, cos) = symbol.rotation_rad.sin_cos();
        let anchor = [
            (symbol.world_anchor[0] - camera_origin.x) as f32 + anchor_x,
            (symbol.world_anchor[1] - camera_origin.y) as f32 + anchor_y,
            (symbol.world_anchor[2] - camera_origin.z) as f32,
        ];
        let image_width = icon.image.width as f32;
        let image_height = icon.image.height as f32;
        let u0 = icon.sprite.origin[0] as f32 / image_width;
        let v0 = icon.sprite.origin[1] as f32 / image_height;
        let u1 = (icon.sprite.origin[0] + icon.sprite.pixel_size[0]) as f32 / image_width;
        let v1 = (icon.sprite.origin[1] + icon.sprite.pixel_size[1]) as f32 / image_height;
        let color = if icon.sdf {
            [
                symbol.fill_color[0],
                symbol.fill_color[1],
                symbol.fill_color[2],
                symbol.fill_color[3] * symbol.opacity,
            ]
        } else {
            [1.0, 1.0, 1.0, symbol.opacity]
        };
        let params = [if icon.sdf { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0];
        let base = vertices.len() as u32;
        for (x, y, uv) in [
            (-width * 0.5, height * 0.5, [u0, v0]),
            (width * 0.5, height * 0.5, [u1, v0]),
            (-width * 0.5, -height * 0.5, [u0, v1]),
            (width * 0.5, -height * 0.5, [u1, v1]),
        ] {
            let x = x + offset_x;
            let y = y + offset_y;
            vertices.push(SymbolIconVertex {
                position: [
                    anchor[0] + x * cos - y * sin,
                    anchor[1] + x * sin + y * cos,
                    anchor[2],
                ],
                uv,
                color,
                params,
            });
        }
        indices.extend([base, base + 2, base + 1, base + 1, base + 2, base + 3]);
    }

    if indices.is_empty() {
        return None;
    }
    Some(SymbolIconBuild { vertices, indices })
}

fn anchor_offset(anchor: SymbolAnchor, width: f32, height: f32) -> (f32, f32) {
    let (x, y) = match anchor {
        SymbolAnchor::Center => (0.0, 0.0),
        SymbolAnchor::Top => (0.0, 1.0),
        SymbolAnchor::Bottom => (0.0, -1.0),
        SymbolAnchor::Left => (-1.0, 0.0),
        SymbolAnchor::Right => (1.0, 0.0),
        SymbolAnchor::TopLeft => (-1.0, 1.0),
        SymbolAnchor::TopRight => (1.0, 1.0),
        SymbolAnchor::BottomLeft => (-1.0, -1.0),
        SymbolAnchor::BottomRight => (1.0, -1.0),
    };
    (x * width * 0.5, y * height * 0.5)
}
