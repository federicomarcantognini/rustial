//! Heatmap two-pass texture and bind-group helpers.

// ---------------------------------------------------------------------------
// Heatmap two-pass helpers
// ---------------------------------------------------------------------------

/// Create the off-screen R16Float accumulation texture for heatmap Pass 1.
pub(super) fn create_heatmap_accum_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("heatmap_accum_texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// Create a default 256×1 Rgba8Unorm heatmap colour ramp texture.
///
/// The ramp interpolates through: transparent → royal blue → cyan → lime →
/// yellow → red, matching the MapLibre default heat stops.
#[allow(clippy::needless_range_loop)]
pub(super) fn create_default_heatmap_ramp_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> wgpu::Texture {
    const WIDTH: u32 = 256;
    let stops: &[(f32, [u8; 4])] = &[
        (0.00, [0, 0, 0, 0]),
        (0.10, [65, 105, 225, 255]),
        (0.30, [0, 255, 255, 255]),
        (0.50, [0, 255, 0, 255]),
        (0.70, [255, 255, 0, 255]),
        (1.00, [255, 0, 0, 255]),
    ];

    let mut data = vec![0u8; WIDTH as usize * 4];
    for i in 0..WIDTH as usize {
        let t = i as f32 / (WIDTH - 1) as f32;
        // Find the two surrounding stops.
        let mut lo = 0;
        for s in 1..stops.len() {
            if stops[s].0 >= t {
                lo = s - 1;
                break;
            }
        }
        let hi = (lo + 1).min(stops.len() - 1);
        let range = stops[hi].0 - stops[lo].0;
        let frac = if range > 0.0 {
            (t - stops[lo].0) / range
        } else {
            0.0
        };
        for c in 0..4 {
            let a = stops[lo].1[c] as f32;
            let b = stops[hi].1[c] as f32;
            data[i * 4 + c] = (a + (b - a) * frac).round() as u8;
        }
    }

    let size = wgpu::Extent3d {
        width: WIDTH,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("heatmap_ramp_texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(WIDTH * 4),
            rows_per_image: Some(1),
        },
        size,
    );
    texture
}

/// Create the bind group for heatmap colour-mapping Pass 2 (group 1).
pub(super) fn create_heatmap_colormap_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    accum_view: &wgpu::TextureView,
    ramp_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("heatmap_colormap_textures_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(accum_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(ramp_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}
