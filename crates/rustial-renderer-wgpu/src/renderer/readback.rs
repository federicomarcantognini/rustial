//! Headless capture: render to an offscreen texture and read pixels back.

use super::*;

impl WgpuMapRenderer {
    // -- Headless capture -------------------------------------------------

    /// Render one full frame to an offscreen texture and return the pixel
    /// data as a `Vec<u8>` in RGBA8 format (4 bytes per pixel,
    /// `width * height * 4` total bytes).
    ///
    /// This is the primary entry-point for headless rendering and
    /// cross-renderer comparison tests.  It creates a transient
    /// colour texture, calls [`render_full`](Self::render_full), copies
    /// the result to a readback buffer, and returns the pixels.
    ///
    /// # Arguments
    ///
    /// * `state` - Engine map state (camera, layers, terrain).
    /// * `device` - WGPU device.
    /// * `queue` - WGPU queue.
    /// * `visible_tiles` - Tile set for this frame.
    /// * `vector_meshes` - Tessellated vector layers.
    ///
    /// # Returns
    ///
    /// `Some(pixels)` on success, `None` if the GPU readback fails.
    pub fn render_to_buffer(
        &mut self,
        state: &MapState,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        visible_tiles: &[VisibleTile],
        vector_meshes: &[VectorMeshData],
    ) -> Option<Vec<u8>> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rustial_render_to_buffer_color"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let clear_color = state.computed_fog().clear_color;

        self.render_full(&RenderParams {
            state,
            device,
            queue,
            color_view: &color_view,
            visible_tiles,
            vector_meshes,
            clear_color,
        });

        let bytes_per_row = self.width * 4;
        let buffer_size = (bytes_per_row * self.height) as wgpu::BufferAddress;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rustial_render_to_buffer_readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rustial_render_to_buffer_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;

        // wgpu 30 reports an unusable mapping (for example after device loss)
        // as an error; release the mapping and report "no frame" instead.
        let data = match slice.get_mapped_range() {
            Ok(view) => view.to_vec(),
            Err(error) => {
                log::warn!("Frame readback mapping failed: {error}");
                readback.unmap();
                return None;
            }
        };
        readback.unmap();
        Some(data)
    }
}
