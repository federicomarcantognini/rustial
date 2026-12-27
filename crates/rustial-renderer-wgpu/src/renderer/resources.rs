//! Surface management, tile/hillshade uploads, shared meshes, and accessors.

use super::*;

impl WgpuMapRenderer {
    // -- Surface management -----------------------------------------------

    /// Notify the renderer that the surface was resized.
    ///
    /// Recreates the depth texture.  Dimensions are clamped to at least
    /// 1x1 -- passing `0` is safe and produces a 1-pixel texture.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        self.depth_view = create_depth_texture(device, self.width, self.height);
        self.terrain_interaction_buffers
            .resize(device, self.width, self.height);
        self.terrain_data_dirty.dirty = true;

        // Recreate heatmap accumulation texture at new size and rebuild the
        // colour-map bind group that references it.
        let (tex, view) = create_heatmap_accum_texture(device, self.width, self.height);
        self.heatmap_accum_texture = tex;
        self.heatmap_accum_view = view;
        self.heatmap_colormap_textures_bind_group = create_heatmap_colormap_bind_group(
            device,
            &self.heatmap_colormap_pipeline.textures_bind_group_layout,
            &self.heatmap_accum_view,
            &self.heatmap_ramp_view,
            &self.sampler,
        );
    }

    /// Replace the glyph provider used for symbol text rendering.
    ///
    /// By default the renderer uses [`ProceduralGlyphProvider`](rustial_engine::ProceduralGlyphProvider) which
    /// produces placeholder glyphs.  Pass a
    /// [`ShapedGlyphProvider`](rustial_engine::symbols::text_shaper::ShapedGlyphProvider)
    /// (when the `text-shaping` feature is enabled) to render real
    /// font-based SDF text.
    pub fn set_glyph_provider(
        &mut self,
        provider: Box<dyn rustial_engine::symbols::GlyphProvider>,
    ) {
        self.symbol_glyph_provider = provider;
        // Bump revision first so all downstream cache keys are guaranteed to
        // represent the newly installed provider.
        self.symbol_provider_revision.0 = self.symbol_provider_revision.0.wrapping_add(1);
        // The provider defines glyph bitmaps/metrics, so both atlas texture and
        // symbol batch geometry must be rebuilt against the new source.
        self.symbol_glyph_atlas = rustial_engine::symbols::GlyphAtlas::new();
        self.symbol_atlas_texture = None;
        self.symbol_atlas_bind_group = None;
        self.cached_symbol_batch = None;
        self.cached_occlusion_symbol_batch = None;
        self.symbol_atlas_cache_key = None;
        self.symbol_batch_cache_key = None;
    }

    /// Replace the host-loaded images used for placed symbol icons.
    ///
    /// Any existing icon texture or geometry cache is invalidated so the next
    /// rendered frame uses the newly registered images.
    pub fn set_symbol_icon_provider(&mut self, provider: SymbolIconProvider) {
        self.symbol_icon_provider = provider;
        self.symbol_icon_provider_revision = self.symbol_icon_provider_revision.wrapping_add(1);
        self.cached_symbol_icon_batches.clear();
        self.cached_occlusion_symbol_icon_batches.clear();
        self.cached_symbol_icon_textures.clear();
        self.symbol_icon_batch_cache_key = None;
        self.missing_symbol_icon_ids.clear();
    }

    // -- Tile upload ------------------------------------------------------

    /// Enqueue a decoded tile image for deferred GPU upload.
    ///
    /// An unchanged image is a no-op. A replacement image at the same
    /// coordinates reuses the atlas slot. The actual GPU
    /// `write_texture` happens when [`flush_atlas_uploads`](Self::flush_atlas_uploads) is called
    /// during the frame.  Page bind groups are rebuilt if a new atlas page
    /// was created.
    pub fn upload_tile(&mut self, device: &wgpu::Device, tile_id: TileId, image: &DecodedImage) {
        if self.tile_atlas.contains_image(tile_id, image) {
            return;
        }

        if let Err(err) = image.validate_rgba8() {
            log::warn!(
                "wgpu upload_tile: skipping invalid tile {:?}: {}",
                tile_id,
                err
            );
            return;
        }

        self.tile_atlas.insert(device, tile_id, image);
        self.tile_batch_cache_key = None;

        // Rebuild page bind groups if new pages were created.
        self.rebuild_page_bind_groups(device);
    }

    /// Enqueue a prepared hillshade texture for deferred GPU upload.
    pub fn upload_hillshade(
        &mut self,
        device: &wgpu::Device,
        tile_id: TileId,
        image: &DecodedImage,
    ) {
        if self.hillshade_atlas.contains(&tile_id) {
            return;
        }
        if let Err(err) = image.validate_rgba8() {
            log::warn!(
                "wgpu upload_hillshade: skipping invalid tile {:?}: {}",
                tile_id,
                err
            );
            return;
        }
        self.hillshade_atlas.insert(device, tile_id, image);
        self.rebuild_page_bind_groups(device);
    }

    /// Flush all pending atlas texture uploads to the GPU.
    ///
    /// Writes only the affected slot pixel rectangles (partial writes)
    /// rather than re-uploading full atlas pages.  Call once per frame
    /// after all [`upload_tile`](Self::upload_tile) /
    /// [`upload_hillshade`](Self::upload_hillshade) calls and before
    /// building batched geometry.
    pub fn flush_atlas_uploads(&mut self, queue: &wgpu::Queue) {
        self.tile_atlas.flush_uploads(queue);
        self.hillshade_atlas.flush_uploads(queue);
    }

    pub(super) fn get_or_create_shared_column_mesh(
        &mut self,
        device: &wgpu::Device,
    ) -> &SharedColumnMesh {
        if self.shared_column_mesh.is_none() {
            let (vertices, indices) = build_unit_column_mesh();
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("column_unit_box_vb"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("column_unit_box_ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.shared_column_mesh = Some(SharedColumnMesh {
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
            });
        }
        self.shared_column_mesh.as_ref().expect("column mesh")
    }

    pub(super) fn get_or_create_shared_agent_meshes(
        &mut self,
        device: &wgpu::Device,
    ) -> &SharedAgentMeshes {
        if self.shared_agent_meshes.is_none() {
            let (vehicle, pedestrian, cyclist) = build_unit_agent_meshes();
            let make_mesh = |label: &str, (vertices, indices): (Vec<AgentVertex>, Vec<u32>)| {
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("{label}_vb")),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("{label}_ib")),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                AgentShapeMesh {
                    vertex_buffer,
                    index_buffer,
                    index_count: indices.len() as u32,
                }
            };
            self.shared_agent_meshes = Some(SharedAgentMeshes {
                vehicle: make_mesh("agent_vehicle", vehicle),
                pedestrian: make_mesh("agent_pedestrian", pedestrian),
                cyclist: make_mesh("agent_cyclist", cyclist),
            });
        }
        self.shared_agent_meshes.as_ref().expect("agent meshes")
    }

    pub(super) fn get_or_create_shared_halo_mesh(
        &mut self,
        device: &wgpu::Device,
    ) -> &SharedHaloMesh {
        if self.shared_halo_mesh.is_none() {
            let vertices = [
                HaloVertex {
                    local: [-1.0, -1.0],
                },
                HaloVertex { local: [1.0, -1.0] },
                HaloVertex { local: [1.0, 1.0] },
                HaloVertex { local: [-1.0, 1.0] },
            ];
            let indices = [0_u32, 1, 2, 0, 2, 3];
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("halo_quad_vb"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("halo_quad_ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.shared_halo_mesh = Some(SharedHaloMesh {
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
            });
        }
        self.shared_halo_mesh.as_ref().expect("halo mesh")
    }

    pub(super) fn vector_mesh_verified_content_fingerprint(
        &mut self,
        mesh: &VectorMeshData,
    ) -> u64 {
        // Always hash live mesh payload at the cache boundary so in-place
        // caller mutations invalidate GPU vector batches immediately.
        mesh.compute_cache_fingerprint()
    }

    pub(super) fn build_vector_batch_cache_key(
        &mut self,
        vector_meshes: &[VectorMeshData],
        camera_origin: DVec3,
    ) -> VectorBatchCacheKey {
        let mut layers = Vec::with_capacity(vector_meshes.len());
        for mesh in vector_meshes {
            let content_fingerprint = self.vector_mesh_verified_content_fingerprint(mesh);
            layers.push(vector_mesh_fingerprint(mesh, content_fingerprint));
        }

        VectorBatchCacheKey::new(layers, camera_origin)
    }

    /// Return the current renderer width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Return the current renderer height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Return per-frame visualization cache activity from the last render.
    pub fn visualization_perf_stats(&self) -> VisualizationPerfStats {
        self.visualization_perf_stats
    }

    /// Return atlas health diagnostics for the tile atlas.
    ///
    /// Useful for performance overlays and automated tests.  Call after
    /// [`render_full`](Self::render_full) for post-frame metrics, or at
    /// any time for the current snapshot.
    pub fn tile_atlas_diagnostics(&self) -> crate::gpu::tile_atlas::AtlasDiagnostics {
        self.tile_atlas.diagnostics()
    }

    /// Return atlas health diagnostics for the hillshade atlas.
    pub fn hillshade_atlas_diagnostics(&self) -> crate::gpu::tile_atlas::AtlasDiagnostics {
        self.hillshade_atlas.diagnostics()
    }
}
