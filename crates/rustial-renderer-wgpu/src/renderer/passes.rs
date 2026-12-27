//! Per-layer encode passes (tiles, overlays, terrain, vectors, symbols,
//! image overlays, heatmaps) recorded into an active render pass.

use super::*;

impl WgpuMapRenderer {
    // -- Batched tile rendering -------------------------------------------

    /// Issue one `draw_indexed` per atlas page that has visible tile geometry.
    pub(super) fn render_tile_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [TilePageBatches],
        ground_translucent: bool,
    ) {
        pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        let opaque_pipeline = if ground_translucent {
            &self.tile_pipeline.translucent_pipeline
        } else {
            &self.tile_pipeline.pipeline
        };

        for (page_idx, batch) in batches.iter().enumerate() {
            let bg = match self.page_bind_groups.get(page_idx) {
                Some(bg) => bg,
                None => continue,
            };

            if let Some(batch) = batch.opaque.as_ref() {
                pass.set_pipeline(opaque_pipeline);
                pass.set_bind_group(1, bg, &[]);
                pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..batch.index_count, 0, 0..1);
            }

            if let Some(batch) = batch.translucent.as_ref() {
                pass.set_pipeline(&self.tile_pipeline.translucent_pipeline);
                pass.set_bind_group(1, bg, &[]);
                pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..batch.index_count, 0, 0..1);
            }
        }
    }

    pub(super) fn render_grid_scalar_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        pass.set_pipeline(&self.grid_scalar_pipeline.pipeline);
        pass.set_bind_group(0, &self.grid_scalar_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::GridScalar { layer_id, .. } = overlay else {
                continue;
            };
            let Some(cached) = self.grid_scalar_overlay_cache.get(layer_id) else {
                continue;
            };
            pass.set_bind_group(1, &cached.bind_group, &[]);
            pass.set_vertex_buffer(0, cached.vertex_buffer.slice(..));
            pass.set_index_buffer(cached.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..cached.index_count, 0, 0..1);
        }
    }

    pub(super) fn render_grid_extrusion_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        pass.set_pipeline(&self.grid_extrusion_pipeline.pipeline);
        pass.set_bind_group(0, &self.grid_extrusion_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::GridExtrusion { layer_id, .. } = overlay else {
                continue;
            };
            let Some(cached) = self.grid_extrusion_overlay_cache.get(layer_id) else {
                continue;
            };
            pass.set_vertex_buffer(0, cached.vertex_buffer.slice(..));
            pass.set_index_buffer(cached.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..cached.index_count, 0, 0..1);
        }
    }

    pub(super) fn render_column_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        let Some(mesh) = self.shared_column_mesh.as_ref() else {
            return;
        };

        pass.set_pipeline(&self.column_pipeline.pipeline);
        pass.set_bind_group(0, &self.column_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::Columns { layer_id, .. } = overlay else {
                continue;
            };
            let Some(cached) = self.column_overlay_cache.get(layer_id) else {
                continue;
            };
            if cached.instance_count == 0 {
                continue;
            }
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, cached.instance_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..cached.instance_count);
        }
    }

    /// Render every mobile-agent layer: one draw call per (layer, shape)
    /// bucket -- at most 3 draw calls per layer regardless of how many
    /// agents or distinct kinds it holds.
    pub(super) fn render_agent_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        let Some(meshes) = self.shared_agent_meshes.as_ref() else {
            return;
        };

        pass.set_pipeline(&self.agent_pipeline.pipeline);
        pass.set_bind_group(0, &self.agent_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::Agents { layer_id, .. } = overlay else {
                continue;
            };
            let Some(layer) = self.agent_overlay_cache.get(layer_id) else {
                continue;
            };
            for shape in AgentShape::ALL {
                let Some(bucket) = layer.buckets.get(&shape) else {
                    continue;
                };
                if bucket.instance_count == 0 {
                    continue;
                }
                let mesh = meshes.mesh(shape);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_vertex_buffer(1, bucket.instance_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.instance_count);
            }
        }
    }

    pub(super) fn render_point_cloud_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        let Some(mesh) = self.shared_column_mesh.as_ref() else {
            return;
        };

        pass.set_pipeline(&self.column_pipeline.pipeline);
        pass.set_bind_group(0, &self.column_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::Points { layer_id, .. } = overlay else {
                continue;
            };
            let Some(cached) = self.point_cloud_overlay_cache.get(layer_id) else {
                continue;
            };
            if cached.instance_count == 0 {
                continue;
            }
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, cached.instance_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..cached.instance_count);
        }
    }

    pub(super) fn render_marker_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        for marker_pass in [
            MarkerRenderPass::DepthTestOpaque,
            MarkerRenderPass::DepthBiasOpaque,
            MarkerRenderPass::DepthTestBlend,
            MarkerRenderPass::DepthBiasBlend,
            MarkerRenderPass::AlwaysOnTop,
        ] {
            let mut pipeline_set = false;
            for overlay in overlays {
                let VisualizationOverlay::Markers { layer_id, .. } = overlay else {
                    continue;
                };
                let Some(cached) = self.marker_overlay_cache.get(layer_id) else {
                    continue;
                };
                let Some(geometry) = cached.geometry(marker_pass) else {
                    continue;
                };
                if !pipeline_set {
                    pass.set_pipeline(self.marker_pipeline.pipeline(marker_pass));
                    pass.set_bind_group(0, &self.marker_uniform_bind_group, &[]);
                    pipeline_set = true;
                }
                pass.set_vertex_buffer(0, geometry.vertex_buffer.slice(..));
                pass.set_index_buffer(geometry.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..geometry.index_count, 0, 0..1);
            }
        }
    }

    pub(super) fn render_halo_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        let Some(mesh) = self.shared_halo_mesh.as_ref() else {
            return;
        };

        for halo_pass in [
            HaloRenderPass::DepthTest,
            HaloRenderPass::DepthBias,
            HaloRenderPass::AlwaysOnTop,
        ] {
            let mut pipeline_set = false;
            for overlay in overlays {
                let VisualizationOverlay::Halos { layer_id, .. } = overlay else {
                    continue;
                };
                let Some(cached) = self.halo_overlay_cache.get(layer_id) else {
                    continue;
                };
                let Some(bucket) = cached.bucket(halo_pass) else {
                    continue;
                };
                if bucket.instance_count == 0 {
                    continue;
                }
                if !pipeline_set {
                    pass.set_pipeline(self.halo_pipeline.pipeline(halo_pass));
                    pass.set_bind_group(0, &self.halo_uniform_bind_group, &[]);
                    pipeline_set = true;
                }
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_vertex_buffer(1, bucket.instance_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.instance_count);
            }
        }
    }

    // -- Batched terrain rendering ----------------------------------------

    /// Issue one `draw_indexed` per atlas page that has terrain geometry.
    pub(super) fn render_terrain_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<TerrainBatch>],
        ground_translucent: bool,
    ) {
        pass.set_pipeline(self.terrain_pipeline.select(ground_translucent));
        pass.set_bind_group(0, &self.terrain_uniform_bind_group, &[]);

        for (page_idx, batch) in batches.iter().enumerate() {
            let batch = match batch {
                Some(b) => b,
                None => continue,
            };
            let bg = match self.page_terrain_bind_groups.get(page_idx) {
                Some(bg) => bg,
                None => continue,
            };

            pass.set_bind_group(1, bg, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    /// Issue one `draw_indexed` per terrain batch into the renderer-owned
    /// depth / coordinate buffers.
    pub(super) fn render_terrain_data_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<TerrainBatch>],
    ) {
        pass.set_pipeline(&self.terrain_data_pipeline.pipeline);
        pass.set_bind_group(0, &self.terrain_data_uniform_bind_group, &[]);

        for batch in batches.iter().flatten() {
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched hillshade rendering -------------------------------------

    /// Issue one `draw_indexed` per atlas page that has hillshade geometry.
    pub(super) fn render_hillshade_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<HillshadeBatch>],
    ) {
        pass.set_pipeline(&self.hillshade_pipeline.pipeline);
        pass.set_bind_group(0, &self.hillshade_uniform_bind_group, &[]);

        for (page_idx, batch) in batches.iter().enumerate() {
            let batch = match batch {
                Some(b) => b,
                None => continue,
            };
            let bg = match self.page_hillshade_bind_groups.get(page_idx) {
                Some(bg) => bg,
                None => continue,
            };

            pass.set_bind_group(1, bg, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched vector rendering -----------------------------------------

    /// Draw each non-empty vector layer.  Pipeline state is set lazily on
    /// the first actual draw to avoid overhead when there are no vectors.
    pub(super) fn render_vector_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<VectorBatchEntry>],
    ) {
        let mut pipeline_set = false;

        for batch in batches.iter().flatten() {
            if !pipeline_set {
                pass.set_pipeline(&self.vector_pipeline.pipeline);
                pass.set_bind_group(0, &self.vector_uniform_bind_group, &[]);
                pipeline_set = true;
            }

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    /// Draw basic symbol markers with the non-depth-writing marker pipeline
    /// so each layer's fill quad paints over its own coplanar halo quad.
    pub(super) fn render_symbol_marker_batches<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        let mut batches = self
            .cached_symbol_marker_batches
            .iter()
            .flatten()
            .peekable();
        if batches.peek().is_none() {
            return;
        }
        pass.set_pipeline(&self.vector_pipeline.symbol_marker_pipeline);
        pass.set_bind_group(0, &self.vector_uniform_bind_group, &[]);
        for batch in batches {
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched fill rendering -------------------------------------------

    /// Draw each non-empty fill layer with per-batch fill params.
    pub(super) fn render_fill_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<FillBatchEntry>],
    ) {
        for batch in batches.iter().flatten() {
            pass.set_pipeline(&self.fill_pipeline.pipeline);
            // Each batch has its own bind group (view-proj + fill params).
            pass.set_bind_group(0, &batch.bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched fill-pattern rendering ------------------------------------

    /// Draw each non-empty fill-pattern layer with texture sampling.
    pub(super) fn render_fill_pattern_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<FillPatternBatchEntry>],
    ) {
        for batch in batches.iter().flatten() {
            pass.set_pipeline(&self.fill_pattern_pipeline.pipeline);
            pass.set_bind_group(0, &batch.uniform_bind_group, &[]);
            pass.set_bind_group(1, &batch.texture_bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched fill-extrusion rendering ---------------------------------

    /// Draw each non-empty fill-extrusion layer with per-face lighting.
    pub(super) fn render_fill_extrusion_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<FillExtrusionBatchEntry>],
    ) {
        let mut pipeline_set = false;

        for batch in batches.iter().flatten() {
            if !pipeline_set {
                pass.set_pipeline(&self.fill_extrusion_pipeline.pipeline);
                pass.set_bind_group(0, &self.fill_extrusion_uniform_bind_group, &[]);
                pass.set_bind_group(1, &self.shadow_receiver_bind_group, &[]);
                pipeline_set = true;
            }

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    pub(super) fn render_line_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<LineBatchEntry>],
        on_top_pass: bool,
    ) {
        let mut active_policy = None;

        for batch in batches.iter().flatten() {
            if (batch.depth_policy == OverlayDepthPolicy::AlwaysOnTop) != on_top_pass {
                continue;
            }
            if active_policy != Some(batch.depth_policy) {
                pass.set_pipeline(self.line_pipeline.pipeline(batch.depth_policy));
                pass.set_bind_group(0, &self.line_uniform_bind_group, &[]);
                active_policy = Some(batch.depth_policy);
            }
            // Dash/gap/cap style differs per layer, so group 1 is rebound
            // for every batch.
            pass.set_bind_group(1, &batch.style_bind_group, &[]);

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    pub(super) fn render_line_pattern_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<LinePatternBatchEntry>],
        on_top_pass: bool,
    ) {
        for batch in batches.iter().flatten() {
            if (batch.depth_policy == OverlayDepthPolicy::AlwaysOnTop) != on_top_pass {
                continue;
            }
            pass.set_pipeline(self.line_pattern_pipeline.pipeline(batch.depth_policy));
            pass.set_bind_group(0, &batch.uniform_bind_group, &[]);
            pass.set_bind_group(1, &batch.texture_bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    pub(super) fn render_circle_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<CircleBatchEntry>],
    ) {
        let mut pipeline_set = false;

        for batch in batches.iter().flatten() {
            if !pipeline_set {
                pass.set_pipeline(&self.circle_pipeline.pipeline);
                pass.set_bind_group(0, &self.circle_uniform_bind_group, &[]);
                pipeline_set = true;
            }

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    pub(super) fn render_heatmap_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<HeatmapBatchEntry>],
    ) {
        let mut pipeline_set = false;

        for batch in batches.iter().flatten() {
            if !pipeline_set {
                pass.set_pipeline(&self.heatmap_pipeline.pipeline);
                pass.set_bind_group(0, &self.heatmap_uniform_bind_group, &[]);
                pipeline_set = true;
            }

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Image overlay batches ---------------------------------------------

    /// Build GPU batches for image overlays.  Reuses textures and bind
    /// groups from the previous frame when the overlay data has not
    /// changed (Arc pointer identity) or when only the geometry moved
    /// (same dimensions → `write_texture` instead of recreating).
    pub(super) fn build_image_overlay_batches(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlays: &[rustial_engine::layers::ImageOverlayData],
        camera_origin: glam::DVec3,
    ) {
        // Take the old cache so we can harvest reusable entries.
        let mut old_cache: Vec<CachedImageOverlayBatch> =
            std::mem::take(&mut self.cached_image_overlay_batches);

        for overlay in overlays {
            if overlay.width == 0 || overlay.height == 0 || overlay.data.is_empty() {
                continue;
            }

            let data_arc_ptr = Arc::as_ptr(&overlay.data) as usize;

            // Try to find a matching cached entry (by layer id).
            let cached_idx = old_cache
                .iter()
                .position(|c| c.layer_id == overlay.layer_id);

            // Corner UVs: [top-left, top-right, bottom-right, bottom-left]
            let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
            let vertices: Vec<ImageOverlayVertex> = overlay
                .corners
                .iter()
                .zip(uvs.iter())
                .map(|(corner, uv)| {
                    let rel = [
                        (corner[0] - camera_origin.x) as f32,
                        (corner[1] - camera_origin.y) as f32,
                        (corner[2] - camera_origin.z) as f32,
                    ];
                    ImageOverlayVertex {
                        position: rel,
                        uv: *uv,
                        opacity: overlay.opacity,
                    }
                })
                .collect();
            let indices: Vec<u32> = vec![0, 1, 2, 0, 2, 3];

            if let Some(idx) = cached_idx {
                let mut cached = old_cache.remove(idx);

                // Always rebuild vertex/index (positions may have changed).
                cached.vertex_buffer =
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("image_overlay_vb"),
                        contents: bytemuck::cast_slice(&vertices),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                cached.index_buffer =
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("image_overlay_ib"),
                        contents: bytemuck::cast_slice(&indices),
                        usage: wgpu::BufferUsages::INDEX,
                    });

                // If data pointer is identical, skip texture re-upload.
                if cached.data_arc_ptr != data_arc_ptr {
                    if cached.tex_dimensions == (overlay.width, overlay.height) {
                        // Same dimensions → write_texture (no reallocation).
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &cached.texture,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            &overlay.data,
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(overlay.width * 4),
                                rows_per_image: Some(overlay.height),
                            },
                            wgpu::Extent3d {
                                width: overlay.width,
                                height: overlay.height,
                                depth_or_array_layers: 1,
                            },
                        );
                    } else {
                        // Dimensions changed → recreate texture + bind group.
                        let (texture, texture_view, texture_bind_group) =
                            self.create_overlay_texture(device, queue, overlay);
                        cached.texture = texture;
                        cached._texture_view = texture_view;
                        cached.texture_bind_group = texture_bind_group;
                        cached.tex_dimensions = (overlay.width, overlay.height);
                    }
                    cached.data_arc_ptr = data_arc_ptr;
                }

                self.cached_image_overlay_batches.push(cached);
            } else {
                // New overlay — full creation.
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("image_overlay_vb"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("image_overlay_ib"),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let (texture, texture_view, texture_bind_group) =
                    self.create_overlay_texture(device, queue, overlay);

                self.cached_image_overlay_batches
                    .push(CachedImageOverlayBatch {
                        vertex_buffer,
                        index_buffer,
                        texture,
                        _texture_view: texture_view,
                        texture_bind_group,
                        layer_id: overlay.layer_id,
                        tex_dimensions: (overlay.width, overlay.height),
                        data_arc_ptr,
                    });
            }
        }
        // old_cache entries not matched are dropped (stale overlays).
    }

    /// Create a new GPU texture + bind group for an image overlay.
    pub(super) fn create_overlay_texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &rustial_engine::layers::ImageOverlayData,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("image_overlay_tex"),
            size: wgpu::Extent3d {
                width: overlay.width,
                height: overlay.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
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
            &overlay.data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(overlay.width * 4),
                rows_per_image: Some(overlay.height),
            },
            wgpu::Extent3d {
                width: overlay.width,
                height: overlay.height,
                depth_or_array_layers: 1,
            },
        );
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let texture_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("image_overlay_tex_bg"),
            layout: &self.image_overlay_pipeline.texture_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        (texture, texture_view, texture_bind_group)
    }

    /// Draw all cached image overlay batches.
    pub(super) fn render_image_overlay_batches<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.cached_image_overlay_batches.is_empty() {
            return;
        }
        pass.set_pipeline(&self.image_overlay_pipeline.pipeline);
        pass.set_bind_group(0, &self.image_overlay_uniform_bind_group, &[]);
        for batch in &self.cached_image_overlay_batches {
            pass.set_bind_group(1, &batch.texture_bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..6, 0, 0..1);
        }
    }

    pub(super) fn build_symbol_icon_batches(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        symbols: &[rustial_engine::symbols::PlacedSymbol],
        camera_origin: DVec3,
    ) {
        let cache_key = SymbolIconBatchCacheKey::new(
            symbols,
            camera_origin,
            self.symbol_icon_provider_revision,
        );
        if self.symbol_icon_batch_cache_key.as_ref() == Some(&cache_key) {
            return;
        }

        let occlusion_symbols = symbols_for_occlusion(symbols);
        let (normal_batches, mut used_texture_keys) =
            self.build_symbol_icon_batches_for(device, queue, symbols, camera_origin);
        let (occlusion_batches, occlusion_texture_keys) =
            self.build_symbol_icon_batches_for(device, queue, &occlusion_symbols, camera_origin);
        used_texture_keys.extend(occlusion_texture_keys);
        self.cached_symbol_icon_textures
            .retain(|key, _| used_texture_keys.contains(key));
        self.cached_symbol_icon_batches = normal_batches;
        self.cached_occlusion_symbol_icon_batches = occlusion_batches;
        self.symbol_icon_batch_cache_key = Some(cache_key);
    }

    pub(super) fn build_symbol_icon_batches_for(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        symbols: &[rustial_engine::symbols::PlacedSymbol],
        camera_origin: DVec3,
    ) -> (
        Vec<CachedSymbolIconBatch>,
        std::collections::HashSet<SymbolIconTextureKey>,
    ) {
        let mut groups = Vec::<(
            SymbolIconTextureKey,
            Vec<(&rustial_engine::symbols::PlacedSymbol, &SymbolIconTexture)>,
        )>::new();
        for symbol in symbols {
            if !symbol.visible || symbol.opacity <= 0.0 {
                continue;
            }
            let Some(icon_id) = symbol.icon_image.as_deref() else {
                continue;
            };
            let Some(icon) = self.symbol_icon_provider.get(icon_id) else {
                if self.missing_symbol_icon_ids.insert(icon_id.to_owned()) {
                    log::warn!(
                        "Placed symbol references unregistered icon image `{icon_id}`; register it with `set_symbol_icon_provider`"
                    );
                }
                continue;
            };
            self.missing_symbol_icon_ids.remove(icon_id);
            let key = SymbolIconTextureKey {
                data_ptr: Arc::as_ptr(&icon.image.data) as usize,
                width: icon.image.width,
                height: icon.image.height,
                sdf: icon.sdf,
            };
            if let Some((last_key, last_group)) = groups.last_mut() {
                if *last_key == key {
                    last_group.push((symbol, icon));
                    continue;
                }
            }
            groups.push((key, vec![(symbol, icon)]));
        }

        let mut next_batches = Vec::with_capacity(groups.len());
        let mut used_texture_keys = std::collections::HashSet::new();

        for (key, icon_symbols) in groups {
            let Some(build) = build_symbol_icon_vertices(&icon_symbols, camera_origin) else {
                continue;
            };
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("symbol_icon_batch_vb"),
                contents: bytemuck::cast_slice(&build.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("symbol_icon_batch_ib"),
                contents: bytemuck::cast_slice(&build.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

            let icon = icon_symbols[0].1;
            let texture = self
                .cached_symbol_icon_textures
                .entry(key)
                .or_insert_with(|| {
                    let format = if key.sdf {
                        wgpu::TextureFormat::Rgba8Unorm
                    } else {
                        wgpu::TextureFormat::Rgba8UnormSrgb
                    };
                    let texture = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("symbol_icon_texture"),
                        size: wgpu::Extent3d {
                            width: icon.image.width,
                            height: icon.image.height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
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
                        &icon.image.data,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(icon.image.width * 4),
                            rows_per_image: Some(icon.image.height),
                        },
                        wgpu::Extent3d {
                            width: icon.image.width,
                            height: icon.image.height,
                            depth_or_array_layers: 1,
                        },
                    );
                    let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("symbol_icon_texture_bg"),
                        layout: &self.symbol_icon_pipeline.texture_bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&texture_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&self.sampler),
                            },
                        ],
                    });
                    Arc::new(CachedSymbolIconTexture {
                        _texture: texture,
                        _texture_view: texture_view,
                        bind_group,
                    })
                })
                .clone();
            used_texture_keys.insert(key);
            next_batches.push(CachedSymbolIconBatch {
                vertex_buffer,
                index_buffer,
                index_count: build.indices.len() as u32,
                texture,
            });
        }

        (next_batches, used_texture_keys)
    }

    pub(super) fn render_symbol_icon_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        occlusion_fallback: bool,
    ) {
        let batches = if occlusion_fallback {
            &self.cached_occlusion_symbol_icon_batches
        } else {
            &self.cached_symbol_icon_batches
        };
        if batches.is_empty() {
            return;
        }
        let pipeline = if occlusion_fallback {
            &self.symbol_icon_pipeline.occlusion_pipeline
        } else {
            &self.symbol_icon_pipeline.pipeline
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.symbol_uniform_bind_group, &[]);
        for batch in batches {
            pass.set_bind_group(1, &batch.texture.bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    pub(super) fn render_symbol_batch<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        occlusion_fallback: bool,
    ) {
        let batch = match if occlusion_fallback {
            &self.cached_occlusion_symbol_batch
        } else {
            &self.cached_symbol_batch
        } {
            Some(b) => b,
            None => return,
        };
        let atlas_bg = match &self.symbol_atlas_bind_group {
            Some(bg) => bg,
            None => return,
        };

        let pipeline = if occlusion_fallback {
            &self.symbol_pipeline.occlusion_pipeline
        } else {
            &self.symbol_pipeline.pipeline
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.symbol_uniform_bind_group, &[]);
        pass.set_bind_group(1, atlas_bg, &[]);
        pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
        pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..batch.index_count, 0, 0..1);
    }
}
