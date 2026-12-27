//! Terrain tile bind caching, shared grids, drape textures, and terrain
//! encode passes.

use super::*;

/// Cached per-tile terrain uniform buffer + bind group.
///
/// Matches MapLibre's approach of retaining per-tile GPU state across
/// frames and only recreating when the tile's data or the camera origin
/// changes.  This avoids allocating a fresh `wgpu::Buffer` and
/// `wgpu::BindGroup` for every terrain tile on every frame.
pub(super) struct CachedTerrainTileBind {
    pub(super) _uniform_buffer: wgpu::Buffer,
    pub(super) bind_group: wgpu::BindGroup,
    /// Quantised scene origin used when this entry was created.
    pub(super) origin_key: SceneOriginKey,
    /// Elevation data generation when this entry was created.
    pub(super) generation: u64,
    /// Atlas rect baked into the uniform. Atlas slots move on eviction and
    /// the colour source changes when a parent fallback is replaced by the
    /// real tile, so a changed rect must rebuild the entry.
    pub(super) atlas_uv_rect: [f32; 4],
}

/// Cache key for per-tile terrain uniform/bind-group entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct TerrainTileBindKey {
    pub(super) tile: TileId,
    /// Which pipeline family created this entry.
    pub(super) pipeline: TerrainPipelineKind,
}

/// Frame-wide inputs shared by every per-tile terrain bind-group refresh.
#[derive(Clone, Copy)]
pub(super) struct TerrainTileBindContext<'a> {
    pub(super) state: &'a MapState,
    /// Camera-relative origin the tile uniforms are expressed against.
    pub(super) scene_origin: DVec3,
    /// Used to resolve parent-fallback colour tiles for the atlas UV rect.
    pub(super) visible_tiles: &'a [VisibleTile],
}

/// Distinguish terrain vs terrain-data vs hillshade pipeline bind groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum TerrainPipelineKind {
    Terrain,
    TerrainData,
    Hillshade,
}

/// Dirty-tracking state for the terrain-data interaction pass.
///
/// Mirrors MapLibre's `terrainFacilitator` pattern: the depth/coordinate
/// framebuffers are only redrawn when the VP matrix or the visible terrain
/// set has changed, rather than unconditionally every frame.
pub(super) struct TerrainDataDirtyState {
    /// Whether an explicit dirty flag has been set (e.g. after resize).
    pub(super) dirty: bool,
    /// Last VP matrix (f32, column-major) that was rendered into the
    /// terrain-data buffers.
    pub(super) last_vp: [f32; 16],
    /// Tile set fingerprint (sorted tile IDs + generations).
    pub(super) last_terrain_fingerprint: u64,
}

impl Default for TerrainDataDirtyState {
    fn default() -> Self {
        Self {
            dirty: true,
            last_vp: [0.0; 16],
            last_terrain_fingerprint: 0,
        }
    }
}

impl TerrainDataDirtyState {
    /// Check whether the terrain-data pass needs to be redrawn.
    pub(super) fn needs_update(
        &self,
        vp: &glam::DMat4,
        terrain_meshes: &[TerrainMeshData],
    ) -> bool {
        if self.dirty {
            return true;
        }
        let vp_f32 = vp.to_cols_array().map(|v| v as f32);
        if vp_f32 != self.last_vp {
            return true;
        }
        let fp = Self::terrain_fingerprint(terrain_meshes);
        fp != self.last_terrain_fingerprint
    }

    /// Record that the terrain-data pass was just rendered with these inputs.
    pub(super) fn mark_clean(&mut self, vp: &glam::DMat4, terrain_meshes: &[TerrainMeshData]) {
        self.dirty = false;
        self.last_vp = vp.to_cols_array().map(|v| v as f32);
        self.last_terrain_fingerprint = Self::terrain_fingerprint(terrain_meshes);
    }

    pub(super) fn terrain_fingerprint(terrain_meshes: &[TerrainMeshData]) -> u64 {
        let mut h: u64 = terrain_meshes.len() as u64;
        for mesh in terrain_meshes {
            h = h
                .wrapping_mul(31)
                .wrapping_add(mesh.tile.zoom as u64)
                .wrapping_mul(31)
                .wrapping_add(mesh.tile.x as u64)
                .wrapping_mul(31)
                .wrapping_add(mesh.tile.y as u64)
                .wrapping_mul(31)
                .wrapping_add(mesh.generation);
        }
        h
    }
}

impl WgpuMapRenderer {
    // -- Page bind group management ---------------------------------------

    /// Rebuild per-atlas-page bind groups when new atlas pages are created.
    pub(super) fn rebuild_page_bind_groups(&mut self, device: &wgpu::Device) {
        let tile_pages = self.tile_atlas.page_count();
        while self.page_bind_groups.len() < tile_pages {
            let idx = self.page_bind_groups.len();
            let view = &self.tile_atlas.pages[idx].view;
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("rustial_tile_page_bg_{idx}")),
                layout: &self.tile_pipeline.texture_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.page_bind_groups.push(bg);

            let terrain_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("rustial_terrain_page_bg_{idx}")),
                layout: &self.terrain_pipeline.texture_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.page_terrain_bind_groups.push(terrain_bg);
        }

        let hillshade_pages = self.hillshade_atlas.page_count();
        while self.page_hillshade_bind_groups.len() < hillshade_pages {
            let idx = self.page_hillshade_bind_groups.len();
            let view = &self.hillshade_atlas.pages[idx].view;
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("rustial_hillshade_page_bg_{idx}")),
                layout: &self.hillshade_pipeline.texture_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.page_hillshade_bind_groups.push(bg);
        }
    }

    // -- Shared-grid terrain rendering ------------------------------------

    pub(super) fn get_or_create_shared_grid(
        &mut self,
        device: &wgpu::Device,
        resolution: u16,
    ) -> &SharedTerrainGridMesh {
        self.shared_terrain_grids
            .entry(resolution)
            .or_insert_with(|| {
                let (vertices, indices) = build_shared_terrain_grid(resolution as usize);
                let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("terrain_grid_vb_{resolution}")),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("terrain_grid_ib_{resolution}")),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                SharedTerrainGridMesh {
                    vertex_buffer: vb,
                    index_buffer: ib,
                    index_count: indices.len() as u32,
                }
            });
        #[allow(clippy::unwrap_used)] // Just inserted above.
        self.shared_terrain_grids.get(&resolution).unwrap()
    }

    pub(super) fn get_or_create_terrain_tile_bind(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &TerrainMeshData,
        ctx: &TerrainTileBindContext<'_>,
        pipeline_kind: TerrainPipelineKind,
    ) -> Option<()> {
        let TerrainTileBindContext {
            state,
            scene_origin,
            visible_tiles,
        } = *ctx;
        let elevation = mesh.elevation_texture.as_ref()?;
        let key = TerrainTileBindKey {
            tile: mesh.tile,
            pipeline: pipeline_kind,
        };
        let origin_key = exact_scene_origin_key(scene_origin);

        // A textured pass without an atlas slot has nothing valid to sample:
        // drop any stale entry so the draw loop skips this tile instead of
        // sampling whatever slot the old rect pointed at.
        let Some(atlas_uv_rect) = self.terrain_atlas_uv_rect(mesh, visible_tiles, pipeline_kind)
        else {
            self.terrain_tile_bind_cache.remove(&key);
            return None;
        };

        // Check if already cached and valid.
        if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
            if cached.origin_key == origin_key
                && cached.generation == mesh.generation
                && cached.atlas_uv_rect == atlas_uv_rect
            {
                return Some(());
            }
        }

        // Ensure height texture is cached.
        let tile = mesh.tile;
        let gen = mesh.generation;
        let needs_height = self
            .height_texture_cache
            .get(&tile)
            .is_none_or(|c| c.generation != gen);
        if needs_height {
            let size = wgpu::Extent3d {
                width: elevation.width.max(1),
                height: elevation.height.max(1),
                depth_or_array_layers: 1,
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("height_tex_{:?}", tile)),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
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
                bytemuck::cast_slice(&elevation.data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(elevation.width.max(1) * 4),
                    rows_per_image: None,
                },
                size,
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.height_texture_cache.insert(
                tile,
                CachedHeightTexture {
                    generation: gen,
                    view,
                },
            );
        }

        // Build the tile uniform and bind group.
        let tile_uniform =
            build_terrain_tile_uniform(mesh, elevation, state, scene_origin, atlas_uv_rect);

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!(
                "terrain_tile_uniform_{:?}_{:?}",
                mesh.tile, pipeline_kind
            )),
            contents: bytemuck::bytes_of(&tile_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let layout = match pipeline_kind {
            TerrainPipelineKind::Terrain => &self.terrain_pipeline.tile_bind_group_layout,
            TerrainPipelineKind::TerrainData => &self.terrain_data_pipeline.tile_bind_group_layout,
            TerrainPipelineKind::Hillshade => &self.hillshade_pipeline.tile_bind_group_layout,
        };

        // Obtain the height texture view pointer safely.
        let height_view_ref = &self.height_texture_cache.get(&tile)?.view;
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!(
                "terrain_tile_bg_{:?}_{:?}",
                mesh.tile, pipeline_kind
            )),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(height_view_ref),
                },
            ],
        });

        self.terrain_tile_bind_cache.insert(
            key,
            CachedTerrainTileBind {
                _uniform_buffer: uniform_buffer,
                bind_group,
                origin_key,
                generation: mesh.generation,
                atlas_uv_rect,
            },
        );
        Some(())
    }

    /// Atlas UV rect for a shared-grid terrain tile, or `None` when the
    /// textured pass has no resident atlas slot for it yet.
    ///
    /// Mirrors the materialized path in `build_terrain_batches`: tile UVs go
    /// through the (possibly parent-fallback) texture region and then the
    /// atlas slot inset. Both maps are affine, so mapping the two corners
    /// yields a rect the shader can apply with a single `mix`.
    pub(super) fn terrain_atlas_uv_rect(
        &self,
        mesh: &TerrainMeshData,
        visible_tiles: &[VisibleTile],
        pipeline_kind: TerrainPipelineKind,
    ) -> Option<[f32; 4]> {
        match pipeline_kind {
            // The data pass writes positions only and samples no atlas.
            TerrainPipelineKind::TerrainData => Some([0.0, 0.0, 1.0, 1.0]),
            TerrainPipelineKind::Terrain => {
                let actual =
                    find_terrain_texture_actual(mesh.tile, visible_tiles).unwrap_or(mesh.tile);
                let region = self.tile_atlas.get(&actual)?;
                let texture_region = VisibleTile {
                    target: mesh.tile,
                    actual,
                    data: None,
                    fade_opacity: 1.0,
                }
                .texture_region();
                let [u0, v0] = region.remap_uv(texture_region.u_min, texture_region.v_min);
                let [u1, v1] = region.remap_uv(texture_region.u_max, texture_region.v_max);
                Some([u0, v0, u1, v1])
            }
            // Hillshade rasters are keyed by the terrain tile itself.
            TerrainPipelineKind::Hillshade => {
                let region = self.hillshade_atlas.get(&mesh.tile)?;
                let [u0, v0] = region.remap_uv(0.0, 0.0);
                let [u1, v1] = region.remap_uv(1.0, 1.0);
                Some([u0, v0, u1, v1])
            }
        }
    }

    pub(super) fn render_shared_terrain_tiles<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        terrain_meshes: &[TerrainMeshData],
        visible_tiles: &[VisibleTile],
        ground_translucent: bool,
    ) {
        pass.set_pipeline(self.terrain_pipeline.select(ground_translucent));
        pass.set_bind_group(0, &self.terrain_uniform_bind_group, &[]);

        for mesh in terrain_meshes {
            let grid = match self.shared_terrain_grids.get(&mesh.grid_resolution) {
                Some(g) => g,
                None => continue,
            };

            if let Some(actual) = find_terrain_texture_actual(mesh.tile, visible_tiles) {
                if let Some(region) = self.tile_atlas.get(&actual) {
                    if let Some(bg) = self.page_terrain_bind_groups.get(region.page) {
                        pass.set_bind_group(1, bg, &[]);
                    }
                }
            }

            let key = TerrainTileBindKey {
                tile: mesh.tile,
                pipeline: TerrainPipelineKind::Terrain,
            };
            if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
                pass.set_bind_group(2, &cached.bind_group, &[]);
                pass.set_vertex_buffer(0, grid.vertex_buffer.slice(..));
                pass.set_index_buffer(grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..grid.index_count, 0, 0..1);
            }
        }
    }

    pub(super) fn render_shared_terrain_data_tiles<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        _state: &MapState,
        terrain_meshes: &[TerrainMeshData],
    ) {
        pass.set_pipeline(&self.terrain_data_pipeline.pipeline);
        pass.set_bind_group(0, &self.terrain_data_uniform_bind_group, &[]);

        for mesh in terrain_meshes {
            let grid = match self.shared_terrain_grids.get(&mesh.grid_resolution) {
                Some(g) => g,
                None => continue,
            };

            let key = TerrainTileBindKey {
                tile: mesh.tile,
                pipeline: TerrainPipelineKind::TerrainData,
            };
            if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
                pass.set_bind_group(1, &cached.bind_group, &[]);
                pass.set_vertex_buffer(0, grid.vertex_buffer.slice(..));
                pass.set_index_buffer(grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..grid.index_count, 0, 0..1);
            }
        }
    }

    pub(super) fn render_shared_hillshade_tiles<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        _state: &MapState,
        terrain_meshes: &[TerrainMeshData],
    ) {
        pass.set_pipeline(&self.hillshade_pipeline.pipeline);
        pass.set_bind_group(0, &self.hillshade_uniform_bind_group, &[]);

        for mesh in terrain_meshes {
            let grid = match self.shared_terrain_grids.get(&mesh.grid_resolution) {
                Some(g) => g,
                None => continue,
            };

            if let Some(region) = self.hillshade_atlas.get(&mesh.tile) {
                if let Some(bg) = self.page_hillshade_bind_groups.get(region.page) {
                    pass.set_bind_group(1, bg, &[]);
                }
            }

            let key = TerrainTileBindKey {
                tile: mesh.tile,
                pipeline: TerrainPipelineKind::Hillshade,
            };
            if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
                pass.set_bind_group(2, &cached.bind_group, &[]);
                pass.set_vertex_buffer(0, grid.vertex_buffer.slice(..));
                pass.set_index_buffer(grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..grid.index_count, 0, 0..1);
            }
        }
    }

    // -- Cache pruning ----------------------------------------------------

    pub(super) fn prune_height_texture_cache(&mut self, terrain_meshes: &[TerrainMeshData]) {
        let live: std::collections::HashSet<TileId> =
            terrain_meshes.iter().map(|m| m.tile).collect();
        self.height_texture_cache
            .retain(|tile, _| live.contains(tile));
    }

    pub(super) fn prune_terrain_tile_bind_cache(&mut self, terrain_meshes: &[TerrainMeshData]) {
        let live: std::collections::HashSet<TileId> =
            terrain_meshes.iter().map(|m| m.tile).collect();
        self.terrain_tile_bind_cache
            .retain(|key, _| live.contains(&key.tile));
    }

    pub(super) fn prune_drape_tile_cache(&mut self, terrain_meshes: &[TerrainMeshData]) {
        let live: std::collections::HashSet<TileId> =
            terrain_meshes.iter().map(|m| m.tile).collect();
        self.drape_tile_cache.retain(|tile, _| live.contains(tile));
    }

    // -- Drape (render-to-texture) ----------------------------------------

    /// Compute an orthographic projection that maps the given world-space
    /// AABB (derived from tile geo bounds projected to world meters, relative
    /// to `scene_origin`) into NDC `[-1, +1]`.
    pub(super) fn compute_drape_ortho(
        mesh: &TerrainMeshData,
        scene_origin: glam::DVec3,
    ) -> glam::Mat4 {
        use rustial_engine::WebMercator;

        let nw = rustial_engine::tile_to_geo(&mesh.tile);
        let se = rustial_engine::tile_xy_to_geo(
            mesh.tile.zoom,
            mesh.tile.x as f64 + 1.0,
            mesh.tile.y as f64 + 1.0,
        );
        let nw_w = WebMercator::project_clamped(&nw);
        let se_w = WebMercator::project_clamped(&se);

        let left = (nw_w.position.x - scene_origin.x) as f32;
        let right = (se_w.position.x - scene_origin.x) as f32;
        // Note: in Web Mercator, NW has higher Y than SE.
        let bottom = (se_w.position.y - scene_origin.y) as f32;
        let top = (nw_w.position.y - scene_origin.y) as f32;

        glam::camera::rh::proj::directx::orthographic(left, right, bottom, top, -1.0, 1.0)
    }

    /// Create or retrieve a cached drape texture and bind group for a tile.
    pub(super) fn get_or_create_drape_tile(
        &mut self,
        device: &wgpu::Device,
        tile: TileId,
    ) -> &CachedDrapeTile {
        use crate::pipeline::drape_pipeline::{DRAPE_TEXTURE_FORMAT, DRAPE_TEXTURE_SIZE};
        if !self.drape_tile_cache.contains_key(&tile) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rustial_drape_tile_tex"),
                size: wgpu::Extent3d {
                    width: DRAPE_TEXTURE_SIZE,
                    height: DRAPE_TEXTURE_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DRAPE_TEXTURE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_drape_tile_bg"),
                layout: &self.drape_terrain_pipeline.drape_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.drape_sampler),
                    },
                ],
            });
            self.drape_tile_cache.insert(
                tile,
                CachedDrapeTile {
                    _texture: texture,
                    view,
                    bind_group,
                },
            );
        }
        self.drape_tile_cache
            .get(&tile)
            .expect("drape tile cached above")
    }

    /// Render drapeable vector layers into per-tile off-screen textures.
    pub(super) fn render_drape_tiles(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _state: &MapState,
        terrain_meshes: &[TerrainMeshData],
        scene_origin: glam::DVec3,
    ) {
        use crate::pipeline::drape_pipeline::DrapeUniform;

        let has_vector = self.cached_vector_batches.iter().any(|b| b.is_some());
        let has_fill = self.cached_fill_batches.iter().any(|b| b.is_some());

        if !has_vector && !has_fill {
            return;
        }

        // Pre-create drape textures for all terrain tiles.
        let tile_ids: Vec<TileId> = terrain_meshes.iter().map(|m| m.tile).collect();
        for &tile in &tile_ids {
            self.get_or_create_drape_tile(device, tile);
        }

        // Now render into each tile's drape texture.
        for mesh in terrain_meshes {
            // Compute orthographic projection for this tile.
            let ortho = Self::compute_drape_ortho(mesh, scene_origin);
            let drape_uniform = DrapeUniform {
                ortho_proj: ortho.to_cols_array_2d(),
            };
            queue.write_buffer(
                &self.drape_uniform_buffer,
                0,
                bytemuck::bytes_of(&drape_uniform),
            );

            // Get the drape tile's texture view for the render pass.
            let drape_view = &self.drape_tile_cache[&mesh.tile].view;

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("rustial_pass_drape_tile"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: drape_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });

                pass.set_pipeline(&self.drape_pipeline.pipeline);
                pass.set_bind_group(0, &self.drape_uniform_bind_group, &[]);

                // Render generic vector batches.
                for batch in self.cached_vector_batches.iter().flatten() {
                    pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                    pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..batch.index_count, 0, 0..1);
                }

                // Render fill batches (same vertex format as VectorVertex).
                for batch in self.cached_fill_batches.iter().flatten() {
                    pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                    pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..batch.index_count, 0, 0..1);
                }
            }
        }
    }

    /// Render terrain tiles using the drape-aware pipeline that composites
    /// per-tile drape textures over raster imagery.
    pub(super) fn render_shared_draped_terrain_tiles<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        terrain_meshes: &[TerrainMeshData],
        visible_tiles: &[VisibleTile],
        ground_translucent: bool,
    ) {
        pass.set_pipeline(self.drape_terrain_pipeline.select(ground_translucent));
        pass.set_bind_group(0, &self.terrain_uniform_bind_group, &[]);

        for mesh in terrain_meshes {
            let grid = match self.shared_terrain_grids.get(&mesh.grid_resolution) {
                Some(g) => g,
                None => continue,
            };

            // Group 1: imagery texture.
            if let Some(actual) = find_terrain_texture_actual(mesh.tile, visible_tiles) {
                if let Some(region) = self.tile_atlas.get(&actual) {
                    if let Some(bg) = self.page_terrain_bind_groups.get(region.page) {
                        pass.set_bind_group(1, bg, &[]);
                    }
                }
            }

            // Group 2: per-tile uniform + elevation.
            let key = TerrainTileBindKey {
                tile: mesh.tile,
                pipeline: TerrainPipelineKind::Terrain,
            };
            if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
                pass.set_bind_group(2, &cached.bind_group, &[]);
            } else {
                continue;
            }

            // Group 3: drape texture.
            if let Some(drape) = self.drape_tile_cache.get(&mesh.tile) {
                pass.set_bind_group(3, &drape.bind_group, &[]);
            } else {
                // No drape texture for this tile; fall back to non-drape
                // rendering by skipping this tile (the regular terrain
                // pipeline would draw it without drape).
                continue;
            }

            pass.set_vertex_buffer(0, grid.vertex_buffer.slice(..));
            pass.set_index_buffer(grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..grid.index_count, 0, 0..1);
        }
    }
}

pub(super) fn build_shared_terrain_grid(resolution: usize) -> (Vec<TerrainGridVertex>, Vec<u32>) {
    let res = resolution.max(2);
    let mut vertices = Vec::with_capacity(res * res);
    let mut indices = Vec::with_capacity((res - 1) * (res - 1) * 6);

    for row in 0..res {
        for col in 0..res {
            let u = col as f32 / (res - 1) as f32;
            let v = row as f32 / (res - 1) as f32;
            vertices.push(TerrainGridVertex {
                uv: [u, v],
                skirt: 0.0,
            });
        }
    }

    for row in 0..(res - 1) {
        for col in 0..(res - 1) {
            let tl = (row * res + col) as u32;
            let tr = tl + 1;
            let bl = ((row + 1) * res + col) as u32;
            let br = bl + 1;
            indices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
        }
    }

    let edges: [Vec<usize>; 4] = [
        (0..res).collect(),
        ((res - 1) * res..res * res).collect(),
        (0..res).map(|r| r * res).collect(),
        (0..res).map(|r| r * res + res - 1).collect(),
    ];

    for edge in &edges {
        for i in 0..edge.len() - 1 {
            let a = edge[i] as u32;
            let b = edge[i + 1] as u32;
            let uv_a = vertices[edge[i]].uv;
            let uv_b = vertices[edge[i + 1]].uv;
            let base_a = vertices.len() as u32;
            let base_b = base_a + 1;
            vertices.push(TerrainGridVertex {
                uv: uv_a,
                skirt: 1.0,
            });
            vertices.push(TerrainGridVertex {
                uv: uv_b,
                skirt: 1.0,
            });
            indices.extend_from_slice(&[a, base_a, b, b, base_a, base_b]);
        }
    }

    (vertices, indices)
}

pub(super) fn build_terrain_tile_uniform(
    mesh: &TerrainMeshData,
    elevation: &rustial_engine::TerrainElevationTexture,
    state: &MapState,
    scene_origin: DVec3,
    atlas_uv_rect: [f32; 4],
) -> TerrainTileUniform {
    let nw = rustial_math::tile_to_geo(&mesh.tile);
    let se = rustial_math::tile_xy_to_geo(
        mesh.tile.zoom,
        mesh.tile.x as f64 + 1.0,
        mesh.tile.y as f64 + 1.0,
    );
    let projection_kind = match state.camera().projection() {
        rustial_engine::CameraProjection::WebMercator => 0.0,
        rustial_engine::CameraProjection::Equirectangular => 1.0,
        _ => 0.0,
    };
    let skirt = rustial_engine::effective_skirt_height(mesh) as f32;
    let skirt_base = (elevation.min_elev * mesh.vertical_exaggeration - skirt).max(-skirt * 3.0);
    let elev_region = rustial_engine::elevation_region_in_texture_space(
        mesh.elevation_region,
        elevation.width,
        elevation.height,
    );
    TerrainTileUniform {
        geo_bounds: [nw.lat as f32, nw.lon as f32, se.lat as f32, se.lon as f32],
        scene_origin: [
            scene_origin.x as f32,
            scene_origin.y as f32,
            scene_origin.z as f32,
            projection_kind,
        ],
        elev_params: [
            mesh.vertical_exaggeration,
            skirt_base,
            elevation.min_elev,
            elevation.max_elev,
        ],
        elev_region: [
            elev_region.u_min,
            elev_region.v_min,
            elev_region.u_max,
            elev_region.v_max,
        ],
        atlas_uv_rect,
    }
}
