//! Frame orchestration: [`WgpuMapRenderer::render`] and
//! [`WgpuMapRenderer::render_full`].

use super::*;

impl WgpuMapRenderer {
    // -- Render entry points ----------------------------------------------

    /// Render one frame of the map (tiles only, no vectors or models).
    ///
    /// Convenience wrapper around [`render_full`](Self::render_full) that
    /// passes an empty vector slice; model draws come from the frame output.
    pub fn render(
        &mut self,
        state: &MapState,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_view: &wgpu::TextureView,
        visible_tiles: &[VisibleTile],
    ) {
        let clear_color = state.computed_fog().clear_color;
        self.render_full(&RenderParams {
            state,
            device,
            queue,
            color_view,
            visible_tiles,
            vector_meshes: &[],
            clear_color,
        });
    }

    /// Render one full frame: tiles (or terrain), vectors, and models.
    ///
    /// See the module-level frame lifecycle for the step-by-step
    /// breakdown.
    ///
    /// ## Batching strategy
    ///
    /// 1. **Tiles / terrain** -- all quads / meshes sharing the same atlas
    ///    page are merged into a single vertex + index buffer and drawn
    ///    with one `draw_indexed` call per page.
    /// 2. **Vectors** -- each vector layer produces one draw call (already
    ///    pre-merged by the engine tessellator).
    /// 3. **Models** -- mesh GPU buffers are cached by identity fingerprint;
    ///    per-instance transform uniform + bind group are allocated
    ///    per-frame (future: dynamic UBO).
    pub fn render_full(&mut self, params: &RenderParams<'_>) {
        self.visualization_perf_stats = VisualizationPerfStats::default();
        self.model_geometry_evictions_last_frame = 0;
        self.model_material_evictions_last_frame = 0;
        self.model_image_evictions_last_frame = 0;
        self.model_cache_epoch = self.model_cache_epoch.wrapping_add(1);
        // ?? 1. Camera-relative view-projection ??????????????????????????
        let scene_camera_origin = params.state.scene_world_origin();
        let frame = params.state.frame_output();
        let visualization = &frame.visualization;
        let view = params.state.camera().view_matrix(DVec3::ZERO);
        let proj = params.state.camera().projection_matrix();
        let vp = proj * view;

        // Fog: read pre-computed fog from the engine (centralised,
        // replaces the duplicated fog math that was previously inline here).
        let cam = params.state.camera();
        let eye = cam.eye_offset();
        let fog = params.state.computed_fog();
        let clear_color = fog.clear_color;

        let mut uniform = ViewProjUniform::from_dmat4(&vp);
        uniform.fog_color = fog.fog_color;
        uniform.eye_pos = [eye.x as f32, eye.y as f32, eye.z as f32, 0.0];
        uniform.fog_params = [
            fog.fog_start,
            fog.fog_end,
            fog.fog_density,
            fog.theme_darkness,
        ];
        if let Some(hillshade) = params.state.hillshade() {
            uniform.hillshade_highlight = hillshade.highlight_color;
            uniform.hillshade_shadow = hillshade.shadow_color;
            uniform.hillshade_accent = hillshade.accent_color;
            uniform.hillshade_light = [
                hillshade.illumination_direction,
                hillshade.illumination_altitude,
                hillshade.exaggeration,
                hillshade.opacity,
            ];
        }

        // Lighting: read pre-computed lighting from the engine.
        let lighting = params.state.computed_lighting();
        uniform.ambient_color = [
            lighting.ambient_color[0],
            lighting.ambient_color[1],
            lighting.ambient_color[2],
            lighting.lighting_enabled,
        ];
        uniform.directional_dir = [
            lighting.directional_dir[0],
            lighting.directional_dir[1],
            lighting.directional_dir[2],
            0.0,
        ];
        uniform.directional_color = [
            lighting.directional_color[0],
            lighting.directional_color[1],
            lighting.directional_color[2],
            0.0,
        ];
        uniform.ground_translucency =
            rustial_engine::GroundTranslucency::shader_params(params.state.ground_translucency());

        params
            .queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));

        // Upload sky uniform (separate buffer, different layout).
        {
            let sky = params.state.computed_sky();
            let inv_vp = vp.inverse();
            let inv_vp_f32 = inv_vp.as_mat4();
            let sky_uniform = SkyUniform {
                inv_view_proj: inv_vp_f32.to_cols_array_2d(),
                sun_dir: [
                    sky.sun_direction[0],
                    sky.sun_direction[1],
                    sky.sun_direction[2],
                    sky.sun_intensity,
                ],
                rayleigh_tint: [
                    sky.rayleigh_color[0],
                    sky.rayleigh_color[1],
                    sky.rayleigh_color[2],
                    sky.sky_enabled,
                ],
                mie_tint: [sky.mie_color[0], sky.mie_color[1], sky.mie_color[2], 1.0],
            };
            params.queue.write_buffer(
                &self.sky_uniform_buffer,
                0,
                bytemuck::bytes_of(&sky_uniform),
            );
        }

        // Upload precipitation uniform.
        let has_precipitation;
        {
            let rain = params.state.computed_rain();
            let snow = params.state.computed_snow();
            has_precipitation = rain.enabled || snow.enabled;

            if has_precipitation {
                // Pick the first enabled mode (rain takes priority).
                let (precip, is_snow) = if rain.enabled {
                    (rain, false)
                } else {
                    (snow, true)
                };

                let cam = params.state.camera();
                let target_world = cam.target_world();
                let view_mat = cam.view_matrix(target_world).as_mat4();
                let proj_mat = cam.projection_matrix().as_mat4();

                let precip_uniform = PrecipitationUniform {
                    modelview: view_mat.to_cols_array_2d(),
                    projection: proj_mat.to_cols_array_2d(),
                    cam_pos: [0.0, 0.0, 0.0, 0.0], // camera-relative origin
                    direction: [
                        precip.direction[0],
                        precip.direction[1],
                        precip.direction[2],
                        precip.cone_aperture,
                    ],
                    color: precip.color,
                    params_a: [
                        params.state.precipitation_time() as f32,
                        precip.velocity,
                        precip.box_size,
                        if is_snow { 1.0 } else { 0.0 },
                    ],
                    params_b: [
                        precip.particle_size[0],
                        precip.particle_size[1],
                        self.width as f32,
                        self.height as f32,
                    ],
                    thinning: [
                        precip.thinning_shape[0],
                        precip.thinning_shape[1],
                        precip.thinning_shape[2],
                        precip.thinning_affected_ratio,
                    ],
                    params_c: [
                        precip.thinning_particle_offset,
                        precip.oscillation_radius,
                        precip.oscillation_rate,
                        precip.billboard_size,
                    ],
                    params_d: [2.0, precip.vignette[0], 0.0, 0.0],
                };
                params.queue.write_buffer(
                    &self.precipitation_uniform_buffer,
                    0,
                    bytemuck::bytes_of(&precip_uniform),
                );
            }
        }

        // Upload raster-particle uniform.
        {
            let rp = params.state.computed_raster_particle();
            if rp.enabled {
                let rp_uniform = RasterParticleUniform {
                    velocity_params: [
                        rp.tex_size as f32,
                        rp.tex_size as f32,
                        rp.max_speed,
                        params.state.raster_particle_time() as f32,
                    ],
                    anim_params: [
                        rp.speed_factor,
                        rp.fade_opacity,
                        rp.reset_rate,
                        rp.particle_size,
                    ],
                    color: rp.color,
                    info: [
                        rp.particle_count as f32,
                        TRAIL_TEXTURE_SIZE as f32,
                        TRAIL_TEXTURE_SIZE as f32,
                        params.state.raster_particle_time() as f32,
                    ],
                };
                params.queue.write_buffer(
                    &self.raster_particle_uniform_buffer,
                    0,
                    bytemuck::bytes_of(&rp_uniform),
                );
            }
        }

        // Upload shadow params uniform.
        {
            let shadow = params.state.computed_shadow();
            let shadow_uniform = ShadowParamsUniform {
                light_matrix_0: shadow.light_matrices[0],
                light_matrix_1: shadow.light_matrices[1],
                shadow_config: [
                    shadow.intensity,
                    shadow.texel_size,
                    shadow.normal_offset,
                    shadow.cascade_split,
                ],
                shadow_dir: [
                    lighting.directional_dir[0],
                    lighting.directional_dir[1],
                    lighting.directional_dir[2],
                    if shadow.enabled { 1.0 } else { 0.0 },
                ],
            };
            params.queue.write_buffer(
                &self.shadow_params_buffer,
                0,
                bytemuck::bytes_of(&shadow_uniform),
            );
        }

        // ?? 2. Enqueue new tile textures into the atlas ??????????????????
        for vt in params.visible_tiles {
            if let Some(TileData::Raster(ref img)) = vt.data {
                self.upload_tile(params.device, vt.actual, img);
            }
        }
        for raster in params.state.hillshade_rasters() {
            self.upload_hillshade(params.device, raster.tile, &raster.image);
        }

        // ?? 2b. Flush deferred atlas uploads (partial texture writes) ??
        self.flush_atlas_uploads(params.queue);

        // ?? 3. Mark visible + terrain tiles as used (prevents eviction) ?
        for vt in params.visible_tiles {
            self.tile_atlas.mark_used(&vt.actual);
        }
        let terrain_meshes = params.state.terrain_meshes();
        for mesh in terrain_meshes {
            if let Some(actual_tile) = find_terrain_texture_actual(mesh.tile, params.visible_tiles)
            {
                self.tile_atlas.mark_used(&actual_tile);
            }
        }
        for raster in params.state.hillshade_rasters() {
            self.hillshade_atlas.mark_used(&raster.tile);
        }

        let use_shared_terrain = !terrain_meshes.is_empty()
            && matches!(
                params.state.camera().projection(),
                rustial_engine::CameraProjection::WebMercator
                    | rustial_engine::CameraProjection::Equirectangular
            )
            && terrain_meshes
                .iter()
                .all(|mesh| mesh.elevation_texture.is_some());

        let materialized_terrain_meshes: Vec<TerrainMeshData> = if use_shared_terrain {
            Vec::new()
        } else {
            terrain_meshes
                .iter()
                .map(|mesh| {
                    materialize_terrain_mesh(
                        mesh,
                        params.state.camera().projection(),
                        rustial_engine::effective_skirt_height(mesh),
                    )
                })
                .collect()
        };

        // 4. Cache prepared model resources.
        if !frame.models.is_empty() {
            self.cache_model_geometries(params.device, &frame.models);
            self.cache_model_images(params.device, params.queue, &frame.models);
            self.cache_model_materials(params.device, &frame.models);
            self.cache_model_transforms(params.device, &frame.models);
        } else {
            self.cached_model_transforms = None;
        }

        // ?? 5. Build batched geometry (tiles, terrain, vectors) ??????
        let tile_batch_key = TileBatchCacheKey::new(
            params.visible_tiles,
            scene_camera_origin,
            params.state.camera().projection(),
        );
        if self.tile_batch_cache_key.as_ref() != Some(&tile_batch_key) {
            self.cached_tile_batches = build_tile_batches(
                params.device,
                params.visible_tiles,
                &self.tile_atlas,
                scene_camera_origin,
                params.state.camera().projection(),
            );
            self.tile_batch_cache_key = Some(tile_batch_key);
        }

        let terrain_batches = if !use_shared_terrain && !materialized_terrain_meshes.is_empty() {
            build_terrain_batches(
                params.device,
                &materialized_terrain_meshes,
                &self.tile_atlas,
                scene_camera_origin,
                params.visible_tiles,
            )
        } else {
            Vec::new()
        };

        let hillshade_batches = if !materialized_terrain_meshes.is_empty()
            && !params.state.hillshade_rasters().is_empty()
        {
            build_hillshade_batches(
                params.device,
                &materialized_terrain_meshes,
                params.state.hillshade_rasters(),
                &self.hillshade_atlas,
                scene_camera_origin,
            )
        } else {
            Vec::new()
        };

        let vector_batch_key =
            self.build_vector_batch_cache_key(params.vector_meshes, scene_camera_origin);
        if self.vector_batch_cache_key.as_ref() != Some(&vector_batch_key) {
            self.cached_vector_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::Generic)
                .map(|mesh| build_vector_batch(params.device, mesh, scene_camera_origin))
                .collect();
            // Basic symbol markers are pre-tessellated, vertex-coloured quads
            // (text/icon symbols go through placed symbols instead), so they
            // reuse the generic vertex format but draw with the non-depth-
            // writing marker pipeline and are never draped.
            self.cached_symbol_marker_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::Symbol)
                .map(|mesh| build_vector_batch(params.device, mesh, scene_camera_origin))
                .collect();
            self.cached_fill_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| {
                    mesh.render_mode == VectorRenderMode::Fill && mesh.fill_pattern.is_none()
                })
                .map(|mesh| {
                    build_fill_batch(
                        params.device,
                        mesh,
                        scene_camera_origin,
                        &self.uniform_buffer,
                        &self.fill_pipeline.uniform_bind_group_layout,
                    )
                })
                .collect();
            self.cached_fill_pattern_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| {
                    mesh.render_mode == VectorRenderMode::Fill && mesh.fill_pattern.is_some()
                })
                .map(|mesh| {
                    build_fill_pattern_batch(
                        params.device,
                        params.queue,
                        mesh,
                        scene_camera_origin,
                        &self.uniform_buffer,
                        &self.fill_pattern_pipeline.uniform_bind_group_layout,
                        &self.fill_pattern_pipeline.texture_bind_group_layout,
                        &self.fill_pattern_sampler,
                    )
                })
                .collect();
            self.cached_fill_extrusion_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::FillExtrusion)
                .map(|mesh| build_fill_extrusion_batch(params.device, mesh, scene_camera_origin))
                .collect();
            self.cached_line_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| {
                    mesh.render_mode == VectorRenderMode::Line && mesh.line_pattern.is_none()
                })
                .map(|mesh| {
                    build_line_batch(
                        params.device,
                        mesh,
                        scene_camera_origin,
                        &self.line_pipeline.style_bind_group_layout,
                    )
                })
                .collect();
            self.cached_line_pattern_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| {
                    mesh.render_mode == VectorRenderMode::Line && mesh.line_pattern.is_some()
                })
                .map(|mesh| {
                    build_line_pattern_batch(
                        params.device,
                        params.queue,
                        mesh,
                        scene_camera_origin,
                        &self.uniform_buffer,
                        &self.line_pattern_pipeline.uniform_bind_group_layout,
                        &self.line_pattern_pipeline.texture_bind_group_layout,
                        &self.fill_pattern_sampler,
                    )
                })
                .collect();
            self.cached_circle_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::Circle)
                .map(|mesh| build_circle_batch(params.device, mesh, scene_camera_origin))
                .collect();
            self.cached_heatmap_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::Heatmap)
                .map(|mesh| build_heatmap_batch(params.device, mesh, scene_camera_origin))
                .collect();
            self.vector_batch_cache_key = Some(vector_batch_key);
        }

        let line_animation_time = frame.line_animation_time as f32;
        let line_pixel_ratio =
            self.height as f32 / params.state.camera().viewport_height().max(1) as f32;
        for batch in self.cached_line_batches.iter_mut().flatten() {
            let mut style_changed = false;
            if batch.style_uniform.animation[1] != 0.0
                && batch.style_uniform.animation[2] != line_animation_time
            {
                batch.style_uniform.animation[2] = line_animation_time;
                style_changed = true;
            }
            if batch.style_uniform.arrow[0] > 0.5 {
                let viewport = [self.width as f32, self.height as f32, line_pixel_ratio];
                if batch.style_uniform.arrow[2] != viewport[0]
                    || batch.style_uniform.arrow[3] != viewport[1]
                    || batch.style_uniform.arrow_viewport[0] != viewport[2]
                {
                    batch.style_uniform.arrow[2] = viewport[0];
                    batch.style_uniform.arrow[3] = viewport[1];
                    batch.style_uniform.arrow_viewport[0] = viewport[2];
                    style_changed = true;
                }
            }
            if style_changed {
                params.queue.write_buffer(
                    &batch.style_buffer,
                    0,
                    bytemuck::bytes_of(&batch.style_uniform),
                );
            }
        }
        for batch in self.cached_line_pattern_batches.iter_mut().flatten() {
            let mut style_changed = false;
            if batch.style_uniform.animation[1] != 0.0
                && batch.style_uniform.animation[2] != line_animation_time
            {
                batch.style_uniform.animation[2] = line_animation_time;
                style_changed = true;
            }
            if batch.style_uniform.arrow[0] > 0.5 {
                let viewport = [self.width as f32, self.height as f32, line_pixel_ratio];
                if batch.style_uniform.arrow[2] != viewport[0]
                    || batch.style_uniform.arrow[3] != viewport[1]
                    || batch.style_uniform.arrow_viewport[0] != viewport[2]
                {
                    batch.style_uniform.arrow[2] = viewport[0];
                    batch.style_uniform.arrow[3] = viewport[1];
                    batch.style_uniform.arrow_viewport[0] = viewport[2];
                    style_changed = true;
                }
            }
            if style_changed {
                params.queue.write_buffer(
                    &batch.style_buffer,
                    0,
                    bytemuck::bytes_of(&batch.style_uniform),
                );
            }
        }

        // Build symbol batch from placed symbols.
        {
            let symbols = &frame.symbols;
            if symbols.is_empty() {
                // Keep atlas resources alive for reuse, but drop draw buffers for
                // this frame because there is no symbol geometry to render.
                self.cached_symbol_batch = None;
                self.cached_occlusion_symbol_batch = None;
                self.symbol_batch_cache_key = None;
            } else {
                let atlas_cache_key =
                    SymbolAtlasCacheKey::new(symbols, self.symbol_provider_revision);
                if self.symbol_atlas_cache_key.as_ref() != Some(&atlas_cache_key) {
                    // Rebuild and upload the glyph atlas only when glyph
                    // dependencies (font stack + codepoints) change.
                    self.symbol_glyph_atlas = rustial_engine::symbols::GlyphAtlas::new();
                    for (font_stack, codepoint) in atlas_cache_key.glyphs.iter() {
                        self.symbol_glyph_atlas
                            .request_text(font_stack, &codepoint.to_string());
                    }
                    self.symbol_glyph_atlas
                        .load_requested(&*self.symbol_glyph_provider);

                    let dims = self.symbol_glyph_atlas.dimensions();
                    if dims[0] > 0 && dims[1] > 0 {
                        let tex = params.device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("symbol_atlas_tex"),
                            size: wgpu::Extent3d {
                                width: dims[0] as u32,
                                height: dims[1] as u32,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::R8Unorm,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING
                                | wgpu::TextureUsages::COPY_DST,
                            view_formats: &[],
                        });
                        params.queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            self.symbol_glyph_atlas.alpha(),
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(dims[0] as u32),
                                rows_per_image: Some(dims[1] as u32),
                            },
                            wgpu::Extent3d {
                                width: dims[0] as u32,
                                height: dims[1] as u32,
                                depth_or_array_layers: 1,
                            },
                        );
                        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                        let atlas_bg =
                            params.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("symbol_atlas_bg"),
                                layout: &self.symbol_pipeline.atlas_bind_group_layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(&view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                                    },
                                ],
                            });
                        self.symbol_atlas_texture = Some((tex, view));
                        self.symbol_atlas_bind_group = Some(atlas_bg);
                    } else {
                        self.symbol_atlas_texture = None;
                        self.symbol_atlas_bind_group = None;
                    }
                    self.symbol_atlas_cache_key = Some(atlas_cache_key.clone());
                    // Atlas metrics feed glyph layout, so batch geometry must be
                    // recomputed whenever atlas content changes.
                    self.symbol_batch_cache_key = None;
                }

                let batch_cache_key = SymbolBatchCacheKey::new(
                    symbols,
                    scene_camera_origin,
                    params.state.camera().projection(),
                    atlas_cache_key.fingerprint(),
                    self.symbol_provider_revision,
                );
                if self.symbol_batch_cache_key.as_ref() != Some(&batch_cache_key) {
                    // Layout and batch upload are expensive; rebuild only when
                    // symbol content/layout inputs or camera-relative inputs change.
                    let mut laid_out_symbols: Vec<rustial_engine::symbols::PlacedSymbol> =
                        symbols.to_vec();
                    rustial_engine::symbols::layout_symbol_glyphs(
                        &mut laid_out_symbols,
                        &self.symbol_glyph_atlas,
                    );
                    self.cached_symbol_batch = build_symbol_batch(
                        params.device,
                        &laid_out_symbols,
                        &self.symbol_glyph_atlas,
                        scene_camera_origin,
                        self.symbol_glyph_atlas.render_em_px(),
                    );
                    let mut occlusion_symbols = symbols_for_occlusion(symbols);
                    rustial_engine::symbols::layout_symbol_glyphs(
                        &mut occlusion_symbols,
                        &self.symbol_glyph_atlas,
                    );
                    self.cached_occlusion_symbol_batch = build_symbol_batch(
                        params.device,
                        &occlusion_symbols,
                        &self.symbol_glyph_atlas,
                        scene_camera_origin,
                        self.symbol_glyph_atlas.render_em_px(),
                    );
                    self.symbol_batch_cache_key = Some(batch_cache_key);
                }
            }
        }

        self.build_symbol_icon_batches(
            params.device,
            params.queue,
            &frame.symbols,
            scene_camera_origin,
        );

        // Build placeholder quad batch for loading tiles.
        self.cached_placeholder_batch = build_placeholder_batches(
            params.device,
            &frame.placeholders,
            params.state.placeholder_style(),
            scene_camera_origin,
        );

        // Build image overlay batches.
        self.build_image_overlay_batches(
            params.device,
            params.queue,
            &frame.image_overlays,
            scene_camera_origin,
        );

        // Ensure shared terrain resources are prepared before render pass.
        if use_shared_terrain {
            for mesh in terrain_meshes {
                self.get_or_create_shared_grid(params.device, mesh.grid_resolution);
                // Prepare terrain tile bind groups for all three pipeline kinds.
                let ctx = TerrainTileBindContext {
                    state: params.state,
                    scene_origin: scene_camera_origin,
                    visible_tiles: params.visible_tiles,
                };
                for kind in [
                    TerrainPipelineKind::Terrain,
                    TerrainPipelineKind::TerrainData,
                    TerrainPipelineKind::Hillshade,
                ] {
                    self.get_or_create_terrain_tile_bind(
                        params.device,
                        params.queue,
                        mesh,
                        &ctx,
                        kind,
                    );
                }
            }
        }

        let grid_scalar_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::GridScalar { .. }))
            .collect();
        let visible_grid_scalar_overlays: Vec<_> = grid_scalar_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let grid_extrusion_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::GridExtrusion { .. }))
            .collect();
        let visible_grid_extrusion_overlays: Vec<_> = grid_extrusion_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let column_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Columns { .. }))
            .collect();
        let visible_column_overlays: Vec<_> = column_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let point_cloud_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Points { .. }))
            .collect();
        let visible_point_cloud_overlays: Vec<_> = point_cloud_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let marker_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Markers { .. }))
            .collect();
        let visible_marker_overlays: Vec<_> = marker_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let halo_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Halos { .. }))
            .collect();
        let visible_halo_overlays: Vec<_> = halo_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let agent_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Agents { .. }))
            .collect();
        let visible_agent_overlays: Vec<_> = agent_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let terrain_fingerprint = TerrainDataDirtyState::terrain_fingerprint(terrain_meshes);
        if !visible_grid_scalar_overlays.is_empty() {
            for overlay in &visible_grid_scalar_overlays {
                self.get_or_create_grid_scalar_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                    terrain_fingerprint,
                );
            }
        }
        if !visible_column_overlays.is_empty() {
            self.get_or_create_shared_column_mesh(params.device);
            for overlay in &visible_column_overlays {
                self.get_or_create_column_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                );
            }
        }
        if !visible_point_cloud_overlays.is_empty() {
            self.get_or_create_shared_column_mesh(params.device);
            for overlay in &visible_point_cloud_overlays {
                self.get_or_create_point_cloud_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                );
            }
        }
        if !visible_marker_overlays.is_empty() {
            for overlay in &visible_marker_overlays {
                self.get_or_create_marker_overlay(
                    params.device,
                    overlay,
                    params.state,
                    scene_camera_origin,
                    terrain_fingerprint,
                );
            }
        }
        if !visible_agent_overlays.is_empty() {
            self.get_or_create_shared_agent_meshes(params.device);
            for overlay in &visible_agent_overlays {
                self.get_or_create_agent_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                );
            }
        }
        if !visible_halo_overlays.is_empty() {
            self.get_or_create_shared_halo_mesh(params.device);
            for overlay in &visible_halo_overlays {
                self.get_or_create_halo_overlay(
                    params.device,
                    overlay,
                    params.state,
                    scene_camera_origin,
                    terrain_fingerprint,
                );
            }
        }
        let construction_grids = self.prepare_construction_grids(
            params.device,
            params.queue,
            visualization,
            params.state,
        );
        if !visible_grid_extrusion_overlays.is_empty() {
            for overlay in &visible_grid_extrusion_overlays {
                self.get_or_create_grid_extrusion_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                    terrain_fingerprint,
                );
            }
        }

        // ?? 6. Render pass ??????????????????????????????????????????????
        let mut encoder = params
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rustial_encoder"),
            });

        let has_heatmap = !self.cached_heatmap_batches.is_empty()
            && self.cached_heatmap_batches.iter().any(|b| b.is_some());

        let has_drape = frame.drape_enabled && !terrain_meshes.is_empty();

        let has_raster_particle = params.state.computed_raster_particle().enabled;

        let painter_plan = PainterPlan::full(
            !terrain_meshes.is_empty(),
            !params.state.hillshade_rasters().is_empty(),
            has_heatmap,
            params.state.computed_shadow().enabled,
            has_drape,
            has_precipitation,
            has_raster_particle,
        );

        for painter_pass in painter_plan.iter() {
            match painter_pass {
                PainterPass::SkyAtmosphere => {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_sky_atmosphere"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: params.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: clear_color[0] as f64,
                                    g: clear_color[1] as f64,
                                    b: clear_color[2] as f64,
                                    a: clear_color[3] as f64,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });

                    // Draw the atmosphere sky (fullscreen triangle at depth 1.0).
                    // The sky shader discards when sky_enabled < 0.5.
                    if params.state.computed_sky().sky_enabled > 0.5 {
                        pass.set_pipeline(&self.sky_pipeline.pipeline);
                        pass.set_bind_group(0, &self.sky_uniform_bind_group, &[]);
                        pass.draw(0..3, 0..1);
                    }
                }
                PainterPass::TerrainData => {
                    // Conditional terrain-data refresh: skip redrawing
                    // the depth / coordinate interaction buffers when the
                    // view-projection matrix and the terrain tile set
                    // haven't changed since the last render.  This mirrors
                    // MapLibre's `maybeDrawDepthAndCoords(false)` pattern.
                    if !self.terrain_data_dirty.needs_update(&vp, terrain_meshes) {
                        continue;
                    }
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_pass_terrain_data"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: self.terrain_interaction_buffers.coord_view(),
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: self.terrain_interaction_buffers.depth_view(),
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(1.0),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            ..Default::default()
                        });
                        if use_shared_terrain {
                            self.render_shared_terrain_data_tiles(
                                &mut pass,
                                params.state,
                                terrain_meshes,
                            );
                        } else {
                            self.render_terrain_data_batches(&mut pass, &terrain_batches);
                        }
                    }
                    self.terrain_data_dirty.mark_clean(&vp, terrain_meshes);
                }
                PainterPass::ShadowDepth => {
                    let shadow = params.state.computed_shadow();
                    let cascade_count = (shadow.cascade_count as usize)
                        .min(self.shadow_map_views.len())
                        .min(self.shadow_depth_bind_groups.len());

                    // Upload all cascade light VPs upfront.
                    for cascade_idx in 0..cascade_count {
                        let light_vp_bytes: &[u8] =
                            bytemuck::cast_slice(&shadow.light_matrices[cascade_idx]);
                        params.queue.write_buffer(
                            &self.shadow_depth_uniform_buffers[cascade_idx],
                            0,
                            light_vp_bytes,
                        );
                    }

                    for cascade_idx in 0..cascade_count {
                        // Shadow depth render pass (depth-only, no colour attachment).
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_pass_shadow_depth"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: &self.shadow_map_views[cascade_idx],
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(1.0),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            ..Default::default()
                        });

                        // Render fill-extrusion casters into shadow map.
                        if self
                            .cached_fill_extrusion_batches
                            .iter()
                            .any(|b| b.is_some())
                        {
                            pass.set_pipeline(&self.shadow_fill_extrusion_pipeline.pipeline);
                            pass.set_bind_group(
                                0,
                                &self.shadow_depth_bind_groups[cascade_idx],
                                &[],
                            );
                            for batch in self.cached_fill_extrusion_batches.iter().flatten() {
                                pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                                pass.set_index_buffer(
                                    batch.index_buffer.slice(..),
                                    wgpu::IndexFormat::Uint32,
                                );
                                pass.draw_indexed(0..batch.index_count, 0, 0..1);
                            }
                        }

                        // Render model casters into shadow map.
                        if let Some(ref cached) = self.cached_model_transforms {
                            if cached.draw_count > 0 {
                                pass.set_pipeline(&self.shadow_model_pipeline.pipeline);
                                pass.set_bind_group(
                                    0,
                                    &self.shadow_depth_bind_groups[cascade_idx],
                                    &[],
                                );
                                for (i, draw) in frame.models.iter().enumerate() {
                                    let dyn_offset = (i * cached.stride) as u32;
                                    if !matches!(draw.material().alpha_mode, AlphaMode::Blend) {
                                        if let Some(asset_id) = self.model_asset_id(&draw.asset) {
                                            let key = ModelGeometryCacheKey {
                                                asset: asset_id,
                                                geometry: draw.geometry,
                                                primitive: draw.primitive,
                                            };
                                            if let Some(cached_geometry) =
                                                self.model_geometry_cache.get(&key)
                                            {
                                                pass.set_bind_group(
                                                    1,
                                                    &cached.bind_group,
                                                    &[dyn_offset],
                                                );
                                                pass.set_vertex_buffer(
                                                    0,
                                                    cached_geometry.vertex_buffer.slice(..),
                                                );
                                                pass.set_index_buffer(
                                                    cached_geometry.index_buffer.slice(..),
                                                    wgpu::IndexFormat::Uint32,
                                                );
                                                pass.draw_indexed(
                                                    0..cached_geometry.index_count,
                                                    0,
                                                    0..1,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                PainterPass::DrapeLayers => {
                    // Render drapeable vector layers (fill, line, generic)
                    // into per-tile off-screen Rgba8 textures.  These
                    // textures are later sampled by the terrain drape
                    // pipeline in the OpaqueScene pass.
                    self.render_drape_tiles(
                        &mut encoder,
                        params.device,
                        params.queue,
                        params.state,
                        terrain_meshes,
                        scene_camera_origin,
                    );
                }
                PainterPass::OpaqueScene => {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_opaque"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: params.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });

                    // Translucent ground (subsurface inspection): opaque 3D
                    // content is drawn first so the ground, drawn without
                    // depth writes, blends over the parts buried beneath it.
                    let ground_translucent = params.state.ground_translucency().is_some();
                    if ground_translucent {
                        if !visible_grid_extrusion_overlays.is_empty() {
                            self.render_grid_extrusion_overlays(
                                &mut pass,
                                &visible_grid_extrusion_overlays,
                            );
                        }
                        if !visible_column_overlays.is_empty() {
                            self.render_column_overlays(&mut pass, &visible_column_overlays);
                        }
                        if !visible_point_cloud_overlays.is_empty() {
                            self.render_point_cloud_overlays(
                                &mut pass,
                                &visible_point_cloud_overlays,
                            );
                        }
                        self.render_fill_extrusion_batches(
                            &mut pass,
                            &self.cached_fill_extrusion_batches,
                        );
                        if !frame.models.is_empty() {
                            self.render_models(&mut pass, &frame.models);
                        }
                    } else if let Some(ref ph_batch) = self.cached_placeholder_batch {
                        // Draw loading placeholder quads behind tiles so
                        // loaded imagery naturally occludes them. They write
                        // depth, so they are skipped under a translucent
                        // ground where they would hide buried content.
                        pass.set_pipeline(&self.vector_pipeline.pipeline);
                        pass.set_bind_group(0, &self.vector_uniform_bind_group, &[]);
                        pass.set_vertex_buffer(0, ph_batch.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            ph_batch.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..ph_batch.index_count, 0, 0..1);
                    }

                    if use_shared_terrain {
                        if has_drape {
                            self.render_shared_draped_terrain_tiles(
                                &mut pass,
                                terrain_meshes,
                                params.visible_tiles,
                                ground_translucent,
                            );
                        } else {
                            self.render_shared_terrain_tiles(
                                &mut pass,
                                terrain_meshes,
                                params.visible_tiles,
                                ground_translucent,
                            );
                        }
                    } else if !terrain_batches.is_empty() {
                        self.render_terrain_batches(
                            &mut pass,
                            &terrain_batches,
                            ground_translucent,
                        );
                    } else {
                        self.render_tile_batches(
                            &mut pass,
                            &self.cached_tile_batches,
                            ground_translucent,
                        );
                    }

                    if !visible_grid_scalar_overlays.is_empty() {
                        self.render_grid_scalar_overlays(&mut pass, &visible_grid_scalar_overlays);
                    }
                    if !ground_translucent {
                        if !visible_grid_extrusion_overlays.is_empty() {
                            self.render_grid_extrusion_overlays(
                                &mut pass,
                                &visible_grid_extrusion_overlays,
                            );
                        }
                        if !visible_column_overlays.is_empty() {
                            self.render_column_overlays(&mut pass, &visible_column_overlays);
                        }
                        if !visible_point_cloud_overlays.is_empty() {
                            self.render_point_cloud_overlays(
                                &mut pass,
                                &visible_point_cloud_overlays,
                            );
                        }
                    }
                    if !visible_marker_overlays.is_empty() {
                        self.render_marker_overlays(&mut pass, &visible_marker_overlays);
                    }
                    if !visible_agent_overlays.is_empty() {
                        self.render_agent_overlays(&mut pass, &visible_agent_overlays);
                    }

                    // When drape is active, drapeable layers (fill,
                    // generic vector) are already rendered into per-tile
                    // textures and composited via the drape-terrain
                    // pipeline.  Only non-draped layers render here.
                    // Line layers still render directly (different vertex
                    // format requires a dedicated drape line pipeline;
                    // future enhancement).
                    if !has_drape {
                        self.render_vector_batches(&mut pass, &self.cached_vector_batches);
                        self.render_fill_batches(&mut pass, &self.cached_fill_batches);
                        self.render_fill_pattern_batches(
                            &mut pass,
                            &self.cached_fill_pattern_batches,
                        );
                    }
                    if !ground_translucent {
                        self.render_fill_extrusion_batches(
                            &mut pass,
                            &self.cached_fill_extrusion_batches,
                        );
                    }
                    self.render_line_batches(&mut pass, &self.cached_line_batches, false);
                    self.render_line_pattern_batches(
                        &mut pass,
                        &self.cached_line_pattern_batches,
                        false,
                    );
                    self.render_circle_batches(&mut pass, &self.cached_circle_batches);
                    // Heatmap is now rendered in its own two-pass pipeline
                    // (HeatmapAccumulation → HeatmapColormap) rather than
                    // directly into the opaque scene.
                    self.render_image_overlay_batches(&mut pass);
                    // Basic markers sit with the symbol family: after the
                    // geometry layers, just before placed text/icon glyphs.
                    self.render_symbol_marker_batches(&mut pass);

                    if !ground_translucent && !frame.models.is_empty() {
                        self.render_models(&mut pass, &frame.models);
                    }

                    // Draw each opted-in label's dim fallback first with no
                    // depth test, then its ordinary depth-tested geometry.
                    self.render_symbol_icon_batches(&mut pass, true);
                    self.render_symbol_batch(&mut pass, true);
                    self.render_symbol_icon_batches(&mut pass, false);
                    self.render_symbol_batch(&mut pass, false);
                    // Always-on-top lines are deferred until every scene
                    // primitive (including models and placed symbols) has
                    // been drawn, matching the overlay policy's contract.
                    self.render_line_batches(&mut pass, &self.cached_line_batches, true);
                    self.render_line_pattern_batches(
                        &mut pass,
                        &self.cached_line_pattern_batches,
                        true,
                    );
                }
                PainterPass::HeatmapAccumulation => {
                    // Pass 1: Render Gaussian-weighted heatmap points into
                    // the off-screen R16Float accumulation texture.
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_heatmap_accum"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.heatmap_accum_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.0,
                                    g: 0.0,
                                    b: 0.0,
                                    a: 0.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    self.render_heatmap_batches(&mut pass, &self.cached_heatmap_batches);
                }
                PainterPass::HeatmapColormap => {
                    // Pass 2: Fullscreen triangle reads the accumulated
                    // weight texture and maps it through a colour ramp,
                    // compositing onto the main surface.
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_heatmap_colormap"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: params.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(&self.heatmap_colormap_pipeline.pipeline);
                    pass.set_bind_group(0, &self.heatmap_colormap_uniform_bind_group, &[]);
                    pass.set_bind_group(1, &self.heatmap_colormap_textures_bind_group, &[]);
                    pass.draw(0..3, 0..1); // fullscreen triangle
                }
                PainterPass::HillshadeOverlay => {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_hillshade_overlay"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: params.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });

                    if use_shared_terrain {
                        self.render_shared_hillshade_tiles(&mut pass, params.state, terrain_meshes);
                    } else {
                        self.render_hillshade_batches(&mut pass, &hillshade_batches);
                    }
                }
                PainterPass::Precipitation => {
                    // Compute how many particles to draw based on density.
                    let rain = params.state.computed_rain();
                    let snow = params.state.computed_snow();
                    let precip = if rain.enabled { rain } else { snow };
                    let draw_count = precip.particle_count.min(MAX_PARTICLES);
                    if draw_count == 0 {
                        continue;
                    }
                    let index_count = draw_count * 6;

                    // Particle pass (no depth, alpha blended).
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_pass_precipitation_particles"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: params.color_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.precipitation_pipeline.particle_pipeline);
                        pass.set_bind_group(0, &self.precipitation_uniform_bind_group, &[]);
                        pass.set_vertex_buffer(0, self.precipitation_vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            self.precipitation_index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..index_count, 0, 0..1);
                    }

                    // Vignette overlay (fullscreen triangle).
                    if precip.vignette[0] > 0.001 {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_pass_precipitation_vignette"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: params.color_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.precipitation_pipeline.vignette_pipeline);
                        pass.set_bind_group(0, &self.precipitation_uniform_bind_group, &[]);
                        pass.draw(0..3, 0..1);
                    }
                }
                PainterPass::RasterParticle => {
                    let rp = params.state.computed_raster_particle();
                    if !rp.enabled {
                        continue;
                    }
                    let particle_count = rp.particle_count;
                    let src = self.raster_particle_ping;
                    let dst = 1 - src;

                    // Sub-pass 1: Fade — read trail[src], write trail[dst].
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_rp_fade"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.raster_particle_trail_views[dst],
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
                        pass.set_pipeline(&self.raster_particle_pipeline.fade_pipeline);
                        pass.set_bind_group(0, &self.raster_particle_uniform_bg, &[]);
                        pass.set_bind_group(1, &self.raster_particle_trail_bgs[src], &[]);
                        pass.draw(0..3, 0..1);
                    }

                    // Sub-pass 2: Draw — render particles onto trail[dst].
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_rp_draw"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.raster_particle_trail_views[dst],
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.raster_particle_pipeline.draw_pipeline);
                        pass.set_bind_group(0, &self.raster_particle_uniform_bg, &[]);
                        pass.set_bind_group(1, &self.raster_particle_velocity_bg, &[]);
                        pass.set_bind_group(2, &self.raster_particle_storage_ro_bg, &[]);
                        pass.draw(0..particle_count, 0..1);
                    }

                    // Sub-pass 3: Advect — compute shader advances positions.
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("rustial_rp_advect"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.raster_particle_pipeline.advect_pipeline);
                        pass.set_bind_group(0, &self.raster_particle_uniform_bg, &[]);
                        pass.set_bind_group(1, &self.raster_particle_velocity_bg, &[]);
                        pass.set_bind_group(2, &self.raster_particle_storage_rw_bg, &[]);
                        let workgroups = particle_count.div_ceil(64);
                        pass.dispatch_workgroups(workgroups, 1, 1);
                    }

                    // Sub-pass 4: Composite — blit trail[dst] onto the scene.
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_rp_composite"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: params.color_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.raster_particle_pipeline.composite_pipeline);
                        pass.set_bind_group(0, &self.raster_particle_uniform_bg, &[]);
                        pass.set_bind_group(1, &self.raster_particle_composite_bgs[dst], &[]);
                        pass.draw(0..3, 0..1);
                    }

                    // Flip ping-pong.
                    self.raster_particle_ping = dst;
                }
            }
        }

        if !construction_grids.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rustial_pass_construction_grid"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: params.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.construction_grid_view_bind_group, &[]);
            for layer_id in &construction_grids {
                let Some(cached) = self.construction_grid_cache.get(layer_id) else {
                    continue;
                };
                pass.set_pipeline(self.construction_grid_pipeline.pipeline(cached.depth));
                pass.set_bind_group(1, &cached.bind_group, &[]);
                pass.draw(0..6, 0..1);
            }
        }

        if !visible_halo_overlays.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rustial_pass_halo_overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: params.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            self.render_halo_overlays(&mut pass, &visible_halo_overlays);
        }

        // ?? 7. Submit ???????????????????????????????????????????????????
        params.queue.submit(std::iter::once(encoder.finish()));

        self.prune_height_texture_cache(terrain_meshes);
        self.prune_terrain_tile_bind_cache(terrain_meshes);
        self.prune_drape_tile_cache(terrain_meshes);
        self.prune_grid_scalar_overlay_cache(&grid_scalar_overlays);
        self.prune_grid_extrusion_overlay_cache(&grid_extrusion_overlays);
        self.prune_column_overlay_cache(&column_overlays);
        self.prune_point_cloud_overlay_cache(&point_cloud_overlays);
        self.prune_marker_overlay_cache(&marker_overlays);
        self.prune_agent_overlay_cache(&agent_overlays);
        self.prune_halo_overlay_cache(&halo_overlays);
        self.construction_grid_cache.retain(|layer_id, _| {
            visualization.iter().any(|overlay| {
                matches!(
                    overlay,
                    VisualizationOverlay::ConstructionGrid { layer_id: id, .. } if id == layer_id
                )
            })
        });
        self.prune_model_cache_to_budget();

        // ?? 8. Atlas end-of-frame eviction ??????????????????????????????
        let tile_count_before = self.tile_atlas.len();
        self.tile_atlas.end_frame();
        if self.tile_atlas.len() != tile_count_before {
            self.tile_batch_cache_key = None;
        }
        self.hillshade_atlas.end_frame();
    }
}
