//! Renderer construction: pipelines, bind groups, and persistent GPU resources.

use super::*;

impl WgpuMapRenderer {
    /// Create a new renderer.
    ///
    /// # Arguments
    ///
    /// * `device` -- WGPU device.
    /// * `_queue` -- WGPU queue (reserved for future lazy init; unused today).
    /// * `format` -- Colour target format (must match the surface's preferred format).
    /// * `width`  -- Initial surface width in pixels.
    /// * `height` -- Initial surface height in pixels.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let tile_pipeline = TilePipeline::new(device, format);
        let terrain_pipeline =
            TerrainPipeline::new(device, format, &tile_pipeline.uniform_bind_group_layout);
        let terrain_data_pipeline = TerrainDataPipeline::new(device);
        let hillshade_pipeline = HillshadePipeline::new(device, format);
        let grid_scalar_pipeline = GridScalarPipeline::new(device, format);
        let grid_extrusion_pipeline = GridExtrusionPipeline::new(device, format);
        let column_pipeline = ColumnPipeline::new(device, format);
        let agent_pipeline = AgentPipeline::new(device, format);
        let vector_pipeline = VectorPipeline::new(device, format);
        let fill_pipeline = FillPipeline::new(device, format);
        let fill_pattern_pipeline = FillPatternPipeline::new(device, format);
        let fill_extrusion_pipeline = FillExtrusionPipeline::new(device, format);
        let line_pipeline = LinePipeline::new(device, format);
        let line_pattern_pipeline = LinePatternPipeline::new(device, format);
        let circle_pipeline = CirclePipeline::new(device, format);
        let marker_pipeline = MarkerPipeline::new(device, format);
        let halo_pipeline = HaloPipeline::new(device, format);
        let construction_grid_pipeline = ConstructionGridPipeline::new(device, format);
        let heatmap_pipeline = HeatmapPipeline::new(device);
        let heatmap_colormap_pipeline = HeatmapColormapPipeline::new(device, format);
        let symbol_pipeline = SymbolPipeline::new(device, format);
        let symbol_icon_pipeline =
            SymbolIconPipeline::new(device, format, &symbol_pipeline.uniform_bind_group_layout);
        let model_pipeline = ModelPipeline::new(device, format);
        let image_overlay_pipeline = ImageOverlayPipeline::new(device, format);
        let sky_pipeline = SkyPipeline::new(device, format);
        let precipitation_pipeline = PrecipitationPipeline::new(device, format);

        // Shared uniform buffer (view-projection + fog parameters).
        let uniform_data = ViewProjUniform::from_dmat4(&glam::DMat4::IDENTITY);
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rustial_uniform_buf"),
            contents: bytemuck::bytes_of(&uniform_data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Four bind groups pointing to the same buffer -- one per pipeline.
        // Each pipeline may have a different `BindGroupLayout` (even though
        // the layout *happens* to be identical today) so we create separate
        // bind groups to stay correct if layouts diverge.
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_uniform_bg"),
            layout: &tile_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let column_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_column_uniform_bg"),
            layout: &column_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let agent_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_agent_uniform_bg"),
            layout: &agent_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let grid_extrusion_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_grid_extrusion_uniform_bg"),
                layout: &grid_extrusion_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let terrain_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_terrain_uniform_bg"),
            layout: &terrain_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let hillshade_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_hillshade_uniform_bg"),
            layout: &hillshade_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let grid_scalar_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_grid_scalar_uniform_bg"),
            layout: &grid_scalar_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let vector_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_vector_uniform_bg"),
            layout: &vector_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let fill_extrusion_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_fill_extrusion_uniform_bg"),
                layout: &fill_extrusion_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let model_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_model_uniform_bg"),
            layout: &model_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let line_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_line_uniform_bg"),
            layout: &line_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let circle_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_circle_uniform_bg"),
            layout: &circle_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let marker_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_marker_uniform_bg"),
            layout: &marker_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let halo_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_halo_uniform_bg"),
            layout: &halo_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let construction_grid_view_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_construction_grid_view_bg"),
                layout: &construction_grid_pipeline.view_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let heatmap_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_heatmap_uniform_bg"),
            layout: &heatmap_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let heatmap_colormap_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_heatmap_colormap_uniform_bg"),
                layout: &heatmap_colormap_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let symbol_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_symbol_uniform_bg"),
            layout: &symbol_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let image_overlay_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_image_overlay_uniform_bg"),
                layout: &image_overlay_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        // Sky pipeline has its own dedicated uniform buffer (different layout).
        let sky_uniform_data = SkyUniform::default();
        let sky_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rustial_sky_uniform_buf"),
            contents: bytemuck::bytes_of(&sky_uniform_data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let sky_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_sky_uniform_bg"),
            layout: &sky_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sky_uniform_buffer.as_entire_binding(),
            }],
        });

        // Precipitation uniform buffer + static particle VBO.
        let precip_uniform_data = PrecipitationUniform::default();
        let precipitation_uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_precipitation_uniform_buf"),
                contents: bytemuck::bytes_of(&precip_uniform_data),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let precipitation_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_precipitation_uniform_bg"),
                layout: &precipitation_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: precipitation_uniform_buffer.as_entire_binding(),
                }],
            });
        let particle_verts = generate_particle_vertices(MAX_PARTICLES);
        let precipitation_vertex_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_precipitation_vbo"),
                contents: bytemuck::cast_slice(&particle_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let particle_indices = generate_particle_indices(MAX_PARTICLES);
        let _precipitation_index_count = particle_indices.len() as u32;
        let precipitation_index_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_precipitation_ibo"),
                contents: bytemuck::cast_slice(&particle_indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        // -- Raster-particle flow-field resources -------------------------
        let trail_format = wgpu::TextureFormat::Rgba8Unorm;
        let raster_particle_pipeline = RasterParticlePipeline::new(device, format, trail_format);

        let rp_uniform_data = RasterParticleUniform::default();
        let raster_particle_uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_rp_uniform_buf"),
                contents: bytemuck::bytes_of(&rp_uniform_data),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let raster_particle_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_rp_uniform_bg"),
            layout: &raster_particle_pipeline.uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: raster_particle_uniform_buffer.as_entire_binding(),
            }],
        });

        // Initial particle positions (deterministic).
        let rp_default_count = 4096u32;
        let rp_positions = generate_initial_positions(rp_default_count);
        let raster_particle_position_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_rp_positions"),
                contents: bytemuck::cast_slice(&rp_positions),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

        let raster_particle_storage_ro_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_rp_storage_ro_bg"),
            layout: &raster_particle_pipeline.storage_ro_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: raster_particle_position_buffer.as_entire_binding(),
            }],
        });
        let raster_particle_storage_rw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_rp_storage_rw_bg"),
            layout: &raster_particle_pipeline.storage_rw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: raster_particle_position_buffer.as_entire_binding(),
            }],
        });

        // Velocity texture (1×1 placeholder; replaced when FlowField is set).
        let raster_particle_velocity_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rustial_rp_velocity_tex"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let raster_particle_velocity_view =
            raster_particle_velocity_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let raster_particle_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_rp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Rg32Float velocity textures are non-filterable, so the sampler bound
        // alongside them must use Nearest filtering and be NonFiltering at the
        // bind-group-layout level.
        let raster_particle_velocity_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_rp_velocity_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let raster_particle_velocity_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_rp_velocity_bg"),
            layout: &raster_particle_pipeline.velocity_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&raster_particle_velocity_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&raster_particle_velocity_view),
                },
            ],
        });

        // Trail textures (ping-pong pair).
        let create_trail_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: TRAIL_TEXTURE_SIZE,
                    height: TRAIL_TEXTURE_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: trail_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        };
        let raster_particle_trail_textures = [
            create_trail_tex("rustial_rp_trail_0"),
            create_trail_tex("rustial_rp_trail_1"),
        ];
        let raster_particle_trail_views = [
            raster_particle_trail_textures[0].create_view(&wgpu::TextureViewDescriptor::default()),
            raster_particle_trail_textures[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];

        let make_trail_bg = |idx: usize, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &raster_particle_pipeline.texture_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Sampler(&raster_particle_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &raster_particle_trail_views[idx],
                        ),
                    },
                ],
            })
        };
        let raster_particle_trail_bgs = [
            make_trail_bg(0, "rustial_rp_trail_bg_0"),
            make_trail_bg(1, "rustial_rp_trail_bg_1"),
        ];
        let raster_particle_composite_bgs = [
            make_trail_bg(0, "rustial_rp_composite_bg_0"),
            make_trail_bg(1, "rustial_rp_composite_bg_1"),
        ];

        let terrain_data_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_terrain_data_uniform_bg"),
                layout: &terrain_data_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });

        let grid_scalar_ramp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_grid_scalar_ramp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let fill_pattern_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_fill_pattern_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Clamp to at least 1x1 so the depth texture is always valid.
        let w = width.max(1);
        let h = height.max(1);
        let depth_view = create_depth_texture(device, w, h);
        let terrain_interaction_buffers = TerrainInteractionBuffers::new(device, w, h);

        // -- Heatmap off-screen resources ---------------------------------
        let (heatmap_accum_texture, heatmap_accum_view) =
            create_heatmap_accum_texture(device, w, h);
        let heatmap_ramp_texture = create_default_heatmap_ramp_texture(device, queue);
        let heatmap_ramp_view =
            heatmap_ramp_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let heatmap_colormap_textures_bind_group = create_heatmap_colormap_bind_group(
            device,
            &heatmap_colormap_pipeline.textures_bind_group_layout,
            &heatmap_accum_view,
            &heatmap_ramp_view,
            &sampler,
        );

        // -- Shadow map resources -----------------------------------------
        let shadow_fill_extrusion_pipeline =
            crate::pipeline::shadow_pipeline::ShadowFillExtrusionPipeline::new(device);
        let shadow_model_pipeline =
            crate::pipeline::shadow_pipeline::ShadowModelPipeline::new(device);

        let shadow_map_resolution = 2048u32;
        let (shadow_map_textures, shadow_map_views) =
            create_shadow_map_textures(device, shadow_map_resolution, 2);

        let shadow_comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_shadow_comparison_sampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let shadow_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rustial_shadow_params_buffer"),
            size: 160, // 2 × mat4 (128) + 2 × vec4 (32) = 160
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_depth_uniform_buffers: Vec<wgpu::Buffer> = (0..2)
            .map(|i| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("rustial_shadow_depth_uniform_{i}")),
                    size: 64, // mat4x4<f32>
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();

        let shadow_depth_bind_groups: Vec<wgpu::BindGroup> = shadow_depth_uniform_buffers
            .iter()
            .enumerate()
            .map(|(i, buf)| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("rustial_shadow_depth_bg_{i}")),
                    layout: &shadow_fill_extrusion_pipeline.uniform_bind_group_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    }],
                })
            })
            .collect();

        let shadow_receiver_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_shadow_receiver_bg"),
            layout: &fill_extrusion_pipeline.shadow_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_map_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&shadow_map_views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&shadow_comparison_sampler),
                },
            ],
        });

        // -- Drape (render-to-texture for terrain) ------------------------
        let drape_pipeline = crate::pipeline::drape_pipeline::DrapePipeline::new(device);
        let drape_terrain_pipeline = crate::pipeline::drape_pipeline::DrapeTerrainPipeline::new(
            device,
            format,
            &terrain_pipeline.uniform_bind_group_layout,
            &terrain_pipeline.texture_bind_group_layout,
            &terrain_pipeline.tile_bind_group_layout,
        );
        let drape_uniform_data = crate::pipeline::drape_pipeline::DrapeUniform {
            ortho_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
        };
        let drape_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rustial_drape_uniform_buf"),
            contents: bytemuck::bytes_of(&drape_uniform_data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let drape_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_drape_uniform_bg"),
            layout: &drape_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: drape_uniform_buffer.as_entire_binding(),
            }],
        });
        let drape_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_drape_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // -- 1×1 white placeholder texture for unused PBR material slots ----
        let model_placeholder_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("model_placeholder_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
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
                texture: &model_placeholder_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let model_placeholder_texture_view =
            model_placeholder_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let model_material_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("model_material_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        Self {
            tile_pipeline,
            terrain_pipeline,
            terrain_data_pipeline,
            hillshade_pipeline,
            grid_scalar_pipeline,
            grid_extrusion_pipeline,
            column_pipeline,
            agent_pipeline,
            vector_pipeline,
            fill_pipeline,
            fill_pattern_pipeline,
            fill_extrusion_pipeline,
            line_pipeline,
            line_pattern_pipeline,
            circle_pipeline,
            marker_pipeline,
            halo_pipeline,
            construction_grid_pipeline,
            heatmap_pipeline,
            heatmap_colormap_pipeline,
            symbol_pipeline,
            symbol_icon_pipeline,
            model_pipeline,
            image_overlay_pipeline,
            sky_pipeline,
            uniform_buffer,
            uniform_bind_group,
            terrain_uniform_bind_group,
            terrain_data_uniform_bind_group,
            hillshade_uniform_bind_group,
            grid_scalar_uniform_bind_group,
            grid_extrusion_uniform_bind_group,
            column_uniform_bind_group,
            agent_uniform_bind_group,
            vector_uniform_bind_group,
            fill_extrusion_uniform_bind_group,
            model_uniform_bind_group,
            line_uniform_bind_group,
            circle_uniform_bind_group,
            marker_uniform_bind_group,
            halo_uniform_bind_group,
            construction_grid_view_bind_group,
            heatmap_uniform_bind_group,
            heatmap_colormap_uniform_bind_group,
            heatmap_accum_texture,
            heatmap_accum_view,
            _heatmap_ramp_texture: heatmap_ramp_texture,
            heatmap_ramp_view,
            heatmap_colormap_textures_bind_group,
            symbol_uniform_bind_group,
            image_overlay_uniform_bind_group,
            sky_uniform_buffer,
            sky_uniform_bind_group,
            precipitation_pipeline,
            precipitation_uniform_buffer,
            precipitation_uniform_bind_group,
            precipitation_vertex_buffer,
            precipitation_index_buffer,
            raster_particle_pipeline,
            raster_particle_uniform_buffer,
            raster_particle_uniform_bg,
            _raster_particle_position_buffer: raster_particle_position_buffer,
            raster_particle_storage_ro_bg,
            raster_particle_storage_rw_bg,
            _raster_particle_velocity_texture: raster_particle_velocity_texture,
            _raster_particle_velocity_view: raster_particle_velocity_view,
            raster_particle_velocity_bg,
            _raster_particle_trail_textures: raster_particle_trail_textures,
            raster_particle_trail_views,
            raster_particle_trail_bgs,
            raster_particle_composite_bgs,
            _raster_particle_sampler: raster_particle_sampler,
            raster_particle_ping: 0,
            shadow_fill_extrusion_pipeline,
            shadow_model_pipeline,
            _shadow_map_textures: shadow_map_textures,
            shadow_map_views,
            _shadow_comparison_sampler: shadow_comparison_sampler,
            shadow_params_buffer,
            shadow_depth_uniform_buffers,
            shadow_depth_bind_groups,
            shadow_receiver_bind_group,
            drape_pipeline,
            drape_terrain_pipeline,
            drape_uniform_buffer,
            drape_uniform_bind_group,
            drape_tile_cache: std::collections::HashMap::new(),
            drape_sampler,
            sampler,
            grid_scalar_ramp_sampler,
            fill_pattern_sampler,
            depth_view,
            width: w,
            height: h,
            terrain_interaction_buffers,
            tile_atlas: TileAtlas::new(),
            hillshade_atlas: TileAtlas::new(),
            page_bind_groups: Vec::new(),
            page_terrain_bind_groups: Vec::new(),
            page_hillshade_bind_groups: Vec::new(),
            model_assets: Vec::new(),
            model_geometry_cache: std::collections::HashMap::new(),
            model_material_cache: std::collections::HashMap::new(),
            model_image_cache: std::collections::HashMap::new(),
            model_geometry_cache_bytes: 0,
            model_material_cache_bytes: 0,
            model_image_cache_bytes: 0,
            model_geometry_cache_budget_bytes: DEFAULT_MODEL_GEOMETRY_CACHE_BUDGET_BYTES,
            model_material_cache_budget_bytes: DEFAULT_MODEL_MATERIAL_CACHE_BUDGET_BYTES,
            model_image_cache_budget_bytes: DEFAULT_MODEL_IMAGE_CACHE_BUDGET_BYTES,
            model_geometry_evictions_last_frame: 0,
            model_material_evictions_last_frame: 0,
            model_image_evictions_last_frame: 0,
            model_cache_epoch: 0,
            model_material_sampler,
            _model_placeholder_texture: model_placeholder_texture,
            model_placeholder_texture_view,
            shared_terrain_grids: std::collections::HashMap::new(),
            height_texture_cache: std::collections::HashMap::new(),
            shared_column_mesh: None,
            grid_scalar_overlay_cache: std::collections::HashMap::new(),
            grid_extrusion_overlay_cache: std::collections::HashMap::new(),
            column_overlay_cache: std::collections::HashMap::new(),
            point_cloud_overlay_cache: std::collections::HashMap::new(),
            shared_agent_meshes: None,
            agent_overlay_cache: std::collections::HashMap::new(),
            shared_halo_mesh: None,
            halo_overlay_cache: std::collections::HashMap::new(),
            construction_grid_cache: std::collections::HashMap::new(),
            marker_overlay_cache: std::collections::HashMap::new(),
            cached_tile_batches: Vec::new(),
            tile_batch_cache_key: None,
            cached_vector_batches: Vec::new(),
            cached_symbol_marker_batches: Vec::new(),
            vector_batch_cache_key: None,
            cached_fill_extrusion_batches: Vec::new(),
            cached_fill_batches: Vec::new(),
            cached_fill_pattern_batches: Vec::new(),
            cached_line_batches: Vec::new(),
            cached_line_pattern_batches: Vec::new(),
            cached_circle_batches: Vec::new(),
            cached_heatmap_batches: Vec::new(),
            cached_symbol_batch: None,
            cached_occlusion_symbol_batch: None,
            symbol_atlas_texture: None,
            symbol_atlas_bind_group: None,
            symbol_atlas_cache_key: None,
            symbol_provider_revision: SymbolProviderRevision::default(),
            symbol_batch_cache_key: None,
            symbol_glyph_atlas: rustial_engine::symbols::GlyphAtlas::new(),
            symbol_glyph_provider: Box::new(rustial_engine::symbols::ProceduralGlyphProvider::new()),
            symbol_icon_provider: SymbolIconProvider::default(),
            symbol_icon_provider_revision: 0,
            cached_symbol_icon_batches: Vec::new(),
            cached_occlusion_symbol_icon_batches: Vec::new(),
            cached_symbol_icon_textures: HashMap::new(),
            symbol_icon_batch_cache_key: None,
            missing_symbol_icon_ids: std::collections::HashSet::new(),
            terrain_tile_bind_cache: std::collections::HashMap::new(),
            terrain_data_dirty: TerrainDataDirtyState::default(),
            cached_model_transforms: None,
            cached_placeholder_batch: None,
            cached_image_overlay_batches: Vec::new(),
            visualization_perf_stats: VisualizationPerfStats::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Shadow map texture helpers
// ---------------------------------------------------------------------------

/// Create `cascade_count` Depth32Float textures (one per shadow cascade) and
/// their views.
pub(super) fn create_shadow_map_textures(
    device: &wgpu::Device,
    resolution: u32,
    cascade_count: u32,
) -> (Vec<wgpu::Texture>, Vec<wgpu::TextureView>) {
    let mut textures = Vec::with_capacity(cascade_count as usize);
    let mut views = Vec::with_capacity(cascade_count as usize);
    for i in 0..cascade_count {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("shadow_cascade_{i}")),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        textures.push(tex);
        views.push(view);
    }
    (textures, views)
}

/// GPU-side shadow parameters uniform (matches WGSL `ShadowParams`).
///
/// Layout: 2 × mat4x4 (128 B) + 2 × vec4 (32 B) = 160 B total.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ShadowParamsUniform {
    /// Light-space VP matrix for cascade 0.
    pub(super) light_matrix_0: [[f32; 4]; 4],
    /// Light-space VP matrix for cascade 1.
    pub(super) light_matrix_1: [[f32; 4]; 4],
    /// `[intensity, texel_size, normal_offset, cascade_split]`
    pub(super) shadow_config: [f32; 4],
    /// `[dir.x, dir.y, dir.z, enabled (0 or 1)]`
    pub(super) shadow_dir: [f32; 4],
}
