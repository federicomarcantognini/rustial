//! Visualization overlay cache build-up (grids, columns, agents, points,
//! markers, halos) and per-frame cache pruning.

use super::*;

impl WgpuMapRenderer {
    pub(super) fn get_or_create_grid_scalar_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
        terrain_fingerprint: u64,
    ) -> Option<()> {
        let VisualizationOverlay::GridScalar {
            layer_id,
            grid,
            field,
            ramp,
        } = overlay
        else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let ramp_fingerprint = grid_scalar_ramp_fingerprint(ramp);
        let grid_fingerprint = grid_extrusion_grid_fingerprint(grid);
        let projection = state.camera().projection();
        let (vertices, indices) = build_grid_scalar_geometry(grid, state, scene_origin);

        let recreate = if let Some(cached) = self.grid_scalar_overlay_cache.get(layer_id) {
            cached.generation != field.generation
                || cached.ramp_fingerprint != ramp_fingerprint
                || cached.grid_fingerprint != grid_fingerprint
                || cached.projection != projection
                || cached.index_count as usize != indices.len()
                || cached.vertex_count != vertices.len()
        } else {
            true
        };

        if recreate {
            self.visualization_perf_stats.grid_scalar_rebuilds += 1;
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_scalar_vb_{layer_id}")),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_scalar_ib_{layer_id}")),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            });
            let scalar_texture = create_grid_scalar_texture(device, queue, field);
            let scalar_view = scalar_texture.create_view(&wgpu::TextureViewDescriptor::default());
            let ramp_texture = create_grid_scalar_ramp_texture(device, queue, ramp);
            let ramp_view = ramp_texture.create_view(&wgpu::TextureViewDescriptor::default());
            let uniform = build_grid_scalar_uniform(grid, field, state, scene_origin, 1.0);
            let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_scalar_uniform_{layer_id}")),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("grid_scalar_bg_{layer_id}")),
                layout: &self.grid_scalar_pipeline.overlay_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&scalar_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&ramp_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.grid_scalar_ramp_sampler),
                    },
                ],
            });
            self.grid_scalar_overlay_cache.insert(
                *layer_id,
                CachedGridScalarOverlay {
                    vertex_buffer,
                    index_buffer,
                    index_count: indices.len() as u32,
                    vertex_count: vertices.len(),
                    _uniform_buffer: uniform_buffer,
                    bind_group,
                    _scalar_texture: scalar_texture,
                    _ramp_texture: ramp_texture,
                    generation: field.generation,
                    value_generation: field.value_generation,
                    ramp_fingerprint,
                    grid_fingerprint,
                    terrain_fingerprint,
                    projection,
                    origin_key,
                },
            );
            return Some(());
        }

        if let Some(cached) = self.grid_scalar_overlay_cache.get_mut(layer_id) {
            let uniform = build_grid_scalar_uniform(grid, field, state, scene_origin, 1.0);
            if cached.value_generation != field.value_generation {
                self.visualization_perf_stats.grid_scalar_value_updates += 1;
                write_grid_scalar_texture(queue, &cached._scalar_texture, field);
                cached.value_generation = field.value_generation;
                queue.write_buffer(&cached._uniform_buffer, 0, bytemuck::bytes_of(&uniform));
            }
            if cached.origin_key != origin_key || cached.terrain_fingerprint != terrain_fingerprint
            {
                queue.write_buffer(
                    &cached.vertex_buffer,
                    0,
                    bytemuck::cast_slice::<GridScalarVertex, u8>(&vertices),
                );
                queue.write_buffer(&cached._uniform_buffer, 0, bytemuck::bytes_of(&uniform));
                cached.origin_key = origin_key;
                cached.terrain_fingerprint = terrain_fingerprint;
            }
        }

        Some(())
    }

    pub(super) fn get_or_create_point_cloud_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
    ) -> Option<()> {
        let VisualizationOverlay::Points {
            layer_id,
            points,
            ramp,
        } = overlay
        else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let points_fingerprint = point_set_fingerprint(points);
        let ramp_fingerprint = grid_scalar_ramp_fingerprint(ramp);
        let instances = build_point_instances(points, ramp, state, scene_origin);

        let needs_rebuild = if let Some(cached) = self.point_cloud_overlay_cache.get(layer_id) {
            cached.generation != points.generation
                || cached.ramp_fingerprint != ramp_fingerprint
                || cached.instance_count as usize != instances.len()
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.point_cloud_rebuilds += 1;
            let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("point_cloud_instances_{layer_id}")),
                contents: bytemuck::cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            self.point_cloud_overlay_cache.insert(
                *layer_id,
                CachedPointCloudOverlay {
                    instance_buffer,
                    instance_count: instances.len() as u32,
                    generation: points.generation,
                    origin_key,
                    points_fingerprint,
                    ramp_fingerprint,
                    instance_data: instances,
                },
            );
            return Some(());
        }

        if let Some(cached) = self.point_cloud_overlay_cache.get_mut(layer_id) {
            let ranges = diff_column_instance_ranges(&cached.instance_data, &instances);
            if !ranges.is_empty() {
                self.visualization_perf_stats.point_cloud_partial_writes += 1;
                self.visualization_perf_stats
                    .point_cloud_partial_write_ranges += ranges.len() as u32;
            }
            for range in ranges {
                let start = range.start;
                let end = range.end;
                let byte_offset =
                    (start * std::mem::size_of::<ColumnInstanceData>()) as wgpu::BufferAddress;
                queue.write_buffer(
                    &cached.instance_buffer,
                    byte_offset,
                    bytemuck::cast_slice::<ColumnInstanceData, u8>(&instances[start..end]),
                );
            }
            cached.instance_data = instances;
            cached.origin_key = origin_key;
            cached.points_fingerprint = points_fingerprint;
        }

        Some(())
    }

    pub(super) fn get_or_create_marker_overlay(
        &mut self,
        device: &wgpu::Device,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
        terrain_fingerprint: u64,
    ) -> Option<()> {
        let VisualizationOverlay::Markers { layer_id, markers } = overlay else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let markers_fingerprint = marker_set_fingerprint(markers);
        let camera_fingerprint = marker_camera_fingerprint(state);
        let geometry = build_marker_geometry(markers, state, scene_origin);
        let needs_rebuild = if let Some(cached) = self.marker_overlay_cache.get(layer_id) {
            cached.generation != markers.generation
                || cached.origin_key != origin_key
                || cached.markers_fingerprint != markers_fingerprint
                || cached.camera_fingerprint != camera_fingerprint
                || cached.terrain_fingerprint != terrain_fingerprint
                || cached
                    .depth_test_opaque
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.depth_test_opaque.indices.len() as u32
                || cached
                    .depth_test_blend
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.depth_test_blend.indices.len() as u32
                || cached
                    .depth_bias_opaque
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.depth_bias_opaque.indices.len() as u32
                || cached
                    .depth_bias_blend
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.depth_bias_blend.indices.len() as u32
                || cached
                    .always_on_top
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.always_on_top.indices.len() as u32
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.marker_rebuilds += 1;
            self.marker_overlay_cache.insert(
                *layer_id,
                CachedMarkerOverlay {
                    depth_test_opaque: upload_marker_geometry(
                        device,
                        &format!("marker_depth_test_opaque_{layer_id}"),
                        &geometry.depth_test_opaque,
                    ),
                    depth_test_blend: upload_marker_geometry(
                        device,
                        &format!("marker_depth_test_blend_{layer_id}"),
                        &geometry.depth_test_blend,
                    ),
                    depth_bias_opaque: upload_marker_geometry(
                        device,
                        &format!("marker_depth_bias_opaque_{layer_id}"),
                        &geometry.depth_bias_opaque,
                    ),
                    depth_bias_blend: upload_marker_geometry(
                        device,
                        &format!("marker_depth_bias_blend_{layer_id}"),
                        &geometry.depth_bias_blend,
                    ),
                    always_on_top: upload_marker_geometry(
                        device,
                        &format!("marker_always_on_top_{layer_id}"),
                        &geometry.always_on_top,
                    ),
                    generation: markers.generation,
                    origin_key,
                    markers_fingerprint,
                    camera_fingerprint,
                    terrain_fingerprint,
                },
            );
        }

        Some(())
    }

    pub(super) fn get_or_create_halo_overlay(
        &mut self,
        device: &wgpu::Device,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
        terrain_fingerprint: u64,
    ) -> Option<()> {
        let VisualizationOverlay::Halos { layer_id, halos } = overlay else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let halos_fingerprint = halo_set_fingerprint(halos);
        let camera_fingerprint = marker_camera_fingerprint(state);
        let instances = build_halo_instances(halos, state, scene_origin);
        let needs_rebuild = if let Some(cached) = self.halo_overlay_cache.get(layer_id) {
            cached.generation != halos.generation
                || cached.origin_key != origin_key
                || cached.halos_fingerprint != halos_fingerprint
                || cached.camera_fingerprint != camera_fingerprint
                || cached.terrain_fingerprint != terrain_fingerprint
                || cached
                    .depth_test
                    .as_ref()
                    .map_or(0, |bucket| bucket.instance_count)
                    != instances.depth_test.len() as u32
                || cached
                    .depth_bias
                    .as_ref()
                    .map_or(0, |bucket| bucket.instance_count)
                    != instances.depth_bias.len() as u32
                || cached
                    .always_on_top
                    .as_ref()
                    .map_or(0, |bucket| bucket.instance_count)
                    != instances.always_on_top.len() as u32
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.halo_rebuilds += 1;
            self.halo_overlay_cache.insert(
                *layer_id,
                CachedHaloOverlay {
                    depth_test: upload_halo_instances(
                        device,
                        &format!("halo_depth_test_{layer_id}"),
                        &instances.depth_test,
                    ),
                    depth_bias: upload_halo_instances(
                        device,
                        &format!("halo_depth_bias_{layer_id}"),
                        &instances.depth_bias,
                    ),
                    always_on_top: upload_halo_instances(
                        device,
                        &format!("halo_always_on_top_{layer_id}"),
                        &instances.always_on_top,
                    ),
                    generation: halos.generation,
                    origin_key,
                    halos_fingerprint,
                    camera_fingerprint,
                    terrain_fingerprint,
                },
            );
        }

        Some(())
    }

    pub(super) fn get_or_create_grid_extrusion_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
        terrain_fingerprint: u64,
    ) -> Option<()> {
        let VisualizationOverlay::GridExtrusion {
            layer_id,
            grid,
            field,
            ramp,
            params,
        } = overlay
        else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let grid_fingerprint = grid_extrusion_grid_fingerprint(grid);
        let params_fingerprint = grid_extrusion_params_fingerprint(params);
        let ramp_fingerprint = grid_scalar_ramp_fingerprint(ramp);

        let (vertices, indices) =
            build_grid_extrusion_geometry(grid, field, ramp, params, state, scene_origin);

        let needs_rebuild = if let Some(cached) = self.grid_extrusion_overlay_cache.get(layer_id) {
            cached.generation != field.generation
                || cached.grid_fingerprint != grid_fingerprint
                || cached.params_fingerprint != params_fingerprint
                || cached.ramp_fingerprint != ramp_fingerprint
                || cached.terrain_fingerprint != terrain_fingerprint
                || cached.index_count as usize != indices.len()
                || cached.vertex_count != vertices.len()
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.grid_extrusion_rebuilds += 1;
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_extrusion_vb_{layer_id}")),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_extrusion_ib_{layer_id}")),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            });

            self.grid_extrusion_overlay_cache.insert(
                *layer_id,
                CachedGridExtrusionOverlay {
                    vertex_buffer,
                    index_buffer,
                    index_count: indices.len() as u32,
                    vertex_count: vertices.len(),
                    generation: field.generation,
                    value_generation: field.value_generation,
                    origin_key,
                    grid_fingerprint,
                    params_fingerprint,
                    ramp_fingerprint,
                    terrain_fingerprint,
                },
            );
            return Some(());
        }

        if let Some(cached) = self.grid_extrusion_overlay_cache.get_mut(layer_id) {
            if cached.value_generation != field.value_generation || cached.origin_key != origin_key
            {
                self.visualization_perf_stats.grid_extrusion_value_updates += 1;
                let vertex_bytes = bytemuck::cast_slice::<GridExtrusionVertex, u8>(&vertices);
                queue.write_buffer(&cached.vertex_buffer, 0, vertex_bytes);
            }
            cached.value_generation = field.value_generation;
            cached.origin_key = origin_key;
            cached.terrain_fingerprint = terrain_fingerprint;
        }
        Some(())
    }

    pub(super) fn get_or_create_column_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
    ) -> Option<()> {
        let VisualizationOverlay::Columns {
            layer_id,
            columns,
            ramp,
        } = overlay
        else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let columns_fingerprint = column_set_fingerprint(columns);
        let ramp_fingerprint = grid_scalar_ramp_fingerprint(ramp);
        let instances = build_column_instances(columns, ramp, state, scene_origin);

        let needs_rebuild = if let Some(cached) = self.column_overlay_cache.get(layer_id) {
            cached.generation != columns.generation
                || cached.ramp_fingerprint != ramp_fingerprint
                || cached.instance_count as usize != instances.len()
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.column_rebuilds += 1;
            let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("column_instances_{layer_id}")),
                contents: bytemuck::cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            self.column_overlay_cache.insert(
                *layer_id,
                CachedColumnOverlay {
                    instance_buffer,
                    instance_count: instances.len() as u32,
                    generation: columns.generation,
                    origin_key,
                    columns_fingerprint,
                    ramp_fingerprint,
                    instance_data: instances,
                },
            );
            return Some(());
        }

        if let Some(cached) = self.column_overlay_cache.get_mut(layer_id) {
            let ranges = diff_column_instance_ranges(&cached.instance_data, &instances);
            if !ranges.is_empty() {
                self.visualization_perf_stats.column_partial_writes += 1;
                self.visualization_perf_stats.column_partial_write_ranges += ranges.len() as u32;
            }
            for range in ranges {
                let start = range.start;
                let end = range.end;
                let byte_offset =
                    (start * std::mem::size_of::<ColumnInstanceData>()) as wgpu::BufferAddress;
                queue.write_buffer(
                    &cached.instance_buffer,
                    byte_offset,
                    bytemuck::cast_slice::<ColumnInstanceData, u8>(&instances[start..end]),
                );
            }
            cached.instance_data = instances;
            cached.origin_key = origin_key;
            cached.columns_fingerprint = columns_fingerprint;
        }

        Some(())
    }

    /// Build or refresh the GPU-instanced state for one agent layer.
    ///
    /// Unlike columns/points/markers, this does *not* unconditionally
    /// re-project every instance every frame: at one-million-agent scale
    /// that alone (plus the per-agent terrain lookups a naive port would
    /// imply) would dominate frame time even when nothing changed. Work
    /// only happens when [`rustial_engine::AgentInstanceSet::generation`]
    /// changes (full rebuild) or the scene origin has drifted past
    /// [`AGENT_ORIGIN_SHIFT_THRESHOLD_METERS`] (cheap in-place translate).
    pub(super) fn get_or_create_agent_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
    ) -> Option<()> {
        let VisualizationOverlay::Agents { layer_id, agents } = overlay else {
            return None;
        };

        let layer = self
            .agent_overlay_cache
            .entry(*layer_id)
            .or_insert_with(|| CachedAgentLayer {
                buckets: std::collections::HashMap::new(),
                generation: u64::MAX,
                last_origin: scene_origin,
            });

        if layer.generation == agents.generation {
            let drift = (scene_origin - layer.last_origin).length();
            if drift < AGENT_ORIGIN_SHIFT_THRESHOLD_METERS {
                return Some(());
            }
            let delta = scene_origin - layer.last_origin;
            let delta_f32 = [delta.x as f32, delta.y as f32, delta.z as f32];
            for bucket in layer.buckets.values_mut() {
                for instance in &mut bucket.instance_data {
                    instance.footprint_heading[0] -= delta_f32[0];
                    instance.footprint_heading[1] -= delta_f32[1];
                    instance.footprint_heading[2] -= delta_f32[2];
                }
                queue.write_buffer(
                    &bucket.instance_buffer,
                    0,
                    bytemuck::cast_slice(&bucket.instance_data),
                );
            }
            layer.last_origin = scene_origin;
            return Some(());
        }

        let viewport_bounds = state.scene_viewport_bounds();
        let mut by_shape: std::collections::HashMap<AgentShape, Vec<AgentInstanceData>> =
            std::collections::HashMap::new();
        for agent in agents.agents.iter() {
            if !agent.is_valid() {
                continue;
            }
            let projected = state.camera().projection().project(&agent.position);
            let z = resolve_agent_altitude(agent, state) + agent.clearance_meters as f64;
            let absolute =
                rustial_math::WorldCoord::new(projected.position.x, projected.position.y, z);
            if !viewport_bounds.contains_point(&absolute) {
                continue;
            }
            let instance = AgentInstanceData {
                footprint_heading: [
                    (projected.position.x - scene_origin.x) as f32,
                    (projected.position.y - scene_origin.y) as f32,
                    (z - scene_origin.z) as f32,
                    agent.heading,
                ],
                size_color_rg: [
                    agent.length_meters,
                    agent.width_meters,
                    agent.color[0],
                    agent.color[1],
                ],
                color_ba: [agent.color[2], agent.color[3], 0.0, 0.0],
            };
            by_shape
                .entry(AgentShape::of(agent.kind))
                .or_default()
                .push(instance);
        }

        for shape in AgentShape::ALL {
            let instances = by_shape.remove(&shape).unwrap_or_default();
            if instances.is_empty() {
                layer.buckets.remove(&shape);
                continue;
            }
            match layer.buckets.get_mut(&shape) {
                Some(bucket) if bucket.instance_capacity as usize >= instances.len() => {
                    queue.write_buffer(
                        &bucket.instance_buffer,
                        0,
                        bytemuck::cast_slice(&instances),
                    );
                    bucket.instance_count = instances.len() as u32;
                    bucket.instance_data = instances;
                }
                _ => {
                    // Grow with headroom so a sim whose agent count
                    // fluctuates tick-to-tick (spawns/despawns) doesn't
                    // reallocate the whole buffer every generation bump.
                    let capacity = (instances.len() * 5 / 4).max(instances.len() + 64);
                    let mut padded = instances.clone();
                    padded.resize(
                        capacity,
                        AgentInstanceData {
                            footprint_heading: [0.0; 4],
                            size_color_rg: [0.0; 4],
                            color_ba: [0.0; 4],
                        },
                    );
                    let instance_buffer =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(&format!("agent_instances_{layer_id}_{shape:?}")),
                            contents: bytemuck::cast_slice(&padded),
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        });
                    layer.buckets.insert(
                        shape,
                        CachedAgentBucket {
                            instance_buffer,
                            instance_capacity: capacity as u32,
                            instance_count: instances.len() as u32,
                            instance_data: instances,
                        },
                    );
                }
            }
        }

        layer.generation = agents.generation;
        layer.last_origin = scene_origin;
        Some(())
    }

    pub(super) fn prune_grid_scalar_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::GridScalar { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.grid_scalar_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    pub(super) fn prune_grid_extrusion_overlay_cache(
        &mut self,
        overlays: &[&VisualizationOverlay],
    ) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::GridExtrusion { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.grid_extrusion_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    pub(super) fn prune_column_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Columns { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.column_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    pub(super) fn prune_agent_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Agents { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.agent_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    pub(super) fn prune_halo_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Halos { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.halo_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    /// Write this frame's placement of every construction grid and return
    /// the layers to draw, in layer-stack order.
    pub(super) fn prepare_construction_grids(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        visualization: &[VisualizationOverlay],
        state: &MapState,
    ) -> Vec<LayerId> {
        let pixel_ratio = self.height as f32 / state.camera().viewport_height().max(1) as f32;
        let mut drawn = Vec::new();
        for overlay in visualization {
            let VisualizationOverlay::ConstructionGrid {
                layer_id,
                grid,
                opacity,
            } = overlay
            else {
                continue;
            };
            let placement = match state.construction_grid_placement(grid) {
                Ok(placement) => placement,
                Err(error) => {
                    log::debug!("construction grid {layer_id} not drawn: {error}");
                    continue;
                }
            };
            let params = placement.shader_params(grid, *opacity, pixel_ratio);
            let layout = &self.construction_grid_pipeline.grid_bind_group_layout;
            let cached = self
                .construction_grid_cache
                .entry(*layer_id)
                .or_insert_with(|| {
                    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("construction_grid_uniform"),
                        size: CONSTRUCTION_GRID_UNIFORM_SIZE,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("construction_grid_bg"),
                        layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buffer.as_entire_binding(),
                        }],
                    });
                    CachedConstructionGrid {
                        uniform_buffer,
                        bind_group,
                        depth: grid.depth,
                    }
                });
            cached.depth = grid.depth;
            queue.write_buffer(&cached.uniform_buffer, 0, bytemuck::cast_slice(&params));
            drawn.push(*layer_id);
        }
        drawn
    }

    pub(super) fn prune_point_cloud_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Points { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.point_cloud_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    pub(super) fn prune_marker_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Markers { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.marker_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }
}
