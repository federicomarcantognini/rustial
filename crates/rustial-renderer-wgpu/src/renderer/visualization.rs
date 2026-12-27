//! Column, agent, point, marker, and halo geometry builders, fingerprints,
//! altitude resolution, and visibility bounds.

use super::*;

pub(super) fn build_unit_column_mesh() -> (Vec<ColumnVertex>, Vec<u32>) {
    let vertices = vec![
        // top
        ColumnVertex {
            position: [-0.5, -0.5, 1.0],
            normal: [0.0, 0.0, 1.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 1.0],
            normal: [0.0, 0.0, 1.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 1.0],
            normal: [0.0, 0.0, 1.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 1.0],
            normal: [0.0, 0.0, 1.0],
        },
        // bottom
        ColumnVertex {
            position: [-0.5, -0.5, 0.0],
            normal: [0.0, 0.0, -1.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 0.0],
            normal: [0.0, 0.0, -1.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 0.0],
            normal: [0.0, 0.0, -1.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 0.0],
            normal: [0.0, 0.0, -1.0],
        },
        // north
        ColumnVertex {
            position: [-0.5, -0.5, 0.0],
            normal: [0.0, -1.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 0.0],
            normal: [0.0, -1.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, -0.5, 1.0],
            normal: [0.0, -1.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 1.0],
            normal: [0.0, -1.0, 0.0],
        },
        // south
        ColumnVertex {
            position: [-0.5, 0.5, 1.0],
            normal: [0.0, 1.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 1.0],
            normal: [0.0, 1.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 0.0],
            normal: [0.0, 1.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 0.0],
            normal: [0.0, 1.0, 0.0],
        },
        // west
        ColumnVertex {
            position: [-0.5, -0.5, 0.0],
            normal: [-1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, -0.5, 1.0],
            normal: [-1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 0.0],
            normal: [-1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 1.0],
            normal: [-1.0, 0.0, 0.0],
        },
        // east
        ColumnVertex {
            position: [0.5, -0.5, 1.0],
            normal: [1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 0.0],
            normal: [1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 1.0],
            normal: [1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 0.0],
            normal: [1.0, 0.0, 0.0],
        },
    ];
    let indices = vec![
        0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 8, 10, 9, 9, 10, 11, 12, 14, 13, 13, 14, 15, 16, 18,
        17, 17, 18, 19, 20, 22, 21, 21, 22, 23,
    ];
    (vertices, indices)
}

/// Vertices and triangle indices of one unit agent footprint mesh.
pub(super) type AgentMesh = (Vec<AgentVertex>, Vec<u32>);

/// Fan-triangulate a convex unit footprint polygon (x = right, y =
/// forward, nose at +y) into a flat, upward-facing mesh.
pub(super) fn build_unit_agent_polygon(points: &[[f32; 2]]) -> AgentMesh {
    let vertices: Vec<AgentVertex> = points
        .iter()
        .map(|p| AgentVertex {
            position: [p[0], p[1], 0.0],
            normal: [0.0, 0.0, 1.0],
        })
        .collect();
    let mut indices = Vec::with_capacity((points.len().saturating_sub(2)) * 3);
    for i in 1..points.len().saturating_sub(1) {
        indices.push(0u32);
        indices.push(i as u32);
        indices.push((i + 1) as u32);
    }
    (vertices, indices)
}

pub(super) fn build_unit_agent_circle(segments: u32) -> AgentMesh {
    let mut vertices = vec![AgentVertex {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
    }];
    for i in 0..segments {
        let angle = (i as f32 / segments as f32) * std::f32::consts::TAU;
        vertices.push(AgentVertex {
            position: [0.5 * angle.sin(), 0.5 * angle.cos(), 0.0],
            normal: [0.0, 0.0, 1.0],
        });
    }
    let mut indices = Vec::with_capacity(segments as usize * 3);
    for i in 0..segments {
        let next = if i + 1 == segments { 1 } else { i + 2 };
        indices.push(0u32);
        indices.push(i + 1);
        indices.push(next);
    }
    (vertices, indices)
}

/// Build the three shared unit-footprint meshes for instanced agent
/// rendering: a "house" pentagon (nose at +y) for vehicles, a circle for
/// pedestrians, and a thin diamond for cyclists. Mirrors the shapes used
/// by the Bevy backend's `agent_sync::ensure_shared_agent_meshes`.
pub(super) fn build_unit_agent_meshes() -> (AgentMesh, AgentMesh, AgentMesh) {
    let vehicle = build_unit_agent_polygon(&[
        [-0.5, -0.5],
        [0.5, -0.5],
        [0.5, 0.2],
        [0.0, 0.5],
        [-0.5, 0.2],
    ]);
    let pedestrian = build_unit_agent_circle(16);
    let cyclist = build_unit_agent_polygon(&[[0.0, 0.5], [0.15, 0.0], [0.0, -0.5], [-0.15, 0.0]]);
    (vehicle, pedestrian, cyclist)
}

pub(super) fn build_column_instances(
    columns: &rustial_engine::ColumnInstanceSet,
    ramp: &rustial_engine::ColorRamp,
    state: &MapState,
    scene_origin: DVec3,
) -> Vec<ColumnInstanceData> {
    let (min_height, max_height) = column_height_range(columns);
    columns
        .columns
        .iter()
        .map(|column| {
            let projected = state.camera().projection().project(&column.position);
            let base_z = resolve_column_base_altitude(column, state);
            let normalized = if (max_height - min_height).abs() < f64::EPSILON {
                0.5
            } else {
                ((column.height - min_height) / (max_height - min_height)).clamp(0.0, 1.0)
            } as f32;
            let color = column.color.unwrap_or_else(|| ramp.evaluate(normalized));
            ColumnInstanceData {
                base_position: [
                    (projected.position.x - scene_origin.x) as f32,
                    (projected.position.y - scene_origin.y) as f32,
                    (base_z - scene_origin.z) as f32,
                ],
                dimensions: [column.width as f32, column.height as f32, 0.0, 0.0],
                color,
            }
        })
        .collect()
}

pub(super) fn build_point_instances(
    points: &rustial_engine::PointInstanceSet,
    ramp: &rustial_engine::ColorRamp,
    state: &MapState,
    scene_origin: DVec3,
) -> Vec<ColumnInstanceData> {
    points
        .points
        .iter()
        .map(|point| {
            let projected = state.camera().projection().project(&point.position);
            let center_z = resolve_point_altitude(point, state);
            let diameter = (point.radius * 2.0) as f32;
            let color = point
                .color
                .unwrap_or_else(|| ramp.evaluate(point.intensity.clamp(0.0, 1.0)));
            ColumnInstanceData {
                base_position: [
                    (projected.position.x - scene_origin.x) as f32,
                    (projected.position.y - scene_origin.y) as f32,
                    (center_z - scene_origin.z - point.radius) as f32,
                ],
                dimensions: [diameter, diameter, 0.0, 0.0],
                color,
            }
        })
        .collect()
}

pub(super) fn build_marker_geometry(
    markers: &MapMarkerInstanceSet,
    state: &MapState,
    scene_origin: DVec3,
) -> MarkerGeometrySet {
    let mut geometry = MarkerGeometrySet::default();
    let mut items = Vec::with_capacity(markers.markers.len());
    let meters_per_pixel = state.camera().meters_per_pixel();
    let (screen_right, screen_up) = marker_screen_basis(state);
    let eye = state.camera().eye_offset();

    for (index, marker) in markers.markers.iter().enumerate() {
        if let Err(reason) = validate_marker_instance(marker) {
            log::warn!(
                target: "rustial::markers",
                "marker layer item index={index} skipped by WGPU renderer: {reason}"
            );
            continue;
        }

        let projected = state.camera().projection().project(&marker.position);
        let z = resolve_marker_altitude(marker, state) + marker.clearance_meters;
        let anchor = DVec3::new(projected.position.x, projected.position.y, z) - scene_origin;
        let (width, height) = resolve_marker_size(marker.size, meters_per_pixel);
        let (right, up) = match marker.alignment {
            MarkerAlignment::ScreenAligned => (screen_right, screen_up),
            MarkerAlignment::LocalUp => {
                marker_local_basis(state.camera().projection(), projected.position)
            }
        };
        let half_width = width * 0.5;
        let half_height = height * 0.5;
        items.push(MarkerBuildItem {
            anchor,
            right,
            up,
            half_width,
            half_height,
            color: marker.color,
            glyph: marker_glyph_code(&marker.glyph),
            pass: marker_render_pass(marker.depth_policy, marker.color),
            distance_sq: (anchor - eye).length_squared(),
        });
    }

    items.sort_by(|a, b| b.distance_sq.total_cmp(&a.distance_sq));
    for item in items {
        append_marker_build_item(&mut geometry, &item);
    }

    geometry
}

pub(super) fn marker_render_pass(
    depth_policy: OverlayDepthPolicy,
    color: [f32; 4],
) -> MarkerRenderPass {
    match depth_policy {
        OverlayDepthPolicy::DepthTest if marker_color_is_opaque(color) => {
            MarkerRenderPass::DepthTestOpaque
        }
        OverlayDepthPolicy::DepthTest => MarkerRenderPass::DepthTestBlend,
        OverlayDepthPolicy::DepthTestWithBias if marker_color_is_opaque(color) => {
            MarkerRenderPass::DepthBiasOpaque
        }
        OverlayDepthPolicy::DepthTestWithBias => MarkerRenderPass::DepthBiasBlend,
        OverlayDepthPolicy::AlwaysOnTop => MarkerRenderPass::AlwaysOnTop,
    }
}

pub(super) fn marker_color_is_opaque(color: [f32; 4]) -> bool {
    color[3] >= 1.0
}

pub(super) fn append_marker_build_item(geometry: &mut MarkerGeometrySet, item: &MarkerBuildItem) {
    let target = geometry.geometry_mut(item.pass);
    let base = target.vertices.len() as u32;
    for (local_x, local_y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let position = item.anchor
            + item.right * (local_x * item.half_width)
            + item.up * (local_y * item.half_height);
        target.vertices.push(MarkerVertex {
            position: [position.x as f32, position.y as f32, position.z as f32],
            local: [local_x as f32, local_y as f32],
            color: item.color,
            glyph: item.glyph,
        });
    }
    target
        .indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

pub(super) fn upload_marker_geometry(
    device: &wgpu::Device,
    label: &str,
    geometry: &MarkerGeometry,
) -> Option<CachedMarkerGeometry> {
    if geometry.indices.is_empty() {
        return None;
    }
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_vb")),
        contents: bytemuck::cast_slice(&geometry.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_ib")),
        contents: bytemuck::cast_slice(&geometry.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    Some(CachedMarkerGeometry {
        vertex_buffer,
        index_buffer,
        index_count: geometry.indices.len() as u32,
    })
}

pub(super) struct HaloBuildItem {
    pub(super) instance: HaloInstanceData,
    pub(super) pass: HaloRenderPass,
    pub(super) distance_sq: f64,
}

pub(super) fn build_halo_instances(
    halos: &HaloInstanceSet,
    state: &MapState,
    scene_origin: DVec3,
) -> HaloInstanceBuckets {
    let mut buckets = HaloInstanceBuckets::default();
    let mut items = Vec::with_capacity(halos.halos.len());
    let meters_per_pixel = state.camera().meters_per_pixel();
    let (screen_right, screen_up) = marker_screen_basis(state);
    let eye = state.camera().eye_offset();

    for (index, halo) in halos.halos.iter().enumerate() {
        if !halo.is_valid() {
            log::warn!(
                target: "rustial::halos",
                "halo layer item index={index} skipped by WGPU renderer: invalid halo instance"
            );
            continue;
        }

        let resolved_position = rustial_math::GeoCoord::new(
            halo.position.lat,
            halo.position.lon,
            resolve_halo_altitude(halo, state) + halo.clearance_meters,
        );
        let projected = state.camera().projection().project(&resolved_position);
        let anchor = projected.position - scene_origin;
        let (width, height) = resolve_marker_size(halo.size, meters_per_pixel);
        let half_width = width * 0.5;
        let half_height = height * 0.5;
        let min_half = half_width.min(half_height).max(0.001);
        let thickness = (halo.thickness_pixels as f64 * meters_per_pixel).min(min_half);
        let feather = halo.feather_pixels as f64 * meters_per_pixel;
        let inner_radius = ((min_half - thickness) / min_half).clamp(0.0, 1.0);
        let feather_radius = (feather / min_half).clamp(0.0, 1.0);
        items.push(HaloBuildItem {
            instance: HaloInstanceData {
                anchor_half_width: [
                    anchor.x as f32,
                    anchor.y as f32,
                    anchor.z as f32,
                    half_width as f32,
                ],
                right_half_height: [
                    screen_right.x as f32,
                    screen_right.y as f32,
                    screen_right.z as f32,
                    half_height as f32,
                ],
                up_inner_radius: [
                    screen_up.x as f32,
                    screen_up.y as f32,
                    screen_up.z as f32,
                    inner_radius as f32,
                ],
                color: halo.color,
                params: [feather_radius as f32, 0.0, 0.0, 0.0],
            },
            pass: halo_render_pass(halo.depth_policy),
            distance_sq: (anchor - eye).length_squared(),
        });
    }

    items.sort_by(|a, b| b.distance_sq.total_cmp(&a.distance_sq));
    for item in items {
        buckets.instances_mut(item.pass).push(item.instance);
    }

    buckets
}

pub(super) fn halo_render_pass(depth_policy: OverlayDepthPolicy) -> HaloRenderPass {
    match depth_policy {
        OverlayDepthPolicy::DepthTest => HaloRenderPass::DepthTest,
        OverlayDepthPolicy::DepthTestWithBias => HaloRenderPass::DepthBias,
        OverlayDepthPolicy::AlwaysOnTop => HaloRenderPass::AlwaysOnTop,
    }
}

pub(super) fn upload_halo_instances(
    device: &wgpu::Device,
    label: &str,
    instances: &[HaloInstanceData],
) -> Option<CachedHaloBucket> {
    if instances.is_empty() {
        return None;
    }
    let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_instances")),
        contents: bytemuck::cast_slice(instances),
        usage: wgpu::BufferUsages::VERTEX,
    });
    Some(CachedHaloBucket {
        instance_buffer,
        instance_count: instances.len() as u32,
    })
}

pub(super) fn column_height_range(columns: &rustial_engine::ColumnInstanceSet) -> (f64, f64) {
    let mut min_height = f64::INFINITY;
    let mut max_height = f64::NEG_INFINITY;
    for column in &columns.columns {
        min_height = min_height.min(column.height);
        max_height = max_height.max(column.height);
    }
    if min_height.is_infinite() || max_height.is_infinite() {
        (0.0, 0.0)
    } else {
        (min_height, max_height)
    }
}

pub(super) fn resolve_point_altitude(
    point: &rustial_engine::PointInstance,
    state: &MapState,
) -> f64 {
    let terrain = state.elevation_at(&point.position).unwrap_or(0.0);
    match point.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + point.position.alt,
        rustial_engine::AltitudeMode::Absolute => point.position.alt,
    }
}

pub(super) fn resolve_column_base_altitude(
    column: &rustial_engine::ColumnInstance,
    state: &MapState,
) -> f64 {
    let terrain = state.elevation_at(&column.position).unwrap_or(0.0);
    match column.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain + column.base,
        rustial_engine::AltitudeMode::RelativeToGround => {
            terrain + column.position.alt + column.base
        }
        rustial_engine::AltitudeMode::Absolute => column.position.alt + column.base,
    }
}

pub(super) fn column_set_fingerprint(columns: &rustial_engine::ColumnInstanceSet) -> u64 {
    let mut h = columns.columns.len() as u64;
    for column in &columns.columns {
        h = h
            .wrapping_mul(31)
            .wrapping_add(column.position.lat.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(column.position.lon.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(column.position.alt.to_bits());
        h = h.wrapping_mul(31).wrapping_add(column.height.to_bits());
        h = h.wrapping_mul(31).wrapping_add(column.base.to_bits());
        h = h.wrapping_mul(31).wrapping_add(column.width.to_bits());
        h = h.wrapping_mul(31).wrapping_add(column.pick_id);
        h = h.wrapping_mul(31).wrapping_add(match column.altitude_mode {
            rustial_engine::AltitudeMode::ClampToGround => 0,
            rustial_engine::AltitudeMode::RelativeToGround => 1,
            rustial_engine::AltitudeMode::Absolute => 2,
        });
        if let Some(color) = column.color {
            h = h.wrapping_mul(31).wrapping_add(color[0].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[1].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[2].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[3].to_bits() as u64);
        }
    }
    h
}

pub(super) fn point_set_fingerprint(points: &rustial_engine::PointInstanceSet) -> u64 {
    let mut h = points.points.len() as u64;
    for point in &points.points {
        h = h
            .wrapping_mul(31)
            .wrapping_add(point.position.lat.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(point.position.lon.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(point.position.alt.to_bits());
        h = h.wrapping_mul(31).wrapping_add(point.radius.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(point.intensity.to_bits() as u64);
        h = h.wrapping_mul(31).wrapping_add(point.pick_id);
        h = h.wrapping_mul(31).wrapping_add(match point.altitude_mode {
            rustial_engine::AltitudeMode::ClampToGround => 0,
            rustial_engine::AltitudeMode::RelativeToGround => 1,
            rustial_engine::AltitudeMode::Absolute => 2,
        });
        if let Some(color) = point.color {
            h = h.wrapping_mul(31).wrapping_add(color[0].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[1].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[2].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[3].to_bits() as u64);
        }
    }
    h
}

pub(super) fn marker_set_fingerprint(markers: &MapMarkerInstanceSet) -> u64 {
    let mut h = markers.generation.wrapping_mul(31) ^ markers.markers.len() as u64;
    for marker in &markers.markers {
        h = h
            .wrapping_mul(31)
            .wrapping_add(marker.position.lat.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(marker.position.lon.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(marker.position.alt.to_bits());
        h = hash_marker_size(h, marker.size);
        h = h.wrapping_mul(31).wrapping_add(match marker.glyph {
            MarkerGlyph::Circle => 0,
            MarkerGlyph::Square => 1,
            MarkerGlyph::Diamond => 2,
        });
        h = h.wrapping_mul(31).wrapping_add(match marker.alignment {
            MarkerAlignment::LocalUp => 0,
            MarkerAlignment::ScreenAligned => 1,
        });
        h = h.wrapping_mul(31).wrapping_add(match marker.depth_policy {
            OverlayDepthPolicy::DepthTest => 0,
            OverlayDepthPolicy::DepthTestWithBias => 1,
            OverlayDepthPolicy::AlwaysOnTop => 2,
        });
        h = h.wrapping_mul(31).wrapping_add(match marker.altitude_mode {
            rustial_engine::AltitudeMode::ClampToGround => 0,
            rustial_engine::AltitudeMode::RelativeToGround => 1,
            rustial_engine::AltitudeMode::Absolute => 2,
        });
        h = h
            .wrapping_mul(31)
            .wrapping_add(marker.clearance_meters.to_bits());
        for component in marker.color {
            h = h.wrapping_mul(31).wrapping_add(component.to_bits() as u64);
        }
        h = h.wrapping_mul(31).wrapping_add(marker.pick_id);
    }
    h
}

pub(super) fn halo_set_fingerprint(halos: &HaloInstanceSet) -> u64 {
    let mut h = halos.generation.wrapping_mul(31) ^ halos.halos.len() as u64;
    for halo in &halos.halos {
        h = h.wrapping_mul(31).wrapping_add(halo.position.lat.to_bits());
        h = h.wrapping_mul(31).wrapping_add(halo.position.lon.to_bits());
        h = h.wrapping_mul(31).wrapping_add(halo.position.alt.to_bits());
        h = hash_marker_size(h, halo.size);
        h = h
            .wrapping_mul(31)
            .wrapping_add(halo.thickness_pixels.to_bits() as u64);
        h = h
            .wrapping_mul(31)
            .wrapping_add(halo.feather_pixels.to_bits() as u64);
        h = h.wrapping_mul(31).wrapping_add(match halo.depth_policy {
            OverlayDepthPolicy::DepthTest => 0,
            OverlayDepthPolicy::DepthTestWithBias => 1,
            OverlayDepthPolicy::AlwaysOnTop => 2,
        });
        h = h.wrapping_mul(31).wrapping_add(match halo.altitude_mode {
            rustial_engine::AltitudeMode::ClampToGround => 0,
            rustial_engine::AltitudeMode::RelativeToGround => 1,
            rustial_engine::AltitudeMode::Absolute => 2,
        });
        h = h
            .wrapping_mul(31)
            .wrapping_add(halo.clearance_meters.to_bits());
        for component in halo.color {
            h = h.wrapping_mul(31).wrapping_add(component.to_bits() as u64);
        }
        h = h.wrapping_mul(31).wrapping_add(halo.pick_id);
    }
    h
}

pub(super) fn hash_marker_size(mut h: u64, size: MarkerSizeMode) -> u64 {
    match size {
        MarkerSizeMode::Meters { width, height } => {
            h = h.wrapping_mul(31).wrapping_add(0);
            h = h.wrapping_mul(31).wrapping_add(width.to_bits());
            h.wrapping_mul(31).wrapping_add(height.to_bits())
        }
        MarkerSizeMode::Pixels { width, height } => {
            h = h.wrapping_mul(31).wrapping_add(1);
            h = h.wrapping_mul(31).wrapping_add(width.to_bits() as u64);
            h.wrapping_mul(31).wrapping_add(height.to_bits() as u64)
        }
        MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => {
            h = h.wrapping_mul(31).wrapping_add(2);
            h = h
                .wrapping_mul(31)
                .wrapping_add(pixels_width.to_bits() as u64);
            h = h
                .wrapping_mul(31)
                .wrapping_add(pixels_height.to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(min_width_meters.to_bits());
            h.wrapping_mul(31).wrapping_add(min_height_meters.to_bits())
        }
    }
}

pub(super) fn marker_camera_fingerprint(state: &MapState) -> u64 {
    let mut h = state.camera().meters_per_pixel().to_bits();
    for component in state.camera().view_matrix(DVec3::ZERO).to_cols_array() {
        h = h.wrapping_mul(31).wrapping_add(component.to_bits());
    }
    h
}

pub(super) fn visualization_overlay_intersects_scene_viewport(
    overlay: &VisualizationOverlay,
    state: &MapState,
) -> bool {
    if let VisualizationOverlay::Halos { halos, .. } = overlay {
        if !state.camera().projection().is_tile_compatible() {
            return halos_intersect_frustum(halos, state);
        }
    }

    let scene_origin = state.scene_world_origin();
    let Some(bounds) = visualization_overlay_world_bounds(overlay, state, scene_origin) else {
        return false;
    };
    bounds.intersects(state.scene_viewport_bounds())
}

pub(super) fn halos_intersect_frustum(halos: &HaloInstanceSet, state: &MapState) -> bool {
    let Some(frustum) = state.frustum() else {
        return false;
    };
    let meters_per_pixel = state.camera().meters_per_pixel();

    halos.halos.iter().any(|halo| {
        if !halo.is_valid() {
            return false;
        }
        let resolved_position = rustial_math::GeoCoord::new(
            halo.position.lat,
            halo.position.lon,
            resolve_halo_altitude(halo, state) + halo.clearance_meters,
        );
        let projected = state.camera().projection().project(&resolved_position);
        let (width, height) = resolve_marker_size(halo.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let center = rustial_math::WorldCoord::new(
            projected.position.x,
            projected.position.y,
            projected.position.z,
        );
        frustum.intersects_sphere(&center, radius)
    })
}

pub(super) fn visualization_overlay_world_bounds(
    overlay: &VisualizationOverlay,
    state: &MapState,
    scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    match overlay {
        VisualizationOverlay::GridScalar { grid, .. }
        | VisualizationOverlay::GridExtrusion { grid, .. } => {
            Some(grid_world_bounds(grid, state, scene_origin))
        }
        VisualizationOverlay::Columns { columns, .. } => {
            column_world_bounds(columns, state, scene_origin)
        }
        VisualizationOverlay::Points { points, .. } => {
            point_world_bounds(points, state, scene_origin)
        }
        VisualizationOverlay::Markers { markers, .. } => {
            marker_world_bounds(markers, state, scene_origin)
        }
        VisualizationOverlay::Agents { agents, .. } => agent_world_bounds(agents, state),
        VisualizationOverlay::Halos { halos, .. } => halo_world_bounds(halos, state, scene_origin),
        // Construction grids are centred below the eye and reach the far
        // plane, so they are drawn without bounds culling.
        VisualizationOverlay::ConstructionGrid { .. } => None,
    }
}

pub(super) fn agent_world_bounds(
    agents: &rustial_engine::AgentInstanceSet,
    state: &MapState,
) -> Option<rustial_math::WorldBounds> {
    // Conservative altitude padding instead of a per-agent
    // `elevation_at` terrain lookup: at one-million-agent scale, an
    // exact terrain-clamped Z bound would mean a million raster
    // samples per frame just to answer a coarse "is this layer on
    // screen at all" visibility question. The padding generously
    // covers everything from below sea level to typical flight
    // ceilings, so culling stays correct (if slightly loose).
    const MIN_ALT_PAD_METERS: f64 = -1000.0;
    const MAX_ALT_PAD_METERS: f64 = 9000.0;

    let mut bounds: Option<rustial_math::WorldBounds> = None;
    for agent in agents.agents.iter() {
        if !agent.is_valid() {
            continue;
        }
        let projected = state.camera().projection().project(&agent.position);
        let radius = (agent.length_meters.max(agent.width_meters) as f64) * 0.5;
        let agent_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - radius,
                projected.position.y - radius,
                projected.position.z + MIN_ALT_PAD_METERS,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + radius,
                projected.position.y + radius,
                projected.position.z + MAX_ALT_PAD_METERS,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&agent_bounds);
        } else {
            bounds = Some(agent_bounds);
        }
    }
    bounds
}

pub(super) fn marker_world_bounds(
    markers: &MapMarkerInstanceSet,
    state: &MapState,
    // Bounds are built in absolute projected meters to match
    // `scene_viewport_bounds`; the scene origin is intentionally not applied.
    _scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    let mut bounds: Option<rustial_math::WorldBounds> = None;
    let meters_per_pixel = state.camera().meters_per_pixel();
    for marker in &markers.markers {
        if validate_marker_instance(marker).is_err() {
            continue;
        }
        let projected = state.camera().projection().project(&marker.position);
        let (width, height) = resolve_marker_size(marker.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let z = resolve_marker_altitude(marker, state) + marker.clearance_meters;
        let marker_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - radius,
                projected.position.y - radius,
                z - radius,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + radius,
                projected.position.y + radius,
                z + radius,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&marker_bounds);
        } else {
            bounds = Some(marker_bounds);
        }
    }
    bounds
}

pub(super) fn halo_world_bounds(
    halos: &HaloInstanceSet,
    state: &MapState,
    _scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    let mut bounds: Option<rustial_math::WorldBounds> = None;
    let meters_per_pixel = state.camera().meters_per_pixel();
    for halo in &halos.halos {
        if !halo.is_valid() {
            continue;
        }
        let resolved_position = rustial_math::GeoCoord::new(
            halo.position.lat,
            halo.position.lon,
            resolve_halo_altitude(halo, state) + halo.clearance_meters,
        );
        let projected = state.camera().projection().project(&resolved_position);
        let (width, height) = resolve_marker_size(halo.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let halo_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - radius,
                projected.position.y - radius,
                projected.position.z - radius,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + radius,
                projected.position.y + radius,
                projected.position.z + radius,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&halo_bounds);
        } else {
            bounds = Some(halo_bounds);
        }
    }
    bounds
}

pub(super) fn resolve_marker_size(size: MarkerSizeMode, meters_per_pixel: f64) -> (f64, f64) {
    match size {
        MarkerSizeMode::Meters { width, height } => (width, height),
        MarkerSizeMode::Pixels { width, height } => (
            width as f64 * meters_per_pixel,
            height as f64 * meters_per_pixel,
        ),
        MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => (
            (pixels_width as f64 * meters_per_pixel).max(min_width_meters),
            (pixels_height as f64 * meters_per_pixel).max(min_height_meters),
        ),
    }
}

pub(super) fn resolve_marker_altitude(marker: &MapMarkerInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&marker.position).unwrap_or(0.0);
    match marker.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + marker.position.alt,
        rustial_engine::AltitudeMode::Absolute => marker.position.alt,
    }
}

pub(super) fn resolve_halo_altitude(halo: &HaloInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&halo.position).unwrap_or(0.0);
    match halo.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + halo.position.alt,
        rustial_engine::AltitudeMode::Absolute => halo.position.alt,
    }
}

pub(super) fn resolve_agent_altitude(
    agent: &rustial_engine::AgentInstance,
    state: &MapState,
) -> f64 {
    match agent.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => {
            state.elevation_at(&agent.position).unwrap_or(0.0)
        }
        rustial_engine::AltitudeMode::RelativeToGround => {
            state.elevation_at(&agent.position).unwrap_or(0.0) + agent.position.alt
        }
        rustial_engine::AltitudeMode::Absolute => agent.position.alt,
    }
}

pub(super) fn validate_marker_instance(marker: &MapMarkerInstance) -> Result<(), &'static str> {
    if !marker.position.lat.is_finite()
        || !marker.position.lon.is_finite()
        || !marker.position.alt.is_finite()
    {
        return Err("position contains a non-finite coordinate");
    }
    if !marker.clearance_meters.is_finite() {
        return Err("clearance is not finite");
    }
    if marker.color.iter().any(|component| !component.is_finite()) {
        return Err("color contains a non-finite component");
    }
    match marker.size {
        MarkerSizeMode::Meters { width, height } => validate_marker_size_pair(width, height),
        MarkerSizeMode::Pixels { width, height } => {
            validate_marker_size_pair(width as f64, height as f64)
        }
        MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => validate_marker_size_pair(pixels_width as f64, pixels_height as f64)
            .and_then(|_| validate_marker_size_pair(min_width_meters, min_height_meters)),
    }
}

pub(super) fn validate_marker_size_pair(width: f64, height: f64) -> Result<(), &'static str> {
    if !width.is_finite() || !height.is_finite() {
        return Err("size contains a non-finite component");
    }
    if width <= 0.0 || height <= 0.0 {
        return Err("size must be positive");
    }
    Ok(())
}

pub(super) fn marker_screen_basis(state: &MapState) -> (DVec3, DVec3) {
    let inv_view = state.camera().view_matrix(DVec3::ZERO).inverse();
    let right = normalize_or(inv_view.transform_vector3(DVec3::X), DVec3::X);
    let up = normalize_or(inv_view.transform_vector3(DVec3::Y), DVec3::Y);
    (right, up)
}

pub(super) fn marker_local_basis(
    projection: CameraProjection,
    projected_position: DVec3,
) -> (DVec3, DVec3) {
    match projection {
        CameraProjection::Globe => {
            let normal = if projected_position.length_squared() > 1.0 {
                normalize_or(projected_position, DVec3::Z)
            } else {
                DVec3::Z
            };
            let reference = if normal.z.abs() < 0.9 {
                DVec3::Z
            } else {
                DVec3::Y
            };
            let right = normalize_or(reference.cross(normal), DVec3::X);
            let up = normalize_or(normal.cross(right), DVec3::Y);
            (right, up)
        }
        CameraProjection::WebMercator
        | CameraProjection::Equirectangular
        | CameraProjection::VerticalPerspective { .. } => (DVec3::X, DVec3::Y),
    }
}

pub(super) fn normalize_or(value: DVec3, fallback: DVec3) -> DVec3 {
    if value.length_squared() > 1.0e-24 {
        value.normalize()
    } else {
        fallback
    }
}

pub(super) fn marker_glyph_code(glyph: &MarkerGlyph) -> f32 {
    match glyph {
        MarkerGlyph::Circle => 0.0,
        MarkerGlyph::Square => 1.0,
        MarkerGlyph::Diamond => 2.0,
    }
}

pub(super) fn grid_world_bounds(
    grid: &rustial_engine::GeoGrid,
    state: &MapState,
    // Bounds are built in absolute projected meters to match
    // `scene_viewport_bounds`; the scene origin is intentionally not applied.
    _scene_origin: DVec3,
) -> rustial_math::WorldBounds {
    let corners = [
        grid_corner_coord(grid, 0, 0, state),
        grid_corner_coord(grid, 0, grid.cols, state),
        grid_corner_coord(grid, grid.rows, 0, state),
        grid_corner_coord(grid, grid.rows, grid.cols, state),
    ];
    let projected: Vec<_> = corners
        .iter()
        .map(|coord| state.camera().projection().project(coord))
        .collect();
    let mut bounds = rustial_math::WorldBounds::new(
        rustial_math::WorldCoord::new(
            projected[0].position.x,
            projected[0].position.y,
            projected[0].position.z,
        ),
        rustial_math::WorldCoord::new(
            projected[0].position.x,
            projected[0].position.y,
            projected[0].position.z,
        ),
    );
    for projected in projected.into_iter().skip(1) {
        bounds.extend_point(&rustial_math::WorldCoord::new(
            projected.position.x,
            projected.position.y,
            projected.position.z,
        ));
    }
    bounds
}

pub(super) fn point_world_bounds(
    points: &rustial_engine::PointInstanceSet,
    state: &MapState,
    // Bounds are built in absolute projected meters to match
    // `scene_viewport_bounds`; the scene origin is intentionally not applied.
    _scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    let mut bounds: Option<rustial_math::WorldBounds> = None;
    for point in &points.points {
        let projected = state.camera().projection().project(&point.position);
        let radius = point.radius;
        let center_z = resolve_point_altitude(point, state);
        let point_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - radius,
                projected.position.y - radius,
                center_z - radius,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + radius,
                projected.position.y + radius,
                center_z + radius,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&point_bounds);
        } else {
            bounds = Some(point_bounds);
        }
    }
    bounds
}

pub(super) fn column_world_bounds(
    columns: &rustial_engine::ColumnInstanceSet,
    state: &MapState,
    // Bounds are built in absolute projected meters to match
    // `scene_viewport_bounds`; the scene origin is intentionally not applied.
    _scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    let mut bounds: Option<rustial_math::WorldBounds> = None;
    for column in &columns.columns {
        let projected = state.camera().projection().project(&column.position);
        let base_z = resolve_column_base_altitude(column, state);
        let half_width = column.width * 0.5;
        let column_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - half_width,
                projected.position.y - half_width,
                base_z,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + half_width,
                projected.position.y + half_width,
                base_z + column.height,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&column_bounds);
        } else {
            bounds = Some(column_bounds);
        }
    }
    bounds
}
