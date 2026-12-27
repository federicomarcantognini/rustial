//! Per-geometry tessellation (fill, line, circle, heatmap, extrusion, symbol).

use super::*;

// ---------------------------------------------------------------------------
// Tessellation (module-private)
// ---------------------------------------------------------------------------

/// Recursively tessellate a geometry into `mesh`.
///
/// Multi\* and GeometryCollection variants delegate to their children
/// **by reference** to avoid cloning geometry data.
pub(super) fn tessellate_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    half_width: f64,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    match style.render_mode {
        VectorRenderMode::Generic => {
            tessellate_generic_geometry(geometry, style, projection, half_width, mesh)
        }
        VectorRenderMode::Fill => {
            tessellate_fill_geometry(geometry, style, projection, meters_per_pixel, mesh)
        }
        VectorRenderMode::Line => tessellate_line_geometry(
            geometry,
            style,
            projection,
            half_width,
            meters_per_pixel,
            mesh,
        ),
        VectorRenderMode::Circle => {
            tessellate_circle_geometry(geometry, style, projection, meters_per_pixel, mesh)
        }
        VectorRenderMode::Heatmap => {
            tessellate_heatmap_geometry(geometry, style, projection, meters_per_pixel, mesh)
        }
        VectorRenderMode::FillExtrusion => {
            tessellate_fill_extrusion_geometry(geometry, style, projection, mesh)
        }
        // Symbol layers with text or an icon are drawn exclusively by the
        // placed-symbol pipeline (collision-aware glyph/icon quads). Only a
        // *basic* symbol (no text, no icon -- see `VectorStyle::symbol`)
        // tessellates its square halo+fill marker, so every renderer draws
        // the same thing and labels never get a stray box behind them.
        VectorRenderMode::Symbol
            if style.symbol_text_field.is_none() && style.symbol_icon_image.is_none() =>
        {
            tessellate_symbol_geometry(geometry, style, projection, meters_per_pixel, mesh)
        }
        VectorRenderMode::Symbol => {}
    }
}

fn tessellate_generic_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    half_width: f64,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Point(p) => append_square_marker(
            mesh,
            &p.coord,
            projection,
            half_width * METERS_PER_DEGREE,
            style.fill_color,
        ),
        Geometry::LineString(ls) => append_stroked_line(
            mesh,
            &ls.coords,
            projection,
            half_width,
            style.stroke_color,
            style,
        ),
        Geometry::Polygon(poly) => {
            append_polygon_fill(mesh, &poly.exterior, projection, style.fill_color, None);
            if style.stroke_width > 0.0 {
                append_stroked_line(
                    mesh,
                    &poly.exterior,
                    projection,
                    half_width,
                    style.stroke_color,
                    style,
                );
                for hole in &poly.interiors {
                    append_stroked_line(
                        mesh,
                        hole,
                        projection,
                        half_width,
                        style.stroke_color,
                        style,
                    );
                }
            }
        }
        Geometry::MultiPoint(mp) => {
            for p in &mp.points {
                tessellate_generic_geometry(
                    &Geometry::Point(p.clone()),
                    style,
                    projection,
                    half_width,
                    mesh,
                );
            }
        }
        Geometry::MultiLineString(mls) => {
            for ls in &mls.lines {
                tessellate_generic_geometry(
                    &Geometry::LineString(ls.clone()),
                    style,
                    projection,
                    half_width,
                    mesh,
                );
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mpoly.polygons {
                tessellate_generic_geometry(
                    &Geometry::Polygon(poly.clone()),
                    style,
                    projection,
                    half_width,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_generic_geometry(g, style, projection, half_width, mesh);
            }
        }
    }
}

fn tessellate_fill_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    // Carry the pattern image to the mesh so the renderer can access it.
    if style.fill_pattern.is_some() && mesh.fill_pattern.is_none() {
        mesh.fill_pattern = style.fill_pattern.clone();
    }

    let degrees_per_pixel = meters_per_pixel / METERS_PER_DEGREE;

    match geometry {
        Geometry::Polygon(poly) => {
            append_polygon_fill(
                mesh,
                &poly.exterior,
                projection,
                style.fill_color,
                style.fill_pattern.as_deref(),
            );
            if style.stroke_width > 0.0 {
                let half_width = style.stroke_width as f64 * degrees_per_pixel;
                append_stroked_line(
                    mesh,
                    &poly.exterior,
                    projection,
                    half_width,
                    style.stroke_color,
                    style,
                );
                for hole in &poly.interiors {
                    append_stroked_line(
                        mesh,
                        hole,
                        projection,
                        half_width,
                        style.stroke_color,
                        style,
                    );
                }
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mpoly.polygons {
                tessellate_fill_geometry(
                    &Geometry::Polygon(poly.clone()),
                    style,
                    projection,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_fill_geometry(g, style, projection, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn tessellate_line_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    half_width: f64,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    // Carry the pattern image to the mesh so the renderer can access it.
    if style.line_pattern.is_some() && mesh.line_pattern.is_none() {
        mesh.line_pattern = style.line_pattern.clone();
    }

    match geometry {
        Geometry::LineString(ls) => {
            let width = resolve_line_half_width(style, half_width);
            append_styled_line(mesh, &ls.coords, projection, width, meters_per_pixel, style);
        }
        Geometry::Polygon(poly) => {
            let exterior_width = resolve_line_half_width(style, half_width);
            append_styled_line(
                mesh,
                &poly.exterior,
                projection,
                exterior_width,
                meters_per_pixel,
                style,
            );
            for hole in &poly.interiors {
                let hole_width = resolve_line_half_width(style, half_width);
                append_styled_line(mesh, hole, projection, hole_width, meters_per_pixel, style);
            }
        }
        Geometry::MultiLineString(mls) => {
            for ls in &mls.lines {
                tessellate_line_geometry(
                    &Geometry::LineString(ls.clone()),
                    style,
                    projection,
                    half_width,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mpoly.polygons {
                tessellate_line_geometry(
                    &Geometry::Polygon(poly.clone()),
                    style,
                    projection,
                    half_width,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_line_geometry(g, style, projection, half_width, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn resolve_line_half_width(style: &VectorStyle, pixel_half_width: f64) -> f64 {
    if style.line_width_unit == LineWidthUnit::Pixels {
        return pixel_half_width * METERS_PER_DEGREE;
    }
    style.stroke_width as f64 * 0.5
}

fn tessellate_circle_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Point(p) => {
            let radius = style.point_radius as f64 * meters_per_pixel;
            let stroke_w = style.stroke_width.max(0.0) as f64 * meters_per_pixel;
            append_circle(
                mesh,
                &p.coord,
                projection,
                radius,
                style.fill_color,
                Some((style.stroke_color, stroke_w)),
            );

            // Also populate the instanced circle data used by the WGPU
            // SDF circle pipeline (screen-aligned quads evaluated by the
            // fragment shader).
            let w = projection.project(&p.coord);
            mesh.circle_instances.push(CircleInstanceData {
                center: [w.position.x, w.position.y, w.position.z],
                radius: radius as f32,
                color: style.fill_color,
                stroke_color: style.stroke_color,
                stroke_width: stroke_w as f32,
                blur: 0.0,
            });
        }
        Geometry::MultiPoint(mp) => {
            for p in &mp.points {
                tessellate_circle_geometry(
                    &Geometry::Point(p.clone()),
                    style,
                    projection,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_circle_geometry(g, style, projection, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn tessellate_heatmap_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Point(p) => {
            let radius = style.heatmap_radius.max(0.0) as f64 * meters_per_pixel;
            append_heat_blob(
                mesh,
                &p.coord,
                projection,
                radius,
                style.fill_color,
                style.heatmap_intensity.max(0.0),
            );

            // Also populate the instanced heatmap data used by the WGPU
            // two-pass heatmap pipeline (accumulation + colormap).
            let w = projection.project(&p.coord);
            let weight = style.heatmap_intensity.max(0.0) as f64;
            mesh.heatmap_points
                .push([w.position.x, w.position.y, weight, radius]);
        }
        Geometry::MultiPoint(mp) => {
            for p in &mp.points {
                tessellate_heatmap_geometry(
                    &Geometry::Point(p.clone()),
                    style,
                    projection,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_heatmap_geometry(g, style, projection, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn tessellate_fill_extrusion_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Polygon(poly) => append_extruded_polygon(mesh, &poly.exterior, projection, style),
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mpoly.polygons {
                append_extruded_polygon(mesh, &poly.exterior, projection, style);
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_fill_extrusion_geometry(g, style, projection, mesh);
            }
        }
        _ => {}
    }
}

fn tessellate_symbol_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Point(p) => {
            let size = style.symbol_size.max(0.0) as f64 * meters_per_pixel;
            append_square_marker(
                mesh,
                &p.coord,
                projection,
                size * 1.35,
                style.symbol_halo_color,
            );
            append_square_marker(mesh, &p.coord, projection, size, style.fill_color);
        }
        Geometry::MultiPoint(mp) => {
            for p in &mp.points {
                tessellate_symbol_geometry(
                    &Geometry::Point(p.clone()),
                    style,
                    projection,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_symbol_geometry(g, style, projection, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn append_polygon_fill(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    color: [f32; 4],
    pattern: Option<&PatternImage>,
) {
    let ring = normalized_ring(coords);
    if ring.len() < 3 {
        return;
    }
    let indices = tessellator::triangulate_polygon(&ring);
    let base = mesh.positions.len() as u32;
    for coord in &ring {
        let w = projection.project(coord);
        mesh.positions
            .push([w.position.x, w.position.y, w.position.z]);
        mesh.colors.push(color);

        // Generate pattern UVs when a fill-pattern is present.
        // One pattern repetition = pattern dimensions in meters.
        // World-space position is already in meters, so UV = pos / size.
        if let Some(pat) = pattern {
            let u = w.position.x as f32 / pat.width.max(1) as f32;
            let v = w.position.y as f32 / pat.height.max(1) as f32;
            mesh.fill_pattern_uvs.push([u, v]);
        }
    }
    for idx in indices {
        mesh.indices.push(base + idx);
    }
}

fn append_stroked_line(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    half_width: f64,
    color: [f32; 4],
    style: &VectorStyle,
) {
    let metric_origin = if style.render_mode == VectorRenderMode::Line {
        coords.first().copied()
    } else {
        None
    };
    let metric_cos_lat =
        metric_origin.map_or(1.0, |origin| origin.lat.to_radians().cos().abs().max(1e-6));
    let result = if let Some(origin) = metric_origin {
        tessellator::stroke_line_in_plane(
            coords.len(),
            |i| {
                let coord = coords[i];
                [
                    (coord.lon - origin.lon) * METERS_PER_DEGREE * metric_cos_lat,
                    (coord.lat - origin.lat) * METERS_PER_DEGREE,
                ]
            },
            half_width,
            style.line_cap,
            style.line_join,
            style.miter_limit,
        )
    } else {
        tessellator::stroke_line_styled(
            coords,
            half_width,
            style.line_cap,
            style.line_join,
            style.miter_limit,
        )
    };
    if result.positions.is_empty() {
        return;
    }

    // Pre-compute normalized distances for gradient evaluation.
    let gradient_max_dist = if style.line_gradient.is_some() {
        result
            .distances
            .iter()
            .cloned()
            .fold(0.0_f64, f64::max)
            .max(f64::EPSILON)
    } else {
        1.0
    };

    // Track left/right side alternation for line-pattern V coordinate.
    // Body vertices (cap_join = 0) are always pushed in left-right pairs
    // by the tessellator: left = 0.0, right = 1.0.
    // Cap/join fan vertices (cap_join = 1) get V = 0.5.
    let has_pattern = style.line_pattern.is_some();
    let pat_width = style
        .line_pattern
        .as_ref()
        .map_or(1.0_f32, |p| p.width.max(1) as f32);
    let mut body_side = false; // false = left (V=0), true = right (V=1)
    let mut projected_distances = Vec::new();
    if metric_origin.is_some() {
        projected_distances.reserve(coords.len());
        let mut previous: Option<glam::DVec3> = None;
        let mut length = 0.0;
        for coord in coords {
            let p = projection
                .project(&GeoCoord::from_lat_lon(coord.lat, coord.lon))
                .position;
            if let Some(previous) = previous {
                length += p.distance(previous);
            }
            projected_distances.push(length);
            previous = Some(p);
        }
    }

    let base = mesh.positions.len() as u32;
    for (i, pos) in result.positions.iter().enumerate() {
        let distance = result.distances[i];
        let centerline = &result.centerline_distances;
        let end = centerline
            .partition_point(|&d| d < distance)
            .min(coords.len() - 1);
        let start = end.saturating_sub(1);
        let span = centerline[end] - centerline[start];
        let fraction = if span > 0.0 {
            ((distance - centerline[start]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let altitude = coords[start].alt + (coords[end].alt - coords[start].alt) * fraction;
        let coord = if let Some(origin) = metric_origin {
            GeoCoord::new(
                origin.lat + pos[1] / METERS_PER_DEGREE,
                origin.lon + pos[0] / (METERS_PER_DEGREE * metric_cos_lat),
                altitude,
            )
        } else {
            GeoCoord::new(pos[1], pos[0], altitude)
        };
        let w = projection.project(&coord);
        mesh.positions
            .push([w.position.x, w.position.y, w.position.z]);

        // When a gradient is present, override the vertex colour with
        // the ramp evaluated at the normalised distance along the line.
        let vertex_color = if let Some(ref ramp) = style.line_gradient {
            let t = (result.distances[i] / gradient_max_dist) as f32;
            let mut gradient = ramp.evaluate(t);
            gradient[3] *= color[3];
            gradient
        } else {
            color
        };
        mesh.colors.push(vertex_color);

        mesh.line_normals
            .push([result.normals[i][0] as f32, result.normals[i][1] as f32]);
        mesh.line_arrow_direction_z.push(0.0);
        let dist_meters = if metric_origin.is_some() {
            let a = projected_distances[start];
            (a + (projected_distances[end] - a) * fraction) as f32
        } else {
            (result.distances[i] * METERS_PER_DEGREE) as f32
        };
        mesh.line_distances.push(dist_meters);
        mesh.line_cap_joins.push(result.cap_join[i]);

        // Generate line-pattern UVs when a pattern is present.
        // U = distance_meters / pattern_width (repeats via GPU sampler).
        // V = perpendicular position across line width [0 = left, 1 = right].
        if has_pattern {
            let u = dist_meters / pat_width;
            let v = if result.cap_join[i] > 0.5 {
                // Cap/join fan vertex — map to centre.
                0.5
            } else {
                // Body vertex — alternate left (0) / right (1).
                let v = if body_side { 1.0 } else { 0.0 };
                body_side = !body_side;
                v
            };
            mesh.line_pattern_uvs.push([u, v]);
        }
    }
    for idx in &result.indices {
        mesh.indices.push(base + idx);
    }
}

fn append_styled_line(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    stroke_width: f64,
    meters_per_pixel: f64,
    style: &VectorStyle,
) {
    let pixel_to_local = if style.render_mode == VectorRenderMode::Line
        && projection == CameraProjection::WebMercator
    {
        coords
            .first()
            .map_or(1.0, |coord| coord.lat.to_radians().cos().abs().max(1e-6))
    } else {
        1.0
    };
    let stroke_width = if style.line_width_unit == LineWidthUnit::Pixels {
        stroke_width * pixel_to_local
    } else {
        stroke_width
    };
    if let Some(casing_color) = style.line_casing_color {
        let casing_width = style.line_casing_width;
        if casing_width.is_finite() && casing_width > 0.0 {
            let mut casing_style = style.clone();
            casing_style.line_gradient = None;
            let casing_half_width = if style.render_mode == VectorRenderMode::Line {
                casing_width as f64 * meters_per_pixel * pixel_to_local
            } else {
                casing_width as f64 * meters_per_pixel / METERS_PER_DEGREE
            };
            append_stroked_line(
                mesh,
                coords,
                projection,
                stroke_width + casing_half_width,
                casing_color,
                &casing_style,
            );
        }
    }

    append_stroked_line(
        mesh,
        coords,
        projection,
        stroke_width,
        style.stroke_color,
        style,
    );
    append_direction_arrowheads(mesh, coords, projection, meters_per_pixel, style);
}

/// Append pixel-spaced, line-following arrow triangles to the shared line
/// mesh. This keeps placement in the engine and uses the same world-space
/// projection as the line stroke.
fn append_direction_arrowheads(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    meters_per_pixel: f64,
    style: &VectorStyle,
) {
    let spacing = style.line_arrow_spacing as f64 * meters_per_pixel;
    let size = style.line_arrow_size as f64 * meters_per_pixel;
    if !spacing.is_finite()
        || !size.is_finite()
        || spacing <= 0.0
        || size <= 0.0
        || coords.len() < 2
        || !meters_per_pixel.is_finite()
        || meters_per_pixel <= 0.0
    {
        return;
    }

    let projected: Vec<_> = coords
        .iter()
        .map(|coord| {
            let point = projection.project(coord);
            [point.position.x, point.position.y, point.position.z]
        })
        .collect();
    let segment_lengths: Vec<f64> = projected
        .windows(2)
        .map(|pair| {
            let dx = pair[1][0] - pair[0][0];
            let dy = pair[1][1] - pair[0][1];
            (dx * dx + dy * dy).sqrt()
        })
        .collect();
    let total_length: f64 = segment_lengths.iter().sum();
    if !total_length.is_finite() || total_length <= size {
        return;
    }

    let pattern_width = style
        .line_pattern
        .as_ref()
        .map_or(1.0, |pattern| pattern.width.max(1) as f32);
    let mut distance = spacing * 0.5;
    while distance < total_length {
        let mut segment_start = 0.0;
        let mut located = None;
        for (index, segment_length) in segment_lengths.iter().copied().enumerate() {
            if segment_length > 0.0 && distance <= segment_start + segment_length {
                let t = (distance - segment_start) / segment_length;
                let start = projected[index];
                let end = projected[index + 1];
                let tangent = [
                    (end[0] - start[0]) / segment_length,
                    (end[1] - start[1]) / segment_length,
                    (end[2] - start[2]) / segment_length,
                ];
                located = Some((
                    [
                        start[0] + (end[0] - start[0]) * t,
                        start[1] + (end[1] - start[1]) * t,
                        start[2] + (end[2] - start[2]) * t,
                    ],
                    tangent,
                ));
                break;
            }
            segment_start += segment_length;
        }

        if let Some((tip, tangent)) = located {
            let base_center = [tip[0] - tangent[0] * size, tip[1] - tangent[1] * size];
            let half_width = size * 0.55;
            let normal = [-tangent[1], tangent[0]];
            let base = mesh.positions.len() as u32;
            let vertices = if style.line_arrow_billboard {
                [tip, tip, tip]
            } else {
                [
                    tip,
                    [
                        base_center[0] + normal[0] * half_width,
                        base_center[1] + normal[1] * half_width,
                        tip[2],
                    ],
                    [
                        base_center[0] - normal[0] * half_width,
                        base_center[1] - normal[1] * half_width,
                        tip[2],
                    ],
                ]
            };
            let gradient_color = style
                .line_gradient
                .as_ref()
                .map_or(style.stroke_color, |ramp| {
                    let mut gradient = ramp.evaluate((distance / total_length) as f32);
                    gradient[3] *= style.stroke_color[3];
                    gradient
                });
            for (vertex_index, position) in vertices.into_iter().enumerate() {
                mesh.positions.push(position);
                mesh.colors.push(gradient_color);
                mesh.line_normals.push(if style.line_arrow_billboard {
                    [tangent[0] as f32, tangent[1] as f32]
                } else {
                    [0.0, 0.0]
                });
                mesh.line_arrow_direction_z
                    .push(if style.line_arrow_billboard {
                        tangent[2] as f32
                    } else {
                        0.0
                    });
                // 2.0 marks arrow triangles so line shaders can keep them
                // solid even when the route stroke uses a dash pattern.
                mesh.line_distances.push(vertex_index as f32);
                mesh.line_cap_joins.push(2.0);
                if style.line_pattern.is_some() {
                    mesh.line_pattern_uvs
                        .push([distance as f32 / pattern_width, 0.5]);
                }
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }

        distance += spacing;
    }
}

fn append_square_marker(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    half_size: f64,
    color: [f32; 4],
) {
    let w = projection.project(coord);
    let base = mesh.positions.len() as u32;
    mesh.positions.push([
        w.position.x - half_size,
        w.position.y - half_size,
        w.position.z,
    ]);
    mesh.positions.push([
        w.position.x + half_size,
        w.position.y - half_size,
        w.position.z,
    ]);
    mesh.positions.push([
        w.position.x + half_size,
        w.position.y + half_size,
        w.position.z,
    ]);
    mesh.positions.push([
        w.position.x - half_size,
        w.position.y + half_size,
        w.position.z,
    ]);
    for _ in 0..4 {
        mesh.colors.push(color);
    }
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn append_circle(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    radius: f64,
    fill_color: [f32; 4],
    outline: Option<([f32; 4], f64)>,
) {
    append_radial_fan(mesh, coord, projection, radius, fill_color, fill_color);
    if let Some((outline_color, outline_width)) = outline {
        if outline_width > 0.0 {
            let outer = radius + outline_width;
            append_ring(mesh, coord, projection, radius, outer, outline_color);
        }
    }
}

fn append_heat_blob(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    radius: f64,
    color: [f32; 4],
    intensity: f32,
) {
    let mut center_color = color;
    center_color[3] = (center_color[3] * intensity).clamp(0.0, 1.0);
    let mut edge_color = color;
    edge_color[3] = 0.0;
    append_radial_fan(mesh, coord, projection, radius, center_color, edge_color);
}

fn append_radial_fan(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    radius: f64,
    center_color: [f32; 4],
    edge_color: [f32; 4],
) {
    let center = projection.project(coord);
    let base = mesh.positions.len() as u32;
    mesh.positions
        .push([center.position.x, center.position.y, center.position.z]);
    mesh.colors.push(center_color);
    for i in 0..=DEFAULT_CIRCLE_SEGMENTS {
        let t = i as f64 / DEFAULT_CIRCLE_SEGMENTS as f64;
        let angle = std::f64::consts::TAU * t;
        mesh.positions.push([
            center.position.x + radius * angle.cos(),
            center.position.y + radius * angle.sin(),
            center.position.z,
        ]);
        mesh.colors.push(edge_color);
    }
    for i in 1..=DEFAULT_CIRCLE_SEGMENTS as u32 {
        mesh.indices
            .extend_from_slice(&[base, base + i, base + i + 1]);
    }
}

fn append_ring(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    inner_radius: f64,
    outer_radius: f64,
    color: [f32; 4],
) {
    if outer_radius <= inner_radius {
        return;
    }
    let center = projection.project(coord);
    let base = mesh.positions.len() as u32;
    for i in 0..=DEFAULT_CIRCLE_SEGMENTS {
        let t = i as f64 / DEFAULT_CIRCLE_SEGMENTS as f64;
        let angle = std::f64::consts::TAU * t;
        let (sin, cos) = angle.sin_cos();
        mesh.positions.push([
            center.position.x + inner_radius * cos,
            center.position.y + inner_radius * sin,
            center.position.z,
        ]);
        mesh.colors.push(color);
        mesh.positions.push([
            center.position.x + outer_radius * cos,
            center.position.y + outer_radius * sin,
            center.position.z,
        ]);
        mesh.colors.push(color);
    }
    for i in 0..DEFAULT_CIRCLE_SEGMENTS as u32 {
        let a = base + i * 2;
        mesh.indices
            .extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
    }
}

fn append_extruded_polygon(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    style: &VectorStyle,
) {
    let ring = normalized_ring(coords);
    if ring.len() < 3 {
        return;
    }

    // --- Top surface ---
    let top_base = mesh.positions.len() as u32;
    for coord in &ring {
        let w = projection.project(coord);
        mesh.positions.push([
            w.position.x,
            w.position.y,
            coord.alt + style.extrusion_base as f64 + style.extrusion_height as f64,
        ]);
        mesh.colors.push(style.fill_color);
        mesh.normals.push([0.0, 0.0, 1.0]); // top face points up
    }
    for idx in tessellator::triangulate_polygon(&ring) {
        mesh.indices.push(top_base + idx);
    }

    // --- Side faces ---
    let side_color = [
        style.fill_color[0] * 0.75,
        style.fill_color[1] * 0.75,
        style.fill_color[2] * 0.75,
        style.fill_color[3],
    ];

    for i in 0..ring.len() {
        let a = &ring[i];
        let b = &ring[(i + 1) % ring.len()];
        let wa = projection.project(a);
        let wb = projection.project(b);
        let base_z_a = a.alt + style.extrusion_base as f64;
        let base_z_b = b.alt + style.extrusion_base as f64;
        let top_z_a = base_z_a + style.extrusion_height as f64;
        let top_z_b = base_z_b + style.extrusion_height as f64;

        // Outward-facing normal for this wall quad.
        // Edge direction: a→b in the XY plane.  Normal = perpendicular in XY, no Z.
        let dx = (wb.position.x - wa.position.x) as f32;
        let dy = (wb.position.y - wa.position.y) as f32;
        let len = (dx * dx + dy * dy).sqrt().max(1e-12);
        let normal = [dy / len, -dx / len, 0.0];

        let base = mesh.positions.len() as u32;
        mesh.positions
            .push([wa.position.x, wa.position.y, base_z_a]);
        mesh.positions
            .push([wb.position.x, wb.position.y, base_z_b]);
        mesh.positions.push([wb.position.x, wb.position.y, top_z_b]);
        mesh.positions.push([wa.position.x, wa.position.y, top_z_a]);
        for _ in 0..4 {
            mesh.colors.push(side_color);
            mesh.normals.push(normal);
        }
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn normalized_ring(coords: &[GeoCoord]) -> Vec<GeoCoord> {
    if coords.len() > 1 {
        let first = coords.first().expect("ring first");
        let last = coords.last().expect("ring last");
        if (first.lat - last.lat).abs() < 1e-12
            && (first.lon - last.lon).abs() < 1e-12
            && (first.alt - last.alt).abs() < 1e-6
        {
            return coords[..coords.len() - 1].to_vec();
        }
    }
    coords.to_vec()
}
