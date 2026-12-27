//! Terrain draping and elevation-sample application.

use super::*;

// ---------------------------------------------------------------------------
// Terrain draping (module-private)
// ---------------------------------------------------------------------------

/// Recursively drape all coordinates in a geometry onto terrain.
pub(super) fn drape_geometry(
    geometry: &mut Geometry,
    terrain: &TerrainManager,
    mode: VectorElevationMode,
    elevation_offset: f64,
) {
    if mode == VectorElevationMode::Source {
        return;
    }

    match geometry {
        Geometry::Point(p) => {
            drape_coord(&mut p.coord, terrain, mode, elevation_offset);
        }
        Geometry::LineString(ls) => {
            drape_coords(&mut ls.coords, terrain, mode, elevation_offset);
        }
        Geometry::Polygon(poly) => {
            drape_coords(&mut poly.exterior, terrain, mode, elevation_offset);
            for hole in &mut poly.interiors {
                drape_coords(hole, terrain, mode, elevation_offset);
            }
        }
        Geometry::MultiPoint(mp) => {
            for p in &mut mp.points {
                drape_coord(&mut p.coord, terrain, mode, elevation_offset);
            }
        }
        Geometry::MultiLineString(mls) => {
            for ls in &mut mls.lines {
                drape_coords(&mut ls.coords, terrain, mode, elevation_offset);
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mut mpoly.polygons {
                drape_coords(&mut poly.exterior, terrain, mode, elevation_offset);
                for hole in &mut poly.interiors {
                    drape_coords(hole, terrain, mode, elevation_offset);
                }
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                drape_geometry(g, terrain, mode, elevation_offset);
            }
        }
    }
}

/// Drape a coordinate slice onto terrain.
fn drape_coords(
    coords: &mut [GeoCoord],
    terrain: &TerrainManager,
    mode: VectorElevationMode,
    elevation_offset: f64,
) {
    for coord in coords.iter_mut() {
        drape_coord(coord, terrain, mode, elevation_offset);
    }
}

fn drape_coord(
    coord: &mut GeoCoord,
    terrain: &TerrainManager,
    mode: VectorElevationMode,
    elevation_offset: f64,
) {
    if !terrain.enabled() {
        match mode {
            VectorElevationMode::Ground => coord.alt = elevation_offset,
            VectorElevationMode::Source => {}
            VectorElevationMode::RelativeToGround => coord.alt += elevation_offset,
        }
        return;
    }

    if let Some(elev) = terrain.elevation_at(coord) {
        match mode {
            VectorElevationMode::Ground => coord.alt = elev + elevation_offset,
            VectorElevationMode::Source => {}
            VectorElevationMode::RelativeToGround => coord.alt += elev + elevation_offset,
        }
    }
}

pub(super) fn apply_elevation_samples_to_geometry(
    geometry: &mut Geometry,
    lookup: &HashMap<(i64, i64), f64>,
    mode: VectorElevationMode,
    elevation_offset: f64,
    fallback_to_flat: bool,
) {
    if mode == VectorElevationMode::Source {
        return;
    }

    match geometry {
        Geometry::Point(p) => {
            apply_elevation_samples_to_coord(
                &mut p.coord,
                lookup,
                mode,
                elevation_offset,
                fallback_to_flat,
            );
        }
        Geometry::LineString(ls) => {
            apply_elevation_samples_to_coords(
                &mut ls.coords,
                lookup,
                mode,
                elevation_offset,
                fallback_to_flat,
            );
        }
        Geometry::Polygon(poly) => {
            apply_elevation_samples_to_coords(
                &mut poly.exterior,
                lookup,
                mode,
                elevation_offset,
                fallback_to_flat,
            );
            for hole in &mut poly.interiors {
                apply_elevation_samples_to_coords(
                    hole,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
            }
        }
        Geometry::MultiPoint(mp) => {
            for p in &mut mp.points {
                apply_elevation_samples_to_coord(
                    &mut p.coord,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
            }
        }
        Geometry::MultiLineString(mls) => {
            for ls in &mut mls.lines {
                apply_elevation_samples_to_coords(
                    &mut ls.coords,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mut mpoly.polygons {
                apply_elevation_samples_to_coords(
                    &mut poly.exterior,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
                for hole in &mut poly.interiors {
                    apply_elevation_samples_to_coords(
                        hole,
                        lookup,
                        mode,
                        elevation_offset,
                        fallback_to_flat,
                    );
                }
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                apply_elevation_samples_to_geometry(
                    g,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
            }
        }
    }
}

fn apply_elevation_samples_to_coords(
    coords: &mut [GeoCoord],
    lookup: &HashMap<(i64, i64), f64>,
    mode: VectorElevationMode,
    elevation_offset: f64,
    fallback_to_flat: bool,
) {
    for coord in coords.iter_mut() {
        apply_elevation_samples_to_coord(coord, lookup, mode, elevation_offset, fallback_to_flat);
    }
}

fn apply_elevation_samples_to_coord(
    coord: &mut GeoCoord,
    lookup: &HashMap<(i64, i64), f64>,
    mode: VectorElevationMode,
    elevation_offset: f64,
    fallback_to_flat: bool,
) {
    if let Some(elev) = lookup.get(&terrain_sample_key(coord)) {
        match mode {
            VectorElevationMode::Ground => coord.alt = *elev + elevation_offset,
            VectorElevationMode::Source => {}
            VectorElevationMode::RelativeToGround => coord.alt += *elev + elevation_offset,
        }
    } else if fallback_to_flat {
        match mode {
            VectorElevationMode::Ground => coord.alt = elevation_offset,
            VectorElevationMode::Source => {}
            VectorElevationMode::RelativeToGround => coord.alt += elevation_offset,
        }
    }
}

pub(super) fn terrain_sample_key(coord: &GeoCoord) -> (i64, i64) {
    (
        (coord.lat * 100_000.0).round() as i64,
        (coord.lon * 100_000.0).round() as i64,
    )
}

pub(crate) fn elevation_samples_fingerprint(
    samples: &[(GeoCoord, f64)],
    fallback_to_flat: bool,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    fallback_to_flat.hash(&mut hasher);
    samples.len().hash(&mut hasher);
    for (coord, elev) in samples {
        terrain_sample_key(coord).hash(&mut hasher);
        elev.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

pub(super) fn feature_elevation_mode(
    feature: &Feature,
    default_mode: VectorElevationMode,
    property_name: Option<&str>,
) -> VectorElevationMode {
    property_name
        .and_then(|property_name| feature.properties.get(property_name))
        .and_then(VectorElevationMode::from_property_value)
        .unwrap_or(default_mode)
}
