//! Geometry validation for editor and ingestion boundaries.

use crate::geometry::{Feature, Geometry, Polygon};
use crate::geometry_ops::{point_in_ring, segments_intersect};
use rustial_math::GeoCoord;
use thiserror::Error;

/// Required winding direction for a polygon ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingWinding {
    /// Counter-clockwise ring, used by polygon exteriors.
    CounterClockwise,
    /// Clockwise ring, used by polygon holes.
    Clockwise,
}

/// Error returned when geographic geometry is not suitable for rendering or editing.
#[allow(missing_docs)]
#[derive(Debug, Clone, PartialEq, Error)]
pub enum GeometryValidationError {
    /// A geometry contains no coordinate data.
    #[error("{path}: geometry is empty")]
    EmptyGeometry { path: String },
    /// A coordinate contains a non-finite value.
    #[error("{path}: coordinate contains a non-finite value")]
    NonFiniteCoordinate { path: String },
    /// Latitude is outside the valid geographic range.
    #[error("{path}: latitude {value} is outside [-90, 90]")]
    LatitudeOutOfRange { path: String, value: f64 },
    /// Longitude is outside the valid geographic range.
    #[error("{path}: longitude {value} is outside [-180, 180]")]
    LongitudeOutOfRange { path: String, value: f64 },
    /// Altitude is not finite.
    #[error("{path}: altitude is not finite")]
    AltitudeNotFinite { path: String },
    /// A line has too few vertices.
    #[error("{path}: line string requires at least two coordinates")]
    LineTooShort { path: String },
    /// A polygon ring has too few vertices.
    #[error("{path}: ring requires at least three distinct coordinates")]
    RingTooShort { path: String },
    /// A polygon ring has zero signed area.
    #[error("{path}: ring has zero area")]
    ZeroAreaRing { path: String },
    /// A ring has the wrong orientation for its role.
    #[error("{path}: expected {expected:?} winding")]
    WrongWinding { path: String, expected: RingWinding },
    /// Two non-adjacent edges of a ring intersect.
    #[error("{path}: ring self-intersects between edges {first_edge} and {second_edge}")]
    SelfIntersection {
        path: String,
        first_edge: usize,
        second_edge: usize,
    },
    /// A hole lies outside its exterior ring.
    #[error("{path}: hole is outside the exterior ring")]
    HoleOutsideExterior { path: String },
    /// A hole intersects its exterior ring.
    #[error("{path}: hole intersects the exterior ring")]
    HoleIntersectsExterior { path: String },
    /// Two holes intersect or touch.
    #[error("{path}: hole intersects another hole")]
    HolesIntersect { path: String },
    /// A feature has no geometry identity path.
    #[error("feature geometry is invalid: {source}")]
    Feature {
        source: Box<GeometryValidationError>,
    },
}

/// Validate a feature's geometry.
pub fn validate_feature(feature: &Feature) -> Result<(), GeometryValidationError> {
    validate_geometry(&feature.geometry).map_err(|source| GeometryValidationError::Feature {
        source: Box::new(source),
    })
}

/// Validate any supported geometry recursively.
pub fn validate_geometry(geometry: &Geometry) -> Result<(), GeometryValidationError> {
    validate_geometry_at(geometry, "geometry")
}

/// Validate a polygon, including ring winding, self-intersections, and holes.
pub fn validate_polygon(polygon: &Polygon) -> Result<(), GeometryValidationError> {
    validate_polygon_at(polygon, "polygon")
}

fn validate_geometry_at(geometry: &Geometry, path: &str) -> Result<(), GeometryValidationError> {
    match geometry {
        Geometry::Point(point) => validate_coord(&point.coord, &format!("{path}.point")),
        Geometry::LineString(line) => {
            if line.coords.len() < 2 {
                return Err(GeometryValidationError::LineTooShort {
                    path: path.to_owned(),
                });
            }
            for (index, coord) in line.coords.iter().enumerate() {
                validate_coord(coord, &format!("{path}.coords[{index}]"))?;
            }
            Ok(())
        }
        Geometry::Polygon(polygon) => validate_polygon_at(polygon, path),
        Geometry::MultiPoint(points) => {
            if points.points.is_empty() {
                return Err(GeometryValidationError::EmptyGeometry {
                    path: path.to_owned(),
                });
            }
            for (index, point) in points.points.iter().enumerate() {
                validate_coord(&point.coord, &format!("{path}.points[{index}]"))?;
            }
            Ok(())
        }
        Geometry::MultiLineString(lines) => {
            if lines.lines.is_empty() {
                return Err(GeometryValidationError::EmptyGeometry {
                    path: path.to_owned(),
                });
            }
            for (index, line) in lines.lines.iter().enumerate() {
                validate_geometry_at(
                    &Geometry::LineString(line.clone()),
                    &format!("{path}.lines[{index}]"),
                )?;
            }
            Ok(())
        }
        Geometry::MultiPolygon(polygons) => {
            if polygons.polygons.is_empty() {
                return Err(GeometryValidationError::EmptyGeometry {
                    path: path.to_owned(),
                });
            }
            for (index, polygon) in polygons.polygons.iter().enumerate() {
                validate_polygon_at(polygon, &format!("{path}.polygons[{index}]"))?;
            }
            Ok(())
        }
        Geometry::GeometryCollection(geometries) => {
            if geometries.is_empty() {
                return Err(GeometryValidationError::EmptyGeometry {
                    path: path.to_owned(),
                });
            }
            for (index, geometry) in geometries.iter().enumerate() {
                validate_geometry_at(geometry, &format!("{path}.geometries[{index}]"))?;
            }
            Ok(())
        }
    }
}

fn validate_polygon_at(polygon: &Polygon, path: &str) -> Result<(), GeometryValidationError> {
    validate_ring(
        &polygon.exterior,
        RingWinding::CounterClockwise,
        &format!("{path}.exterior"),
    )?;

    for (index, hole) in polygon.interiors.iter().enumerate() {
        let hole_path = format!("{path}.interiors[{index}]");
        validate_ring(hole, RingWinding::Clockwise, &hole_path)?;
        if ring_intersects(&polygon.exterior, hole) {
            return Err(GeometryValidationError::HoleIntersectsExterior { path: hole_path });
        }
        let representative = effective_ring(hole)[0];
        if !point_in_ring(&representative, &effective_ring(&polygon.exterior)) {
            return Err(GeometryValidationError::HoleOutsideExterior { path: hole_path });
        }
    }

    for first in 0..polygon.interiors.len() {
        for second in (first + 1)..polygon.interiors.len() {
            if ring_intersects(&polygon.interiors[first], &polygon.interiors[second])
                || point_in_ring(
                    &effective_ring(&polygon.interiors[first])[0],
                    &effective_ring(&polygon.interiors[second]),
                )
                || point_in_ring(
                    &effective_ring(&polygon.interiors[second])[0],
                    &effective_ring(&polygon.interiors[first]),
                )
            {
                return Err(GeometryValidationError::HolesIntersect {
                    path: format!("{path}.interiors[{first},{second}]"),
                });
            }
        }
    }
    Ok(())
}

fn validate_ring(
    ring: &[GeoCoord],
    expected: RingWinding,
    path: &str,
) -> Result<(), GeometryValidationError> {
    let effective = effective_ring(ring);
    if effective.len() < 3 {
        return Err(GeometryValidationError::RingTooShort {
            path: path.to_owned(),
        });
    }
    for (index, coord) in effective.iter().enumerate() {
        validate_coord(coord, &format!("{path}[{index}]"))?;
    }
    let area = signed_planar_area(&effective);
    if area.abs() <= f64::EPSILON {
        return Err(GeometryValidationError::ZeroAreaRing {
            path: path.to_owned(),
        });
    }
    let actual = if area > 0.0 {
        RingWinding::CounterClockwise
    } else {
        RingWinding::Clockwise
    };
    if actual != expected {
        return Err(GeometryValidationError::WrongWinding {
            path: path.to_owned(),
            expected,
        });
    }
    for first in 0..effective.len() {
        for second in (first + 1)..effective.len() {
            if first == second
                || (first + 1) % effective.len() == second
                || (second + 1) % effective.len() == first
            {
                continue;
            }
            if segments_intersect(
                &effective[first],
                &effective[(first + 1) % effective.len()],
                &effective[second],
                &effective[(second + 1) % effective.len()],
            ) {
                return Err(GeometryValidationError::SelfIntersection {
                    path: path.to_owned(),
                    first_edge: first,
                    second_edge: second,
                });
            }
        }
    }
    Ok(())
}

fn validate_coord(coord: &GeoCoord, path: &str) -> Result<(), GeometryValidationError> {
    if !coord.lat.is_finite() || !coord.lon.is_finite() {
        return Err(GeometryValidationError::NonFiniteCoordinate {
            path: path.to_owned(),
        });
    }
    if !(-90.0..=90.0).contains(&coord.lat) {
        return Err(GeometryValidationError::LatitudeOutOfRange {
            path: path.to_owned(),
            value: coord.lat,
        });
    }
    if !(-180.0..=180.0).contains(&coord.lon) {
        return Err(GeometryValidationError::LongitudeOutOfRange {
            path: path.to_owned(),
            value: coord.lon,
        });
    }
    if !coord.alt.is_finite() {
        return Err(GeometryValidationError::AltitudeNotFinite {
            path: path.to_owned(),
        });
    }
    Ok(())
}

fn signed_planar_area(ring: &[GeoCoord]) -> f64 {
    let mut area = 0.0;
    for index in 0..ring.len() {
        let next = (index + 1) % ring.len();
        area += ring[index].lon * ring[next].lat - ring[next].lon * ring[index].lat;
    }
    area * 0.5
}

fn effective_ring(ring: &[GeoCoord]) -> Vec<GeoCoord> {
    if ring.len() > 1 && ring.first() == ring.last() {
        ring[..ring.len() - 1].to_vec()
    } else {
        ring.to_vec()
    }
}

fn ring_intersects(first: &[GeoCoord], second: &[GeoCoord]) -> bool {
    let first = effective_ring(first);
    let second = effective_ring(second);
    for first_index in 0..first.len() {
        for second_index in 0..second.len() {
            if segments_intersect(
                &first[first_index],
                &first[(first_index + 1) % first.len()],
                &second[second_index],
                &second[(second_index + 1) % second.len()],
            ) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{LineString, Point};
    use std::collections::HashMap;

    fn coord(lat: f64, lon: f64) -> GeoCoord {
        GeoCoord::from_lat_lon(lat, lon)
    }

    fn valid_polygon() -> Polygon {
        Polygon {
            exterior: vec![
                coord(0.0, 0.0),
                coord(0.0, 2.0),
                coord(2.0, 2.0),
                coord(2.0, 0.0),
            ],
            interiors: vec![vec![
                coord(0.5, 0.5),
                coord(1.5, 0.5),
                coord(1.5, 1.5),
                coord(0.5, 1.5),
            ]],
        }
    }

    #[test]
    fn validates_polygon_with_implicit_closure_and_hole() {
        assert!(validate_polygon(&valid_polygon()).is_ok());
    }

    #[test]
    fn rejects_wrong_winding() {
        let mut polygon = valid_polygon();
        polygon.exterior.reverse();
        assert!(matches!(
            validate_polygon(&polygon),
            Err(GeometryValidationError::WrongWinding { .. })
        ));
    }

    #[test]
    fn rejects_self_intersection_and_outside_holes() {
        let bow_tie = Polygon {
            exterior: vec![
                coord(0.0, 0.0),
                coord(2.0, 2.0),
                coord(0.0, 2.0),
                coord(2.0, 0.0),
            ],
            interiors: Vec::new(),
        };
        assert!(matches!(
            validate_polygon(&bow_tie),
            Err(GeometryValidationError::SelfIntersection { .. })
                | Err(GeometryValidationError::WrongWinding { .. })
                | Err(GeometryValidationError::ZeroAreaRing { .. })
        ));

        let mut outside = valid_polygon();
        outside.interiors[0][0] = coord(3.0, 3.0);
        assert!(matches!(
            validate_polygon(&outside),
            Err(GeometryValidationError::HoleOutsideExterior { .. })
                | Err(GeometryValidationError::WrongWinding { .. })
        ));
    }

    #[test]
    fn validates_nested_geometry_and_rejects_bad_coordinates() {
        let geometry = Geometry::GeometryCollection(vec![
            Geometry::Point(Point {
                coord: coord(1.0, 1.0),
            }),
            Geometry::LineString(LineString {
                coords: vec![coord(0.0, 0.0), coord(1.0, 1.0)],
            }),
        ]);
        assert!(validate_geometry(&geometry).is_ok());

        let bad = Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord {
                    lat: f64::NAN,
                    lon: 0.0,
                    alt: 0.0,
                },
            }),
            properties: HashMap::new(),
        };
        assert!(matches!(
            validate_feature(&bad),
            Err(GeometryValidationError::Feature { .. })
        ));
    }
}
