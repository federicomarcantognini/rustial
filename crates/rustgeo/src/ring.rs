//! Closed-ring helpers and `geo` polygon conversion.

use crate::{Coord, LineString, Polygon};

/// Signed-area magnitude of a closed ring (first/last vertex need not repeat).
pub fn ring_area(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut area2 = 0.0;
    for idx in 0..n {
        let a = ring[idx];
        let b = ring[(idx + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    (area2 * 0.5).abs()
}

/// Drop consecutive vertices closer than `eps` and an optional closing duplicate.
pub fn dedupe_ring_vertices(points: &mut Vec<[f64; 2]>, eps: f64) {
    points.dedup_by(|current, previous| {
        let dx = current[0] - previous[0];
        let dy = current[1] - previous[1];
        (dx * dx + dy * dy).sqrt() <= eps
    });
    if points.len() >= 2 {
        let first = points[0];
        let last = *points.last().unwrap();
        let dx = first[0] - last[0];
        let dy = first[1] - last[1];
        if (dx * dx + dy * dy).sqrt() <= eps {
            points.pop();
        }
    }
}

/// Build a [`Polygon`] from an open or closed planar ring.
pub fn polygon_from_ring(mut ring: Vec<[f64; 2]>) -> Option<Polygon<f64>> {
    ring.retain(|point| point[0].is_finite() && point[1].is_finite());
    dedupe_ring_vertices(&mut ring, 1.0e-7);
    if ring.len() < 3 || ring_area(&ring) <= 1.0e-9 {
        return None;
    }
    let mut coords: Vec<Coord<f64>> = ring
        .iter()
        .map(|point| Coord {
            x: point[0],
            y: point[1],
        })
        .collect();
    coords.push(coords[0]);
    Some(Polygon::new(LineString::from(coords), Vec::new()))
}

/// Extract the exterior ring as `[x, y]` vertices without the closing duplicate.
pub fn polygon_exterior_ring(polygon: Polygon<f64>) -> Option<Vec<[f64; 2]>> {
    let mut outline: Vec<[f64; 2]> = polygon
        .exterior()
        .0
        .iter()
        .map(|coord| [coord.x, coord.y])
        .collect();
    dedupe_ring_vertices(&mut outline, 1.0e-7);
    if outline.len() < 3 {
        return None;
    }
    if signed_area2(&outline) < 0.0 {
        outline.reverse();
    }
    Some(outline)
}

fn signed_area2(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut area2 = 0.0;
    for idx in 0..n {
        let a = ring[idx];
        let b = ring[(idx + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    area2 * 0.5
}
