//! Boolean operations on planar rings.

use crate::{polygon_exterior_ring, polygon_from_ring, ring_area, unary_union, Polygon};

/// Boolean-union a set of rings and return the largest resulting exterior ring,
/// normalised to CCW winding.
pub fn unary_union_largest_exterior(rings: Vec<Vec<[f64; 2]>>) -> Option<Vec<[f64; 2]>> {
    let polygons: Vec<Polygon<f64>> = rings.into_iter().filter_map(polygon_from_ring).collect();
    if polygons.is_empty() {
        return None;
    }
    let union = unary_union(&polygons);
    union
        .0
        .into_iter()
        .filter_map(|polygon| {
            let outline = polygon_exterior_ring(polygon)?;
            let area = ring_area(&outline);
            (area > 1.0e-6).then_some((area, outline))
        })
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(_, outline)| outline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unary_union_largest_exterior_merges_adjacent_rectangles() {
        let left = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let right = vec![[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]];
        let outline = unary_union_largest_exterior(vec![left, right]).expect("union");
        assert!(outline.len() >= 4);
        assert!(ring_area(&outline) > 1.5);
    }
}
