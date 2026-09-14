//! Polyline buffering via native [`geo::Buffer`].

use crate::{polygon_exterior_ring, ring_area, Buffer, BufferStyle, LineCap, LineJoin, LineString};

/// Buffer a polyline with flat end caps and rounded joins.
///
/// `max_arc_angle_radians` bounds the angular step used to approximate each
/// rounded corner. Smaller values produce smoother boundaries.
pub fn buffer_polyline_flat_round(
    coords: &[[f64; 2]],
    half_width: f64,
    max_arc_angle_radians: f64,
) -> Option<Vec<[f64; 2]>> {
    if coords.len() < 2
        || !half_width.is_finite()
        || half_width <= 0.0
        || !max_arc_angle_radians.is_finite()
        || max_arc_angle_radians <= 0.0
    {
        return None;
    }
    let line = LineString::from(
        coords
            .iter()
            .map(|point| geo::Coord {
                x: point[0],
                y: point[1],
            })
            .collect::<Vec<_>>(),
    );
    let style = BufferStyle::new(half_width)
        .line_cap(LineCap::Butt)
        .line_join(LineJoin::Round(
            max_arc_angle_radians.clamp(0.01, std::f64::consts::FRAC_PI_2),
        ));
    let buffered = line.buffer_with_style(style);
    let mut outlines = buffered
        .0
        .into_iter()
        .filter_map(|polygon| {
            let outline = polygon_exterior_ring(polygon)?;
            let area = ring_area(&outline);
            (area > 1.0e-6).then_some(outline)
        })
        .collect::<Vec<_>>();
    (outlines.len() == 1).then(|| outlines.pop().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_polyline_flat_round_covers_simple_segment() {
        let centre = vec![[0.0, 0.0], [10.0, 0.0]];
        let outline =
            buffer_polyline_flat_round(&centre, 2.0, 5.0_f64.to_radians()).expect("buffer");
        assert!((ring_area(&outline) - 40.0).abs() < 1.0e-6);
    }
}
