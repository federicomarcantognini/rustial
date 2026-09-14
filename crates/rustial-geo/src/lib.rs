#![warn(missing_docs)]
//! Pure-Rust planar geometry built on the [`geo`] crate.
//!
//! This crate is the shared computational-geometry layer for corridor buffering,
//! boolean assembly, and future gateline/junction work. Downstream crates should
//! depend on it through the [`rustial`] facade (`rustial::geo`) rather than
//! taking a direct `geo` dependency when they already use rustial.
//!
//! # Stack
//!
//! - **[`geo`]** — buffering ([`Buffer`]), boolean ops ([`BooleanOps`], [`unary_union`]),
//!   and line primitives ([`Line`], intersections).
//! - **`rustial-geo`** — ring/polygon conversions and navmesh-oriented helpers
//!   ([`polygon_from_ring`], [`unary_union_largest_exterior`],
//!   [`buffer_polyline_flat_round`]).
//!
//! Gateline placement and junction polygon assembly remain application logic;
//! this crate supplies the shape primitives those algorithms compose.

mod bool_ops;
mod buffer;
mod ring;

pub use bool_ops::unary_union_largest_exterior;
pub use buffer::buffer_polyline_flat_round;
pub use ring::{dedupe_ring_vertices, polygon_exterior_ring, polygon_from_ring, ring_area};

// ---------------------------------------------------------------------------
// Re-exports — `geo` primitives used across rustapp lowering / future gatelines
// ---------------------------------------------------------------------------

pub use geo::algorithm::buffer::{BufferStyle, LineCap, LineJoin};
pub use geo::{
    algorithm::bool_ops::unary_union, algorithm::line_intersection::line_intersection, BooleanOps,
    Buffer, Coord, Line, LineString, MultiPolygon, Polygon,
};
