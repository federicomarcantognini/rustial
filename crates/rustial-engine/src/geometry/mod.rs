//! OGC geometry model, validation, operations, simplification, and tessellation.

mod model;

pub mod geometry_ops;
pub mod geometry_validation;
pub mod shapes;
pub(crate) mod simplify;
pub(crate) mod tessellator;

pub use model::*;
