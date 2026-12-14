//! PROJ.4-compatible coordinate transformation for dataset reprojection.
//!
//! Vendored from `proj4rs` 0.3.1 (<https://github.com/3liz/proj4rs>),
//! Copyright (c) David Marteau / 3Liz, used under the MIT license option of
//! its `MIT OR Apache-2.0` dual license. On `wasm32-unknown-unknown` the
//! upstream crate always exports JS bindings (`Projection`, `Point`,
//! `transform`, `add_nadgrid`) whose generic names collide with host
//! application exports. This copy omits those bindings, the JS number parser,
//! file-based grid loading, GeoTIFF grids, and `geo-types` adaptors.
//!
//! Angular units are radians. No grid builder is registered, so `+nadgrids`
//! definitions resolve only optional (`@`-prefixed) grids.

// Upstream code is kept close to verbatim for diffability; PROJ constants
// keep their published precision.
#![allow(
    clippy::excessive_precision,
    clippy::enum_variant_names,
    clippy::module_inception,
    clippy::wrong_self_convention
)]
#![cfg_attr(
    test,
    allow(
        clippy::bool_assert_comparison,
        clippy::useless_concat,
        clippy::type_complexity
    )
)]

mod datum_params;
mod datum_transform;
mod datums;
mod ellipsoids;
mod ellps;
mod errors;
mod geocent;
mod math;
mod nadgrids;
mod parameters;
mod prime_meridians;
mod proj;
mod projections;
mod projstring;
pub(crate) mod transform;
mod units;

pub(crate) use proj::Proj;

#[cfg(test)]
mod tests;
