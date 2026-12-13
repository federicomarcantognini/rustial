//! WKT1/WKT2 CRS to PROJ string conversion for `proj4rs`.
//!
//! Vendored from `proj4wkt` 0.2.0 (<https://github.com/3liz/proj4wkt-rs>),
//! Copyright (c) David Marteau / 3Liz, used under the MIT license option of
//! its `MIT OR Apache-2.0` dual license. The upstream crate unconditionally
//! exports a `#[wasm_bindgen(start)]` entry point and JS bindings on
//! `wasm32-unknown-unknown`, which collides with host applications and test
//! harnesses; this copy omits those bindings and its JS number parser.
//!
//! PROJ adds datum shifts from its database for some datums without
//! `TOWGS84`; no database is used here, so those corrections are unavailable.

mod builder;
mod consts;
mod errors;
mod methods;
mod model;
mod params;
mod parser;
mod projstr;

pub(crate) use builder::{Builder, Node};

use errors::Result;
use projstr::Formatter;

/// Convert a WKT string to a PROJ string.
pub(crate) fn wkt_to_projstring(i: &str) -> Result<String> {
    let mut buf = Vec::new();
    Builder::new()
        .parse(i)
        .and_then(|node| Formatter::new(&mut buf).format(&node))?;
    // The formatter only writes str.
    String::from_utf8(buf)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err).into())
}

#[cfg(test)]
mod tests;
