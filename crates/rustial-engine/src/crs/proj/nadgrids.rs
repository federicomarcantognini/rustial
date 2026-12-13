//! `+nadgrids` grid-shift lists.
//!
//! No grid files are bundled or loaded, so every named grid is unavailable.
//! As in PROJ, a mandatory grid is an error, optional (`@`) grids are skipped,
//! and a list must end in `@null` (identity shift) to resolve.

use crate::crs::proj::errors::{Error, Result};
use crate::crs::proj::transform::Direction;

/// Resolved grid list: always the `@null` identity shift.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NadGrids;

impl NadGrids {
    pub(crate) fn apply_shift(
        &self,
        _dir: Direction,
        lam: f64,
        phi: f64,
        z: f64,
    ) -> Result<(f64, f64, f64)> {
        Ok((lam, phi, z))
    }

    pub(crate) fn new_grid_transform(names: &str) -> Result<Self> {
        for name in names.split(',').map(str::trim) {
            if name == "@null" || name == "null" {
                return Ok(Self);
            }
            if !name.starts_with('@') {
                break;
            }
        }
        Err(Error::NadGridNotAvailable)
    }
}
