//! Indoor level metadata and active-floor selection primitives.
//!
//! The engine deliberately keeps indoor source parsing separate from floor
//! selection: vector sources differ in how they encode level membership, while
//! the active-level policy is renderer independent.

use crate::{BoolExpression, Camera, GeoBounds, GeoCoord};
use std::collections::BTreeMap;
use thiserror::Error;

/// A level in an indoor building, ordered by its vertical level value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndoorLevel {
    /// Numeric level value used by common indoor data schemas.
    pub value: i32,
    /// Display name, when supplied by the dataset.
    pub name: Option<String>,
}

impl IndoorLevel {
    /// Create a level with an optional user-facing name.
    pub fn new(value: i32, name: Option<String>) -> Self {
        Self { value, name }
    }
}

/// A building's known indoor levels and current selection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IndoorBuilding {
    /// Stable source or application building identifier.
    pub id: String,
    /// Geographic footprint used for viewport-based building discovery.
    pub footprint: Option<GeoBounds>,
    levels: BTreeMap<i32, IndoorLevel>,
    active_level: Option<i32>,
}

/// Invalid request to select an indoor level that is not part of the building.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("indoor level {value} is not registered for this building")]
pub struct IndoorLevelError {
    /// Requested level value.
    pub value: i32,
}

impl IndoorBuilding {
    /// Create an indoor building registry.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            ..Self::default()
        }
    }

    /// Create an indoor building with a geographic footprint.
    pub fn with_footprint(id: impl Into<String>, footprint: GeoBounds) -> Self {
        Self {
            id: id.into(),
            footprint: Some(footprint),
            ..Self::default()
        }
    }

    /// Insert or replace a level and select it if it is the first level.
    pub fn insert_level(&mut self, level: IndoorLevel) {
        let value = level.value;
        self.levels.insert(value, level);
        if self.active_level.is_none() {
            self.active_level = Some(value);
        }
    }

    /// All levels in ascending vertical order.
    pub fn levels(&self) -> impl Iterator<Item = &IndoorLevel> {
        self.levels.values()
    }

    /// Currently selected level value, if this building has levels.
    pub fn active_level(&self) -> Option<i32> {
        self.active_level
    }

    /// Whether this building's footprint overlaps the current camera view.
    ///
    /// The viewport is sampled along its perimeter and interior to account
    /// for camera pitch and nonlinear projections. Footprint corners are
    /// also projected to catch small buildings that fall between samples.
    pub fn intersects_viewport(&self, camera: &Camera) -> bool {
        let Some(footprint) = self.footprint else {
            return false;
        };
        let width = f64::from(camera.viewport_width().max(1));
        let height = f64::from(camera.viewport_height().max(1));
        const GRID: usize = 8;
        for y in 0..=GRID {
            for x in 0..=GRID {
                let px = width * x as f64 / GRID as f64;
                let py = height * y as f64 / GRID as f64;
                if camera
                    .screen_to_geo(px, py)
                    .is_some_and(|coord| footprint.contains_coord(&coord))
                {
                    return true;
                }
            }
        }
        [
            footprint.sw(),
            GeoCoord::from_lat_lon(footprint.sw().lat, footprint.ne().lon),
            footprint.ne(),
            GeoCoord::from_lat_lon(footprint.ne().lat, footprint.sw().lon),
        ]
        .iter()
        .any(|coord| {
            camera
                .geo_to_screen(coord)
                .is_some_and(|(x, y)| x >= 0.0 && x <= width && y >= 0.0 && y <= height)
        })
    }

    /// Build a feature filter for the currently active level property.
    ///
    /// Values may be integer properties or strings containing semicolon or
    /// comma separated integer levels, such as `"0;1"`.
    pub fn level_filter(&self, property: impl Into<String>) -> Option<BoolExpression> {
        self.active_level.map(|level| BoolExpression::LevelMatches {
            property: property.into(),
            level,
        })
    }

    /// Select a registered level.
    pub fn select_level(&mut self, value: i32) -> Result<(), IndoorLevelError> {
        if !self.levels.contains_key(&value) {
            return Err(IndoorLevelError { value });
        }
        self.active_level = Some(value);
        Ok(())
    }

    /// Whether a feature assigned to `levels` should be shown on the active
    /// floor. `levels` accepts one integer or semicolon-separated integers,
    /// as used by common indoor vector datasets.
    pub fn feature_is_on_active_level(&self, levels: &str) -> bool {
        let Some(active) = self.active_level else {
            return false;
        };
        level_tag_matches(levels, active)
    }
}

pub(crate) fn level_tag_matches(value: &str, level: i32) -> bool {
    value
        .split([';', ','])
        .filter_map(|part| part.trim().parse::<i32>().ok())
        .any(|candidate| candidate == level)
}
