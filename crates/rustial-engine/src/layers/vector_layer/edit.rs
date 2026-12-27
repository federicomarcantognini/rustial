//! Atomic feature edits, snapshots, and the per-feature spatial grid.

use super::*;

/// A single atomic edit to a vector layer's authoritative feature collection.
#[derive(Debug, Clone)]
pub enum VectorFeatureEdit {
    /// Insert a new feature with the supplied stable id.
    Insert {
        /// Stable feature id written to the feature's `id` property.
        id: String,
        /// Feature geometry and properties.
        feature: crate::geometry::Feature,
    },
    /// Replace an existing feature while preserving its stable id.
    Update {
        /// Stable id of the feature to replace.
        id: String,
        /// Replacement geometry and properties.
        feature: crate::geometry::Feature,
    },
    /// Remove an existing feature by stable id.
    Remove {
        /// Stable id of the feature to remove.
        id: String,
    },
}

/// Failure returned when an atomic vector feature edit cannot be committed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum VectorFeatureEditError {
    /// An edit supplied an empty stable id.
    #[error("feature id must not be empty")]
    EmptyId,
    /// A feature in the existing collection has no intrinsic stable id.
    #[error("feature at index {index} has no intrinsic `id` or `feature_id` property")]
    MissingId {
        /// Index of the feature without an intrinsic id.
        index: usize,
    },
    /// Two features would have the same stable id after the edit.
    #[error("feature id `{id}` is duplicated")]
    DuplicateId {
        /// Duplicated stable id.
        id: String,
    },
    /// An update or remove targeted an unknown feature.
    #[error("feature id `{id}` was not found")]
    NotFound {
        /// Requested stable id.
        id: String,
    },
    /// The inserted or replacement geometry violates the validation contract.
    #[error("feature geometry is invalid: {source}")]
    InvalidGeometry {
        /// Validation failure from the geometry contract.
        #[source]
        source: crate::geometry::geometry_validation::GeometryValidationError,
    },
    /// A requested layer does not exist.
    #[error("vector layer `{layer_name}` was not found")]
    LayerNotFound {
        /// Requested layer name.
        layer_name: String,
    },
    /// A requested layer exists but is not a vector layer.
    #[error("layer `{layer_name}` is not a vector layer")]
    LayerTypeMismatch {
        /// Requested layer name.
        layer_name: String,
    },
    /// A transaction names the same layer more than once.
    #[error("vector layer `{layer_name}` appears more than once in a transaction")]
    DuplicateLayer {
        /// Duplicated layer name.
        layer_name: String,
    },
}

/// Summary returned after an atomic edit batch commits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorFeatureEditSummary {
    /// Number of inserted features.
    pub inserted: usize,
    /// Number of updated features.
    pub updated: usize,
    /// Number of removed features.
    pub removed: usize,
    /// New feature-data generation after the commit.
    pub data_generation: u64,
}

/// A batch of edits targeting one named vector layer.
#[derive(Debug, Clone)]
pub struct VectorEditBatch {
    /// Name of the target vector layer.
    pub layer_name: String,
    /// Edits applied to the target layer.
    pub edits: Vec<VectorFeatureEdit>,
}

/// Result for one layer in a committed multi-layer transaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorEditBatchResult {
    /// Target layer name.
    pub layer_name: String,
    /// Edit counts and post-commit layer generation.
    pub summary: VectorFeatureEditSummary,
}

/// Result of a committed multi-layer vector edit transaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorEditTransactionResult {
    /// Per-layer commit summaries in transaction order.
    pub layers: Vec<VectorEditBatchResult>,
    /// MapState layer revision after the transaction commit.
    pub layers_revision_after: u64,
}

/// Immutable snapshot of a vector layer's authoritative feature payload.
///
/// The snapshot is bound to the originating layer id and contains feature
/// geometry, properties, and tile provenance. Style, query metadata, and
/// feature-state styling remain owned by the live layer and are not restored.
#[derive(Debug, Clone)]
pub struct VectorLayerSnapshot {
    pub(super) layer_id: LayerId,
    pub(super) features: Arc<FeatureCollection>,
    pub(super) feature_provenance: Arc<Vec<Option<FeatureProvenance>>>,
}

impl VectorLayerSnapshot {
    /// Stable id of the layer that created this snapshot.
    pub fn layer_id(&self) -> LayerId {
        self.layer_id
    }

    /// Authoritative feature payload in this snapshot.
    pub fn features(&self) -> &FeatureCollection {
        &self.features
    }

    /// Source-tile provenance aligned with [`Self::features`].
    pub fn feature_provenance(&self) -> &[Option<FeatureProvenance>] {
        &self.feature_provenance
    }
}

/// Failure returned when restoring a vector layer snapshot.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum VectorLayerSnapshotError {
    /// The requested vector layer does not exist.
    #[error("vector layer `{layer_name}` was not found")]
    LayerNotFound {
        /// Requested layer name.
        layer_name: String,
    },
    /// The requested layer exists but is not a vector layer.
    #[error("layer `{layer_name}` is not a vector layer")]
    LayerTypeMismatch {
        /// Requested layer name.
        layer_name: String,
    },
    /// The snapshot belongs to another vector layer.
    #[error("snapshot belongs to layer {snapshot_layer}, not layer {target_layer}")]
    LayerMismatch {
        /// Snapshot's originating layer id.
        snapshot_layer: LayerId,
        /// Target layer id.
        target_layer: LayerId,
    },
    /// Snapshot geometry violates the geometry validation contract.
    #[error("snapshot geometry is invalid: {source}")]
    InvalidGeometry {
        /// Validation failure.
        #[source]
        source: crate::geometry::geometry_validation::GeometryValidationError,
    },
}

pub(crate) struct PreparedVectorFeatureEdit {
    pub(super) features: FeatureCollection,
    pub(super) provenance: Vec<Option<FeatureProvenance>>,
    pub(super) inserted: usize,
    pub(super) updated: usize,
    pub(super) removed: usize,
}

#[derive(Debug, Default)]
pub(super) struct FeatureSpatialGrid {
    cells: HashMap<(i32, i32), Vec<usize>>,
}

impl FeatureSpatialGrid {
    const LON_CELLS: i32 = 72;
    const LAT_CELLS: i32 = 36;

    pub(super) fn rebuild(features: &FeatureCollection) -> Self {
        let mut grid = Self::default();
        for (index, feature) in features.features.iter().enumerate() {
            let Some(bounds) = crate::geometry::geometry_ops::geometry_bbox(&feature.geometry)
            else {
                continue;
            };
            grid.insert_feature(index, bounds);
        }
        grid
    }

    fn insert_feature(&mut self, index: usize, bounds: GeoBounds) {
        let south = bounds.south().clamp(-90.0, 90.0);
        let north = bounds.north().clamp(-90.0, 90.0);

        let lat_start = ((south + 90.0) / 180.0 * f64::from(Self::LAT_CELLS)).floor() as i32;
        let lat_end = ((north + 90.0) / 180.0 * f64::from(Self::LAT_CELLS)).ceil() as i32;
        let lat_start = lat_start.clamp(0, Self::LAT_CELLS - 1);
        let lat_end = lat_end.clamp(0, Self::LAT_CELLS - 1);

        for (range_west, range_east) in Self::longitude_ranges(bounds.west(), bounds.east()) {
            let lon_start =
                ((range_west + 180.0) / 360.0 * f64::from(Self::LON_CELLS)).floor() as i32;
            let lon_end = ((range_east + 180.0) / 360.0 * f64::from(Self::LON_CELLS)).ceil() as i32;
            let lon_start = lon_start.clamp(0, Self::LON_CELLS - 1);
            let lon_end = lon_end.clamp(0, Self::LON_CELLS - 1);
            for lat in lat_start..=lat_end {
                for lon in lon_start..=lon_end {
                    self.cells.entry((lon, lat)).or_default().push(index);
                }
            }
        }
    }

    pub(super) fn candidates(&self, bounds: GeoBounds) -> Vec<usize> {
        let mut result = HashSet::new();
        let south = bounds.south().clamp(-90.0, 90.0);
        let north = bounds.north().clamp(-90.0, 90.0);
        let lat_start = ((south + 90.0) / 180.0 * f64::from(Self::LAT_CELLS)).floor() as i32;
        let lat_end = ((north + 90.0) / 180.0 * f64::from(Self::LAT_CELLS)).ceil() as i32;
        let lat_start = lat_start.clamp(0, Self::LAT_CELLS - 1);
        let lat_end = lat_end.clamp(0, Self::LAT_CELLS - 1);

        for (range_west, range_east) in Self::longitude_ranges(bounds.west(), bounds.east()) {
            let lon_start =
                ((range_west + 180.0) / 360.0 * f64::from(Self::LON_CELLS)).floor() as i32;
            let lon_end = ((range_east + 180.0) / 360.0 * f64::from(Self::LON_CELLS)).ceil() as i32;
            let lon_start = lon_start.clamp(0, Self::LON_CELLS - 1);
            let lon_end = lon_end.clamp(0, Self::LON_CELLS - 1);
            for lat in lat_start..=lat_end {
                for lon in lon_start..=lon_end {
                    if let Some(indices) = self.cells.get(&(lon, lat)) {
                        result.extend(indices.iter().copied());
                    }
                }
            }
        }
        let mut result: Vec<_> = result.into_iter().collect();
        result.sort_unstable();
        result
    }

    fn longitude_ranges(west: f64, east: f64) -> Vec<(f64, f64)> {
        if !(west.is_finite() && east.is_finite()) {
            return Vec::new();
        }
        // Explicit antimeridian form (`west > east`) maps to two contiguous
        // ranges so both longitude halves are searched.
        if west > east {
            return vec![
                (wrap_longitude(west), 180.0),
                (-180.0, wrap_longitude(east)),
            ];
        }

        let width = east - west;
        if width >= 360.0 {
            return vec![(-180.0, 180.0)];
        }

        // Preserve the original width after wrapping so bounds such as
        // [179, 181] still split across the antimeridian.
        let wrapped_west = wrap_longitude(west);
        let wrapped_east = wrapped_west + width;
        if wrapped_east <= 180.0 {
            vec![(wrapped_west, wrapped_east)]
        } else {
            vec![(wrapped_west, 180.0), (-180.0, wrapped_east - 360.0)]
        }
    }
}

fn wrap_longitude(lon: f64) -> f64 {
    ((lon + 180.0).rem_euclid(360.0)) - 180.0
}
