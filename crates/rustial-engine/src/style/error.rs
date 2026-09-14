//! Style/runtime errors and identifiers.

use std::fmt;

/// Style/runtime errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StyleError {
    /// Attempted to add a source whose id already exists.
    DuplicateSourceId(String),
    /// Attempted to add a layer whose id already exists.
    DuplicateLayerId(String),
    /// A style layer referenced a source that does not exist.
    MissingSource(String),
    /// A style layer referenced a source of the wrong kind.
    SourceKindMismatch {
        /// Layer id being evaluated.
        layer_id: String,
        /// Source id being referenced.
        source_id: String,
        /// Expected source kind name.
        expected: &'static str,
        /// Actual source kind name.
        actual: &'static str,
    },
    /// A vector style layer referenced a source layer that does not exist.
    MissingSourceLayer {
        /// Layer id being evaluated.
        layer_id: String,
        /// Source id being referenced.
        source_id: String,
        /// Requested source-layer name.
        source_layer: String,
    },
    /// The layer type cannot be converted to a runtime layer.
    UnsupportedLayerType(String),
}

impl fmt::Display for StyleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StyleError::DuplicateSourceId(id) => write!(f, "duplicate style source id `{id}`"),
            StyleError::DuplicateLayerId(id) => write!(f, "duplicate style layer id `{id}`"),
            StyleError::MissingSource(id) => write!(f, "missing style source `{id}`"),
            StyleError::SourceKindMismatch {
                layer_id,
                source_id,
                expected,
                actual,
            } => write!(
                f,
                "style layer `{layer_id}` expected source `{source_id}` of kind `{expected}`, got `{actual}`"
            ),
            StyleError::MissingSourceLayer {
                layer_id,
                source_id,
                source_layer,
            } => write!(
                f,
                "style layer `{layer_id}` referenced missing source-layer `{source_layer}` on source `{source_id}`"
            ),
            StyleError::UnsupportedLayerType(kind) => {
                write!(f, "unsupported layer type `{kind}`")
            }
        }
    }
}

impl std::error::Error for StyleError {}

/// A style source identifier.
pub type StyleSourceId = String;

/// A style layer identifier.
pub type StyleLayerId = String;
