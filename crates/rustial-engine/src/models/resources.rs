//! In-memory resources referenced by model files.

use std::collections::HashMap;
use std::sync::Arc;

/// Resource store used by in-memory glTF and OBJ imports.
#[derive(Debug, Clone, Default)]
pub struct ModelResources {
    entries: HashMap<String, Arc<[u8]>>,
}

impl ModelResources {
    /// Create an empty resource store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert bytes under the exact URI written by the source file.
    pub fn insert(
        &mut self,
        uri: impl Into<String>,
        data: impl Into<Arc<[u8]>>,
    ) -> Option<Arc<[u8]>> {
        self.entries.insert(uri.into(), data.into())
    }

    /// Return a referenced resource.
    pub fn get(&self, uri: &str) -> Option<&[u8]> {
        self.entries.get(uri).map(AsRef::as_ref)
    }

    /// Return the number of stored resources.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
