//! Host-facing map state resource.

use bevy::prelude::*;
use rustial_engine::MapState;

// ---------------------------------------------------------------------------
// MapStateResource
// ---------------------------------------------------------------------------

/// Bevy resource wrapping the engine's [`MapState`].
///
/// Sync systems read this each frame. Host apps should treat it as the
/// map handle: call [`MapState`] methods directly via `Deref`/`DerefMut`
/// (`map.fly_to(...)`, `map.push_layer(...)`, `map.camera()`, …).
///
/// The engine tick runs in [`crate::RustialSet::Engine`]; mutate the map
/// in [`crate::RustialSet::Host`] (or earlier) so changes land in the
/// same frame.
#[derive(Resource)]
pub struct MapStateResource(pub(crate) MapState);

impl MapStateResource {
    /// Wrap an existing [`MapState`].
    #[inline]
    pub fn new(state: MapState) -> Self {
        Self(state)
    }
}

impl std::ops::Deref for MapStateResource {
    type Target = MapState;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for MapStateResource {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
