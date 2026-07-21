//! Thread-safe handle wrapping [`MapState`].

use rustial_engine::interaction::{InteractionEvent, InteractionEventKind};
use rustial_engine::{
    EaseToOptions, FitBoundsOptions, FlyToOptions, GeoBounds, GeoCoord, ListenerId, MapState,
    RobustnessError,
};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use thiserror::Error;

/// Error returned when the internal `RwLock` is poisoned.
///
/// A poisoned lock means another thread panicked while holding the lock.
/// The inner guard is still accessible via [`into_inner`](PoisonError::into_inner)
/// if you want to recover.
pub type LockPoisonedError<T> = PoisonError<T>;

/// Error returned by fallible [`MapHandle`] convenience methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum MapHandleError {
    /// The internal `RwLock` was poisoned by a panic in another thread.
    #[error("map handle lock poisoned")]
    LockPoisoned,
    /// Host-provided input failed the engine robustness contract.
    #[error("invalid map input: {0}")]
    InvalidInput(#[from] RobustnessError),
}

/// Thread-safe handle to the map state.
///
/// Provides shared read access for renderers and exclusive write
/// access for input processing, using a `RwLock` internally.
///
/// # Panic policy
///
/// Production integrations should prefer the `try_*` convenience methods when
/// a poisoned lock or invalid host input is recoverable in the host
/// application. Those methods return [`MapHandleError`] and can be converted into
/// [`RustialError`](crate::RustialError) with `?`.
///
/// The shorter convenience wrappers (`fly_to`, `ease_to`, `jump_to`,
/// `fit_bounds`, `geo_to_screen`, `screen_to_geo`, `zoom_level`, `on`, `once`,
/// and `off`) intentionally panic only when the internal lock is poisoned. They
/// exist for applications that treat a panic while mutating shared map state as
/// unrecoverable.
///
/// # Lock poisoning
///
/// If a thread panics while holding a read or write guard, the lock
/// becomes "poisoned".  [`read`](Self::read) and [`write`](Self::write)
/// return `Err(PoisonError)` in this case so the caller can detect
/// the situation rather than silently receiving stale data.
pub struct MapHandle {
    inner: RwLock<MapState>,
}

impl MapHandle {
    /// Create a new handle wrapping the given state.
    pub fn new(state: MapState) -> Self {
        Self {
            inner: RwLock::new(state),
        }
    }

    /// Acquire a shared read lock on the state.
    ///
    /// Returns `Err` if the lock is poisoned (a thread panicked while
    /// holding it).
    pub fn read(
        &self,
    ) -> Result<RwLockReadGuard<'_, MapState>, LockPoisonedError<RwLockReadGuard<'_, MapState>>>
    {
        self.inner.read()
    }

    /// Acquire an exclusive write lock on the state.
    ///
    /// Returns `Err` if the lock is poisoned (a thread panicked while
    /// holding it).
    pub fn write(
        &self,
    ) -> Result<RwLockWriteGuard<'_, MapState>, LockPoisonedError<RwLockWriteGuard<'_, MapState>>>
    {
        self.inner.write()
    }

    // -- Camera convenience methods ---------------------------------------

    /// Begin a fly-to animation.
    ///
    /// Returns [`MapHandleError::LockPoisoned`] if the internal lock is
    /// poisoned, or [`MapHandleError::InvalidInput`] if validation fails.
    pub fn try_fly_to(&self, options: FlyToOptions) -> Result<(), MapHandleError> {
        self.inner
            .write()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .fly_to(options);
        Ok(())
    }

    /// Begin a fly-to animation.
    ///
    /// Convenience wrapper that acquires a write lock internally.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn fly_to(&self, options: FlyToOptions) {
        self.try_fly_to(options).expect("MapHandle: lock poisoned");
    }

    /// Begin an ease-to animation.
    ///
    /// Returns [`MapHandleError::LockPoisoned`] if the internal lock is
    /// poisoned, or [`MapHandleError::InvalidInput`] if validation fails.
    pub fn try_ease_to(&self, options: EaseToOptions) -> Result<(), MapHandleError> {
        self.inner
            .write()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .ease_to(options);
        Ok(())
    }

    /// Begin an ease-to animation.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn ease_to(&self, options: EaseToOptions) {
        self.try_ease_to(options).expect("MapHandle: lock poisoned");
    }

    /// Immediately jump the camera to the given state.
    ///
    /// Returns [`MapHandleError::LockPoisoned`] if the internal lock is
    /// poisoned.
    pub fn try_jump_to(
        &self,
        target: GeoCoord,
        distance: f64,
        pitch: Option<f64>,
        yaw: Option<f64>,
    ) -> Result<(), MapHandleError> {
        self.inner
            .write()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .try_jump_to(target, distance, pitch, yaw)?;
        Ok(())
    }

    /// Immediately jump the camera to the given state.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn jump_to(&self, target: GeoCoord, distance: f64, pitch: Option<f64>, yaw: Option<f64>) {
        self.try_jump_to(target, distance, pitch, yaw)
            .expect("MapHandle: lock poisoned");
    }

    /// Fit the camera to a geographic bounding box.
    ///
    /// Returns [`MapHandleError::LockPoisoned`] if the internal lock is
    /// poisoned.
    pub fn try_fit_bounds(
        &self,
        bounds: &GeoBounds,
        options: &FitBoundsOptions,
    ) -> Result<(), MapHandleError> {
        self.inner
            .write()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .try_fit_bounds(bounds, options)?;
        Ok(())
    }

    /// Fit the camera to a geographic bounding box.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn fit_bounds(&self, bounds: &GeoBounds, options: &FitBoundsOptions) {
        self.try_fit_bounds(bounds, options)
            .expect("MapHandle: lock poisoned");
    }

    // -- Query convenience methods ----------------------------------------

    /// Project a geographic coordinate to screen pixels.
    ///
    /// Returns `Ok(None)` if the point is behind the camera.
    pub fn try_geo_to_screen(&self, geo: &GeoCoord) -> Result<Option<(f64, f64)>, MapHandleError> {
        Ok(self
            .inner
            .read()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .geo_to_screen(geo))
    }

    /// Project a geographic coordinate to screen pixels.
    ///
    /// Returns `None` if the point is behind the camera.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn geo_to_screen(&self, geo: &GeoCoord) -> Option<(f64, f64)> {
        self.try_geo_to_screen(geo)
            .expect("MapHandle: lock poisoned")
    }

    /// Unproject a screen pixel to a geographic coordinate (flat ground).
    pub fn try_screen_to_geo(&self, px: f64, py: f64) -> Result<Option<GeoCoord>, MapHandleError> {
        Ok(self
            .inner
            .read()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .screen_to_geo(px, py))
    }

    /// Unproject a screen pixel to a geographic coordinate (flat ground).
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn screen_to_geo(&self, px: f64, py: f64) -> Option<GeoCoord> {
        self.try_screen_to_geo(px, py)
            .expect("MapHandle: lock poisoned")
    }

    /// Current integer zoom level (0-22).
    pub fn try_zoom_level(&self) -> Result<u8, MapHandleError> {
        Ok(self
            .inner
            .read()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .zoom_level())
    }

    /// Current integer zoom level (0–22).
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn zoom_level(&self) -> u8 {
        self.try_zoom_level().expect("MapHandle: lock poisoned")
    }

    // -- Event subscription convenience -----------------------------------

    /// Subscribe to interaction events of a given kind.
    ///
    /// Returns [`MapHandleError::LockPoisoned`] if the internal lock is
    /// poisoned.
    pub fn try_on<F>(
        &self,
        kind: InteractionEventKind,
        callback: F,
    ) -> Result<ListenerId, MapHandleError>
    where
        F: Fn(&InteractionEvent) + Send + Sync + 'static,
    {
        Ok(self
            .inner
            .write()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .on(kind, callback))
    }

    /// Subscribe to interaction events of a given kind.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn on<F>(&self, kind: InteractionEventKind, callback: F) -> ListenerId
    where
        F: Fn(&InteractionEvent) + Send + Sync + 'static,
    {
        self.try_on(kind, callback)
            .expect("MapHandle: lock poisoned")
    }

    /// Subscribe to a single occurrence of an interaction event kind.
    ///
    /// Returns [`MapHandleError::LockPoisoned`] if the internal lock is
    /// poisoned.
    pub fn try_once<F>(
        &self,
        kind: InteractionEventKind,
        callback: F,
    ) -> Result<ListenerId, MapHandleError>
    where
        F: Fn(&InteractionEvent) + Send + Sync + 'static,
    {
        Ok(self
            .inner
            .write()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .once(kind, callback))
    }

    /// Subscribe to a single occurrence of an interaction event kind.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn once<F>(&self, kind: InteractionEventKind, callback: F) -> ListenerId
    where
        F: Fn(&InteractionEvent) + Send + Sync + 'static,
    {
        self.try_once(kind, callback)
            .expect("MapHandle: lock poisoned")
    }

    /// Unsubscribe a previously registered event listener.
    pub fn try_off(&self, id: ListenerId) -> Result<bool, MapHandleError> {
        Ok(self
            .inner
            .write()
            .map_err(|_| MapHandleError::LockPoisoned)?
            .off(id))
    }

    /// Unsubscribe a previously registered event listener.
    ///
    /// # Panics
    ///
    /// Panics if the lock is poisoned.
    pub fn off(&self, id: ListenerId) -> bool {
        self.try_off(id).expect("MapHandle: lock poisoned")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn read_write() {
        let handle = MapHandle::new(MapState::new());
        {
            let state = handle.read().expect("read");
            assert_eq!(state.zoom_level(), 0);
        }
        {
            let mut state = handle.write().expect("write");
            state.update();
        }
    }

    #[test]
    fn multiple_readers() {
        let handle = MapHandle::new(MapState::new());
        let r1 = handle.read().expect("read 1");
        let r2 = handle.read().expect("read 2");
        assert_eq!(r1.zoom_level(), r2.zoom_level());
    }

    #[test]
    fn fallible_convenience_methods_report_poisoned_lock() {
        let handle = Arc::new(MapHandle::new(MapState::new()));
        let listener_id = handle
            .try_on(InteractionEventKind::Click, |_| {})
            .expect("listener registered");
        let thread_handle = Arc::clone(&handle);
        let result = std::thread::spawn(move || {
            let _guard = thread_handle.write().expect("write lock");
            panic!("poison map handle for test");
        })
        .join();

        assert!(result.is_err());
        assert_eq!(
            handle.try_fly_to(FlyToOptions::default()),
            Err(MapHandleError::LockPoisoned)
        );
        assert_eq!(
            handle.try_ease_to(EaseToOptions::default()),
            Err(MapHandleError::LockPoisoned)
        );
        assert_eq!(
            handle.try_jump_to(GeoCoord::from_lat_lon(0.0, 0.0), 1_000.0, None, None),
            Err(MapHandleError::LockPoisoned)
        );
        assert_eq!(
            handle.try_fit_bounds(
                &GeoBounds::from_coords(0.0, 0.0, 1.0, 1.0),
                &FitBoundsOptions::default()
            ),
            Err(MapHandleError::LockPoisoned)
        );
        assert_eq!(
            handle.try_geo_to_screen(&GeoCoord::from_lat_lon(0.0, 0.0)),
            Err(MapHandleError::LockPoisoned)
        );
        assert_eq!(
            handle.try_screen_to_geo(0.0, 0.0),
            Err(MapHandleError::LockPoisoned)
        );
        assert_eq!(handle.try_zoom_level(), Err(MapHandleError::LockPoisoned));
        assert_eq!(
            handle.try_on(InteractionEventKind::Click, |_| {}),
            Err(MapHandleError::LockPoisoned)
        );
        assert_eq!(
            handle.try_once(InteractionEventKind::Click, |_| {}),
            Err(MapHandleError::LockPoisoned)
        );
        assert_eq!(
            handle.try_off(listener_id),
            Err(MapHandleError::LockPoisoned)
        );
    }

    #[test]
    fn map_handle_error_converts_to_top_level_error() {
        let err: crate::RustialError = MapHandleError::LockPoisoned.into();
        assert_eq!(
            err.to_string(),
            "map handle error: map handle lock poisoned"
        );
    }

    #[test]
    fn fallible_convenience_methods_report_invalid_input() {
        let handle = MapHandle::new(MapState::new());

        assert_eq!(
            handle.try_jump_to(GeoCoord::from_lat_lon(0.0, 0.0), 0.0, None, None),
            Err(MapHandleError::InvalidInput(RobustnessError::NonPositive {
                parameter: "distance"
            }))
        );
        assert_eq!(
            handle.try_fit_bounds(
                &GeoBounds::from_coords(-1.0, 4.0, 1.0, 3.0),
                &FitBoundsOptions::default()
            ),
            Err(MapHandleError::InvalidInput(
                RobustnessError::InvalidBounds {
                    reason: "south latitude must be less than or equal to north latitude"
                }
            ))
        );
    }
}
