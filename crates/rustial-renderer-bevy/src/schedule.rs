//! Public schedule hooks for host applications.
//!
//! Hosts should order their systems against these sets — never against
//! private sync/upload function paths.  That keeps the renderer free to
//! reshape its internals without breaking app schedules.

use bevy::prelude::*;

/// Top-level rustial schedule stages.
///
/// ```text
/// PreUpdate:  Host  →  Engine  →  PostEngine
/// PostUpdate: (PainterSet uploads…)  →  AfterUpload
/// ```
///
/// # Host usage
///
/// ```rust,ignore
/// app.add_systems(
///     PreUpdate,
///     my_input.in_set(RustialSet::Host),
/// );
/// app.add_systems(
///     PostUpdate,
///     my_visibility.in_set(RustialSet::AfterUpload),
/// );
/// ```
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RustialSet {
    /// Mutate [`crate::MapStateResource`] before the engine ticks
    /// (custom input, layer sync, picking setup).
    Host,
    /// `MapState::update` and engine-owned request work.
    Engine,
    /// Camera / painter / change-detection sync after the engine tick.
    PostEngine,
    /// Runs after GPU texture uploads finish in `PostUpdate`.
    AfterUpload,
}
