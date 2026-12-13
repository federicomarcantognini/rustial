//! Standalone module validation independent of the shared facade registration.
//! The parent task owns public module/re-export wiring.
#[cfg(feature = "http-tiles")]
pub use rustial_renderer_bevy::TileFetchConfig;
pub use rustial_renderer_bevy::{components, MapStateResource};

#[path = "../src/attribution.rs"]
mod attribution;
