//! Higher-level overlay helpers built on top of the rustial Bevy
//! renderer.
//!
//! Each submodule is fully self-contained and can be added to a Bevy
//! `App` independently:
//!
//! | Submodule | Purpose |
//! |-----------|---------|
//! | [`instanced_bars`](crate::overlays::instanced_bars) | GPU-instanced cuboid bars (single draw call for N bars) |

pub mod instanced_bars;

pub use instanced_bars::{
    BarInstance, BarsPhaseSelection, BarsRendererConfig, BarsRendererPlugin, InstancedBars,
};
