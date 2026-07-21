//! Minimal painter / pass-plan model for the scena renderer.
//!
//! Mirrors the WGPU and Bevy pass vocabulary so scena stays aligned with the
//! shared MapLibre-style ordering even though scena executes through its own
//! prepare/render lifecycle.

/// Ordered render-pass kinds used by the scena renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PainterPass {
    /// Explicit sky / atmosphere background pass.
    SkyAtmosphere,
    /// Main opaque scene pass: tiles, vectors, models.
    OpaqueScene,
    /// Hillshade overlay pass rendered on top of the opaque scene.
    HillshadeOverlay,
}

/// Renderer pass plan for one frame.
#[derive(Debug, Clone, Default)]
pub struct PainterPlan {
    passes: Vec<PainterPass>,
}

impl PainterPlan {
    /// Build the pass plan for the current frame.
    pub fn new(has_hillshade_overlay: bool) -> Self {
        let mut passes = vec![PainterPass::SkyAtmosphere, PainterPass::OpaqueScene];
        if has_hillshade_overlay {
            passes.push(PainterPass::HillshadeOverlay);
        }
        Self { passes }
    }

    /// Ordered passes for this frame.
    pub fn passes(&self) -> &[PainterPass] {
        &self.passes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_includes_hillshade_when_requested() {
        let plan = PainterPlan::new(true);
        assert!(plan.passes().contains(&PainterPass::HillshadeOverlay));
    }
}
