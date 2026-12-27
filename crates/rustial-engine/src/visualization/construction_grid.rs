//! Shader-drawn CAD construction grid on a georeferenced local plane.
//!
//! The grid lies in the `z = 0` plane of a local east/north/up frame (see
//! [`MapState::try_local_frame`](crate::MapState::try_local_frame)). The
//! anchor's altitude and [`AltitudeMode`] set the plane's elevation, so a
//! host can put one grid on any floor or clamp it to terrain at the anchor.
//! The plane stays flat; it does not follow terrain away from the anchor.
//!
//! ## Spacing levels
//!
//! Level `k` has spacing `unit_m * subdivisions^k` for `k >= 0`. For a
//! level whose lines are `p` pixels apart, the level's weight is
//! `clamp((p - min_pixel_spacing) / min_pixel_spacing, 0, 1)`: it fades out
//! as lines approach `min_pixel_spacing` and is fully drawn at twice that.
//! Each level blends from the minor to the major colour as the next finer
//! level fades in, so handover between levels is continuous.
//!
//! Renderers evaluate these rules per pixel from screen-space derivatives,
//! and [`MapState::construction_grid_spacing_at`](crate::MapState::construction_grid_spacing_at)
//! evaluates them on the CPU for the same pixel, so snapping can follow the
//! spacing the user actually sees.

use std::any::Any;

use glam::{DAffine3, DVec2, DVec3};
use rustial_math::GeoCoord;

use super::OverlayDepthPolicy;
use crate::contracts::robustness::{require_finite, require_positive, RobustnessError};
use crate::layer::{Layer, LayerId, LayerKind};
use crate::models::AltitudeMode;

/// Number of `vec4<f32>` rows in [`ConstructionGridPlacement::shader_params`].
pub const CONSTRUCTION_GRID_SHADER_PARAM_ROWS: usize = 11;

/// Line colours of a [`ConstructionGrid`], as straight-alpha RGBA in `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstructionGridColors {
    /// Lines of the finest visible level.
    pub minor: [f32; 4],
    /// Lines of coarser levels.
    pub major: [f32; 4],
    /// The local X axis (the line `y = 0`).
    pub axis_x: [f32; 4],
    /// The local Y axis (the line `x = 0`).
    pub axis_y: [f32; 4],
}

impl Default for ConstructionGridColors {
    fn default() -> Self {
        Self {
            minor: [0.55, 0.55, 0.55, 0.35],
            major: [0.55, 0.55, 0.55, 0.75],
            axis_x: [0.90, 0.25, 0.25, 0.90],
            axis_y: [0.30, 0.80, 0.30, 0.90],
        }
    }
}

/// A construction grid drawn per pixel on a georeferenced local plane.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstructionGrid {
    /// Grid origin. `alt` is interpreted with [`Self::altitude_mode`].
    pub anchor: GeoCoord,
    /// Right-handed rotation about local up; zero puts local X east.
    pub heading_rad: f64,
    /// How [`Self::anchor`]'s altitude sets the plane elevation.
    pub altitude_mode: AltitudeMode,
    /// Spacing of the finest level in metres.
    pub unit_m: f64,
    /// Lines per major line, e.g. 10 for metric or 5 for imperial grids.
    pub subdivisions: u32,
    /// Pixel spacing at which a level has faded out.
    pub min_pixel_spacing: f64,
    /// Line width in viewport pixels.
    pub line_width_px: f32,
    /// Line colours.
    pub colors: ConstructionGridColors,
    /// Fade lines towards the horizon and the edge of the drawn extent.
    pub horizon_fade: bool,
    /// Depth interaction with terrain and scene geometry.
    ///
    /// [`OverlayDepthPolicy::DepthTestWithBias`] keeps a grid that is
    /// coplanar with the ground visible without z-fighting.
    pub depth: OverlayDepthPolicy,
}

impl ConstructionGrid {
    /// A metric grid with default styling at `anchor`.
    pub fn new(anchor: GeoCoord, heading_rad: f64, altitude_mode: AltitudeMode) -> Self {
        Self {
            anchor,
            heading_rad,
            altitude_mode,
            unit_m: 1.0,
            subdivisions: 10,
            min_pixel_spacing: 8.0,
            line_width_px: 1.0,
            colors: ConstructionGridColors::default(),
            horizon_fade: true,
            depth: OverlayDepthPolicy::DepthTestWithBias,
        }
    }

    /// Check that every parameter is usable.
    pub fn validate(&self) -> Result<(), RobustnessError> {
        require_finite("anchor latitude", self.anchor.lat)?;
        require_finite("anchor longitude", self.anchor.lon)?;
        require_finite("anchor altitude", self.anchor.alt)?;
        require_finite("heading", self.heading_rad)?;
        require_positive("unit_m", self.unit_m)?;
        require_positive("min_pixel_spacing", self.min_pixel_spacing)?;
        require_positive("line_width_px", self.line_width_px as f64)?;
        if self.subdivisions < 2 {
            return Err(RobustnessError::InvalidBounds {
                reason: "construction grid subdivisions must be at least 2",
            });
        }
        for color in [
            self.colors.minor,
            self.colors.major,
            self.colors.axis_x,
            self.colors.axis_y,
        ] {
            if color.iter().any(|c| !c.is_finite()) {
                return Err(RobustnessError::NonFinite {
                    parameter: "construction grid colour",
                });
            }
        }
        Ok(())
    }

    /// Spacing of `level` in metres.
    pub fn level_spacing_m(&self, level: u32) -> f64 {
        self.unit_m * (self.subdivisions as f64).powf(level as f64)
    }

    /// Weight of a level whose lines are `pixel_spacing` pixels apart.
    pub fn level_weight(&self, pixel_spacing: f64) -> f64 {
        ((pixel_spacing - self.min_pixel_spacing) / self.min_pixel_spacing).clamp(0.0, 1.0)
    }

    /// Finest level drawn at `meters_per_pixel`, possibly with a small weight.
    pub fn finest_drawn_level(&self, meters_per_pixel: f64) -> u32 {
        self.level_at_pixel_spacing(self.min_pixel_spacing, meters_per_pixel)
    }

    /// Finest level with weight of at least one half at `meters_per_pixel`.
    ///
    /// This is the level a host should snap to: it is the finest level the
    /// user can clearly see.
    pub fn visible_level(&self, meters_per_pixel: f64) -> u32 {
        self.level_at_pixel_spacing(1.5 * self.min_pixel_spacing, meters_per_pixel)
    }

    /// Spacing in metres of [`Self::visible_level`].
    pub fn visible_spacing_m(&self, meters_per_pixel: f64) -> f64 {
        self.level_spacing_m(self.visible_level(meters_per_pixel))
    }

    fn level_at_pixel_spacing(&self, pixel_spacing: f64, meters_per_pixel: f64) -> u32 {
        let ratio = pixel_spacing * meters_per_pixel / self.unit_m;
        if !ratio.is_finite() || ratio <= 1.0 {
            return 0;
        }
        let level = (ratio.ln() / (self.subdivisions as f64).ln()).ceil();
        level.clamp(0.0, u32::MAX as f64) as u32
    }
}

/// Per-frame placement of a [`ConstructionGrid`] in the camera-relative scene.
///
/// Recompute after camera, projection, or terrain changes with
/// [`MapState::construction_grid_placement`](crate::MapState::construction_grid_placement).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstructionGridPlacement {
    /// Grid-local metres to camera-relative scene coordinates.
    pub frame: DAffine3,
    /// Centre of the drawn square in grid-local metres (below the eye).
    pub center_m: DVec2,
    /// Half side length of the drawn square in grid-local metres.
    pub half_extent_m: f64,
    /// Camera eye in grid-local metres.
    pub eye_m: DVec3,
}

impl ConstructionGridPlacement {
    /// Pack placement and style into the row layout read by the renderer shaders.
    ///
    /// `pixel_ratio` is framebuffer pixels per camera viewport pixel, so
    /// pixel-based style values stay in the units of the camera viewport.
    ///
    /// | Row | xyz | w |
    /// |-----|-----|---|
    /// | 0-2 | frame X/Y/Z basis columns | 0 |
    /// | 3 | frame translation | half extent (m) |
    /// | 4 | centre x, centre y, unit (m) | subdivisions |
    /// | 5 | eye (local m) | min pixel spacing |
    /// | 6 | line width (px), horizon fade (0/1), pixel ratio | opacity |
    /// | 7-10 | minor, major, axis X, axis Y colours | |
    pub fn shader_params(
        &self,
        grid: &ConstructionGrid,
        opacity: f32,
        pixel_ratio: f32,
    ) -> [[f32; 4]; CONSTRUCTION_GRID_SHADER_PARAM_ROWS] {
        let m = self.frame.matrix3;
        let t = self.frame.translation;
        let column = |c: DVec3| [c.x as f32, c.y as f32, c.z as f32, 0.0];
        [
            column(m.x_axis),
            column(m.y_axis),
            column(m.z_axis),
            [
                t.x as f32,
                t.y as f32,
                t.z as f32,
                self.half_extent_m as f32,
            ],
            [
                self.center_m.x as f32,
                self.center_m.y as f32,
                grid.unit_m as f32,
                grid.subdivisions as f32,
            ],
            [
                self.eye_m.x as f32,
                self.eye_m.y as f32,
                self.eye_m.z as f32,
                grid.min_pixel_spacing as f32,
            ],
            [
                grid.line_width_px,
                if grid.horizon_fade { 1.0 } else { 0.0 },
                pixel_ratio,
                opacity.clamp(0.0, 1.0),
            ],
            grid.colors.minor,
            grid.colors.major,
            grid.colors.axis_x,
            grid.colors.axis_y,
        ]
    }
}

/// Grid spacing under one screen pixel, from
/// [`MapState::construction_grid_spacing_at`](crate::MapState::construction_grid_spacing_at).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstructionGridSpacing {
    /// The finest clearly visible level, see [`ConstructionGrid::visible_level`].
    pub level: u32,
    /// Spacing of [`Self::level`] in metres.
    pub spacing_m: f64,
    /// Grid-local metres per viewport pixel at the hit, as used by the shader.
    pub meters_per_pixel: f64,
    /// Ray hit on the grid plane in grid-local metres.
    pub local_m: DVec2,
}

impl ConstructionGridSpacing {
    /// [`Self::local_m`] rounded to the nearest visible grid intersection.
    pub fn snapped_local_m(&self) -> DVec2 {
        (self.local_m / self.spacing_m).round() * self.spacing_m
    }
}

/// Visualization layer holding one [`ConstructionGrid`].
#[derive(Debug, Clone)]
pub struct ConstructionGridLayer {
    id: LayerId,
    name: String,
    visible: bool,
    opacity: f32,
    z_index: i32,
    /// Grid specification.
    pub grid: ConstructionGrid,
}

impl ConstructionGridLayer {
    /// Create a construction grid layer.
    pub fn new(name: impl Into<String>, grid: ConstructionGrid) -> Self {
        Self {
            id: LayerId::next(),
            name: name.into(),
            visible: true,
            opacity: 1.0,
            z_index: 0,
            grid,
        }
    }

    /// Replace the grid specification.
    pub fn set_grid(&mut self, grid: ConstructionGrid) {
        self.grid = grid;
    }
}

impl Layer for ConstructionGridLayer {
    fn id(&self) -> LayerId {
        self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> LayerKind {
        LayerKind::Visualization
    }

    fn visible(&self) -> bool {
        self.visible
    }

    fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    fn opacity(&self) -> f32 {
        self.opacity
    }

    fn set_opacity(&mut self, opacity: f32) {
        self.opacity = opacity.clamp(0.0, 1.0);
    }

    fn z_index(&self) -> i32 {
        self.z_index
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> ConstructionGrid {
        ConstructionGrid::new(GeoCoord::new(51.5, -0.12, 0.0), 0.0, AltitudeMode::Absolute)
    }

    #[test]
    fn levels_hand_over_continuously() {
        let grid = grid();
        // 1 m lines 20 px apart: fully drawn and clearly visible.
        assert_eq!(grid.finest_drawn_level(0.05), 0);
        assert_eq!(grid.visible_level(0.05), 0);
        assert_eq!(grid.level_weight(20.0), 1.0);
        // 1 m lines 10 px apart: drawn at weight 0.25, so snap to 10 m.
        assert_eq!(grid.finest_drawn_level(0.1), 0);
        assert_eq!(grid.level_weight(10.0), 0.25);
        assert_eq!(grid.visible_level(0.1), 1);
        assert_eq!(grid.visible_spacing_m(0.1), 10.0);
        // 1 m lines below 8 px are gone; 10 m lines take over.
        assert_eq!(grid.finest_drawn_level(0.2), 1);
        assert_eq!(grid.level_weight(5.0), 0.0);
        // Imperial-style grids step by the configured subdivision.
        let feet = ConstructionGrid {
            unit_m: 0.3048,
            subdivisions: 5,
            ..grid.clone()
        };
        assert!((feet.visible_spacing_m(0.2) - 0.3048 * 25.0).abs() < 1e-12);
        // Very close zoom never selects a level finer than the unit.
        assert_eq!(grid.visible_level(1e-9), 0);
    }

    #[test]
    fn validation_rejects_unusable_grids() {
        assert!(grid().validate().is_ok());
        for bad in [
            ConstructionGrid {
                unit_m: 0.0,
                ..grid()
            },
            ConstructionGrid {
                subdivisions: 1,
                ..grid()
            },
            ConstructionGrid {
                min_pixel_spacing: f64::NAN,
                ..grid()
            },
            ConstructionGrid {
                line_width_px: 0.0,
                ..grid()
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn snapping_rounds_to_visible_spacing() {
        let spacing = ConstructionGridSpacing {
            level: 1,
            spacing_m: 10.0,
            meters_per_pixel: 0.1,
            local_m: DVec2::new(14.0, -26.0),
        };
        assert_eq!(spacing.snapped_local_m(), DVec2::new(10.0, -30.0));
    }

    #[test]
    fn layer_downcasts() {
        let layer: Box<dyn Layer> = Box::new(ConstructionGridLayer::new("grid", grid()));
        assert_eq!(layer.kind(), LayerKind::Visualization);
        assert!(layer
            .as_any()
            .downcast_ref::<ConstructionGridLayer>()
            .is_some());
    }
}
