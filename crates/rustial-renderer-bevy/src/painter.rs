//! Minimal painter / pass-plan model for the Bevy renderer.
//!
//! This mirrors the WGPU renderer's explicit pass planning and gives Bevy
//! systems a renderer-architecture layer closer to MapLibre's `Painter`, even
//! though execution is mapped onto Bevy schedules and material phases.

use bevy::prelude::*;
use rustial_engine::TileId;
use std::collections::HashSet;

use crate::plugin::MapStateResource;

pub(crate) fn terrain_mesh_is_renderable(mesh: &rustial_engine::TerrainMeshData) -> bool {
    mesh.generation > 0
}

pub(crate) fn terrain_has_renderable_meshes(state: &rustial_engine::MapState) -> bool {
    state.terrain().enabled()
        && state
            .terrain_meshes()
            .iter()
            .any(terrain_mesh_is_renderable)
}

pub(crate) fn tile_covers_tile(cover: TileId, tile: TileId) -> bool {
    if cover.zoom > tile.zoom {
        return false;
    }

    let shift = u32::from(tile.zoom - cover.zoom);
    cover.x == (tile.x >> shift) && cover.y == (tile.y >> shift)
}

pub(crate) fn tiles_overlap(a: TileId, b: TileId) -> bool {
    tile_covers_tile(a, b) || tile_covers_tile(b, a)
}

pub(crate) fn non_overlapping_terrain_tiles(tiles: &HashSet<TileId>) -> HashSet<TileId> {
    let mut ordered: Vec<TileId> = tiles.iter().copied().collect();
    ordered.sort_by(|a, b| {
        b.zoom
            .cmp(&a.zoom)
            .then_with(|| a.x.cmp(&b.x))
            .then_with(|| a.y.cmp(&b.y))
    });

    let mut selected = HashSet::with_capacity(tiles.len());
    for tile in ordered {
        if selected
            .iter()
            .any(|&descendant| tile_covers_tile(tile, descendant))
        {
            continue;
        }
        selected.insert(tile);
    }
    selected
}

#[cfg(test)]
fn tile_fully_covered_by_tiles(tile: TileId, covers: &HashSet<TileId>) -> bool {
    if covers.is_empty() {
        return false;
    }

    if covers.iter().any(|&cover| tile_covers_tile(cover, tile)) {
        return true;
    }

    let max_cover_zoom = covers
        .iter()
        .map(|cover| cover.zoom)
        .max()
        .unwrap_or(tile.zoom);
    tile.zoom < max_cover_zoom
        && tile
            .children()
            .into_iter()
            .all(|child| tile_fully_covered_by_tiles(child, covers))
}

/// Ordered render-pass kinds used by the Bevy integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PainterPass {
    /// Explicit sky / atmosphere stage.
    SkyAtmosphere,
    /// Renderer-owned terrain depth / coordinate data stage.
    TerrainData,
    /// Drape layers stage: render drapeable layers (fill, line, raster) into
    /// per-tile off-screen textures for terrain compositing.
    DrapeLayers,
    /// Main opaque scene phase: tiles / terrain / vectors / models.
    OpaqueScene,
    /// Host-defined map geometry and custom Bevy materials.
    CustomScene,
    /// Hillshade overlay phase rendered on top of the opaque scene.
    HillshadeOverlay,
    /// Precipitation particles (rain / snow) overlaid on the scene.
    Precipitation,
    /// Raster-particle flow-field visualization (wind / currents).
    RasterParticle,
}

/// Per-frame painter pass plan resource.
#[derive(Resource, Debug, Clone, Default)]
pub struct PainterPlanResource {
    passes: Vec<PainterPass>,
}

/// Bevy-side terrain buffer metadata mirroring renderer-owned terrain data state.
#[derive(Resource, Debug, Clone, Default)]
pub struct TerrainInteractionBuffersResource {
    /// Current viewport-sized interaction buffer extent.
    pub size: (u32, u32),
    /// Whether terrain depth/coord capture is active this frame.
    pub active: bool,
}

impl PainterPlanResource {
    /// Build a plan from the current engine state.
    pub fn from_state(state: &rustial_engine::MapState) -> Self {
        let mut passes = vec![PainterPass::SkyAtmosphere];
        let terrain_active = terrain_has_renderable_meshes(state);
        if terrain_active {
            passes.push(PainterPass::TerrainData);
        }
        if terrain_active {
            passes.push(PainterPass::DrapeLayers);
        }
        if terrain_active && state.hillshade().is_some() && !state.hillshade_rasters().is_empty() {
            passes.push(PainterPass::OpaqueScene);
            passes.push(PainterPass::HillshadeOverlay);
        } else {
            passes.push(PainterPass::OpaqueScene);
        }
        // Precipitation after all content.
        let has_rain = state.computed_rain().enabled;
        let has_snow = state.computed_snow().enabled;
        if has_rain || has_snow {
            passes.push(PainterPass::Precipitation);
        }
        // Raster-particle flow after all other content.
        if state.computed_raster_particle().enabled {
            passes.push(PainterPass::RasterParticle);
        }
        Self { passes }
    }

    /// Iterate passes in execution order.
    pub fn iter(&self) -> impl Iterator<Item = PainterPass> + '_ {
        self.passes.iter().copied()
    }

    /// Whether the frame contains a given pass.
    pub fn contains(&self, pass: PainterPass) -> bool {
        self.passes.contains(&pass)
    }
}

/// System-set ordering that mirrors the painter pass order.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PainterSet {
    /// Sky / atmosphere stage.
    SkyAtmosphere,
    /// Terrain depth / coordinate stage.
    TerrainData,
    /// Drape layers stage: render drapeable vector layers into the
    /// off-screen drape atlas (consumed by the terrain mesh shader).
    DrapeLayers,
    /// Base opaque scene sync / upload stage.
    OpaqueScene,
    /// Host-owned mesh and material updates, ordered before overlays.
    CustomScene,
    /// Hillshade overlay sync / upload stage.
    HillshadeOverlay,
    /// Precipitation sync / upload stage.
    Precipitation,
}

/// Refresh the painter plan from `MapState` once per frame.
pub fn update_painter_plan(state: Res<MapStateResource>, mut plan: ResMut<PainterPlanResource>) {
    *plan = PainterPlanResource::from_state(&state.0);
}

/// Refresh terrain interaction-buffer metadata from the engine state.
pub fn update_terrain_interaction_buffers(
    state: Res<MapStateResource>,
    mut buffers: ResMut<TerrainInteractionBuffersResource>,
) {
    let camera = state.0.camera();
    buffers.size = (
        camera.viewport_width().max(1),
        camera.viewport_height().max(1),
    );
    buffers.active = terrain_has_renderable_meshes(&state.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_is_always_present() {
        let state = rustial_engine::MapState::new();
        let plan = PainterPlanResource::from_state(&state);
        assert_eq!(
            plan.iter().collect::<Vec<_>>(),
            vec![PainterPass::SkyAtmosphere, PainterPass::OpaqueScene]
        );
    }

    #[test]
    fn terrain_tile_coverage_handles_ancestors_and_complete_descendants() {
        let tile = TileId::new(3, 4, 2);
        let mut covers = HashSet::new();

        covers.insert(TileId::new(2, 2, 1));
        assert!(tile_fully_covered_by_tiles(tile, &covers));

        covers.clear();
        for child in tile.children() {
            covers.insert(child);
        }
        assert!(tile_fully_covered_by_tiles(tile, &covers));

        covers.remove(&TileId::new(4, 9, 5));
        assert!(!tile_fully_covered_by_tiles(tile, &covers));
    }

    #[test]
    fn non_overlapping_terrain_tiles_prefers_finer_descendants() {
        let parent = TileId::new(12, 1000, 1500);
        let child = TileId::new(13, 2000, 3000);
        let unrelated = TileId::new(12, 1001, 1500);
        let tiles = HashSet::from([parent, child, unrelated]);

        let selected = non_overlapping_terrain_tiles(&tiles);

        assert!(!selected.contains(&parent));
        assert!(selected.contains(&child));
        assert!(selected.contains(&unrelated));
    }

    #[test]
    fn non_overlapping_terrain_tiles_refines_when_descendants_cover_parent() {
        let parent = TileId::new(12, 1000, 1500);
        let tiles = HashSet::from([
            parent,
            TileId::new(13, 2000, 3000),
            TileId::new(13, 2001, 3000),
            TileId::new(13, 2000, 3001),
            TileId::new(13, 2001, 3001),
        ]);

        let selected = non_overlapping_terrain_tiles(&tiles);

        assert!(!selected.contains(&parent));
        assert_eq!(selected.len(), 4);
        for child in parent.children() {
            assert!(selected.contains(&child));
        }
    }
}
