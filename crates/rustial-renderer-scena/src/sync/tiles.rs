//! Synchronise engine visible tiles into scena mesh nodes.

use std::collections::{HashMap, HashSet};

use glam::DVec3;
use rustial_engine::{CameraProjection, DecodedImage, MapState, TileData, TileId, VisibleTile};
use scena::{
    Assets, Color, GeometryDesc, GeometryTopology, GeometryVertex, LookupError, MaterialDesc,
    MaterialHandle, NodeKey, Scene, Transform, Vec3,
};

/// Never rebase during a world `fly_to` tour.
///
/// London→New York is ~5.5e6 m; rebasing there forced a full tile rewrite and
/// trapped the renderer on scena's slow prepare path. Float32 localisation
/// stays usable for map quads out to planetary distances from one sticky
/// origin.
const REBASE_METERS: f64 = 1.0e9;

/// Tile ID used for flat quad geometry for one engine-visible tile.
///
/// Child fallback entries render at the child's grid-cell bounds.
fn flat_tile_geometry_id(tile: &VisibleTile) -> TileId {
    if tile.actual.zoom > tile.target.zoom {
        tile.actual
    } else {
        tile.target
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TileRenderKey {
    tile_id: TileId,
}

fn tile_render_key(tile: &VisibleTile) -> TileRenderKey {
    // Key only by geometry cell. Including `actual` (parent fallback / freshly
    // fetched imagery) made every HTTP completion remove+readd the mesh and
    // force a full scena GPU prepare.
    TileRenderKey {
        tile_id: flat_tile_geometry_id(tile),
    }
}

struct TileNode {
    node: NodeKey,
    color_key: u32,
    transform: Transform,
}

/// Retained tile-node table keyed by render identity.
pub(crate) struct TileSyncState {
    nodes: HashMap<TileRenderKey, TileNode>,
    materials: HashMap<u32, MaterialHandle>,
    /// Tile locals are authored relative to this sticky origin.
    sticky_origin: Option<DVec3>,
}

impl TileSyncState {
    pub(crate) fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            materials: HashMap::new(),
            sticky_origin: None,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Sticky frame used by the camera sync.
    ///
    /// Returns `(sticky, rebased)`. Callers must force a tile sync when
    /// `rebased` is true so quads are rewritten before the next present.
    pub(crate) fn sticky_origin_or(&mut self, origin: DVec3) -> (DVec3, bool) {
        match self.sticky_origin {
            Some(sticky) if (sticky - origin).length() <= REBASE_METERS => (sticky, false),
            _ => {
                self.sticky_origin = Some(origin);
                // Force child transforms to be rewritten in the new sticky frame.
                for entry in self.nodes.values_mut() {
                    entry.transform.translation.x = f32::NAN;
                }
                (origin, true)
            }
        }
    }

    fn material_for(&mut self, assets: &Assets, color: Color, color_key: u32) -> MaterialHandle {
        if let Some(handle) = self.materials.get(&color_key) {
            return *handle;
        }
        let handle =
            // Single-sided keeps scena's dynamic transform prepare path eligible
            // (depth-prepass). Map tiles face the camera in Z-up.
            assets.create_material(MaterialDesc::unlit(color));
        self.materials.insert(color_key, handle);
        handle
    }
}

/// Diff the engine visible-tile set into scena mesh nodes.
///
/// Tile imagery is represented as an unlit average-colour quad for now
/// (scena's public texture path is file/fetcher based). Geometry uses the
/// same Z-up map convention as the Bevy renderer.
///
/// Tiles are authored in a sticky origin frame. The camera chases
/// `scene_world_origin - sticky`, so tile nodes stay put during fly_to.
/// Returns false when structural changes have been deferred to a later frame.
pub(crate) fn sync_tiles(
    scene: &mut Scene,
    assets: &Assets,
    state: &MapState,
    unit_quad: scena::GeometryHandle,
    tiles: &mut TileSyncState,
    sticky: DVec3,
) -> Result<bool, LookupError> {
    let projection = state.camera().projection();

    let desired: HashMap<TileRenderKey, &VisibleTile> = state
        .visible_tiles()
        .iter()
        .map(|tile| (tile_render_key(tile), tile))
        .collect();

    let desired_keys: HashSet<TileRenderKey> = desired.keys().copied().collect();
    // Cap structural churn once a set exists: each add/remove invalidates
    // scena's GPU template. Bootstrap (empty table) fills without a cap so the
    // first frozen animating set is complete.
    const MAX_STRUCTURAL_CHANGES: usize = 8;
    let structural_budget = if tiles.nodes.is_empty() {
        usize::MAX
    } else {
        MAX_STRUCTURAL_CHANGES
    };
    let mut structural_changes = 0usize;
    let mut complete = true;

    let stale: Vec<TileRenderKey> = tiles
        .nodes
        .keys()
        .copied()
        .filter(|key| !desired_keys.contains(key))
        .collect();
    for key in stale {
        if structural_changes >= structural_budget {
            complete = false;
            break;
        }
        if let Some(entry) = tiles.nodes.remove(&key) {
            let _ = scene.remove_node(entry.node);
            structural_changes += 1;
        }
    }

    for (key, tile) in desired {
        let color = tile_color(tile);
        let color_key = color_key_u32(color);
        let transform = tile_transform(key.tile_id, projection, sticky);
        let material = tiles.material_for(assets, color, color_key);

        if let Some(entry) = tiles.nodes.get_mut(&key) {
            if entry.transform != transform {
                scene.set_transform(entry.node, transform)?;
                entry.transform = transform;
            }
            if entry.color_key != color_key {
                scene.set_mesh_material(entry.node, material)?;
                entry.color_key = color_key;
            }
            continue;
        }

        if structural_changes >= structural_budget {
            complete = false;
            continue;
        }

        let node = scene.mesh(unit_quad, material).transform(transform).add()?;
        structural_changes += 1;
        tiles.nodes.insert(
            key,
            TileNode {
                node,
                color_key,
                transform,
            },
        );
    }

    Ok(complete)
}

fn tile_transform(tile_id: TileId, projection: CameraProjection, origin: DVec3) -> Transform {
    let center = DVec3::from_array(projection.project_tile_center(&tile_id)) - origin;
    let sw = DVec3::from_array(projection.project_tile_corner(&tile_id, 0.0, 1.0));
    let se = DVec3::from_array(projection.project_tile_corner(&tile_id, 1.0, 1.0));
    let nw = DVec3::from_array(projection.project_tile_corner(&tile_id, 0.0, 0.0));
    let width = (se - sw).length().max(1.0) as f32;
    let height = (nw - sw).length().max(1.0) as f32;

    Transform {
        translation: Vec3::new(center.x as f32, center.y as f32, center.z as f32),
        rotation: scena::Quat::IDENTITY,
        scale: Vec3::new(width, height, 1.0),
    }
}

fn tile_color(tile: &VisibleTile) -> Color {
    match tile.data.as_ref() {
        Some(TileData::Raster(image)) => average_color(image),
        _ => Color::from_srgb_u8(0x5a, 0x6b, 0x7a),
    }
}

fn average_color(image: &DecodedImage) -> Color {
    if image.is_empty() || image.data.len() < 4 {
        return Color::from_srgb_u8(0x5a, 0x6b, 0x7a);
    }
    let mut r = 0u64;
    let mut g = 0u64;
    let mut b = 0u64;
    let mut count = 0u64;
    // Sparse sample keeps sync cheap for 256² tiles.
    for pixel in image.data.chunks_exact(4).step_by(16) {
        r += u64::from(pixel[0]);
        g += u64::from(pixel[1]);
        b += u64::from(pixel[2]);
        count += 1;
    }
    if count == 0 {
        return Color::from_srgb_u8(0x5a, 0x6b, 0x7a);
    }
    Color::from_srgb_u8((r / count) as u8, (g / count) as u8, (b / count) as u8)
}

fn color_key_u32(color: Color) -> u32 {
    // Coarse quantisation keeps the material cache small during fly_to.
    let r = (color.r.clamp(0.0, 1.0) * 15.0).round() as u32;
    let g = (color.g.clamp(0.0, 1.0) * 15.0).round() as u32;
    let b = (color.b.clamp(0.0, 1.0) * 15.0).round() as u32;
    (r << 8) | (g << 4) | b
}

/// Unit quad in the map XY plane (Z-up), centred on the origin.
pub(crate) fn unit_tile_quad() -> GeometryDesc {
    let normal = Vec3::Z;
    let vertices = vec![
        GeometryVertex {
            position: Vec3::new(-0.5, -0.5, 0.0),
            normal,
        },
        GeometryVertex {
            position: Vec3::new(0.5, -0.5, 0.0),
            normal,
        },
        GeometryVertex {
            position: Vec3::new(0.5, 0.5, 0.0),
            normal,
        },
        GeometryVertex {
            position: Vec3::new(-0.5, 0.5, 0.0),
            normal,
        },
    ];
    GeometryDesc::try_new_with_vertex_colors_and_tex_coords(
        GeometryTopology::Triangles,
        vertices,
        vec![0, 1, 2, 0, 2, 3],
        vec![Color::WHITE; 4],
        vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
    )
    .expect("unit tile quad is valid")
}
