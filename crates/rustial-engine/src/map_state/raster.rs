use crate::layers::{LayerStack, TileLayer};
use crate::tiles::tile_source::{linear_to_srgb8, srgb8_to_linear};
use crate::{DecodedImage, TileData, TileId, TileTextureRegion, VisibleTile};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

impl super::MapState {
    pub(super) fn prepare_raster_tiles(&mut self) {
        if let Some(tiles) = self.raster_composer.prepare(&self.layers) {
            self.visible_tiles = Arc::new(tiles);
        }
    }

    pub(super) fn raster_tiles_are_fading(&self) -> bool {
        self.raster_composer.has_fading_tiles
    }
}

#[derive(Default)]
pub(super) struct RasterComposer {
    cache: HashMap<TileId, Composite>,
    had_layers: bool,
    has_fading_tiles: bool,
}

struct Composite {
    layers: Vec<LayerSamples>,
    image: DecodedImage,
}

#[derive(PartialEq)]
struct LayerSamples {
    opacity: f32,
    tiles: Vec<Sample>,
}

struct Sample {
    image: DecodedImage,
    region: TileTextureRegion,
    fade: f32,
}

impl PartialEq for Sample {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.image.data, &other.image.data)
            && self.image.width == other.image.width
            && self.image.height == other.image.height
            && self.region == other.region
            && self.fade == other.fade
    }
}

impl RasterComposer {
    pub(super) fn prepare(&mut self, stack: &LayerStack) -> Option<Vec<VisibleTile>> {
        let layers: Vec<_> = stack
            .iter()
            .filter(|layer| layer.visible() && layer.opacity() > 0.0)
            .filter_map(|layer| {
                let tiles = &layer
                    .as_any()
                    .downcast_ref::<TileLayer>()?
                    .visible_tiles()
                    .tiles;
                Some((layer.opacity(), tiles.as_slice()))
            })
            .collect();
        let had_layers = std::mem::replace(&mut self.had_layers, !layers.is_empty());
        self.has_fading_tiles = layers.iter().any(|(_, tiles)| {
            tiles
                .iter()
                .any(|tile| tile.data.is_some() && tile.fade_opacity < 1.0)
        });
        self.prepare_layers(&layers, had_layers)
    }

    fn prepare_layers(
        &mut self,
        layers: &[(f32, &[VisibleTile])],
        had_layers: bool,
    ) -> Option<Vec<VisibleTile>> {
        match layers {
            [] => {
                self.cache.clear();
                return had_layers.then(Vec::new);
            }
            [(1.0, tiles)] => {
                self.cache.clear();
                return Some(tiles.to_vec());
            }
            _ => {}
        }

        let mut occupied = BTreeSet::new();
        let indexes: Vec<_> = layers
            .iter()
            .map(|&(opacity, tiles)| {
                let mut index: HashMap<TileId, Vec<_>> = HashMap::new();
                for tile in tiles {
                    let cell = if tile.is_child_fallback() {
                        tile.actual
                    } else {
                        tile.target
                    };
                    occupied.insert(cell);
                    if let Some(TileData::Raster(image)) = &tile.data {
                        if let Err(error) = image.validate_rgba8() {
                            log::warn!("invalid raster tile {:?}: {error}", tile.actual);
                        } else {
                            index.entry(cell).or_default().push((tile, image));
                        }
                    }
                }
                (opacity, index)
            })
            .collect();

        // Partition the union into non-overlapping cells. A coarse layer
        // still covers the other three quadrants when a finer tile overlaps.
        let split: HashSet<_> = occupied
            .iter()
            .flat_map(|tile| std::iter::successors(tile.parent(), TileId::parent))
            .collect();
        let mut pending: Vec<_> = occupied
            .iter()
            .copied()
            .filter(|tile| {
                !std::iter::successors(tile.parent(), TileId::parent)
                    .any(|parent| occupied.contains(&parent))
            })
            .collect();
        let mut output = Vec::new();
        let mut old_cache = std::mem::take(&mut self.cache);
        while let Some(cell) = pending.pop() {
            if split.contains(&cell) {
                pending.extend(cell.children());
                continue;
            }

            let layers: Vec<_> = indexes
                .iter()
                .filter_map(|(opacity, index)| {
                    let tiles = std::iter::successors(Some(cell), TileId::parent)
                        .find_map(|ancestor| index.get(&ancestor))?;
                    Some(LayerSamples {
                        opacity: *opacity,
                        tiles: tiles
                            .iter()
                            .map(|(tile, image)| Sample {
                                image: (*image).clone(),
                                region: TileTextureRegion::from_tiles(&cell, &tile.actual),
                                fade: tile.fade_opacity,
                            })
                            .collect(),
                    })
                })
                .collect();
            let data = if layers.is_empty() {
                None
            } else {
                let entry = match old_cache.remove(&cell) {
                    Some(entry) if entry.layers == layers => entry,
                    _ => Composite {
                        image: compose(&layers),
                        layers,
                    },
                };
                let image = entry.image.clone();
                self.cache.insert(cell, entry);
                Some(TileData::Raster(image))
            };
            output.push(VisibleTile {
                target: cell,
                actual: cell,
                data,
                fade_opacity: 1.0,
            });
        }
        Some(output)
    }
}

fn compose(layers: &[LayerSamples]) -> DecodedImage {
    if let [layer] = layers {
        if let [tile] = layer.tiles.as_slice() {
            if layer.opacity == 1.0 && tile.fade == 1.0 && tile.region.is_full() {
                return tile.image.clone();
            }
        }
    }

    let (width, height) = layers
        .iter()
        .flat_map(|layer| &layer.tiles)
        .fold((1, 1), |(w, h), sample| {
            (w.max(sample.image.width), h.max(sample.image.height))
        });
    let mut rgba = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let v = (y as f32 + 0.5) / height as f32;
            let mut out = glam::Vec4::ZERO;
            for layer in layers.iter().rev() {
                // Fallback/exact pairs are a weighted mix within one layer.
                // Only the result is composited over lower layers.
                let mut color = glam::Vec4::ZERO;
                for tile in &layer.tiles {
                    color += sample(tile, u, v) * tile.fade;
                }
                color *= layer.opacity;
                out += color * (1.0 - out.w);
                if out.w >= 1.0 {
                    break;
                }
            }

            let alpha = out.w.clamp(0.0, 1.0);
            let rgb = if alpha > 0.0 {
                out.truncate() / alpha
            } else {
                glam::Vec3::ZERO
            };
            rgba.extend(rgb.to_array().map(linear_to_srgb8));
            rgba.push((alpha * 255.0).round() as u8);
        }
    }
    DecodedImage::new(width, height, Arc::new(rgba))
}

fn sample(tile: &Sample, u: f32, v: f32) -> glam::Vec4 {
    let Sample { image, region, .. } = tile;
    let axis = |t: f32, lo: f32, hi: f32, size: u32| {
        let px = ((lo + (hi - lo) * t) * size as f32 - 0.5).clamp(0.0, (size - 1) as f32);
        let i = px as u32;
        (i, (i + 1).min(size - 1), px - i as f32)
    };
    let (x0, x1, fx) = axis(u, region.u_min, region.u_max, image.width);
    let (y0, y1, fy) = axis(v, region.v_min, region.v_max, image.height);
    let pixel = |x, y| {
        let i = 4 * (y as usize * image.width as usize + x as usize);
        let a = f32::from(image.data[i + 3]) / 255.0;
        glam::Vec4::new(
            srgb8_to_linear(image.data[i]) * a,
            srgb8_to_linear(image.data[i + 1]) * a,
            srgb8_to_linear(image.data[i + 2]) * a,
            a,
        )
    };
    if fx == 0.0 && fy == 0.0 {
        return pixel(x0, y0);
    }
    pixel(x0, y0)
        .lerp(pixel(x1, y0), fx)
        .lerp(pixel(x0, y1).lerp(pixel(x1, y1), fx), fy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finer_raster_only_overlays_its_quadrant_of_a_coarse_tile() {
        let parent = TileId::new(0, 0, 0);
        let child = parent.children()[3];
        let tile = |id, rgba: [u8; 4]| VisibleTile {
            target: id,
            actual: id,
            data: Some(TileData::Raster(DecodedImage::new(
                1,
                1,
                Arc::new(rgba.to_vec()),
            ))),
            fade_opacity: 1.0,
        };
        let base = [tile(parent, [255, 0, 0, 255])];
        let overlay = [tile(child, [0, 0, 255, 255])];
        let tiles = RasterComposer::default()
            .prepare_layers(&[(1.0, &base), (1.0, &overlay)], false)
            .unwrap();
        assert_eq!(tiles.len(), 4);
        for tile in &tiles {
            assert_eq!(tile.target.parent(), Some(parent));
            let image = tile.data.as_ref().and_then(TileData::as_raster).unwrap();
            let expected = if tile.target == child {
                [0, 0, 255, 255]
            } else {
                [255, 0, 0, 255]
            };
            assert_eq!(image.data.as_slice(), expected);
        }
    }
}
