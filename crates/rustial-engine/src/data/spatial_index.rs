use crate::data::SourceBounds;
use crate::geometry::{FeatureCollection, Geometry};
use crate::{GeoBounds, GeoCoord};

const LEAF_CAPACITY: usize = 16;

#[derive(Debug, Clone, Copy)]
struct Entry {
    feature_index: usize,
    bounds: SourceBounds,
}

#[derive(Debug, Clone, Copy)]
enum NodeKind {
    Leaf { start: usize, end: usize },
    Branch { left: usize, right: usize },
}

#[derive(Debug, Clone, Copy)]
struct Node {
    bounds: SourceBounds,
    kind: NodeKind,
}

#[derive(Debug, Clone, Default)]
pub(super) struct SpatialIndex {
    entries: Vec<Entry>,
    nodes: Vec<Node>,
}

impl SpatialIndex {
    #[cfg(test)]
    pub(super) fn new(bounds: &[Option<SourceBounds>]) -> Self {
        Self::new_filtered(bounds, &vec![true; bounds.len()])
    }

    pub(super) fn new_filtered(bounds: &[Option<SourceBounds>], included: &[bool]) -> Self {
        debug_assert_eq!(bounds.len(), included.len());
        let mut index = Self {
            entries: bounds
                .iter()
                .enumerate()
                .filter_map(|(feature_index, bounds)| {
                    if !included[feature_index] {
                        return None;
                    }
                    bounds.map(|bounds| Entry {
                        feature_index,
                        bounds,
                    })
                })
                .collect(),
            nodes: Vec::new(),
        };
        if !index.entries.is_empty() {
            let end = index.entries.len();
            index.build_node(0, end);
        }
        index
    }

    pub(super) fn query(&self, bounds: SourceBounds, output: &mut Vec<usize>) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = vec![0];
        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index];
            if !intersects(node.bounds, bounds) {
                continue;
            }
            match node.kind {
                NodeKind::Leaf { start, end } => {
                    output.extend(
                        self.entries[start..end]
                            .iter()
                            .filter(|entry| intersects(entry.bounds, bounds))
                            .map(|entry| entry.feature_index),
                    );
                }
                NodeKind::Branch { left, right } => {
                    stack.push(left);
                    stack.push(right);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PointEntry {
    feature_index: usize,
    x: f64,
    y: f64,
    morton: u64,
}

#[derive(Debug, Clone, Copy)]
enum PointNodeKind {
    Leaf { start: usize, end: usize },
    Branch { children: [Option<usize>; 4] },
}

#[derive(Debug, Clone, Copy)]
struct PointNode {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    count: usize,
    sum_x: f64,
    sum_y: f64,
    kind: PointNodeKind,
}

#[derive(Debug, Clone, Default)]
pub(super) struct PointIndex {
    entries: Vec<PointEntry>,
    nodes: Vec<PointNode>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PointCluster {
    pub(super) point_count: usize,
    pub(super) bounds: GeoBounds,
    pub(super) center: GeoCoord,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum PointViewItem {
    Record(usize),
    Cluster(PointCluster),
}

impl PointIndex {
    const LEAF_CAPACITY: usize = 64;

    pub(super) fn new(features: &FeatureCollection) -> Self {
        let mut entries: Vec<_> = features
            .iter()
            .enumerate()
            .filter_map(|(feature_index, feature)| {
                let Geometry::Point(point) = &feature.geometry else {
                    return None;
                };
                let x = ((point.coord.lon + 180.0) / 360.0).clamp(0.0, 1.0);
                let y = mercator_y(point.coord.lat);
                Some(PointEntry {
                    feature_index,
                    x,
                    y,
                    morton: morton_code(x, y),
                })
            })
            .collect();
        entries.sort_unstable_by_key(|entry| (entry.morton, entry.feature_index));
        let mut index = Self {
            entries,
            nodes: Vec::new(),
        };
        if !index.entries.is_empty() {
            let end = index.entries.len();
            index.build_node(0, end, 0);
        }
        index
    }

    pub(super) fn query_records(&self, bounds: GeoBounds, output: &mut Vec<usize>) {
        self.traverse(bounds, None, |item| {
            if let PointViewItem::Record(index) = item {
                output.push(index);
            }
        });
    }

    pub(super) fn query_view(
        &self,
        bounds: GeoBounds,
        zoom: f64,
        tile_size: f64,
        cluster_radius_pixels: f64,
    ) -> Vec<PointViewItem> {
        let mut output = Vec::new();
        let world_pixels = tile_size * 2.0_f64.powf(zoom);
        self.traverse(
            bounds,
            Some((world_pixels, cluster_radius_pixels)),
            |item| output.push(item),
        );
        output
    }

    fn traverse(
        &self,
        bounds: GeoBounds,
        cluster: Option<(f64, f64)>,
        mut emit: impl FnMut(PointViewItem),
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let min_y = mercator_y(bounds.north());
        let max_y = mercator_y(bounds.south());
        let x_ranges = if bounds.west() <= bounds.east() {
            vec![(
                ((bounds.west() + 180.0) / 360.0).clamp(0.0, 1.0),
                ((bounds.east() + 180.0) / 360.0).clamp(0.0, 1.0),
            )]
        } else {
            vec![
                (((bounds.west() + 180.0) / 360.0).clamp(0.0, 1.0), 1.0),
                (0.0, ((bounds.east() + 180.0) / 360.0).clamp(0.0, 1.0)),
            ]
        };

        for (min_x, max_x) in x_ranges {
            let mut stack = vec![0];
            while let Some(node_index) = stack.pop() {
                let node = self.nodes[node_index];
                if !point_bounds_intersect(node, min_x, min_y, max_x, max_y) {
                    continue;
                }
                let fully_visible = node.min_x >= min_x
                    && node.max_x <= max_x
                    && node.min_y >= min_y
                    && node.max_y <= max_y;
                if let Some((world_pixels, radius)) = cluster {
                    let width_pixels = (node.max_x - node.min_x) * world_pixels;
                    let height_pixels = (node.max_y - node.min_y) * world_pixels;
                    if fully_visible
                        && node.count > 1
                        && radius > 0.0
                        && width_pixels.max(height_pixels) <= radius
                    {
                        emit(PointViewItem::Cluster(point_cluster(node)));
                        continue;
                    }
                }
                match node.kind {
                    PointNodeKind::Leaf { start, end } => {
                        for entry in &self.entries[start..end] {
                            if entry.x >= min_x
                                && entry.x <= max_x
                                && entry.y >= min_y
                                && entry.y <= max_y
                            {
                                emit(PointViewItem::Record(entry.feature_index));
                            }
                        }
                    }
                    PointNodeKind::Branch { children } => {
                        stack.extend(children.into_iter().flatten());
                    }
                }
            }
        }
    }

    fn build_node(&mut self, start: usize, end: usize, depth: u8) -> usize {
        let node_index = self.nodes.len();
        let placeholder = PointNode {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 0.0,
            max_y: 0.0,
            count: 0,
            sum_x: 0.0,
            sum_y: 0.0,
            kind: PointNodeKind::Leaf { start, end },
        };
        self.nodes.push(placeholder);

        if end - start <= Self::LEAF_CAPACITY || depth >= 32 {
            let entries = &self.entries[start..end];
            self.nodes[node_index] = PointNode {
                min_x: entries
                    .iter()
                    .map(|entry| entry.x)
                    .fold(f64::INFINITY, f64::min),
                min_y: entries
                    .iter()
                    .map(|entry| entry.y)
                    .fold(f64::INFINITY, f64::min),
                max_x: entries
                    .iter()
                    .map(|entry| entry.x)
                    .fold(f64::NEG_INFINITY, f64::max),
                max_y: entries
                    .iter()
                    .map(|entry| entry.y)
                    .fold(f64::NEG_INFINITY, f64::max),
                count: entries.len(),
                sum_x: entries.iter().map(|entry| entry.x).sum(),
                sum_y: entries.iter().map(|entry| entry.y).sum(),
                kind: PointNodeKind::Leaf { start, end },
            };
            return node_index;
        }

        let shift = 62 - u32::from(depth) * 2;
        let mut children = [None; 4];
        let mut cursor = start;
        while cursor < end {
            let quadrant = ((self.entries[cursor].morton >> shift) & 3) as usize;
            let group_start = cursor;
            cursor += 1;
            while cursor < end && ((self.entries[cursor].morton >> shift) & 3) as usize == quadrant
            {
                cursor += 1;
            }
            children[quadrant] = Some(self.build_node(group_start, cursor, depth + 1));
        }

        let mut aggregate = PointNode {
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_y: f64::NEG_INFINITY,
            count: 0,
            sum_x: 0.0,
            sum_y: 0.0,
            kind: PointNodeKind::Branch { children },
        };
        for child in children
            .into_iter()
            .flatten()
            .map(|index| self.nodes[index])
        {
            aggregate.min_x = aggregate.min_x.min(child.min_x);
            aggregate.min_y = aggregate.min_y.min(child.min_y);
            aggregate.max_x = aggregate.max_x.max(child.max_x);
            aggregate.max_y = aggregate.max_y.max(child.max_y);
            aggregate.count += child.count;
            aggregate.sum_x += child.sum_x;
            aggregate.sum_y += child.sum_y;
        }
        self.nodes[node_index] = aggregate;
        node_index
    }
}

fn point_cluster(node: PointNode) -> PointCluster {
    let min_lon = node.min_x * 360.0 - 180.0;
    let max_lon = node.max_x * 360.0 - 180.0;
    let north = inverse_mercator_y(node.min_y);
    let south = inverse_mercator_y(node.max_y);
    let center_x = node.sum_x / node.count as f64;
    let center_y = node.sum_y / node.count as f64;
    PointCluster {
        point_count: node.count,
        bounds: GeoBounds::from_coords(min_lon, south, max_lon, north),
        center: GeoCoord::from_lat_lon(inverse_mercator_y(center_y), center_x * 360.0 - 180.0),
    }
}

fn point_bounds_intersect(node: PointNode, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> bool {
    node.min_x <= max_x && node.max_x >= min_x && node.min_y <= max_y && node.max_y >= min_y
}

fn mercator_y(latitude: f64) -> f64 {
    let latitude = latitude.clamp(-85.051_128_779_806_6, 85.051_128_779_806_6);
    let sin_latitude = latitude.to_radians().sin();
    (0.5 - 0.25 * ((1.0 + sin_latitude) / (1.0 - sin_latitude)).ln() / std::f64::consts::PI)
        .clamp(0.0, 1.0)
}

fn inverse_mercator_y(y: f64) -> f64 {
    (std::f64::consts::PI * (1.0 - 2.0 * y))
        .sinh()
        .atan()
        .to_degrees()
}

fn morton_code(x: f64, y: f64) -> u64 {
    fn spread(value: u32) -> u64 {
        let mut value = u64::from(value);
        value = (value | (value << 16)) & 0x0000_FFFF_0000_FFFF;
        value = (value | (value << 8)) & 0x00FF_00FF_00FF_00FF;
        value = (value | (value << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
        value = (value | (value << 2)) & 0x3333_3333_3333_3333;
        value = (value | (value << 1)) & 0x5555_5555_5555_5555;
        value
    }
    let x = (x * f64::from(u32::MAX)).round() as u32;
    let y = (y * f64::from(u32::MAX)).round() as u32;
    (spread(y) << 1) | spread(x)
}

impl SpatialIndex {
    fn build_node(&mut self, start: usize, end: usize) -> usize {
        let bounds = union(self.entries[start..end].iter().map(|entry| entry.bounds));
        let node_index = self.nodes.len();
        self.nodes.push(Node {
            bounds,
            kind: NodeKind::Leaf { start, end },
        });

        if end - start <= LEAF_CAPACITY {
            return node_index;
        }

        let split_x = (bounds.max_x - bounds.min_x) >= (bounds.max_y - bounds.min_y);
        let middle = start + (end - start) / 2;
        self.entries[start..end].select_nth_unstable_by(middle - start, |left, right| {
            let left_center = center(left.bounds, split_x);
            let right_center = center(right.bounds, split_x);
            left_center.total_cmp(&right_center)
        });
        let left = self.build_node(start, middle);
        let right = self.build_node(middle, end);
        self.nodes[node_index].kind = NodeKind::Branch { left, right };
        node_index
    }
}

fn center(bounds: SourceBounds, x_axis: bool) -> f64 {
    if x_axis {
        bounds.min_x + (bounds.max_x - bounds.min_x) * 0.5
    } else {
        bounds.min_y + (bounds.max_y - bounds.min_y) * 0.5
    }
}

fn union(bounds: impl Iterator<Item = SourceBounds>) -> SourceBounds {
    bounds.fold(
        SourceBounds::new(
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ),
        |acc, bounds| {
            SourceBounds::new(
                acc.min_x.min(bounds.min_x),
                acc.min_y.min(bounds.min_y),
                acc.max_x.max(bounds.max_x),
                acc.max_y.max(bounds.max_y),
            )
        },
    )
}

fn intersects(left: SourceBounds, right: SourceBounds) -> bool {
    left.min_x <= right.max_x
        && left.max_x >= right.min_x
        && left.min_y <= right.max_y
        && left.max_y >= right.min_y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Feature, FeatureCollection, Geometry, Point};

    #[test]
    fn query_matches_brute_force_for_dense_and_empty_windows() {
        let bounds: Vec<_> = (0..4096)
            .map(|index| {
                let x = f64::from(index % 128);
                let y = f64::from(index / 128);
                Some(SourceBounds::new(x, y, x + 0.25, y + 0.25))
            })
            .collect();
        let index = SpatialIndex::new(&bounds);

        for query in [
            SourceBounds::new(0.0, 0.0, 0.0, 0.0),
            SourceBounds::new(32.5, 12.5, 47.0, 29.0),
            SourceBounds::new(200.0, 200.0, 210.0, 210.0),
        ] {
            let mut actual = Vec::new();
            index.query(query, &mut actual);
            actual.sort_unstable();
            let expected: Vec<_> = bounds
                .iter()
                .enumerate()
                .filter_map(|(feature_index, bounds)| {
                    bounds
                        .filter(|bounds| intersects(*bounds, query))
                        .map(|_| feature_index)
                })
                .collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn index_skips_features_without_bounds() {
        let index = SpatialIndex::new(&[None, Some(SourceBounds::new(1.0, 2.0, 3.0, 4.0))]);
        let mut actual = Vec::new();
        index.query(SourceBounds::new(0.0, 0.0, 5.0, 5.0), &mut actual);
        assert_eq!(actual, [1]);
    }

    #[test]
    fn point_view_clustering_aggregates_visible_records_and_can_be_disabled() {
        let features = FeatureCollection {
            features: (0..1024)
                .map(|index| Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(
                            f64::from(index % 32) * 0.0001,
                            f64::from(index / 32) * 0.0001,
                        ),
                    }),
                    properties: Default::default(),
                })
                .collect(),
        };
        let index = PointIndex::new(&features);
        let bounds = GeoBounds::from_coords(-1.0, -1.0, 1.0, 1.0);
        let clustered = index.query_view(bounds, 0.0, 512.0, 40.0);
        assert_eq!(clustered.len(), 1);
        let PointViewItem::Cluster(cluster) = clustered[0] else {
            panic!("expected a point cluster")
        };
        assert_eq!(cluster.point_count, features.len());

        let unclustered = index.query_view(bounds, 0.0, 512.0, 0.0);
        assert_eq!(unclustered.len(), features.len());
        assert!(unclustered
            .iter()
            .all(|item| matches!(item, PointViewItem::Record(_))));
    }

    #[test]
    fn point_spatial_query_returns_only_view_records() {
        let features = FeatureCollection {
            features: vec![
                Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(0.0, 0.0),
                    }),
                    properties: Default::default(),
                },
                Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(40.0, 40.0),
                    }),
                    properties: Default::default(),
                },
            ],
        };
        let index = PointIndex::new(&features);
        let mut records = Vec::new();
        index.query_records(GeoBounds::from_coords(-1.0, -1.0, 1.0, 1.0), &mut records);
        assert_eq!(records, [0]);
    }
}
