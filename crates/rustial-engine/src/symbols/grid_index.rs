//! Uniform-grid spatial index for axis-aligned bounding boxes.
//!
//! This is a light-weight equivalent of Mapbox GL JS's `grid_index.ts`:
//! objects are stamped into every grid cell they overlap, and queries
//! scan the cells covering the query AABB. It trades a small memory
//! overhead for an O(n) (amortised) insert/query cost where the
//! constant factor depends on cell density, replacing naive O(n²) scans.
//!
//! # Invariants
//!
//! - Cell size must be strictly positive and finite.
//! - All inserted boxes are stored verbatim; callers can recover them via
//!   [`GridIndex::items`] in insertion order.
//! - Query returns **candidate** indices (cell co-occupants); the caller
//!   must still do the exact AABB test if desired. [`GridIndex::query`]
//!   applies the exact test for convenience.
//!
//! # Complexity
//!
//! Let `N` be the number of inserted items, `A` the average AABB area in
//! cell units, and `K` the number of returned candidates per query.
//!
//! - `insert`: `O(A)`
//! - `query`: `O(A + K)`
//!
//! For the canonical symbol-placement workload (`A` ≈ 1–4 cells per box)
//! this collapses to effectively constant-time per operation.

use std::collections::HashMap;

use crate::symbols::SymbolCollisionBox;

/// A 2D axis-aligned bounding box in the index coordinate space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb2 {
    /// Minimum X/Y corner.
    pub min: [f64; 2],
    /// Maximum X/Y corner.
    pub max: [f64; 2],
}

impl Aabb2 {
    /// Construct an AABB from `min` / `max` pairs. Does **not** validate
    /// ordering; callers are responsible for `min <= max`.
    pub const fn new(min: [f64; 2], max: [f64; 2]) -> Self {
        Self { min, max }
    }

    /// Classic separating-axis AABB overlap test.
    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        !(self.max[0] <= other.min[0]
            || self.min[0] >= other.max[0]
            || self.max[1] <= other.min[1]
            || self.min[1] >= other.max[1])
    }
}

impl From<&SymbolCollisionBox> for Aabb2 {
    fn from(b: &SymbolCollisionBox) -> Self {
        Self {
            min: b.min,
            max: b.max,
        }
    }
}

/// Uniform-grid spatial index mapping 2D AABBs → arbitrary payload `T`.
///
/// The grid is lazy — cells are allocated on demand in a `HashMap`, so
/// unbounded world extents work without a pre-allocated sparse array.
#[derive(Debug, Clone)]
pub struct GridIndex<T> {
    cell_size: f64,
    inv_cell_size: f64,
    items: Vec<(Aabb2, T)>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

impl<T: Clone> GridIndex<T> {
    /// Create a new empty grid index with the given cell size.
    ///
    /// Pick a cell size close to the **median AABB extent** of inserted
    /// items for best performance. A cell size much smaller than the
    /// average box means each box stamps many cells (high insert cost);
    /// a cell size much larger means many unrelated boxes share cells
    /// (high query cost).
    ///
    /// # Panics
    ///
    /// Panics if `cell_size` is not strictly positive and finite.
    pub fn new(cell_size: f64) -> Self {
        assert!(
            cell_size > 0.0 && cell_size.is_finite(),
            "GridIndex cell_size must be > 0 and finite, got {cell_size}"
        );
        Self {
            cell_size,
            inv_cell_size: 1.0 / cell_size,
            items: Vec::new(),
            cells: HashMap::new(),
        }
    }

    /// Number of items currently in the index.
    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the index is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Cell size used by this index.
    #[inline]
    pub fn cell_size(&self) -> f64 {
        self.cell_size
    }

    /// Inserted `(aabb, payload)` pairs, in insertion order.
    pub fn items(&self) -> &[(Aabb2, T)] {
        &self.items
    }

    /// Insert an AABB + payload. Returns the inserted index.
    pub fn insert(&mut self, aabb: Aabb2, value: T) -> usize {
        let idx = self.items.len() as u32;
        let (x0, y0, x1, y1) = self.cell_range(&aabb);
        for cy in y0..=y1 {
            for cx in x0..=x1 {
                self.cells.entry((cx, cy)).or_default().push(idx);
            }
        }
        self.items.push((aabb, value));
        idx as usize
    }

    /// Whether any indexed AABB intersects `query`.
    pub fn any_intersects(&self, query: &Aabb2) -> bool {
        let (x0, y0, x1, y1) = self.cell_range(query);
        // Use a small bitset to avoid double-testing items that appear in
        // multiple cells. `u32` index keeps this cheap.
        let mut seen: Vec<u32> = Vec::new();
        for cy in y0..=y1 {
            for cx in x0..=x1 {
                if let Some(bucket) = self.cells.get(&(cx, cy)) {
                    for &i in bucket {
                        if seen.contains(&i) {
                            continue;
                        }
                        seen.push(i);
                        if self.items[i as usize].0.intersects(query) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Collect references to all payloads whose AABB intersects `query`.
    pub fn query<'a>(&'a self, query: &Aabb2) -> Vec<&'a T> {
        let (x0, y0, x1, y1) = self.cell_range(query);
        let mut out: Vec<&T> = Vec::new();
        let mut seen: Vec<u32> = Vec::new();
        for cy in y0..=y1 {
            for cx in x0..=x1 {
                if let Some(bucket) = self.cells.get(&(cx, cy)) {
                    for &i in bucket {
                        if seen.contains(&i) {
                            continue;
                        }
                        seen.push(i);
                        if self.items[i as usize].0.intersects(query) {
                            out.push(&self.items[i as usize].1);
                        }
                    }
                }
            }
        }
        out
    }

    /// Remove every item and reset the grid without releasing capacity.
    pub fn clear(&mut self) {
        self.items.clear();
        self.cells.clear();
    }

    #[inline]
    fn cell_range(&self, aabb: &Aabb2) -> (i32, i32, i32, i32) {
        let x0 = (aabb.min[0] * self.inv_cell_size).floor() as i32;
        let y0 = (aabb.min[1] * self.inv_cell_size).floor() as i32;
        let x1 = (aabb.max[0] * self.inv_cell_size).floor() as i32;
        let y1 = (aabb.max[1] * self.inv_cell_size).floor() as i32;
        (x0, y0, x1, y1)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn bx(x0: f64, y0: f64, x1: f64, y1: f64) -> Aabb2 {
        Aabb2::new([x0, y0], [x1, y1])
    }

    #[test]
    fn empty_index_has_no_matches() {
        let idx: GridIndex<u32> = GridIndex::new(10.0);
        assert!(idx.is_empty());
        assert_eq!(idx.len(), 0);
        assert!(!idx.any_intersects(&bx(0.0, 0.0, 1.0, 1.0)));
        assert!(idx.query(&bx(0.0, 0.0, 1.0, 1.0)).is_empty());
    }

    #[test]
    fn insert_and_query_single_cell() {
        let mut idx = GridIndex::new(10.0);
        idx.insert(bx(1.0, 1.0, 2.0, 2.0), 42u32);
        assert!(idx.any_intersects(&bx(0.0, 0.0, 1.5, 1.5)));
        assert_eq!(idx.query(&bx(0.0, 0.0, 1.5, 1.5)), vec![&42u32]);
        assert!(!idx.any_intersects(&bx(5.0, 5.0, 6.0, 6.0)));
    }

    #[test]
    fn insert_spanning_multiple_cells_deduplicated() {
        let mut idx = GridIndex::new(1.0);
        // Box spans a 3x3 cell region.
        idx.insert(bx(0.0, 0.0, 2.5, 2.5), 7u32);
        let hits = idx.query(&bx(0.0, 0.0, 2.5, 2.5));
        // Must be returned exactly once despite covering 9 cells.
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0], &7u32);
    }

    #[test]
    fn query_filters_non_overlapping_cell_co_occupants() {
        let mut idx = GridIndex::new(10.0);
        // Two boxes share cell (0, 0) but don't actually intersect.
        idx.insert(bx(0.0, 0.0, 1.0, 1.0), 1u32);
        idx.insert(bx(5.0, 5.0, 6.0, 6.0), 2u32);
        let hits = idx.query(&bx(0.0, 0.0, 1.0, 1.0));
        assert_eq!(hits, vec![&1u32]);
    }

    #[test]
    fn query_returns_all_overlapping_items() {
        let mut idx = GridIndex::new(10.0);
        idx.insert(bx(0.0, 0.0, 5.0, 5.0), 1u32);
        idx.insert(bx(3.0, 3.0, 8.0, 8.0), 2u32);
        idx.insert(bx(20.0, 20.0, 25.0, 25.0), 3u32);
        let mut hits: Vec<u32> = idx
            .query(&bx(4.0, 4.0, 4.5, 4.5))
            .into_iter()
            .copied()
            .collect();
        hits.sort();
        assert_eq!(hits, vec![1u32, 2]);
    }

    #[test]
    fn any_intersects_short_circuits_correctly() {
        let mut idx = GridIndex::new(10.0);
        for i in 0..100 {
            let x = (i % 10) as f64 * 20.0;
            let y = (i / 10) as f64 * 20.0;
            idx.insert(bx(x, y, x + 1.0, y + 1.0), i as u32);
        }
        assert!(idx.any_intersects(&bx(40.5, 40.5, 40.7, 40.7)));
        assert!(!idx.any_intersects(&bx(-100.0, -100.0, -99.0, -99.0)));
    }

    #[test]
    fn clear_resets_state() {
        let mut idx = GridIndex::new(10.0);
        idx.insert(bx(0.0, 0.0, 1.0, 1.0), 1u32);
        idx.clear();
        assert!(idx.is_empty());
        assert!(!idx.any_intersects(&bx(0.0, 0.0, 1.0, 1.0)));
    }

    #[test]
    fn negative_coordinates_work() {
        let mut idx = GridIndex::new(10.0);
        idx.insert(bx(-50.0, -50.0, -45.0, -45.0), 1u32);
        assert!(idx.any_intersects(&bx(-48.0, -48.0, -47.0, -47.0)));
    }

    #[test]
    #[should_panic(expected = "cell_size")]
    fn zero_cell_size_panics() {
        let _: GridIndex<u32> = GridIndex::new(0.0);
    }

    #[test]
    #[should_panic(expected = "cell_size")]
    fn negative_cell_size_panics() {
        let _: GridIndex<u32> = GridIndex::new(-1.0);
    }

    #[test]
    fn from_symbol_collision_box_preserves_extents() {
        let b = SymbolCollisionBox {
            min: [1.0, 2.0],
            max: [3.0, 4.0],
        };
        let a: Aabb2 = (&b).into();
        assert_eq!(a.min, [1.0, 2.0]);
        assert_eq!(a.max, [3.0, 4.0]);
    }

    #[test]
    fn matches_brute_force_for_random_workload() {
        // 500 random boxes; every query must return exactly the same
        // set as a brute-force linear scan.
        let mut rng_state: u64 = 0xCAFE_BABE_DEAD_BEEF;
        let mut rand = || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            (rng_state as f64) / (u64::MAX as f64)
        };

        let mut idx = GridIndex::<u32>::new(5.0);
        let mut all = Vec::new();
        for i in 0..500 {
            let x = rand() * 100.0;
            let y = rand() * 100.0;
            let w = 1.0 + rand() * 4.0;
            let h = 1.0 + rand() * 4.0;
            let b = bx(x, y, x + w, y + h);
            idx.insert(b, i as u32);
            all.push((b, i as u32));
        }

        for _ in 0..50 {
            let x = rand() * 100.0;
            let y = rand() * 100.0;
            let q = bx(x, y, x + 3.0, y + 3.0);

            let mut grid_hits: Vec<u32> = idx.query(&q).into_iter().copied().collect();
            grid_hits.sort();

            let mut brute_hits: Vec<u32> = all
                .iter()
                .filter(|(b, _)| b.intersects(&q))
                .map(|(_, i)| *i)
                .collect();
            brute_hits.sort();

            assert_eq!(grid_hits, brute_hits);
            assert_eq!(idx.any_intersects(&q), !brute_hits.is_empty());
        }
    }
}
