//! Elevation source trait and built-in implementations.

use crate::terrain::error::TerrainError;
use rustial_math::{ElevationGrid, TileId};

/// Failure counters for terrain elevation sources.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ElevationSourceFailureDiagnostics {
    /// Number of network/transport failures.
    pub network_failures: usize,
    /// Number of decode failures.
    pub decode_failures: usize,
    /// Number of unsupported-format failures.
    pub unsupported_format_failures: usize,
    /// Number of uncategorized failures.
    pub other_failures: usize,
    /// Number of completed responses ignored because no pending tile matched.
    pub ignored_completed_responses: usize,
}

/// Diagnostics snapshot for an elevation source.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ElevationSourceDiagnostics {
    /// Number of requests waiting in a queue before transport dispatch.
    pub queued_requests: usize,
    /// Number of requests currently in-flight.
    pub in_flight_requests: usize,
    /// Configured maximum concurrent requests, or 0 if not applicable.
    pub max_concurrent_requests: usize,
    /// Number of known requests tracked by the source.
    pub known_requests: usize,
    /// Number of requests cancelled while in-flight.
    pub cancelled_in_flight_requests: usize,
    /// Categorized failure counters.
    pub failure_diagnostics: ElevationSourceFailureDiagnostics,
}

/// A source of elevation data for terrain tiles.
///
/// Same polling pattern as `TileSource`: the engine does not own an
/// async runtime.
pub trait ElevationSource: Send + Sync {
    /// Start fetching elevation data for a tile. Returns immediately.
    fn request(&self, id: TileId);

    /// Poll for completed elevation fetches.
    fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)>;

    /// Cancel a queued request for a terrain tile if it has not yet been sent.
    ///
    /// Returns `true` if the source found and removed a queued request.
    /// In-flight requests are unaffected and return `false`.
    fn cancel(&self, _id: TileId) -> bool {
        false
    }

    /// Optional source diagnostics for debugging terrain fetch/decode behavior.
    fn diagnostics(&self) -> Option<ElevationSourceDiagnostics> {
        None
    }
}

/// Encoding scheme for Terrain-RGB PNG tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerrainRgbEncoding {
    /// AWS Terrain Tiles / Terrarium.
    /// `elevation = (R * 256 + G + B / 256) - 32768`
    Terrarium,
    /// Mapbox Terrain-RGB / MapTiler.
    /// `elevation = -10000 + (R * 65536 + G * 256 + B) * 0.1`
    Mapbox,
}

impl TerrainRgbEncoding {
    /// Decode a single pixel's RGB values to elevation in meters.
    ///
    /// Values are clamped to \[-500, +9\_100\] meters to filter out
    /// "no data" sentinels (Terrarium encodes `(0,0,0)` as −32 768 m)
    /// and corrupt pixels.  −500 m is well below any real land surface
    /// (Dead Sea ≈ −430 m) and prevents extreme depressions that create
    /// visible gaps between terrain tiles.
    #[inline]
    pub fn decode(&self, r: u8, g: u8, b: u8) -> f32 {
        let raw = match self {
            TerrainRgbEncoding::Terrarium => {
                (r as f32 * 256.0 + g as f32 + b as f32 / 256.0) - 32768.0
            }
            TerrainRgbEncoding::Mapbox => {
                -10000.0 + (r as f32 * 65536.0 + g as f32 * 256.0 + b as f32) * 0.1
            }
        };
        raw.clamp(-500.0, 9_100.0)
    }

    /// Decode a single pixel, returning [`None`] when the pixel is a
    /// no-data sentinel.
    ///
    /// Only the exact no-data sentinel values are rejected:
    /// - **Terrarium**: RGB `(0,0,0)` (raw `−32 768`).
    /// - **Mapbox**: RGB `(0,0,0)` (raw `−10 000`).
    ///
    /// All other decodes are returned as-is.  Genuine bathymetry (ocean
    /// floor depths down to several thousand metres negative) flows
    /// through here and is handled by the caller -- see
    /// [`decode_rgba_to_elevation_grid`] which clamps the final grid to
    /// sea level (`>= 0 m`) to match MapLibre / Mapbox rendering
    /// conventions.  Distinguishing no-data from valid low elevations
    /// is critical: the clamping [`decode`](Self::decode) method maps
    /// the Terrarium no-data sentinel up to `−500 m`, which then
    /// creates ~500 m vertical cliffs between no-data pixels and
    /// adjacent valid sea-level pixels.
    #[inline]
    pub fn decode_checked(&self, r: u8, g: u8, b: u8) -> Option<f32> {
        if r == 0 && g == 0 && b == 0 {
            return None;
        }
        let raw = match self {
            TerrainRgbEncoding::Terrarium => {
                (r as f32 * 256.0 + g as f32 + b as f32 / 256.0) - 32768.0
            }
            TerrainRgbEncoding::Mapbox => {
                -10000.0 + (r as f32 * 65536.0 + g as f32 * 256.0 + b as f32) * 0.1
            }
        };
        // Defensive ceiling: pixels above Mt Everest are corrupt and we
        // never want to displace geometry by 30 km.
        if raw > 9_100.0 {
            return None;
        }
        Some(raw)
    }
}

/// Decode an RGBA8 buffer into an [`ElevationGrid`], inpainting any
/// no-data pixels detected via [`TerrainRgbEncoding::decode_checked`].
///
/// AWS Terrarium tiles in particular use RGB `(0,0,0)` as a no-data
/// sentinel which decodes to `−32 768 m`.  If those samples are clamped
/// to `−500 m` and fed directly into the mesher they produce ~500 m
/// vertical cliffs between no-data and adjacent valid pixels, visible
/// as bright shards around coastlines.
///
/// This helper:
/// 1. Decodes each pixel via `decode_checked`, marking no-data as NaN.
/// 2. If all pixels are no-data, returns a flat zero grid.
/// 3. Otherwise iteratively fills NaN cells with the mean of their
///    4-connected valid neighbours (up to 8 passes), and replaces any
///    remaining NaN with the tile-wide mean of valid samples.
/// 4. Clamps the final data array to `>= 0 m`, suppressing bathymetry
///    (ocean floor depths) which would otherwise depress coastal
///    pixels and create vertical walls.  Matches MapLibre / Mapbox
///    rendering conventions where the ocean is a flat sea-level
///    surface.
///
/// Returns `None` when the dimensions do not match the buffer length.
pub fn decode_rgba_to_elevation_grid(
    id: TileId,
    rgba: &[u8],
    width: u32,
    height: u32,
    encoding: TerrainRgbEncoding,
) -> Option<ElevationGrid> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba.len() != expected {
        return None;
    }

    let total = (width as usize) * (height as usize);
    let mut data: Vec<f32> = Vec::with_capacity(total);
    let mut valid: Vec<bool> = Vec::with_capacity(total);
    let mut valid_count = 0usize;
    let mut valid_sum: f64 = 0.0;
    for pixel in rgba.chunks_exact(4) {
        match encoding.decode_checked(pixel[0], pixel[1], pixel[2]) {
            Some(h) => {
                data.push(h);
                valid.push(true);
                valid_count += 1;
                valid_sum += h as f64;
            }
            None => {
                data.push(f32::NAN);
                valid.push(false);
            }
        }
    }

    // Tiles that are 100% no-data (e.g. open-ocean Terrarium tiles).
    if valid_count == 0 {
        return Some(ElevationGrid::flat(id, width, height));
    }

    // Mostly-no-data tiles (more than 50% no-data sentinels):  these
    // are open-ocean tiles with a handful of stray non-zero pixels.
    // Inpainting from such a sparse valid set propagates whatever
    // stray (often corrupt or compression-noise) values exist
    // across the whole tile, producing a uniform multi-kilometre
    // plateau that visually manifests as a "raised tile" floating
    // above its neighbours.  Treat these as flat ocean instead -- we
    // cannot recover meaningful relief from <50% coverage.
    if valid_count * 2 < total {
        return Some(ElevationGrid::flat(id, width, height));
    }

    // Inpaint NaN cells using 4-connected valid neighbours. Each pass
    // propagates fills one cell inwards from the valid frontier; 8
    // passes covers tiles up to ~16 cells of contiguous no-data.
    if valid_count < total {
        let w = width as usize;
        let h = height as usize;
        let mean = (valid_sum / valid_count as f64) as f32;
        for _pass in 0..8 {
            let mut changed = false;
            let snapshot = data.clone();
            let prev_valid = valid.clone();
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    if prev_valid[idx] {
                        continue;
                    }
                    let mut sum = 0.0f32;
                    let mut count = 0u32;
                    if x > 0 && prev_valid[idx - 1] {
                        sum += snapshot[idx - 1];
                        count += 1;
                    }
                    if x + 1 < w && prev_valid[idx + 1] {
                        sum += snapshot[idx + 1];
                        count += 1;
                    }
                    if y > 0 && prev_valid[idx - w] {
                        sum += snapshot[idx - w];
                        count += 1;
                    }
                    if y + 1 < h && prev_valid[idx + w] {
                        sum += snapshot[idx + w];
                        count += 1;
                    }
                    if count > 0 {
                        data[idx] = sum / count as f32;
                        valid[idx] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for (idx, v) in data.iter_mut().enumerate() {
            if !valid[idx] || !v.is_finite() {
                *v = mean;
            }
        }
    }

    // Final sea-level clamp.
    //
    // AWS Terrarium tiles encode genuine bathymetry (ocean floor depths
    // down to ~-11 000 m).  Rendering that as exaggerated terrain
    // depresses coastal pixels by hundreds of meters and creates tall
    // vertical walls at coastlines where ocean neighbours land.
    // MapLibre / Mapbox both render the ocean as a flat sea-level
    // surface, so we follow the same convention: clamp all samples to
    // >= 0 m.  This loses real sub-sea-level land (Dead Sea -430 m,
    // Death Valley -86 m, Caspian Depression -28 m) but those areas
    // are rare and the visual cost of preserving them is high.
    for v in data.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }

    // Outlier suppression via IQR-based clamp + 5x5 median filter.
    //
    // AWS Terrarium tiles occasionally contain individual corrupt
    // pixels -- and sometimes entire strips or sub-blocks of pixels --
    // with absurd decoded values (e.g. 6 000 m elevation in central
    // Paris).  These survive the no-data sentinel rejection and the
    // Everest ceiling because each individual raw value is still
    // physically plausible somewhere on Earth -- just not at this
    // tile's location.  Exaggerated by the vertical-exaggeration
    // factor they produce multi-kilometre cliffs that visually
    // manifest as "vertical strips" between adjacent tiles.
    //
    // A naive 3x3 median filter only suppresses isolated spikes;
    // contiguous corrupt regions of 3+ pixels survive because they
    // dominate the local window.  Two-stage strategy:
    //
    //   1.  Tukey IQR clamp:  compute Q1, Q3 and IQR over the whole
    //       tile, cap any pixel above `Q3 + 6 * IQR` (and below
    //       `Q1 - 6 * IQR`) to that bound.  This adapts to per-tile
    //       relief:  a flat Parisian tile with Q3 ~ 80 m, IQR ~ 50 m
    //       has a cap of ~ 380 m which crushes spike noise; a
    //       Himalayan tile with Q3 ~ 7 000 m, IQR ~ 4 000 m has a cap
    //       of ~ 31 000 m which preserves Everest.  The 6x factor is
    //       far beyond the Tukey 1.5x "mild outlier" or 3x "extreme
    //       outlier" thresholds -- we only want to clip catastrophic
    //       data-corruption spikes, not real terrain.
    //
    //   2.  5x5 median filter with 500 m threshold:  smooths any
    //       residual spike groups up to 2 pixels wide on every side.
    //       Larger windows would over-smooth real ridges.
    {
        // Stage 1: IQR clamp.
        let mut sorted: Vec<f32> = data.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.len() >= 4 {
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let q1 = sorted[sorted.len() / 4];
            let q3 = sorted[(3 * sorted.len()) / 4];
            let iqr = (q3 - q1).max(50.0); // floor IQR at 50m so flat tiles still have a finite cap
            let upper = q3 + 6.0 * iqr;
            let lower = (q1 - 6.0 * iqr).max(0.0);
            for v in data.iter_mut() {
                if *v > upper {
                    *v = upper;
                }
                if *v < lower {
                    *v = lower;
                }
            }
        }

        // Stage 2: 5x5 median with 500 m threshold.
        const OUTLIER_THRESHOLD_M: f32 = 500.0;
        let w = width as usize;
        let h = height as usize;
        let snapshot = data.clone();
        let mut buf = [0.0f32; 25];
        for y in 0..h {
            for x in 0..w {
                let mut n = 0usize;
                for dy in -2i32..=2 {
                    let yy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    for dx in -2i32..=2 {
                        let xx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        buf[n] = snapshot[yy * w + xx];
                        n += 1;
                    }
                }
                let slice = &mut buf[..n];
                slice.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let median = slice[n / 2];
                let idx = y * w + x;
                if (snapshot[idx] - median).abs() > OUTLIER_THRESHOLD_M {
                    data[idx] = median;
                }
            }
        }
    }

    ElevationGrid::from_data(id, width, height, data)
}

/// A flat elevation source that always returns zero elevation.
pub struct FlatElevationSource {
    width: u32,
    height: u32,
    pending: std::sync::Mutex<Vec<TileId>>,
}

impl FlatElevationSource {
    /// Create a flat elevation source with the given grid resolution.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pending: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl ElevationSource for FlatElevationSource {
    fn request(&self, id: TileId) {
        if let Ok(mut pending) = self.pending.lock() {
            pending.push(id);
        }
    }

    fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)> {
        let tiles = if let Ok(mut pending) = self.pending.lock() {
            std::mem::take(&mut *pending)
        } else {
            return Vec::new();
        };

        tiles
            .into_iter()
            .map(|id| {
                let grid = ElevationGrid::flat(id, self.width, self.height);
                (id, Ok(grid))
            })
            .collect()
    }

    fn diagnostics(&self) -> Option<ElevationSourceDiagnostics> {
        let pending = self.pending.lock().map(|p| p.len()).unwrap_or(0);
        Some(ElevationSourceDiagnostics {
            queued_requests: 0,
            in_flight_requests: pending,
            max_concurrent_requests: 0,
            known_requests: pending,
            cancelled_in_flight_requests: 0,
            failure_diagnostics: ElevationSourceFailureDiagnostics::default(),
        })
    }

    fn cancel(&self, id: TileId) -> bool {
        if let Ok(mut pending) = self.pending.lock() {
            let before = pending.len();
            pending.retain(|queued| *queued != id);
            return pending.len() != before;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrarium_decode_sea_level() {
        // Sea level in Terrarium: R=128, G=0, B=0
        // elev = (128 * 256 + 0 + 0/256) - 32768 = 32768 - 32768 = 0
        let elev = TerrainRgbEncoding::Terrarium.decode(128, 0, 0);
        assert!((elev - 0.0).abs() < 0.01);
    }

    #[test]
    fn terrarium_decode_positive() {
        // 1000m in Terrarium: (R*256 + G + B/256) = 33768
        // R = 131, G = 232, B=0: 131*256 + 232 + 0 = 33768
        let elev = TerrainRgbEncoding::Terrarium.decode(131, 232, 0);
        assert!((elev - 1000.0).abs() < 1.0);
    }

    #[test]
    fn mapbox_decode_sea_level() {
        // Sea level in Mapbox: elev = -10000 + (R*65536 + G*256 + B) * 0.1 = 0
        // => R*65536 + G*256 + B = 100000
        // R = 1, G = 134, B = 160 => 65536 + 34304 + 160 = 100000
        let elev = TerrainRgbEncoding::Mapbox.decode(1, 134, 160);
        assert!((elev - 0.0).abs() < 0.1);
    }

    #[test]
    fn mapbox_decode_positive() {
        // 1000m: -10000 + x * 0.1 = 1000 => x = 110000
        // R = 1, G = 173, B = 208 => 65536 + 44288 + 208 = 110032
        // So elev ? 1003.2
        let elev = TerrainRgbEncoding::Mapbox.decode(1, 173, 208);
        assert!((elev - 1003.2).abs() < 1.0);
    }

    #[test]
    fn terrarium_decode_checked_treats_zero_rgb_as_nodata() {
        // Terrarium no-data sentinel is RGB(0,0,0), which the clamping
        // `decode()` maps to -500. The checked variant must reject it.
        assert!(TerrainRgbEncoding::Terrarium
            .decode_checked(0, 0, 0)
            .is_none());
        // Sea level (128,0,0) must still decode normally.
        let sea = TerrainRgbEncoding::Terrarium
            .decode_checked(128, 0, 0)
            .expect("sea level is valid");
        assert!(sea.abs() < 0.01);
    }

    #[test]
    fn mapbox_decode_checked_treats_zero_rgb_as_nodata() {
        // Mapbox `(0,0,0)` decodes to exactly -10000 -- treated as no-data.
        assert!(TerrainRgbEncoding::Mapbox.decode_checked(0, 0, 0).is_none());
    }

    #[test]
    fn flat_source_returns_zero() {
        let source = FlatElevationSource::new(3, 3);
        source.request(TileId::new(5, 10, 10));
        let results = source.poll();
        assert_eq!(results.len(), 1);
        let (id, grid) = &results[0];
        assert_eq!(*id, TileId::new(5, 10, 10));
        let grid = grid.as_ref().unwrap();
        assert_eq!(grid.sample(0.5, 0.5), Some(0.0));
    }
}
