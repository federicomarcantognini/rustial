//! Built-in [`ElevationSource`] implementations backed by `reqwest` + `image`.
//!
//! Enabled by the `terrain-rgb` feature flag.
//!
//! # Provided sources
//!
//! | Source | URL template | Encoding |
//! |--------|------|----------|
//! | [`AwsTerrainSource`] | AWS Terrain Tiles (Terrarium) | [`TerrainRgbEncoding::Terrarium`] |
//! | [`MapTilerTerrainSource`] | MapTiler Terrain-RGB v2 | [`TerrainRgbEncoding::Mapbox`] |
//! | [`MapboxTerrainSource`] | Mapbox / MapTiler (user-supplied URL) | [`TerrainRgbEncoding::Mapbox`] |
//!
//! Natively, every source fetches each tile with a blocking client on its
//! own background thread; in browsers tiles are fetched asynchronously on
//! the page's event loop. Either way the calling thread (engine update
//! loop) is never blocked.
//!
//! # Example
//!
//! ```rust,ignore
//! use rustial::{MapTilerTerrainSource, TerrainConfig};
//!
//! let api_key = std::env::var("MAPTILER_API_KEY")?;
//! let config = TerrainConfig {
//!     enabled: true,
//!     source: Box::new(MapTilerTerrainSource::new(api_key)),
//!     ..TerrainConfig::default()
//! };
//! ```

use rustial_engine::{
    decode_rgba_to_elevation_grid, ElevationGrid, ElevationSource, ElevationSourceDiagnostics,
    ElevationSourceFailureDiagnostics, TerrainError, TerrainRgbEncoding, TileId,
};
use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEFAULT_MAX_CONCURRENT_TERRAIN_REQUESTS: usize = 32;

/// Upper bound on one terrain tile request, from connect to the last body byte.
const TERRAIN_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);

/// Environment variable used by MapTiler-backed helper constructors.
pub const MAPTILER_API_KEY_ENV: &str = "MAPTILER_API_KEY";

// ---------------------------------------------------------------------------
// Shared internals
// ---------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
type TerrainHttpClient = reqwest::blocking::Client;
#[cfg(target_arch = "wasm32")]
type TerrainHttpClient = reqwest::Client;

type TerrainResults = Arc<Mutex<Vec<(TileId, Result<ElevationGrid, TerrainError>)>>>;

/// Build the HTTP client shared by every request of one terrain source.
#[cfg(not(target_arch = "wasm32"))]
fn terrain_http_client() -> TerrainHttpClient {
    reqwest::blocking::Client::builder()
        .user_agent("rustial/0.1")
        .build()
        .unwrap_or_else(|_| reqwest::blocking::Client::new())
}

/// Build the HTTP client shared by every request of one terrain source.
///
/// Browsers always send their own `User-Agent`; overriding it would only add
/// a CORS preflight to every tile request.
#[cfg(target_arch = "wasm32")]
fn terrain_http_client() -> TerrainHttpClient {
    reqwest::Client::new()
}

/// Fetch a Terrain-RGB PNG tile and decode it into an [`ElevationGrid`].
#[cfg(not(target_arch = "wasm32"))]
fn fetch_terrain_rgb_tile(
    id: TileId,
    url: &str,
    client: &TerrainHttpClient,
    encoding: TerrainRgbEncoding,
) -> Result<ElevationGrid, TerrainError> {
    let resp = client
        .get(url)
        .timeout(TERRAIN_REQUEST_TIMEOUT)
        .send()
        .map_err(|e| TerrainError::Network(format!("{e}")))?;

    if !resp.status().is_success() {
        return Err(TerrainError::Network(format!("HTTP {}", resp.status())));
    }

    let bytes = resp
        .bytes()
        .map_err(|e| TerrainError::Network(format!("{e}")))?;
    decode_terrain_rgb_tile(id, &bytes, encoding)
}

/// Fetch a Terrain-RGB PNG tile and decode it into an [`ElevationGrid`].
#[cfg(target_arch = "wasm32")]
async fn fetch_terrain_rgb_tile(
    id: TileId,
    url: &str,
    client: &TerrainHttpClient,
    encoding: TerrainRgbEncoding,
) -> Result<ElevationGrid, TerrainError> {
    let resp = client
        .get(url)
        .timeout(TERRAIN_REQUEST_TIMEOUT)
        .send()
        .await
        .map_err(|e| TerrainError::Network(format!("{e}")))?;

    if !resp.status().is_success() {
        return Err(TerrainError::Network(format!("HTTP {}", resp.status())));
    }

    let bytes = resp
        .bytes()
        .await
        .map_err(|e| TerrainError::Network(format!("{e}")))?;
    decode_terrain_rgb_tile(id, &bytes, encoding)
}

/// Decode a Terrain-RGB PNG payload into an [`ElevationGrid`].
fn decode_terrain_rgb_tile(
    id: TileId,
    bytes: &[u8],
    encoding: TerrainRgbEncoding,
) -> Result<ElevationGrid, TerrainError> {
    let img = image::load_from_memory(bytes).map_err(|e| TerrainError::Decode(format!("{e}")))?;
    let rgba = img.to_rgba8();
    let (w, h) = (rgba.width(), rgba.height());

    decode_rgba_to_elevation_grid(id, rgba.as_raw(), w, h, encoding)
        .ok_or_else(|| TerrainError::Decode("grid size mismatch".into()))
}

/// Shared plumbing for a concurrency-limited terrain source.
struct TerrainSourceInner {
    url_template: String,
    encoding: TerrainRgbEncoding,
    client: Arc<TerrainHttpClient>,
    results: TerrainResults,
    in_flight: Mutex<HashSet<TileId>>,
    queued: Mutex<VecDeque<TileId>>,
    max_concurrent: usize,
    diagnostics: Mutex<ElevationSourceFailureDiagnostics>,
}

impl TerrainSourceInner {
    fn new(url_template: String, encoding: TerrainRgbEncoding) -> Self {
        Self {
            url_template,
            encoding,
            client: Arc::new(terrain_http_client()),
            results: Arc::new(Mutex::new(Vec::new())),
            in_flight: Mutex::new(HashSet::new()),
            queued: Mutex::new(VecDeque::new()),
            max_concurrent: DEFAULT_MAX_CONCURRENT_TERRAIN_REQUESTS,
            diagnostics: Mutex::new(ElevationSourceFailureDiagnostics::default()),
        }
    }

    fn with_max_concurrent_requests(mut self, max_concurrent: usize) -> Self {
        self.max_concurrent = max_concurrent.max(1);
        self
    }

    fn tile_url(&self, id: TileId) -> String {
        self.url_template
            .replace("{z}", &id.zoom.to_string())
            .replace("{x}", &id.x.to_string())
            .replace("{y}", &id.y.to_string())
    }

    fn spawn_request(&self, id: TileId) {
        let url = self.tile_url(id);
        let client = Arc::clone(&self.client);
        let results = Arc::clone(&self.results);
        let encoding = self.encoding;

        #[cfg(not(target_arch = "wasm32"))]
        std::thread::spawn(move || {
            let result = fetch_terrain_rgb_tile(id, &url, &client, encoding);
            if let Ok(mut r) = results.lock() {
                r.push((id, result));
            }
        });
        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(async move {
            let result = fetch_terrain_rgb_tile(id, &url, &client, encoding).await;
            if let Ok(mut r) = results.lock() {
                r.push((id, result));
            }
        });
    }

    fn flush_queued(&self) {
        let mut in_flight = match self.in_flight.lock() {
            Ok(s) => s,
            Err(_) => return,
        };
        let mut queued = match self.queued.lock() {
            Ok(q) => q,
            Err(_) => return,
        };

        while in_flight.len() < self.max_concurrent {
            let Some(id) = queued.pop_front() else {
                break;
            };
            if !in_flight.insert(id) {
                continue;
            }
            drop(queued);
            drop(in_flight);
            self.spawn_request(id);
            in_flight = match self.in_flight.lock() {
                Ok(s) => s,
                Err(_) => return,
            };
            queued = match self.queued.lock() {
                Ok(q) => q,
                Err(_) => return,
            };
        }
    }
}

impl ElevationSource for TerrainSourceInner {
    fn request(&self, id: TileId) {
        let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        if in_flight.contains(&id) {
            return;
        }
        let mut queued = self.queued.lock().unwrap_or_else(|e| e.into_inner());
        if queued.contains(&id) {
            return;
        }

        if in_flight.len() < self.max_concurrent {
            in_flight.insert(id);
            drop(queued);
            drop(in_flight);
            self.spawn_request(id);
        } else {
            queued.push_back(id);
        }
    }

    fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)> {
        let completed = self
            .results
            .lock()
            .map(|mut r| std::mem::take(&mut *r))
            .unwrap_or_default();

        if let Ok(mut in_flight) = self.in_flight.lock() {
            for (id, _) in &completed {
                in_flight.remove(id);
            }
        }

        self.flush_queued();

        if let Ok(mut diagnostics) = self.diagnostics.lock() {
            for (_, result) in &completed {
                if let Err(err) = result {
                    match err {
                        TerrainError::Network(_) => diagnostics.network_failures += 1,
                        TerrainError::Decode(_) => diagnostics.decode_failures += 1,
                        TerrainError::UnsupportedFormat(_) => {
                            diagnostics.unsupported_format_failures += 1
                        }
                        TerrainError::Other(_) => diagnostics.other_failures += 1,
                    }
                }
            }
        }

        completed
    }

    fn diagnostics(&self) -> Option<ElevationSourceDiagnostics> {
        let pending = self.in_flight.lock().map(|p| p.len()).unwrap_or(0);
        let queued = self.queued.lock().map(|q| q.len()).unwrap_or(0);
        let failures = self
            .diagnostics
            .lock()
            .map(|d| d.clone())
            .unwrap_or_default();
        Some(ElevationSourceDiagnostics {
            queued_requests: queued,
            in_flight_requests: pending,
            max_concurrent_requests: self.max_concurrent,
            known_requests: queued + pending,
            cancelled_in_flight_requests: 0,
            failure_diagnostics: failures,
        })
    }

    fn cancel(&self, id: TileId) -> bool {
        if let Ok(mut queued) = self.queued.lock() {
            let before = queued.len();
            queued.retain(|queued_id| *queued_id != id);
            return queued.len() != before;
        }
        false
    }
}

// ---------------------------------------------------------------------------
// AWS Terrain Tiles (Terrarium encoding)
// ---------------------------------------------------------------------------

/// Ready-to-use [`ElevationSource`] that fetches Terrain-RGB tiles from
/// the [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/)
/// public S3 bucket using **Terrarium** encoding.
///
/// Tiles are fetched as PNG over HTTPS without blocking the caller.  No API
/// key is required.
///
/// # Default URL
///
/// ```text
/// https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png
/// ```
///
/// # Example
///
/// ```rust,ignore
/// use rustial::{AwsTerrainSource, TerrainConfig};
///
/// let config = TerrainConfig {
///     enabled: true,
///     source: Box::new(AwsTerrainSource::new()),
///     ..TerrainConfig::default()
/// };
/// ```
pub struct AwsTerrainSource(TerrainSourceInner);

impl AwsTerrainSource {
    /// Default AWS Terrain Tiles URL template.
    pub const DEFAULT_URL: &str =
        "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";

    /// Create a new source using the default AWS URL.
    pub fn new() -> Self {
        Self(TerrainSourceInner::new(
            Self::DEFAULT_URL.to_string(),
            TerrainRgbEncoding::Terrarium,
        ))
    }

    /// Create a source with a custom Terrarium-encoded tile URL.
    pub fn with_url(url_template: impl Into<String>) -> Self {
        Self(TerrainSourceInner::new(
            url_template.into(),
            TerrainRgbEncoding::Terrarium,
        ))
    }

    /// Override the maximum number of concurrent terrain HTTP requests.
    pub fn with_max_concurrent_requests(mut self, max_concurrent: usize) -> Self {
        self.0 = self.0.with_max_concurrent_requests(max_concurrent);
        self
    }
}

impl Default for AwsTerrainSource {
    fn default() -> Self {
        Self::new()
    }
}

impl ElevationSource for AwsTerrainSource {
    fn request(&self, id: TileId) {
        self.0.request(id);
    }

    fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)> {
        self.0.poll()
    }

    fn diagnostics(&self) -> Option<ElevationSourceDiagnostics> {
        self.0.diagnostics()
    }

    fn cancel(&self, id: TileId) -> bool {
        self.0.cancel(id)
    }
}

// ---------------------------------------------------------------------------
// MapTiler Terrain-RGB v2
// ---------------------------------------------------------------------------

/// Ready-to-use [`ElevationSource`] for
/// [MapTiler Terrain-RGB v2](https://www.maptiler.com/tiles/terrain-rgb/)
/// tiles using **Mapbox Terrain-RGB** encoding.
///
/// MapTiler's Terrain-RGB v2 tiles are designed for interactive web maps
/// and are a better default for terrain rendering than the older public
/// AWS Terrarium bucket when an API key is available.
///
/// # Default URL
///
/// ```text
/// https://api.maptiler.com/tiles/terrain-rgb-v2/{z}/{x}/{y}.png?key=YOUR_KEY
/// ```
///
/// # Example
///
/// ```rust,ignore
/// use rustial::{MapTilerTerrainSource, TerrainConfig};
///
/// let api_key = std::env::var("MAPTILER_API_KEY")?;
/// let config = TerrainConfig {
///     enabled: true,
///     source: Box::new(MapTilerTerrainSource::new(api_key)),
///     ..TerrainConfig::default()
/// };
/// ```
pub struct MapTilerTerrainSource(TerrainSourceInner);

impl MapTilerTerrainSource {
    /// Environment variable read by [`from_env`](Self::from_env).
    pub const API_KEY_ENV: &str = MAPTILER_API_KEY_ENV;

    /// Default MapTiler Terrain-RGB v2 URL template.
    pub const DEFAULT_URL_TEMPLATE: &str =
        "https://api.maptiler.com/tiles/terrain-rgb-v2/{z}/{x}/{y}.png?key={key}";

    /// Create a new MapTiler terrain source using the default URL template.
    pub fn new(api_key: impl AsRef<str>) -> Self {
        Self::with_url(Self::DEFAULT_URL_TEMPLATE.replace("{key}", api_key.as_ref()))
    }

    /// Create a new MapTiler terrain source from `MAPTILER_API_KEY`.
    ///
    /// Empty values are ignored and return [`None`].
    pub fn from_env() -> Option<Self> {
        std::env::var(Self::API_KEY_ENV)
            .ok()
            .map(|api_key| api_key.trim().to_owned())
            .filter(|api_key| !api_key.is_empty())
            .map(Self::new)
    }

    /// Create a source with a custom Mapbox-encoded terrain tile URL.
    pub fn with_url(url_template: impl Into<String>) -> Self {
        Self(TerrainSourceInner::new(
            url_template.into(),
            TerrainRgbEncoding::Mapbox,
        ))
    }

    /// Override the maximum number of concurrent terrain HTTP requests.
    pub fn with_max_concurrent_requests(mut self, max_concurrent: usize) -> Self {
        self.0 = self.0.with_max_concurrent_requests(max_concurrent);
        self
    }
}

impl ElevationSource for MapTilerTerrainSource {
    fn request(&self, id: TileId) {
        self.0.request(id);
    }

    fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)> {
        self.0.poll()
    }

    fn diagnostics(&self) -> Option<ElevationSourceDiagnostics> {
        self.0.diagnostics()
    }

    fn cancel(&self, id: TileId) -> bool {
        self.0.cancel(id)
    }
}

// ---------------------------------------------------------------------------
// Mapbox / MapTiler Terrain-RGB
// ---------------------------------------------------------------------------

/// Ready-to-use [`ElevationSource`] for Mapbox / MapTiler terrain tiles
/// using **Mapbox Terrain-RGB** encoding.
///
/// Requires a user-supplied URL template (which typically includes an
/// API key).
///
/// # URL template example
///
/// ```text
/// https://api.mapbox.com/v4/mapbox.terrain-rgb/{z}/{x}/{y}.pngraw?access_token=YOUR_TOKEN
/// ```
///
/// # Example
///
/// ```rust,ignore
/// use rustial::{MapboxTerrainSource, TerrainConfig};
///
/// let url = "https://api.mapbox.com/v4/mapbox.terrain-rgb/{z}/{x}/{y}.pngraw?access_token=pk.xxx";
/// let config = TerrainConfig {
///     enabled: true,
///     source: Box::new(MapboxTerrainSource::new(url)),
///     ..TerrainConfig::default()
/// };
/// ```
pub struct MapboxTerrainSource(TerrainSourceInner);

impl MapboxTerrainSource {
    /// Create a new Mapbox terrain source with the given URL template.
    pub fn new(url_template: impl Into<String>) -> Self {
        Self(TerrainSourceInner::new(
            url_template.into(),
            TerrainRgbEncoding::Mapbox,
        ))
    }

    /// Override the maximum number of concurrent terrain HTTP requests.
    pub fn with_max_concurrent_requests(mut self, max_concurrent: usize) -> Self {
        self.0 = self.0.with_max_concurrent_requests(max_concurrent);
        self
    }
}

impl ElevationSource for MapboxTerrainSource {
    fn request(&self, id: TileId) {
        self.0.request(id);
    }

    fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)> {
        self.0.poll()
    }

    fn diagnostics(&self) -> Option<ElevationSourceDiagnostics> {
        self.0.diagnostics()
    }

    fn cancel(&self, id: TileId) -> bool {
        self.0.cancel(id)
    }
}
