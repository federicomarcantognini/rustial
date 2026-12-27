//! Adapter that combines [`HttpTileSource`] with [`FetchPool`] for
//! priority-ordered, concurrency-limited tile fetching.
//!
//! [`PooledTileSource`] implements [`TileSource`] and delegates to a
//! [`FetchPool`] for scheduling.  This wires together the two utilities
//! that previously existed as independent components.
//!
//! # Example
//!
//! ```rust,ignore
//! use rustial_engine::{PooledTileSource, FetchPool};
//!
//! let client: Box<dyn HttpClient> = /* ... */;
//! let source = PooledTileSource::new(
//!     "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
//!     client,
//!     6,   // max concurrent
//! );
//!
//! // Use as any TileSource:
//! source.request(tile_id);
//! let completed = source.poll();
//! ```

use crate::io::{FetchPool, HttpClient, HttpResponse};
use crate::tiles::tile_source::{
    parse_http_date, DecodedImage, TileData, TileDecoder, TileError, TileFreshness, TileResponse,
    TileSource, TileSourceDiagnostics, TileSourceFailureDiagnostics,
};
use rustial_math::TileId;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use web_time::SystemTime;

/// Default shared raster tile URL used by built-in examples and integrations.
///
/// OpenFreeMap's Natural Earth raster layer: no API key required. Its
/// `maxzoom` is 6; requests above that are served as overzoomed display
/// tiles backed by the clamped source tile (see `source_max_zoom` below).
pub const DEFAULT_RASTER_TILE_URL: &str =
    "https://tiles.openfreemap.org/natural_earth/ne2sr/{z}/{x}/{y}.png";

/// Library identity for built-in HTTP tile requests.
///
/// Applications **must set their own** identity and contact URL in request
/// headers, following their provider's usage policy. Browsers control the
/// `User-Agent` header themselves; this default is for native transports.
pub const DEFAULT_RASTER_TILE_USER_AGENT: &str = concat!(
    "rustial/",
    env!("CARGO_PKG_VERSION"),
    " (+https://github.com/federicomarcantognini/rustial)"
);

/// Renderer-agnostic configuration for a pooled HTTP raster tile source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PooledRasterTileSourceConfig {
    /// URL template with `{z}`, `{x}`, and `{y}` placeholders.
    pub url_template: String,
    /// Provider attribution (potentially HTML). Hosts must display required
    /// credits; the engine does not render a user interface.
    pub attribution: Option<String>,
    /// Default request headers applied to every outgoing HTTP request.
    pub headers: Vec<(String, String)>,
    /// Minimum zoom level supported by the source.
    pub source_min_zoom: u8,
    /// Maximum zoom level supported by the source.
    pub source_max_zoom: u8,
    /// Maximum number of concurrent in-flight requests.
    pub max_concurrent: usize,
    /// Maximum retained tile count / visible budget for the layer using this source.
    pub max_cached: usize,
}

impl Default for PooledRasterTileSourceConfig {
    fn default() -> Self {
        Self {
            url_template: DEFAULT_RASTER_TILE_URL.into(),
            attribution: Some("Natural Earth | OpenFreeMap".into()),
            headers: vec![("User-Agent".into(), DEFAULT_RASTER_TILE_USER_AGENT.into())],
            source_min_zoom: 0,
            source_max_zoom: 6,
            // Conservative concurrency to limit GPU upload pressure and
            // network-stack contention on desktops.
            max_concurrent: 12,
            // Sized to comfortably exceed the default visible-tile budget
            // of 256 with sufficient headroom for ancestor/horizon fallback
            // tiles.
            max_cached: 512,
        }
    }
} // Close the Default implementation here

impl PooledRasterTileSourceConfig {
    /// Resolve explicit style options over fetched TileJSON and construct the
    /// raster source configuration in one step. The host still owns HTTP and UI.
    #[cfg(feature = "style-json")]
    pub fn from_style_source(
        source: &crate::style::style_json::StyleSpecSource,
        fetched: Option<&crate::TileJson>,
    ) -> Result<Self, crate::TileJsonError> {
        Self::from_tilejson(&source.tilejson_metadata(fetched)?)
    }

    /// Configure the first raster URL, source zoom range and attribution from
    /// TileJSON. Other fields keep their defaults.
    ///
    /// TMS templates are translated to the engine's `{-y}` placeholder.
    /// Empty templates and invalid zoom ranges are rejected.
    pub fn from_tilejson(metadata: &crate::TileJson) -> Result<Self, crate::TileJsonError> {
        let template = metadata
            .first_tile_url()
            .filter(|url| !url.trim().is_empty())
            .ok_or(crate::TileJsonError::MissingField("tiles"))?;
        if metadata.min_zoom > metadata.max_zoom || metadata.max_zoom > 30 {
            return Err(crate::TileJsonError::InvalidField {
                field: "maxzoom",
                reason: "expected minzoom <= maxzoom <= 30".into(),
            });
        }
        Ok(Self {
            url_template: match metadata.scheme {
                crate::TileScheme::Xyz => template.to_owned(),
                crate::TileScheme::Tms => template.replace("{y}", "{-y}"),
            },
            attribution: metadata.attribution.clone(),
            source_min_zoom: metadata.min_zoom,
            source_max_zoom: metadata.max_zoom,
            ..Self::default()
        })
    }
}

fn is_timeout_error(error: &str) -> bool {
    error.to_ascii_lowercase().contains("timeout")
}

fn parse_cache_control_max_age(value: &str) -> Option<u64> {
    for directive in value.split(',') {
        let directive = directive.trim();
        if let Some(rest) = directive.strip_prefix("max-age=") {
            if let Ok(seconds) = rest.trim_matches('"').parse::<u64>() {
                return Some(seconds);
            }
        }
    }
    None
}

fn parse_age_seconds(response: &HttpResponse) -> u64 {
    response
        .header("age")
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(0)
}

fn parse_http_freshness(response: &HttpResponse) -> TileFreshness {
    let now = SystemTime::now();
    let age = parse_age_seconds(response);

    let expires_at = response
        .header("cache-control")
        .and_then(parse_cache_control_max_age)
        .map(|max_age| max_age.saturating_sub(age))
        .map(Duration::from_secs)
        .and_then(|ttl| now.checked_add(ttl))
        .or_else(|| response.header("expires").and_then(parse_http_date));

    TileFreshness {
        expires_at,
        etag: response.header("etag").map(ToOwned::to_owned),
        last_modified: response.header("last-modified").map(ToOwned::to_owned),
    }
}

/// A [`TileSource`] that fetches tiles over HTTP with concurrency limiting
/// and viewport-center priority ordering via [`FetchPool`].
pub struct PooledTileSource {
    /// URL template with `{z}`, `{x}`, `{y}` placeholders.
    url_template: String,
    /// The underlying fetch pool that schedules HTTP requests.
    pool: FetchPool,
    /// Mapping from request URL to originating `TileId`.
    pending: Mutex<HashMap<String, TileId>>,
    /// Optional image decoder (PNG / JPEG / WebP -> RGBA8).
    decoder: Option<Box<dyn TileDecoder>>,
    /// Extra headers added to every outgoing request.
    default_headers: Vec<(String, String)>,
    /// Categorized source-side failure counters.
    failure_diagnostics: Mutex<TileSourceFailureDiagnostics>,
}

impl std::fmt::Debug for PooledTileSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PooledTileSource")
            .field("url_template", &self.url_template)
            .field("has_decoder", &self.decoder.is_some())
            .field("queued", &self.pool.queued_count())
            .field("in_flight", &self.pool.in_flight_count())
            .finish()
    }
}

impl PooledTileSource {
    /// Create a new pooled tile source without image decoding.
    ///
    /// Response bodies are assumed to be raw RGBA8 256x256 pixel data.
    /// For real tile providers use [`with_decoder`](Self::with_decoder).
    pub fn new(
        url_template: impl Into<String>,
        client: Box<dyn HttpClient>,
        max_concurrent: usize,
    ) -> Self {
        Self {
            url_template: url_template.into(),
            pool: FetchPool::new(client, max_concurrent),
            pending: Mutex::new(HashMap::new()),
            decoder: None,
            default_headers: Vec::new(),
            failure_diagnostics: Mutex::new(TileSourceFailureDiagnostics::default()),
        }
    }

    /// Create a new pooled tile source with a [`TileDecoder`].
    pub fn with_decoder(
        url_template: impl Into<String>,
        client: Box<dyn HttpClient>,
        max_concurrent: usize,
        decoder: Box<dyn TileDecoder>,
    ) -> Self {
        Self {
            url_template: url_template.into(),
            pool: FetchPool::new(client, max_concurrent),
            pending: Mutex::new(HashMap::new()),
            decoder: Some(decoder),
            default_headers: Vec::new(),
            failure_diagnostics: Mutex::new(TileSourceFailureDiagnostics::default()),
        }
    }

    /// Add a default header that will be sent with every tile request.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.default_headers.push((name.into(), value.into()));
        self
    }

    /// Expand the URL template for a given tile ID.
    fn tile_url(&self, id: &TileId) -> String {
        self.url_template
            .replace("{z}", &id.zoom.to_string())
            .replace("{x}", &id.x.to_string())
            .replace("{y}", &id.y.to_string())
            .replace(
                "{-y}",
                &((1_u64 << id.zoom) - 1 - u64::from(id.y)).to_string(),
            )
    }

    /// Compute a priority score for a tile.
    ///
    /// Lower zoom tiles are higher priority (loaded first as fallbacks).
    /// Within the same zoom, tiles are equal priority (the pool's
    /// insertion order breaks ties).
    fn tile_priority(id: &TileId) -> f64 {
        id.zoom as f64
    }
}

impl TileSource for PooledTileSource {
    fn request(&self, id: TileId) {
        let url = self.tile_url(&id);

        if let Ok(mut pending) = self.pending.lock() {
            pending.insert(url.clone(), id);
        }

        let mut request = crate::HttpRequest::get(&url);
        for (name, value) in &self.default_headers {
            request = request.with_header(name.clone(), value.clone());
        }

        if !self.pool.enqueue(request, Self::tile_priority(&id)) {
            // Queue admission failure is terminal for this attempt. Remove the
            // pending marker so the tile can be requested again on a later update.
            if let Ok(mut pending) = self.pending.lock() {
                pending.remove(&url);
            }
        }
        self.pool.flush();
    }

    fn request_many(&self, ids: &[TileId]) {
        if ids.is_empty() {
            return;
        }

        // Build every request and register its pending URL -> TileId
        // mapping under a single `pending` lock, then release the lock
        // *before* touching the fetch pool to preserve the
        // `pending` -> `queue` lock ordering used by `poll` (which takes
        // `queue` first, then `pending`) and avoid a lock-order inversion.
        let mut prepared = Vec::with_capacity(ids.len());
        {
            let mut pending = match self.pending.lock() {
                Ok(pending) => pending,
                Err(_) => return,
            };
            for &id in ids {
                let url = self.tile_url(&id);
                pending.insert(url.clone(), id);

                let mut request = crate::HttpRequest::get(&url);
                for (name, value) in &self.default_headers {
                    request = request.with_header(name.clone(), value.clone());
                }
                prepared.push((request, Self::tile_priority(&id)));
            }
        }

        // Enqueue the whole frame's worth of tiles so the priority heap can
        // order them, then dispatch with a *single* flush. Flushing once per
        // batch (instead of once per request) keeps the contended pool
        // mutexes off the engine-update thread's hot path.
        for (request, priority) in prepared {
            let url = request.url.clone();
            if !self.pool.enqueue(request, priority) {
                // No queued work was evicted. This tile remains retryable:
                // clear only its pending marker and leave other admissions intact.
                if let Ok(mut pending) = self.pending.lock() {
                    pending.remove(&url);
                }
            }
        }
        self.pool.flush();
    }

    fn request_revalidate(&self, id: TileId, hint: crate::tiles::tile_source::RevalidationHint) {
        let url = self.tile_url(&id);

        if let Ok(mut pending) = self.pending.lock() {
            pending.insert(url.clone(), id);
        }

        let mut request = crate::HttpRequest::get(&url);
        for (name, value) in &self.default_headers {
            request = request.with_header(name.clone(), value.clone());
        }
        if let Some(etag) = &hint.etag {
            request = request.with_header("If-None-Match", etag.clone());
        }
        if let Some(last_modified) = &hint.last_modified {
            request = request.with_header("If-Modified-Since", last_modified.clone());
        }

        if !self.pool.enqueue(request, Self::tile_priority(&id)) {
            if let Ok(mut pending) = self.pending.lock() {
                pending.remove(&url);
            }
        }
        self.pool.flush();
    }

    fn request_revalidate_many(
        &self,
        ids: &[(TileId, crate::tiles::tile_source::RevalidationHint)],
    ) {
        if ids.is_empty() {
            return;
        }

        let mut prepared = Vec::with_capacity(ids.len());
        {
            let mut pending = match self.pending.lock() {
                Ok(pending) => pending,
                Err(_) => return,
            };
            for (id, hint) in ids {
                let url = self.tile_url(id);
                pending.insert(url.clone(), *id);

                let mut request = crate::HttpRequest::get(&url);
                for (name, value) in &self.default_headers {
                    request = request.with_header(name.clone(), value.clone());
                }
                if let Some(etag) = &hint.etag {
                    request = request.with_header("If-None-Match", etag.clone());
                }
                if let Some(last_modified) = &hint.last_modified {
                    request = request.with_header("If-Modified-Since", last_modified.clone());
                }
                prepared.push((request, Self::tile_priority(id)));
            }
        }

        for (request, priority) in prepared {
            let url = request.url.clone();
            if !self.pool.enqueue(request, priority) {
                if let Ok(mut pending) = self.pending.lock() {
                    pending.remove(&url);
                }
            }
        }
        self.pool.flush();
    }

    fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
        let responses = self.pool.poll();
        if responses.is_empty() {
            return Vec::new();
        }

        let mut pending = match self.pending.lock() {
            Ok(p) => p,
            Err(_) => return Vec::new(),
        };

        let mut results = Vec::with_capacity(responses.len());

        for (url, response) in responses {
            let tile_id = match pending.remove(&url) {
                Some(id) => id,
                None => {
                    if let Ok(mut diagnostics) = self.failure_diagnostics.lock() {
                        diagnostics.ignored_completed_responses += 1;
                    }
                    continue;
                }
            };

            match response {
                Ok(resp) if resp.status == 304 => {
                    let freshness = parse_http_freshness(&resp);
                    results.push((tile_id, Ok(TileResponse::not_modified(freshness))));
                }
                Ok(resp) if resp.is_success() => {
                    let freshness = parse_http_freshness(&resp);
                    let tile_result = if let Some(pre) = resp.pre_decoded {
                        Ok(TileResponse {
                            data: TileData::Raster(pre),
                            freshness,
                            not_modified: false,
                        })
                    } else if let Some(ref decoder) = self.decoder {
                        decoder
                            .decode(&resp.body)
                            .map(TileData::Raster)
                            .map(|data| TileResponse {
                                data,
                                freshness,
                                not_modified: false,
                            })
                    } else {
                        Ok(TileResponse {
                            data: TileData::Raster(DecodedImage::new(
                                256,
                                256,
                                Arc::new(resp.body),
                            )),
                            freshness,
                            not_modified: false,
                        })
                    };
                    if tile_result.is_err() {
                        if let Ok(mut diagnostics) = self.failure_diagnostics.lock() {
                            diagnostics.decode_failures += 1;
                        }
                    }
                    results.push((tile_id, tile_result));
                }
                Ok(resp) if resp.status == 404 => {
                    if let Ok(mut diagnostics) = self.failure_diagnostics.lock() {
                        diagnostics.not_found_failures += 1;
                    }
                    results.push((tile_id, Err(TileError::NotFound(tile_id))));
                }
                Ok(resp) => {
                    if let Ok(mut diagnostics) = self.failure_diagnostics.lock() {
                        diagnostics.http_status_failures += 1;
                    }
                    results.push((
                        tile_id,
                        Err(TileError::Network(format!("HTTP {}", resp.status))),
                    ));
                }
                Err(err) => {
                    if let Ok(mut diagnostics) = self.failure_diagnostics.lock() {
                        diagnostics.transport_failures += 1;
                        if is_timeout_error(&err) {
                            diagnostics.timeout_failures += 1;
                        }
                    }
                    results.push((tile_id, Err(TileError::Network(err))));
                }
            }
        }

        results
    }

    fn cancel(&self, id: TileId) {
        let url = self.tile_url(&id);
        let removed = if let Ok(mut pending) = self.pending.lock() {
            pending.remove(&url).is_some()
        } else {
            false
        };
        if removed {
            if let Ok(mut diagnostics) = self.failure_diagnostics.lock() {
                diagnostics.forced_cancellations += 1;
            }
        }
        self.pool.force_cancel(&url);
    }

    fn cancel_many(&self, ids: &[TileId]) {
        if ids.is_empty() {
            return;
        }

        let urls: Vec<String> = ids.iter().map(|id| self.tile_url(id)).collect();
        let mut removed = 0u64;
        if let Ok(mut pending) = self.pending.lock() {
            for url in &urls {
                if pending.remove(url).is_some() {
                    removed += 1;
                }
            }
        }
        if removed > 0 {
            if let Ok(mut diagnostics) = self.failure_diagnostics.lock() {
                diagnostics.forced_cancellations += removed;
            }
        }
        self.pool.force_cancel_many(&urls);
    }

    fn diagnostics(&self) -> Option<TileSourceDiagnostics> {
        let failure_diagnostics = self
            .failure_diagnostics
            .lock()
            .map(|diagnostics| diagnostics.clone())
            .unwrap_or_default();
        Some(TileSourceDiagnostics {
            queued_requests: self.pool.queued_count(),
            in_flight_requests: self.pool.in_flight_count(),
            known_requests: self.pool.known_count(),
            cancelled_in_flight_requests: self.pool.cancelled_in_flight_count(),
            max_concurrent_requests: self.pool.max_concurrent(),
            pending_decode_tasks: 0,
            failure_diagnostics,
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn tilejson_config_preserves_attribution_and_source_range() {
        let metadata = crate::TileJson {
            tiles: vec!["https://example.org/{z}/{x}/{y}.png".into()],
            attribution: Some("<a href=\"https://example.org\">Provider</a>".into()),
            min_zoom: 2,
            max_zoom: 16,
            ..Default::default()
        };
        let config = super::PooledRasterTileSourceConfig::from_tilejson(&metadata).unwrap();
        assert_eq!(config.url_template, metadata.tiles[0]);
        assert_eq!(config.attribution, metadata.attribution);
        assert_eq!((config.source_min_zoom, config.source_max_zoom), (2, 16));
        let config = super::PooledRasterTileSourceConfig::from_tilejson(&crate::TileJson {
            attribution: None,
            ..metadata
        })
        .unwrap();
        assert_eq!(config.attribution, None);
    }

    #[test]
    fn tilejson_config_rejects_missing_url_and_bad_range() {
        assert!(
            super::PooledRasterTileSourceConfig::from_tilejson(&crate::TileJson::default())
                .is_err()
        );
        let mut metadata = crate::TileJson::with_tiles(vec![" ".into()]);
        assert!(super::PooledRasterTileSourceConfig::from_tilejson(&metadata).is_err());
        metadata.tiles = vec!["https://example.org/{z}/{x}/{y}".into()];
        metadata.min_zoom = 12;
        metadata.max_zoom = 8;
        assert!(super::PooledRasterTileSourceConfig::from_tilejson(&metadata).is_err());
    }

    #[test]
    fn tilejson_tms_template_is_expanded_by_engine() {
        let metadata = crate::TileJson {
            tiles: vec!["https://example.org/{z}/{x}/{y}.png".into()],
            scheme: crate::TileScheme::Tms,
            ..Default::default()
        };
        let config = super::PooledRasterTileSourceConfig::from_tilejson(&metadata).unwrap();
        let source =
            super::PooledTileSource::new(config.url_template, Box::new(InstantMock::new()), 1);
        assert_eq!(
            source.tile_url(&crate::TileId::new(2, 1, 0)),
            "https://example.org/2/1/3.png"
        );
        assert_eq!(
            source.tile_url(&crate::TileId::new(0, 0, 0)),
            "https://example.org/0/0/0.png"
        );
    }

    use super::*;
    use crate::io::{HttpRequest as Req, HttpResponse};
    use std::sync::Mutex as StdMutex;

    struct FailingDecoder;

    impl TileDecoder for FailingDecoder {
        fn decode(&self, _bytes: &[u8]) -> Result<DecodedImage, TileError> {
            Err(TileError::Decode("bad image".into()))
        }
    }

    struct InstantMock {
        sent: StdMutex<Vec<String>>,
    }

    impl InstantMock {
        fn new() -> Self {
            Self {
                sent: StdMutex::new(Vec::new()),
            }
        }
    }

    impl HttpClient for InstantMock {
        fn send(&self, request: Req) {
            self.sent.lock().unwrap().push(request.url);
        }

        fn poll(&self) -> Vec<(String, Result<HttpResponse, String>)> {
            let sent = std::mem::take(&mut *self.sent.lock().unwrap());
            sent.into_iter()
                .map(|url| {
                    (
                        url,
                        Ok(HttpResponse {
                            status: 200,
                            body: vec![0u8; 256 * 256 * 4],
                            headers: vec![("Cache-Control".into(), "max-age=30".into())],
                            pre_decoded: None,
                        }),
                    )
                })
                .collect()
        }
    }

    #[test]
    fn request_and_poll_cycle() {
        let source = PooledTileSource::new(
            "https://example.com/{z}/{x}/{y}.png",
            Box::new(InstantMock::new()),
            4,
        );

        source.request(TileId::new(5, 10, 20));
        let results = source.poll();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, TileId::new(5, 10, 20));
        assert!(results[0].1.is_ok());
        assert!(results[0]
            .1
            .as_ref()
            .unwrap()
            .freshness
            .expires_at
            .is_some());
    }

    #[test]
    fn cancel_removes_pending() {
        let source = PooledTileSource::new(
            "https://example.com/{z}/{x}/{y}.png",
            Box::new(InstantMock::new()),
            4,
        );

        source.request(TileId::new(0, 0, 0));
        source.cancel(TileId::new(0, 0, 0));

        let results = source.poll();
        // The HTTP mock still returns a response, but we removed the
        // pending entry so the result is discarded.
        assert!(results.is_empty());
    }

    #[test]
    fn queue_overflow_removes_tile_pending_marker() {
        let mut source = PooledTileSource::new(
            "https://example.com/{z}/{x}/{y}.png",
            Box::new(InstantMock::new()),
            1,
        );
        source.pool = FetchPool::new_bounded(Box::new(InstantMock::new()), 1, 0);

        source.request(TileId::new(5, 10, 20));
        assert!(source.pending.lock().unwrap().is_empty());
        assert_eq!(source.pool.queued_count(), 0);
    }

    #[test]
    fn debug_impl() {
        let source = PooledTileSource::new(
            "https://example.com/{z}/{x}/{y}.png",
            Box::new(InstantMock::new()),
            4,
        );
        let dbg = format!("{source:?}");
        assert!(dbg.contains("PooledTileSource"));
    }

    #[test]
    fn default_config_has_shared_raster_defaults() {
        let config = PooledRasterTileSourceConfig::default();
        assert_eq!(config.url_template, DEFAULT_RASTER_TILE_URL);
        assert_eq!(config.source_min_zoom, 0);
        assert_eq!(config.source_max_zoom, 6);
        assert_eq!(config.max_concurrent, 12);
        assert_eq!(config.max_cached, 512);
        assert_eq!(config.headers.len(), 1);
        assert_eq!(config.headers[0].0, "User-Agent");
    }

    struct QueueClient {
        sent: StdMutex<Vec<String>>,
        responses: StdMutex<Vec<(String, Result<HttpResponse, String>)>>,
    }

    impl QueueClient {
        fn new() -> Self {
            Self {
                sent: StdMutex::new(Vec::new()),
                responses: StdMutex::new(Vec::new()),
            }
        }

        fn queue_response(&self, url: String, status: u16, body: Vec<u8>) {
            self.responses.lock().unwrap().push((
                url,
                Ok(HttpResponse {
                    status,
                    body,
                    headers: Vec::new(),
                    pre_decoded: None,
                }),
            ));
        }

        fn queue_error(&self, url: String, error: &str) {
            self.responses
                .lock()
                .unwrap()
                .push((url, Err(error.to_string())));
        }
    }

    impl HttpClient for Arc<QueueClient> {
        fn send(&self, request: Req) {
            self.sent.lock().unwrap().push(request.url);
        }

        fn poll(&self) -> Vec<(String, Result<HttpResponse, String>)> {
            std::mem::take(&mut *self.responses.lock().unwrap())
        }
    }

    #[test]
    fn diagnostics_count_categorized_failures() {
        let client = Arc::new(QueueClient::new());
        let source = PooledTileSource::with_decoder(
            "https://example.com/{z}/{x}/{y}.png",
            Box::new(client.clone()),
            4,
            Box::new(FailingDecoder),
        );

        let decode_tile = TileId::new(3, 0, 0);
        let timeout_tile = TileId::new(3, 0, 1);
        let status_tile = TileId::new(3, 0, 2);
        let not_found_tile = TileId::new(3, 0, 3);
        let cancelled_tile = TileId::new(3, 0, 4);

        for tile_id in [
            decode_tile,
            timeout_tile,
            status_tile,
            not_found_tile,
            cancelled_tile,
        ] {
            source.request(tile_id);
        }

        client.queue_response(source.tile_url(&decode_tile), 200, vec![1, 2, 3]);
        client.queue_error(source.tile_url(&timeout_tile), "request timeout");
        client.queue_response(source.tile_url(&status_tile), 500, Vec::new());
        client.queue_response(source.tile_url(&not_found_tile), 404, Vec::new());

        source.cancel(cancelled_tile);
        client.queue_response(source.tile_url(&cancelled_tile), 200, vec![0; 4]);

        let _ = source.poll();
        let diagnostics = source.diagnostics().expect("pooled source diagnostics");

        assert_eq!(diagnostics.failure_diagnostics.decode_failures, 1);
        assert_eq!(diagnostics.failure_diagnostics.transport_failures, 1);
        assert_eq!(diagnostics.failure_diagnostics.timeout_failures, 1);
        assert_eq!(diagnostics.failure_diagnostics.http_status_failures, 1);
        assert_eq!(diagnostics.failure_diagnostics.not_found_failures, 1);
        assert_eq!(diagnostics.failure_diagnostics.forced_cancellations, 1);
        assert_eq!(
            diagnostics.failure_diagnostics.ignored_completed_responses,
            1
        );
    }
}
