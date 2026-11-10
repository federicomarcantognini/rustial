// ---------------------------------------------------------------------------
//! # Built-in HTTP tile-layer wiring
//!
//! This module (behind the `http-tiles` feature flag) now wires Bevy's built-in
//! HTTP raster source path into an **engine-owned** [`TileLayer`](rustial_engine::TileLayer)
//! instead of maintaining a renderer-side mirror fetch/cache loop.
//!
//! ## Architecture
//!
//! ```text
//! Bevy plugin startup
//!   -> init_http_client()
//!   -> setup_engine_http_tile_layer()
//!        -> BevyHttpClient implements rustial_engine::HttpClient
//!        -> PooledTileSource
//!        -> TileLayer::new_with_selection_config(...)
//!        -> MapState::push_layer(...)
//!
//! MapState::update()
//!   -> TileLayer::update_with_view(...)
//!   -> TileManager::poll/request/cache/fallback/overzoom
//!   -> MapState.visible_tiles
//!
//! Bevy renderer
//!   -> sync_tiles
//!   -> upload_textures
//! ```
//!
//! ## Why this path exists
//!
//! The previous Bevy helper computed desired tiles separately from the engine,
//! fetched them with renderer-local logic, then pushed a synthetic visible-tile
//! list back into [`MapState`](crate::plugin::MapStateResource). That caused
//! divergence from the WGPU path and bypassed engine policies such as source
//! zoom clamping and overzoom fallback.
//!
//! The current design keeps:
//!
//! - tile selection in `rustial-engine`
//! - source zoom limits in `TileSelectionConfig`
//! - parent fallback and overzoom in `TileManager`
//! - renderer parity between Bevy and WGPU
//!
//! ## Runtime bridging
//!
//! `reqwest` still requires a tokio runtime.  This module therefore creates a
//! dedicated tokio runtime at startup and exposes a small adapter
//! ([`BevyHttpClient`]) that satisfies the engine's [`HttpClient`] trait.
//! Completed responses are returned through an internal shared queue and picked
//! up by the engine when `TileManager::poll()` runs during `MapState::update()`.
// ---------------------------------------------------------------------------

use crate::plugin::MapStateResource;
use crate::systems::texture_upload::{UploadedHillshadeTextures, UploadedTileTextures};
use bevy::prelude::*;
use rustial_engine::{
    DecodedImage, FlatTileSelectionConfig, HttpClient, HttpRequest, HttpResponse,
    PooledRasterTileSourceConfig, PooledTileSource, SharedHttpClient, TileDecoder, TileLayer,
    TileSelectionConfig,
};
use std::sync::{Arc, Mutex};

const DEFAULT_TIMEOUT_SECS: u64 = 10;
const BUILTIN_TILE_LAYER_NAME: &str = "__rustial_builtin_http_tiles";

/// Configuration for the built-in Bevy HTTP raster-tile integration.
///
/// This resource controls how the Bevy plugin creates the engine-owned
/// built-in [`TileLayer`](rustial_engine::TileLayer) when the `http-tiles`
/// feature is enabled.
#[derive(Resource, Clone, Debug)]
pub struct TileFetchConfig {
    /// URL template with `{z}`, `{x}`, and `{y}` placeholders.
    pub url_template: String,
    /// HTTP `User-Agent` header sent with every request.
    pub user_agent: String,
    /// Minimum zoom level supported by the tile source.
    pub source_min_zoom: u8,
    /// Maximum zoom level supported by the tile source.
    ///
    /// Requests are clamped to this zoom and higher camera zoom levels are
    /// rendered as overzoomed display tiles backed by the clamped source tiles.
    pub source_max_zoom: u8,
    /// Maximum number of concurrent in-flight HTTP requests.
    pub max_concurrent: usize,
    /// Maximum number of new tile requests issued from one engine update.
    ///
    /// This is intentionally separate from [`Self::max_concurrent`]: the
    /// fetch pool can keep many HTTP requests in flight, but issuing too many
    /// new requests from a single frame creates visible engine-update stalls.
    pub max_requests_per_frame: usize,
    /// Cache capacity — sized for working-set retention across frames.
    ///
    /// See `docs/fix.md` §10 for the cache vs. draw-budget split.
    pub max_cached: usize,
    /// Hard cap on tiles emitted (rendered) per frame.
    ///
    /// Sized for GPU draw cost rather than cache retention.  Defaults to
    /// [`DEFAULT_HTTP_TILE_VISIBLE_BUDGET`].  When the candidate set exceeds this value, the
    /// engine keeps the largest-on-screen tiles and drops the tail
    /// (covered by parent fallback).  See `docs/fix.md` §10.
    pub max_visible_per_frame: usize,
}

#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BuiltinTileSourceKey {
    url_template: String,
    source_min_zoom: u8,
    source_max_zoom: u8,
}

impl From<&TileFetchConfig> for BuiltinTileSourceKey {
    fn from(value: &TileFetchConfig) -> Self {
        Self {
            url_template: value.url_template.clone(),
            source_min_zoom: value.source_min_zoom,
            source_max_zoom: value.source_max_zoom,
        }
    }
}

const DEFAULT_HTTP_TILE_MAX_CONCURRENT: usize = 24;
const DEFAULT_HTTP_TILE_MAX_REQUESTS_PER_FRAME: usize = 8;
const DEFAULT_HTTP_TILE_CACHE_CAPACITY: usize = 2_048;
const DEFAULT_HTTP_TILE_VISIBLE_BUDGET: usize = 128;

impl From<&TileFetchConfig> for PooledRasterTileSourceConfig {
    fn from(value: &TileFetchConfig) -> Self {
        Self {
            url_template: value.url_template.clone(),
            headers: vec![("User-Agent".into(), value.user_agent.clone())],
            source_min_zoom: value.source_min_zoom,
            source_max_zoom: value.source_max_zoom,
            max_concurrent: value.max_concurrent,
            max_cached: value.max_cached,
        }
    }
}

impl Default for TileFetchConfig {
    fn default() -> Self {
        let shared = PooledRasterTileSourceConfig::default();
        let user_agent = shared
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("User-Agent"))
            .map(|(_, value)| value.clone())
            .unwrap_or_default();

        Self {
            url_template: shared.url_template,
            user_agent,
            source_min_zoom: shared.source_min_zoom,
            source_max_zoom: shared.source_max_zoom,
            max_concurrent: DEFAULT_HTTP_TILE_MAX_CONCURRENT,
            max_requests_per_frame: DEFAULT_HTTP_TILE_MAX_REQUESTS_PER_FRAME,
            max_cached: DEFAULT_HTTP_TILE_CACHE_CAPACITY,
            max_visible_per_frame: DEFAULT_HTTP_TILE_VISIBLE_BUDGET,
        }
    }
}

impl TileFetchConfig {
    /// Build a configuration tuned for a steep-pitch horizon view.
    ///
    /// Horizon-style views union near-field, horizon-fill and ancestor
    /// fallback selections and therefore need significantly more cache
    /// headroom than the raw visible-tile count.  See `docs/fix.md` §7.
    ///
    /// `max_visible_per_frame` is sized to the requested visible-tile
    /// count so the GPU draw cost stays bounded even when the cache
    /// retains many more tiles for fast pan/zoom recovery.
    pub fn for_horizon_view(expected_visible_tiles: usize) -> Self {
        let max_cached =
            rustial_engine::recommended_min_cache_capacity(expected_visible_tiles, 0.85).max(256);
        let max_concurrent = DEFAULT_HTTP_TILE_MAX_CONCURRENT;
        let max_requests_per_frame = DEFAULT_HTTP_TILE_MAX_REQUESTS_PER_FRAME;
        let max_visible_per_frame = expected_visible_tiles.max(64);
        Self {
            max_concurrent,
            max_requests_per_frame,
            max_cached,
            max_visible_per_frame,
            ..Self::default()
        }
    }

    /// Build a configuration tuned for an overhead (low-pitch) view.
    ///
    /// Overhead views have no horizon expansion so the cache only needs
    /// modest headroom over the visible-tile count.  See `docs/fix.md` §7.
    pub fn for_overhead_view(expected_visible_tiles: usize) -> Self {
        let max_cached =
            rustial_engine::recommended_min_cache_capacity(expected_visible_tiles, 0.3).max(128);
        let max_concurrent = DEFAULT_HTTP_TILE_MAX_CONCURRENT / 2;
        let max_requests_per_frame = (DEFAULT_HTTP_TILE_MAX_REQUESTS_PER_FRAME / 2).max(1);
        let max_visible_per_frame = expected_visible_tiles.max(32);
        Self {
            max_concurrent,
            max_requests_per_frame,
            max_cached,
            max_visible_per_frame,
            ..Self::default()
        }
    }

    /// Build a horizon-view configuration sized to a specific viewport.
    ///
    /// Picks `expected_visible_tiles` from the engine's recommendation
    /// for the given viewport pixel dimensions (assuming a 192px
    /// target tile size and a 1.6x horizon-fill factor), then defers to
    /// [`Self::for_horizon_view`].  See `docs/fix.md` §11.
    pub fn for_horizon_viewport(viewport_width_px: u32, viewport_height_px: u32) -> Self {
        let expected = rustial_engine::recommended_expected_visible_tiles(
            viewport_width_px,
            viewport_height_px,
            192.0,
            1.6,
        );
        Self::for_horizon_view(expected)
    }

    /// Build an overhead-view configuration sized to a specific viewport.
    ///
    /// Uses a 1.0x fill factor since overhead views have no horizon
    /// expansion.  See `docs/fix.md` §11.
    pub fn for_overhead_viewport(viewport_width_px: u32, viewport_height_px: u32) -> Self {
        let expected = rustial_engine::recommended_expected_visible_tiles(
            viewport_width_px,
            viewport_height_px,
            192.0,
            1.0,
        );
        Self::for_overhead_view(expected)
    }
}

#[derive(Resource)]
pub(crate) struct TokioRuntime(pub Arc<tokio::runtime::Runtime>);

#[derive(Resource, Clone)]
pub(crate) struct SharedReqwestClient(pub Arc<reqwest::Client>);

#[derive(Resource, Default)]
#[allow(clippy::type_complexity)]
pub(crate) struct BevyHttpClientState {
    completed: Arc<Mutex<Vec<(String, Result<HttpResponse, String>)>>>,
}

/// Shared, deduplicating HTTP client resource.
///
/// Wraps the Bevy HTTP transport in a [`SharedHttpClient`] so that
/// multiple tile sources (raster, vector, terrain) issuing requests
/// for the same URL share a single network round-trip.  Clones of
/// this resource can be passed to source factories.
#[derive(Resource, Clone)]
pub struct SharedHttpClientResource(pub SharedHttpClient);

#[derive(Clone)]
#[allow(clippy::type_complexity)]
struct BevyHttpClient {
    client: Arc<reqwest::Client>,
    runtime: Arc<tokio::runtime::Runtime>,
    completed: Arc<Mutex<Vec<(String, Result<HttpResponse, String>)>>>,
}

impl HttpClient for BevyHttpClient {
    fn send(&self, request: HttpRequest) {
        let client = Arc::clone(&self.client);
        let completed = Arc::clone(&self.completed);
        let method = request.method.clone();
        let url = request.url.clone();
        let headers = request.headers.clone();

        self.runtime.spawn(async move {
            let mut result = fetch_http_response(client.as_ref(), &method, &url, &headers).await;

            // Pre-decode image responses on the tokio blocking pool so the
            // engine main thread does not pay PNG/JPEG/WebP decode cost
            // when many tiles complete in the same frame.  Decode runs
            // on a worker thread; the engine sees `pre_decoded = Some(..)`
            // and skips its `TileDecoder` invocation entirely.
            if let Ok(resp) = result.as_mut() {
                if resp.is_success() && is_image_response(resp) {
                    let body = std::mem::take(&mut resp.body);
                    let decode = tokio::task::spawn_blocking(move || {
                        let img = image::load_from_memory(&body)
                            .map_err(|e| e.to_string())?
                            .to_rgba8();
                        let (w, h) = (img.width(), img.height());
                        let data: std::sync::Arc<Vec<u8>> = img.into_raw().into();
                        // Build the full mip pyramid here, on the tokio
                        // blocking pool, so the renderer main thread never
                        // pays the per-pixel sRGB->linear downsample when a
                        // tile burst (e.g. a fly-to landing) completes in one
                        // frame.  On the rare build error we fall through with
                        // `None`; the upload path will regenerate on demand.
                        let mip_chain = DecodedImage::new(w, h, std::sync::Arc::clone(&data))
                            .build_mip_chain_rgba8()
                            .ok()
                            .map(std::sync::Arc::new);
                        Ok::<_, String>((body, w, h, data, mip_chain))
                    })
                    .await;
                    match decode {
                        Ok(Ok((body, w, h, data, mip_chain))) => {
                            resp.body = body;
                            let mut decoded = DecodedImage::new(w, h, data);
                            decoded.mip_chain = mip_chain;
                            resp.pre_decoded = Some(decoded);
                        }
                        Ok(Err(_decode_err)) => {
                            // Leave body empty and pre_decoded None;
                            // engine's decoder path will surface the
                            // failure to the tile manager.
                        }
                        Err(_join_err) => {
                            // spawn_blocking panicked; nothing to do.
                        }
                    }
                }
            }

            if let Ok(mut out) = completed.lock() {
                out.push((url, result));
            }
        });
    }

    fn poll(&self) -> Vec<(String, Result<HttpResponse, String>)> {
        if let Ok(mut out) = self.completed.lock() {
            std::mem::take(&mut *out)
        } else {
            Vec::new()
        }
    }
}

/// Best-effort detection of an image response so we only pre-decode
/// raster tiles, not vector / terrain / JSON payloads.
fn is_image_response(resp: &HttpResponse) -> bool {
    if let Some(ct) = resp.header("content-type") {
        if ct.starts_with("image/") {
            return true;
        }
        // Some CDNs return text/plain or application/octet-stream for
        // image tiles; fall through to magic-byte sniff.
    }
    let b = resp.body.as_slice();
    // PNG, JPEG, WebP, GIF magic bytes.
    (b.len() >= 8 && &b[0..8] == b"\x89PNG\r\n\x1a\n")
        || (b.len() >= 3 && &b[0..3] == b"\xFF\xD8\xFF")
        || (b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP")
        || (b.len() >= 6 && (&b[0..6] == b"GIF87a" || &b[0..6] == b"GIF89a"))
}

struct BevyImageTileDecoder;

impl TileDecoder for BevyImageTileDecoder {
    fn decode(&self, bytes: &[u8]) -> Result<DecodedImage, rustial_engine::TileError> {
        match image::load_from_memory(bytes) {
            Ok(img) => {
                let decoded = img.to_rgba8();
                Ok(DecodedImage::new(
                    decoded.width(),
                    decoded.height(),
                    decoded.into_raw().into(),
                ))
            }
            Err(err) => Err(rustial_engine::TileError::Decode(err.to_string())),
        }
    }
}

/// Build the shared reqwest client and dedicated tokio runtime used by the
/// built-in engine-owned HTTP tile layer.
pub(crate) fn init_http_client(mut commands: Commands) {
    // Size the tokio worker pool against available cores so reqwest can
    // drive TLS handshakes, HTTP/2 streams, and the per-response
    // `spawn_blocking` image-decode pool across multiple threads.
    //
    // Defaults to `min(4, num_cpus)` -- enough to saturate typical home
    // network upload windows without contending with the Bevy render
    // thread on CPU-bound systems.  Overridable via the
    // `RUSTIAL_TILE_RUNTIME_THREADS` environment variable.
    let cpu = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let workers = std::env::var("RUSTIAL_TILE_RUNTIME_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| cpu.clamp(2, 4));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .thread_name("rustial-tile-io")
        // Cap the `spawn_blocking` thread pool used for image decode +
        // mip-chain construction.  A sudden tile-burst (e.g. fly_to
        // landing) completes dozens of tiles in one frame; left
        // unbounded this spawns one CPU-bound decode thread per tile and
        // saturates *every* core, descheduling the latency-critical Bevy
        // render/main threads for tens of milliseconds (the "engine
        // update over budget" spikes).  Size the pool to leave at least
        // two cores for the render loop; decode throughput beyond a
        // handful of threads is network-bound anyway.  Overridable via
        // `RUSTIAL_TILE_DECODE_THREADS`.
        .max_blocking_threads(
            std::env::var("RUSTIAL_TILE_DECODE_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .unwrap_or_else(|| cpu.saturating_sub(2).clamp(1, 4)),
        )
        .enable_all()
        .build()
        .expect("failed to build tokio runtime for tile fetching");

    let client = rt.block_on(async {
        reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(DEFAULT_TIMEOUT_SECS))
            // Keep more idle connections warm per host so bursty tile
            // selection (post fly_to) does not pay TCP+TLS handshake on
            // every request.  With HTTP/2 a single connection multiplexes
            // many requests, but tile CDNs commonly fall back to HTTP/1.1
            // (e.g. cartocdn) where each in-flight request needs its own
            // socket.
            .pool_max_idle_per_host(32)
            // Keep idle connections alive for 90 s -- longer than a typical
            // pan/zoom interaction so cached sockets are reused across
            // sequential viewport changes.
            .pool_idle_timeout(std::time::Duration::from_secs(90))
            // Enable TCP keepalive so long-lived idle connections aren't
            // silently dropped by NATs/routers between viewport changes.
            .tcp_keepalive(std::time::Duration::from_secs(60))
            .build()
            .expect("failed to build HTTP client")
    });

    commands.insert_resource(TokioRuntime(Arc::new(rt)));
    commands.insert_resource(SharedReqwestClient(Arc::new(client)));
    commands.init_resource::<BevyHttpClientState>();

    // The SharedHttpClientResource is created lazily in
    // setup_engine_http_tile_layer once the BevyHttpClientState is
    // available, because it needs the completed-response queue.
}

/// Install the built-in engine-owned HTTP raster tile layer into `MapState`.
pub(crate) fn setup_engine_http_tile_layer(
    mut commands: Commands,
    mut state: ResMut<MapStateResource>,
    config: Res<TileFetchConfig>,
    rt: Option<Res<TokioRuntime>>,
    client: Option<Res<SharedReqwestClient>>,
    http_state: Option<Res<BevyHttpClientState>>,
) {
    let Some(rt) = rt else { return };
    let Some(client) = client else { return };
    let Some(http_state) = http_state else { return };

    let already_present = state
        .0
        .layers()
        .iter()
        .any(|layer| layer.name() == BUILTIN_TILE_LAYER_NAME);
    if already_present {
        return;
    }

    let shared = PooledRasterTileSourceConfig::from(&*config);

    let bevy_client = BevyHttpClient {
        client: Arc::clone(&client.0),
        runtime: Arc::clone(&rt.0),
        completed: Arc::clone(&http_state.completed),
    };

    // Wrap in a SharedHttpClient for cross-source request dedup.
    // Multiple tile sources cloning this handle will share a single
    // HTTP round-trip for identical URLs.
    let shared_client = SharedHttpClient::new(Box::new(bevy_client));
    commands.insert_resource(SharedHttpClientResource(shared_client.clone()));

    let mut source = PooledTileSource::with_decoder(
        shared.url_template.clone(),
        Box::new(shared_client),
        shared.max_concurrent,
        Box::new(BevyImageTileDecoder),
    );
    for (name, value) in &shared.headers {
        source = source.with_header(name.clone(), value.clone());
    }

    let visible_tile_budget = config.max_visible_per_frame.max(1);
    let max_requests_per_frame = config.max_requests_per_frame.max(1);
    let selection = TileSelectionConfig {
        // Per-frame selection budget. Cache retention is controlled by
        // `TileLayer::cache_capacity`; using cache capacity here makes
        // fly-to animations select hundreds of tiles and thrash uploads.
        visible_tile_budget,
        // Per-frame GPU draw budget — see `docs/fix.md` §10.
        max_visible_per_frame: visible_tile_budget,
        max_requests_per_frame,
        source_min_zoom: shared.source_min_zoom,
        source_max_zoom: shared.source_max_zoom,
        // Baked raster labels look badly misplaced when a very coarse
        // ancestor is stretched into a higher-zoom target. Keep parent
        // fallback to the immediate parent only; otherwise show the
        // background until the exact request completes.
        max_parent_fallback_depth: 1,
        // Enable child fallback so cached higher-zoom tiles can cover
        // lower-zoom targets during zoom-out animations, avoiding gaps
        // while the new tiles load.
        max_child_depth: 2,
        // Label-bearing raster basemaps need pitched footprint selection
        // for draw efficiency, plus a small same-zoom margin for pan
        // stability. Keep per-tile LOD disabled so baked labels never
        // mix source scales inside one frame; same-zoom min-area culling
        // may still drop tiny horizon tiles instead of drawing all of
        // them at steep pitch.
        flat_view: FlatTileSelectionConfig {
            footprint_tile_padding: 1,
            target_tile_pixel_size: 0.0,
            min_tile_pixel_area: FlatTileSelectionConfig::default().min_tile_pixel_area,
            max_horizon_distance_m: Some(f64::INFINITY),
            ..FlatTileSelectionConfig::default()
        },
        // Baked-label raster tiles should swap via fallback coverage, not
        // alpha-fade against the background or a different label scale.
        raster_fade_duration: 0.0,
        ..TileSelectionConfig::default()
    };

    state
        .0
        .push_layer(Box::new(TileLayer::new_with_selection_config(
            BUILTIN_TILE_LAYER_NAME,
            Box::new(source),
            shared.max_cached,
            selection,
        )));

    commands.insert_resource(BuiltinTileSourceKey::from(&*config));
}

/// Rebuild the built-in HTTP tile layer when transport/source fields change.
///
/// Runtime fields like viewport-sized cache budgets are updated in-place by
/// `auto_resize_builtin_tile_layer`; this path is only for source identity
/// changes such as URL template or source zoom limits.
pub(crate) fn reconfigure_engine_http_tile_layer_on_source_change(
    config: Res<TileFetchConfig>,
    mut state: ResMut<MapStateResource>,
    mut last_key: ResMut<BuiltinTileSourceKey>,
    shared_client: Option<Res<SharedHttpClientResource>>,
    mut uploaded_tiles: ResMut<UploadedTileTextures>,
    mut uploaded_hillshade: ResMut<UploadedHillshadeTextures>,
) {
    let new_key = BuiltinTileSourceKey::from(&*config);
    if *last_key == new_key {
        return;
    }
    let Some(shared_client) = shared_client else {
        return;
    };

    let Some(existing_index) = state.0.layers().index_of(BUILTIN_TILE_LAYER_NAME) else {
        *last_key = new_key;
        return;
    };

    let _ = state.0.layers_mut().remove(existing_index);

    let shared = PooledRasterTileSourceConfig::from(&*config);
    let mut source = PooledTileSource::with_decoder(
        shared.url_template.clone(),
        Box::new(shared_client.0.clone()),
        shared.max_concurrent,
        Box::new(BevyImageTileDecoder),
    );
    for (name, value) in &shared.headers {
        source = source.with_header(name.clone(), value.clone());
    }

    let visible_tile_budget = config.max_visible_per_frame.max(1);
    let max_requests_per_frame = config.max_requests_per_frame.max(1);
    let selection = TileSelectionConfig {
        visible_tile_budget,
        max_visible_per_frame: visible_tile_budget,
        max_requests_per_frame,
        source_min_zoom: shared.source_min_zoom,
        source_max_zoom: shared.source_max_zoom,
        max_parent_fallback_depth: 1,
        max_child_depth: 2,
        flat_view: FlatTileSelectionConfig {
            footprint_tile_padding: 1,
            target_tile_pixel_size: 0.0,
            min_tile_pixel_area: FlatTileSelectionConfig::default().min_tile_pixel_area,
            max_horizon_distance_m: Some(f64::INFINITY),
            ..FlatTileSelectionConfig::default()
        },
        raster_fade_duration: 0.0,
        ..TileSelectionConfig::default()
    };

    state.0.layers_mut().insert(
        existing_index,
        Box::new(TileLayer::new_with_selection_config(
            BUILTIN_TILE_LAYER_NAME,
            Box::new(source),
            shared.max_cached,
            selection,
        )),
    );

    // Force a clean visual handoff to the new source.  Without this,
    // exact-texture caches keyed only by TileId can reuse old-source
    // imagery for matching z/x/y coordinates.
    uploaded_tiles.clear_all();
    uploaded_hillshade.clear_all();
    state.0.set_visible_tiles(Vec::new());
    // Idle-gating skips tile selection while the camera is stationary, so a
    // theme swap would otherwise leave the map blank until the next camera
    // move. Force a one-shot reselection against the new source.
    state.0.request_tile_reselection();

    *last_key = new_key;
}

/// No-op hook retained in the Bevy schedule.
///
/// The engine now updates the built-in tile layer directly during
/// `MapState::update()`, so this system intentionally does nothing.
pub(crate) fn sync_builtin_tile_layer_visibility(_state: ResMut<MapStateResource>) {}

/// Per-resource state for `auto_resize_builtin_tile_layer`.
///
/// Stores the last viewport dimensions used to size the built-in tile
/// layer so we can apply a small hysteresis (>=10% change) and avoid
/// thrashing the cache during a live resize gesture, plus the last
/// pitch "class" (horizon vs. overhead) so a pitch change alone -- with
/// no accompanying resize -- also retunes the budget.  See `docs/fix.md`
/// §11.
#[derive(Resource, Default)]
pub(crate) struct AutoSizeTileBudgetState {
    last_width_px: u32,
    last_height_px: u32,
    last_pitch_is_horizon: Option<bool>,
}

/// Pitch (radians, absolute value) above which the horizon-view sizing
/// policy applies instead of the overhead-view policy.  Mirrors the
/// threshold used below when picking `for_horizon_viewport` /
/// `for_overhead_viewport`.
const AUTO_SIZE_PITCH_THRESHOLD_RAD: f64 = 0.4;

/// Re-apply [`TileFetchConfig`] sized to the current viewport whenever
/// the engine's own viewport size changes by more than 10%, **or**
/// whenever the camera pitch crosses the horizon/overhead threshold.
///
/// Sized from [`rustial_engine::Camera::viewport_width`] /
/// `viewport_height` rather than the raw Bevy `Window`: embedders that
/// render into an off-screen texture (a separate scene panel, HiDPI
/// scaling, side UI panels) keep the engine viewport in sync with the
/// *actual* rendered surface via `MapState::set_viewport`, which can
/// differ substantially from the OS window size. Sizing the tile
/// budget from the window instead of the real viewport silently under-
/// or over-provisions it, and since tile-selection truncation drops
/// the farthest/smallest tiles first, an under-provisioned budget
/// leaves reproducible gaps at particular pan positions (the camera
/// clear colour shows through where no tile entity was spawned at all).
///
/// A pitch-only change (no resize) previously left the tile budget sized
/// for whichever pitch class was in effect at the last resize -- e.g. an
/// overhead-sized budget would silently under-select tiles once the
/// camera tilted into a horizon view. Tracking the pitch class
/// independently of the resize hysteresis closes that gap.
///
/// Only runs when [`crate::RustialBevyConfig::auto_size_tile_budget`] is
/// `true`.  See `docs/fix.md` §11.
#[cfg(feature = "http-tiles")]
pub(crate) fn auto_resize_builtin_tile_layer(
    cfg: Res<crate::RustialBevyConfig>,
    mut fetch_config: ResMut<TileFetchConfig>,
    mut state: ResMut<MapStateResource>,
    mut auto_state: ResMut<AutoSizeTileBudgetState>,
) {
    if !cfg.auto_size_tile_budget {
        return;
    }
    let w = state.0.camera().viewport_width().max(1);
    let h = state.0.camera().viewport_height().max(1);

    // Pick horizon vs overhead based on current camera pitch.
    let pitch = state.0.camera().pitch().abs();
    let pitch_is_horizon = pitch > AUTO_SIZE_PITCH_THRESHOLD_RAD;

    // Hysteresis: only retune on >=10% viewport change (or first run) --
    // *unless* the pitch class (horizon vs. overhead) just changed, since
    // that alone can leave the budget sized for the wrong policy with no
    // accompanying resize event.
    let first_run = auto_state.last_width_px == 0 || auto_state.last_height_px == 0;
    let pitch_class_changed = auto_state
        .last_pitch_is_horizon
        .is_some_and(|last| last != pitch_is_horizon);
    if !first_run && !pitch_class_changed {
        let dw = (w as i64 - auto_state.last_width_px as i64).unsigned_abs() as f64
            / auto_state.last_width_px.max(1) as f64;
        let dh = (h as i64 - auto_state.last_height_px as i64).unsigned_abs() as f64
            / auto_state.last_height_px.max(1) as f64;
        if dw < 0.10 && dh < 0.10 {
            return;
        }
    }
    auto_state.last_width_px = w;
    auto_state.last_height_px = h;
    auto_state.last_pitch_is_horizon = Some(pitch_is_horizon);

    let new_config = if pitch_is_horizon {
        TileFetchConfig::for_horizon_viewport(w, h)
    } else {
        TileFetchConfig::for_overhead_viewport(w, h)
    };

    // Apply on the engine-owned built-in tile layer, if present.
    let Some(idx) = state.0.layers().index_of(BUILTIN_TILE_LAYER_NAME) else {
        // Layer not yet installed (e.g. running before startup) — just
        // update the resource so subsequent setup picks the right size.
        fetch_config.max_cached = new_config.max_cached;
        fetch_config.max_concurrent = new_config.max_concurrent;
        fetch_config.max_visible_per_frame = new_config.max_visible_per_frame;
        return;
    };
    let Some(layer) = state.0.layers_mut().get_mut(idx) else {
        return;
    };
    let Some(tile_layer) = layer.as_any_mut().downcast_mut::<TileLayer>() else {
        return;
    };
    let mut selection = tile_layer.selection_config().clone();
    let visible_tile_budget = new_config.max_visible_per_frame.max(1);
    selection.visible_tile_budget = visible_tile_budget;
    selection.max_visible_per_frame = visible_tile_budget;
    tile_layer.set_selection_config(selection);
    tile_layer.set_cache_capacity(new_config.max_cached);

    fetch_config.max_cached = new_config.max_cached;
    fetch_config.max_concurrent = new_config.max_concurrent;
    fetch_config.max_visible_per_frame = new_config.max_visible_per_frame;
}

async fn fetch_http_response(
    client: &reqwest::Client,
    method: &str,
    url: &str,
    headers: &[(String, String)],
) -> Result<HttpResponse, String> {
    let req_method = reqwest::Method::from_bytes(method.as_bytes()).unwrap_or(reqwest::Method::GET);
    let mut req = client.request(req_method, url);
    for (name, value) in headers {
        req = req.header(name, value);
    }

    let resp = req.send().await.map_err(|err| err.to_string())?;
    let status = resp.status().as_u16();
    let mut out_headers = Vec::new();
    for (name, value) in resp.headers() {
        if let Ok(value) = value.to_str() {
            out_headers.push((name.as_str().to_owned(), value.to_owned()));
        }
    }
    let body = resp.bytes().await.map_err(|err| err.to_string())?;

    Ok(HttpResponse {
        status,
        body: body.to_vec(),
        headers: out_headers,
        pre_decoded: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::MapStateResource;
    use rustial_engine::{GeoCoord, MapState};

    fn test_runtime() -> Arc<tokio::runtime::Runtime> {
        Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .expect("tokio runtime"),
        )
    }

    fn test_client() -> Arc<reqwest::Client> {
        Arc::new(reqwest::Client::builder().build().expect("reqwest client"))
    }

    #[test]
    fn setup_engine_http_tile_layer_inserts_builtin_tile_layer() {
        let mut app = App::new();
        app.insert_resource(MapStateResource(MapState::new()));
        app.insert_resource(TileFetchConfig::default());
        app.insert_resource(TokioRuntime(test_runtime()));
        app.insert_resource(SharedReqwestClient(test_client()));
        app.init_resource::<BevyHttpClientState>();
        app.add_systems(Startup, setup_engine_http_tile_layer);

        app.update();

        let state = app.world().resource::<MapStateResource>();
        assert!(state
            .0
            .layers()
            .iter()
            .any(|layer| layer.name() == BUILTIN_TILE_LAYER_NAME));
    }

    #[test]
    fn setup_engine_http_tile_layer_uses_visible_budget_not_cache_capacity() {
        let mut app = App::new();
        app.insert_resource(MapStateResource(MapState::new()));
        app.insert_resource(TileFetchConfig {
            max_cached: 512,
            max_visible_per_frame: 48,
            ..TileFetchConfig::default()
        });
        app.insert_resource(TokioRuntime(test_runtime()));
        app.insert_resource(SharedReqwestClient(test_client()));
        app.init_resource::<BevyHttpClientState>();
        app.add_systems(Startup, setup_engine_http_tile_layer);

        app.update();

        let state = app.world().resource::<MapStateResource>();
        let layer = state
            .0
            .layers()
            .iter()
            .find(|layer| layer.name() == BUILTIN_TILE_LAYER_NAME)
            .expect("built-in tile layer");
        let tile_layer = layer
            .as_any()
            .downcast_ref::<TileLayer>()
            .expect("tile layer type");
        assert_eq!(tile_layer.cache_capacity(), 512);
        assert_eq!(tile_layer.selection_config().visible_tile_budget, 48);
        assert_eq!(tile_layer.selection_config().max_visible_per_frame, 48);
    }

    #[test]
    fn setup_engine_http_tile_layer_uses_stable_label_basemap_policy() {
        let mut app = App::new();
        app.insert_resource(MapStateResource(MapState::new()));
        app.insert_resource(TileFetchConfig::default());
        app.insert_resource(TokioRuntime(test_runtime()));
        app.insert_resource(SharedReqwestClient(test_client()));
        app.init_resource::<BevyHttpClientState>();
        app.add_systems(Startup, setup_engine_http_tile_layer);

        app.update();

        let state = app.world().resource::<MapStateResource>();
        let layer = state
            .0
            .layers()
            .iter()
            .find(|layer| layer.name() == BUILTIN_TILE_LAYER_NAME)
            .expect("built-in tile layer");
        let tile_layer = layer
            .as_any()
            .downcast_ref::<TileLayer>()
            .expect("tile layer type");
        let selection = tile_layer.selection_config();
        assert_eq!(
            selection.flat_view.footprint_pitch_threshold_rad,
            FlatTileSelectionConfig::default().footprint_pitch_threshold_rad
        );
        assert_eq!(selection.flat_view.footprint_tile_padding, 1);
        assert_eq!(selection.flat_view.target_tile_pixel_size, 0.0);
        assert_eq!(
            selection.flat_view.min_tile_pixel_area,
            FlatTileSelectionConfig::default().min_tile_pixel_area
        );
        assert_eq!(selection.max_parent_fallback_depth, 1);
        assert_eq!(
            selection.flat_view.max_horizon_distance_m,
            Some(f64::INFINITY)
        );
        assert_eq!(selection.raster_fade_duration, 0.0);
    }

    #[test]
    fn map_state_with_builtin_tile_layer_produces_visible_tiles_after_update() {
        let mut app = App::new();
        app.insert_resource(MapStateResource(MapState::new()));
        app.insert_resource(TileFetchConfig::default());
        app.insert_resource(TokioRuntime(test_runtime()));
        app.insert_resource(SharedReqwestClient(test_client()));
        app.init_resource::<BevyHttpClientState>();
        app.add_systems(Startup, setup_engine_http_tile_layer);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_camera_target(GeoCoord::from_lat_lon(51.1, 17.0));
            state.0.set_camera_distance(997_600.0);
            state.0.set_viewport(1280, 720);
        }

        app.update();
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.update();
        }

        let state = app.world().resource::<MapStateResource>();
        assert!(!state.0.visible_tiles().is_empty());
    }

    #[test]
    fn tile_fetch_config_maps_to_shared_engine_config() {
        let config = TileFetchConfig::default();
        let shared = PooledRasterTileSourceConfig::from(&config);

        assert_eq!(shared.url_template, config.url_template);
        assert_eq!(shared.source_min_zoom, config.source_min_zoom);
        assert_eq!(shared.source_max_zoom, config.source_max_zoom);
        assert_eq!(shared.max_concurrent, config.max_concurrent);
        assert_eq!(shared.max_cached, config.max_cached);
        assert_eq!(shared.headers.len(), 1);
        assert_eq!(shared.headers[0].0, "User-Agent");
        assert_eq!(shared.headers[0].1, config.user_agent);
    }
}
