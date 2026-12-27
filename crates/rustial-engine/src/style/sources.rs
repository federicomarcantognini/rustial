//! Style source registry types.

use super::weather::FlowField;
use crate::cluster::{ClusterOptions, PointCluster};
use crate::geometry::FeatureCollection;
use crate::layers::FrameProviderFactory;
use crate::models::ModelPlacement;
use crate::terrain::{ElevationSource, TerrainConfig};
use crate::tiles::tile_manager::TileSelectionConfig;
use crate::tiles::tile_source::TileSource;
use rustial_math::GeoCoord;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// Factory for constructing a fresh raster tile source when a style document is applied.
pub type RasterSourceFactory = Arc<dyn Fn() -> Box<dyn TileSource> + Send + Sync>;

/// Factory for constructing a fresh streamed vector tile source when a style document is applied.
pub type VectorTileSourceFactory = Arc<dyn Fn() -> Box<dyn TileSource> + Send + Sync>;

/// Factory for constructing a fresh terrain elevation source when a style document is applied.
pub type TerrainSourceFactory = Arc<dyn Fn() -> Box<dyn ElevationSource> + Send + Sync>;

/// Enumerates style/runtime source families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StyleSourceKind {
    /// Raster tile source.
    Raster,
    /// Terrain / raster-dem source.
    Terrain,
    /// In-memory GeoJSON-like feature source.
    GeoJson,
    /// Vector-tile-like feature source resolved into vector features by the host.
    VectorTile,
    /// Image source lowered onto raster rendering.
    Image,
    /// Video source — georeferenced dynamic overlay.
    Video,
    /// Canvas source — georeferenced dynamic overlay.
    Canvas,
    /// Model instance source.
    Model,
    /// Raster-array source for multi-band data (e.g. wind u/v components).
    RasterArray,
}

impl StyleSourceKind {
    /// Stable string name for diagnostics and JSON interop.
    pub fn as_str(self) -> &'static str {
        match self {
            StyleSourceKind::Raster => "raster",
            StyleSourceKind::Terrain => "terrain",
            StyleSourceKind::GeoJson => "geojson",
            StyleSourceKind::VectorTile => "vector",
            StyleSourceKind::Image => "image",
            StyleSourceKind::Video => "video",
            StyleSourceKind::Canvas => "canvas",
            StyleSourceKind::Model => "model",
            StyleSourceKind::RasterArray => "raster-array",
        }
    }
}

/// Source registry entry.
#[derive(Clone)]
pub enum StyleSource {
    /// Raster tile source.
    Raster(RasterSource),
    /// Terrain/elevation source.
    Terrain(TerrainSource),
    /// In-memory vector feature source.
    GeoJson(GeoJsonSource),
    /// Vector-tile-like source represented as resolved features.
    VectorTile(VectorTileSource),
    /// Image source lowered onto raster rendering.
    Image(ImageSource),
    /// Video source — georeferenced dynamic overlay.
    Video(VideoSource),
    /// Canvas source — georeferenced dynamic overlay.
    Canvas(CanvasSource),
    /// In-memory model instance source.
    Model(ModelSource),
    /// Raster-array source for multi-band flow data.
    RasterArray(RasterArraySource),
}

impl StyleSource {
    /// Human-readable source kind.
    pub fn kind_name(&self) -> &'static str {
        self.kind().as_str()
    }

    /// Enumerated source kind.
    pub fn kind(&self) -> StyleSourceKind {
        match self {
            StyleSource::Raster(_) => StyleSourceKind::Raster,
            StyleSource::Terrain(_) => StyleSourceKind::Terrain,
            StyleSource::GeoJson(_) => StyleSourceKind::GeoJson,
            StyleSource::VectorTile(_) => StyleSourceKind::VectorTile,
            StyleSource::Image(_) => StyleSourceKind::Image,
            StyleSource::Video(_) => StyleSourceKind::Video,
            StyleSource::Canvas(_) => StyleSourceKind::Canvas,
            StyleSource::Model(_) => StyleSourceKind::Model,
            StyleSource::RasterArray(_) => StyleSourceKind::RasterArray,
        }
    }
}

impl fmt::Debug for StyleSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StyleSource::Raster(src) => f.debug_tuple("Raster").field(src).finish(),
            StyleSource::Terrain(src) => f.debug_tuple("Terrain").field(src).finish(),
            StyleSource::GeoJson(src) => f.debug_tuple("GeoJson").field(src).finish(),
            StyleSource::VectorTile(src) => f.debug_tuple("VectorTile").field(src).finish(),
            StyleSource::Image(src) => f.debug_tuple("Image").field(src).finish(),
            StyleSource::Video(src) => f.debug_tuple("Video").field(src).finish(),
            StyleSource::Canvas(src) => f.debug_tuple("Canvas").field(src).finish(),
            StyleSource::Model(src) => f.debug_tuple("Model").field(src).finish(),
            StyleSource::RasterArray(src) => f.debug_tuple("RasterArray").field(src).finish(),
        }
    }
}

/// Raster tile source entry.
#[derive(Clone)]
pub struct RasterSource {
    /// Maximum tile-cache capacity used by the created tile layer.
    pub cache_capacity: usize,
    /// Tile-selection policy for the created tile layer.
    pub selection: TileSelectionConfig,
    /// Factory used to build a fresh tile source each time the style is applied.
    pub factory: RasterSourceFactory,
}

impl RasterSource {
    /// Create a raster source from a tile-source factory.
    pub fn new(factory: impl Fn() -> Box<dyn TileSource> + Send + Sync + 'static) -> Self {
        Self {
            cache_capacity: 256,
            selection: TileSelectionConfig::default(),
            factory: Arc::new(factory),
        }
    }

    /// Set tile cache capacity.
    pub fn with_cache_capacity(mut self, cache_capacity: usize) -> Self {
        self.cache_capacity = cache_capacity;
        self
    }

    /// Set tile-selection policy.
    pub fn with_selection(mut self, selection: TileSelectionConfig) -> Self {
        self.selection = selection;
        self
    }
}

impl fmt::Debug for RasterSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RasterSource")
            .field("cache_capacity", &self.cache_capacity)
            .field("selection", &self.selection)
            .finish_non_exhaustive()
    }
}

/// Raster-array source for multi-band velocity data.
///
/// Holds a [`FlowField`] that provides the u/v velocity grid.  The
/// associated raster-particle layer will visualise this as an animated
/// flow-field particle overlay.
#[derive(Debug, Clone)]
pub struct RasterArraySource {
    /// The velocity field driving the particle advection.
    pub flow: std::sync::Arc<FlowField>,
}

impl RasterArraySource {
    /// Create from an owned flow field.
    pub fn new(flow: FlowField) -> Self {
        Self {
            flow: std::sync::Arc::new(flow),
        }
    }
}

/// Terrain source entry.
#[derive(Clone)]
pub struct TerrainSource {
    /// Whether terrain is enabled.
    pub enabled: bool,
    /// Terrain vertical exaggeration.
    pub vertical_exaggeration: f64,
    /// Terrain mesh resolution.
    pub mesh_resolution: u16,
    /// Terrain skirt depth in meters.
    pub skirt_depth: f64,
    /// Terrain cache capacity.
    pub cache_capacity: usize,
    /// Factory used to build a fresh elevation source each time the style is applied.
    pub factory: TerrainSourceFactory,
}

impl TerrainSource {
    /// Create a terrain source from an elevation-source factory.
    pub fn new(factory: impl Fn() -> Box<dyn ElevationSource> + Send + Sync + 'static) -> Self {
        Self {
            enabled: true,
            vertical_exaggeration: 1.0,
            mesh_resolution: 64,
            skirt_depth: 100.0,
            cache_capacity: 256,
            factory: Arc::new(factory),
        }
    }

    /// Set terrain cache capacity.
    pub fn with_cache_capacity(mut self, cache_capacity: usize) -> Self {
        self.cache_capacity = cache_capacity;
        self
    }

    /// Convert this style terrain source to a terrain config using a fresh source instance.
    pub fn to_terrain_config(&self) -> TerrainConfig {
        TerrainConfig {
            enabled: self.enabled,
            vertical_exaggeration: self.vertical_exaggeration,
            mesh_resolution: self.mesh_resolution,
            skirt_depth: self.skirt_depth,
            source_max_zoom: TerrainConfig::default().source_max_zoom,
            source: (self.factory)(),
        }
    }
}

impl fmt::Debug for TerrainSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TerrainSource")
            .field("enabled", &self.enabled)
            .field("vertical_exaggeration", &self.vertical_exaggeration)
            .field("mesh_resolution", &self.mesh_resolution)
            .field("skirt_depth", &self.skirt_depth)
            .field("cache_capacity", &self.cache_capacity)
            .finish_non_exhaustive()
    }
}

/// In-memory vector feature source with optional point clustering.
#[derive(Clone)]
pub struct GeoJsonSource {
    /// Features exposed by the source.
    pub data: FeatureCollection,
    /// Pre-built cluster index.  When present, layers referencing this
    /// source receive clustered features based on the current zoom level.
    cluster_index: Option<Arc<PointCluster>>,
}

impl fmt::Debug for GeoJsonSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeoJsonSource")
            .field("features", &self.data.len())
            .field("clustered", &self.cluster_index.is_some())
            .finish()
    }
}

impl GeoJsonSource {
    /// Create a new in-memory vector source.
    pub fn new(data: FeatureCollection) -> Self {
        Self {
            data,
            cluster_index: None,
        }
    }

    /// Enable point clustering on this source.
    ///
    /// Builds the cluster index immediately from the current `data`.
    /// Layers that reference this source will receive clustered features
    /// at the appropriate zoom level instead of the raw point data.
    pub fn with_clustering(mut self, options: ClusterOptions) -> Self {
        let mut cluster = PointCluster::new(options);
        cluster.load(&self.data);
        self.cluster_index = Some(Arc::new(cluster));
        self
    }

    /// Returns `true` if this source has clustering enabled.
    pub fn is_clustered(&self) -> bool {
        self.cluster_index.is_some()
    }

    /// Resolve features for a given zoom level.
    ///
    /// If clustering is enabled, returns zoom-appropriate clustered features.
    /// Otherwise returns a borrowed reference to the raw data.
    pub fn features_at_zoom(&self, zoom: u8) -> Cow<'_, FeatureCollection> {
        if let Some(ref cluster) = self.cluster_index {
            Cow::Owned(cluster.get_clusters_for_zoom(zoom))
        } else {
            Cow::Borrowed(&self.data)
        }
    }
}

/// Vector-tile-like feature source.
#[derive(Clone)]
pub struct VectorTileSource {
    /// Flattened features exposed by the source.
    ///
    /// Flattened feature collection used by resolved-source and query paths.
    pub data: FeatureCollection,
    /// Optional source-layer partitioning for style/runtime resolution.
    ///
    /// When present, vector style layers may select a specific source layer via
    /// their `source_layer` field, mirroring MapLibre's `source-layer`
    /// behavior. When absent, the flattened `data` collection is used.
    pub source_layers: HashMap<String, FeatureCollection>,
    /// Optional streamed tile source factory.
    ///
    /// When present, the style/runtime path builds a source-owned hidden tile
    /// manager that fetches binary vector tiles at runtime. The in-memory
    /// `data` and `source_layers` remain available for resolved-feature paths,
    /// tests, and tile fallback handling.
    pub factory: Option<VectorTileSourceFactory>,
    /// Maximum tile-cache capacity for the streamed vector source runtime.
    pub cache_capacity: usize,
    /// Tile-selection policy for the streamed vector source runtime.
    pub selection: TileSelectionConfig,
}

impl fmt::Debug for VectorTileSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VectorTileSource")
            .field("feature_count", &self.data.len())
            .field("source_layer_count", &self.source_layers.len())
            .field("streamed", &self.factory.is_some())
            .field("cache_capacity", &self.cache_capacity)
            .field("selection", &self.selection)
            .finish()
    }
}

impl VectorTileSource {
    /// Create a new vector-tile-like source from resolved features.
    pub fn new(data: FeatureCollection) -> Self {
        Self {
            data,
            source_layers: HashMap::new(),
            factory: None,
            cache_capacity: 256,
            selection: TileSelectionConfig::default(),
        }
    }

    /// Create a new streamed vector tile source from a tile-source factory.
    pub fn streamed(factory: impl Fn() -> Box<dyn TileSource> + Send + Sync + 'static) -> Self {
        Self {
            data: FeatureCollection::default(),
            source_layers: HashMap::new(),
            factory: Some(Arc::new(factory)),
            cache_capacity: 256,
            selection: TileSelectionConfig::default(),
        }
    }

    /// Create a new vector-tile-like source from named source-layer feature sets.
    pub fn from_source_layers(source_layers: HashMap<String, FeatureCollection>) -> Self {
        let mut data = FeatureCollection::default();
        for features in source_layers.values() {
            data.features.extend(features.features.iter().cloned());
        }
        Self {
            data,
            source_layers,
            factory: None,
            cache_capacity: 256,
            selection: TileSelectionConfig::default(),
        }
    }

    /// Attach a named source layer to this source.
    pub fn with_source_layer(mut self, name: impl Into<String>, data: FeatureCollection) -> Self {
        self.source_layers.insert(name.into(), data);
        self.rebuild_flattened_data();
        self
    }

    /// Borrow a named source layer if present.
    pub fn source_layer(&self, name: &str) -> Option<&FeatureCollection> {
        self.source_layers.get(name)
    }

    /// Return `true` if this source has explicit source-layer partitioning.
    pub fn has_source_layers(&self) -> bool {
        !self.source_layers.is_empty()
    }

    /// Return `true` if this source should fetch vector tiles at runtime.
    pub fn is_streamed(&self) -> bool {
        self.factory.is_some()
    }

    /// Set streamed tile cache capacity.
    pub fn with_cache_capacity(mut self, cache_capacity: usize) -> Self {
        self.cache_capacity = cache_capacity;
        self
    }

    /// Set streamed tile-selection policy.
    pub fn with_selection(mut self, selection: TileSelectionConfig) -> Self {
        self.selection = selection;
        self
    }

    /// Build a fresh runtime tile source if this vector source is streamed.
    pub fn make_tile_source(&self) -> Option<Box<dyn TileSource>> {
        self.factory.as_ref().map(|factory| (factory)())
    }

    fn rebuild_flattened_data(&mut self) {
        let mut data = FeatureCollection::default();
        for features in self.source_layers.values() {
            data.features.extend(features.features.iter().cloned());
        }
        self.data = data;
    }
}

/// Image source lowered onto raster rendering.
#[derive(Clone)]
pub struct ImageSource {
    /// Maximum tile-cache capacity used by the created raster layer.
    pub cache_capacity: usize,
    /// Tile-selection policy for the created raster layer.
    pub selection: TileSelectionConfig,
    /// Factory used to build a fresh tile source each time the style is applied.
    pub factory: RasterSourceFactory,
}

impl ImageSource {
    /// Create an image source from a tile-source factory.
    pub fn new(factory: impl Fn() -> Box<dyn TileSource> + Send + Sync + 'static) -> Self {
        Self {
            cache_capacity: 16,
            selection: TileSelectionConfig::default(),
            factory: Arc::new(factory),
        }
    }

    /// Set tile cache capacity.
    pub fn with_cache_capacity(mut self, cache_capacity: usize) -> Self {
        self.cache_capacity = cache_capacity;
        self
    }

    /// Set tile-selection policy.
    pub fn with_selection(mut self, selection: TileSelectionConfig) -> Self {
        self.selection = selection;
        self
    }
}

impl fmt::Debug for ImageSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageSource")
            .field("cache_capacity", &self.cache_capacity)
            .field("selection", &self.selection)
            .finish_non_exhaustive()
    }
}

/// Video source — georeferenced dynamic overlay driven by a
/// [`FrameProvider`](crate::layers::FrameProvider).
///
/// This is the Rustial equivalent of MapLibre / Mapbox `video` source.
/// In the browser, a `<video>` element supplies frames; in Rustial the
/// user supplies a [`FrameProviderFactory`] that creates a
/// [`FrameProvider`](crate::layers::FrameProvider) for each style
/// application.
///
/// When a raster style layer references a video source, the style
/// evaluator produces a [`DynamicImageOverlayLayer`](crate::DynamicImageOverlayLayer) instead of a
/// raster tile layer.
#[derive(Clone)]
pub struct VideoSource {
    /// Geographic corner coordinates (TL, TR, BR, BL).
    pub coordinates: [GeoCoord; 4],
    /// Factory used to build a fresh frame provider when the style is applied.
    pub factory: FrameProviderFactory,
}

impl VideoSource {
    /// Create a video source.
    ///
    /// `coordinates` must be in TL → TR → BR → BL order.
    pub fn new(
        coordinates: [GeoCoord; 4],
        factory: impl Fn() -> Box<dyn crate::layers::FrameProvider> + Send + Sync + 'static,
    ) -> Self {
        Self {
            coordinates,
            factory: Arc::new(factory),
        }
    }
}

impl fmt::Debug for VideoSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VideoSource")
            .field("coordinates", &self.coordinates)
            .finish_non_exhaustive()
    }
}

/// Canvas source — georeferenced dynamic overlay driven by a
/// [`FrameProvider`](crate::layers::FrameProvider).
///
/// This is the Rustial equivalent of MapLibre / Mapbox `canvas` source.
/// In the browser, a `<canvas>` element supplies frames; in Rustial the
/// user supplies a [`FrameProviderFactory`] that creates a
/// [`FrameProvider`](crate::layers::FrameProvider) for each style
/// application.
///
/// The `animate` flag controls whether the source re-reads its provider
/// each frame.  Set it to `false` for static canvas content to avoid
/// unnecessary GPU re-uploads.
#[derive(Clone)]
pub struct CanvasSource {
    /// Geographic corner coordinates (TL, TR, BR, BL).
    pub coordinates: [GeoCoord; 4],
    /// Factory used to build a fresh frame provider when the style is applied.
    pub factory: FrameProviderFactory,
    /// Whether this canvas source animates (polls each frame).
    /// Defaults to `true`.
    pub animate: bool,
}

impl CanvasSource {
    /// Create a canvas source.
    ///
    /// `coordinates` must be in TL → TR → BR → BL order.
    pub fn new(
        coordinates: [GeoCoord; 4],
        factory: impl Fn() -> Box<dyn crate::layers::FrameProvider> + Send + Sync + 'static,
    ) -> Self {
        Self {
            coordinates,
            factory: Arc::new(factory),
            animate: true,
        }
    }

    /// Set the `animate` flag.
    pub fn with_animate(mut self, animate: bool) -> Self {
        self.animate = animate;
        self
    }
}

impl fmt::Debug for CanvasSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CanvasSource")
            .field("coordinates", &self.coordinates)
            .field("animate", &self.animate)
            .finish_non_exhaustive()
    }
}

/// In-memory model source.
#[derive(Debug, Clone, Default)]
pub struct ModelSource {
    /// Model placements exposed by the source.
    pub placements: Vec<ModelPlacement>,
}

impl ModelSource {
    /// Create a new in-memory model source.
    pub fn new(placements: Vec<ModelPlacement>) -> Self {
        Self { placements }
    }
}
