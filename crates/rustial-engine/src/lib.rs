#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
// ---------------------------------------------------------------------------
//! # rustial-engine
//!
//! Framework-agnostic 2.5D map engine for the [rustial](https://crates.io/crates/rustial)
//! geospatial library.
//!
//! This crate owns the **core logic** of the map: camera control, layer
//! management, tile fetching, terrain elevation, vector tessellation,
//! 3D model placement, and the per-frame update loop that produces a
//! [`FrameOutput`] consumed by renderers.
//!
//! ## Design principles
//!
//! | Principle | How it is enforced |
//! |-----------|--------------------|
//! | **No GPU code** | Zero dependency on `wgpu`, `bevy`, or any graphics API. Renderers live in separate crates. |
//! | **No windowing** | No `winit`, no event loop. Input arrives via [`InputEvent`] values pushed by the host. |
//! | **No async runtime** | Tile I/O uses a synchronous send/poll pattern ([`HttpClient`], [`TileSource`]) so the engine can be embedded anywhere. |
//! | **Thread-safe** | All public types are `Send + Sync`. [`MapState`] is designed to sit behind an `RwLock`. |
//! | **Precision** | Coordinates are `f64` (meters, WGS-84). Camera-relative rendering avoids f32 jitter at large Mercator values. |
//!
//! ## Module map
//!
//! | Module / File | Visibility | Purpose |
//! |---------------|------------|---------|
//! | `camera/` | private | Camera state, projections, and animation |
//! | `formats/` | feature-gated/public | GeoJSON, GeoPackage, MVT, Shapefile, and TileJSON parsers |
//! | `geometry/` | mixed visibility | OGC geometry types, validation, operations, simplification, and tessellation |
//! | `interaction/` | public/private | Input, picking, queries, gestures, and interaction events |
//! | `tiles/` | private/public | Tile sources, scheduling, cache, retries, and TileJSON |
//! | `contracts/` | mixed visibility | Precision/robustness contracts and engine validation tests |
//! | [`io`] | **public** | [`HttpClient`], [`HttpRequest`], [`HttpResponse`], [`SharedHttpClient`], [`FetchPool`], [`DiskCache`]* |
//! | [`layers`] | **public** | [`LayerStack`], [`TileLayer`], [`VectorLayer`], [`ModelLayer`] |
//! | `map_state` | private | [`MapState`], [`FrameOutput`] |
//! | [`models`] | **public** | [`ModelAsset`], [`ModelPlacement`], [`PreparedModelDraw`] |
//! | [`style`] | **public** | Map style system -- layer configuration, paint, update logic, and style JSON |
//! | [`symbols`] | **public** | Symbol and cartography foundation -- sprite metadata, placement, and collision |
//! | [`terrain`] | **public** | [`TerrainManager`], [`TerrainConfig`], elevation sources, mesh building |
//!
//! *Items marked with `*` require a Cargo feature flag.
//!
//! ## Feature flags
//!
//! | Flag | Default | Description |
//! |------|---------|-------------|
//! | `geojson` | off | Enables GeoJSON path/byte import through [`data::open_dataset`] and [`data::open_dataset_from_bytes`], checked coordinates, legacy `crs` reprojection, and the direct parsers ([`parse_geojson`], [`parse_geojson_in_crs`]). |
//! | `geopackage` | off | Enables GeoPackage path/byte import with EPSG or `gpkg_spatial_ref_sys` WKT reprojection, schema metadata, and spatial reads. |
//! | `shapefile` | off | Enables Shapefile path, ZIP, and part-buffer import with `.prj` WKT reprojection, caller-supplied CRS, `.cpg`/override DBF encoding, plus the direct parser ([`parse_shapefile`]). |
//! | `gltf` | off | Enables glTF 2.0 and GLB import through [`import_model`]. |
//! | `obj` | off | Enables Wavefront OBJ and MTL import through [`import_model`]. |
//! | `disk-cache` | off | Enables [`DiskCache`] for flat-file on-disk tile persistence. |
//!
//! ## Re-exported dependency
//!
//! This crate depends on [`glam`](https://docs.rs/glam) (workspace version)
//! for matrix and vector math. The `glam` types appear in public signatures
//! (e.g. [`FrameOutput::view_projection`] is a `glam::DMat4`). Downstream
//! crates that interact with these values should use the same `glam` version
//! declared in the workspace `Cargo.toml`.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Modules
// ---------------------------------------------------------------------------

#[path = "math/albers.rs"]
mod albers;
#[path = "math/bounds.rs"]
mod bounds;
#[path = "math/coord.rs"]
mod coord;
#[path = "math/elevation.rs"]
mod elevation;
#[path = "math/ellipsoid.rs"]
mod ellipsoid;
#[path = "math/equal_earth.rs"]
mod equal_earth;
#[path = "math/equirectangular.rs"]
mod equirectangular;
#[path = "math/frustum.rs"]
mod frustum;
#[path = "math/geodesic.rs"]
mod geodesic;
#[path = "math/globe.rs"]
mod globe;
#[path = "math/lambert_conformal.rs"]
mod lambert_conformal;
#[path = "math/local_metric_frame.rs"]
mod local_metric_frame;
#[path = "math/mercator.rs"]
mod mercator;
#[path = "math/natural_earth.rs"]
mod natural_earth;
#[path = "math/projection.rs"]
mod projection;
#[path = "math/tile.rs"]
mod tile;
#[path = "math/vertical_perspective.rs"]
mod vertical_perspective;
#[path = "math/winkel_tripel.rs"]
mod winkel_tripel;

pub mod async_data;
mod background_drop;
mod camera;
#[path = "camera/camera_animator.rs"]
mod camera_animator;
#[path = "camera/camera_projection.rs"]
mod camera_projection;
pub mod cluster;
pub mod crs;
pub mod data;
pub mod event_emitter;
pub mod expression;
#[path = "camera/free_camera.rs"]
mod free_camera;
pub(crate) mod geo_wrap;
#[cfg(feature = "geojson")]
#[path = "formats/geojson.rs"]
pub mod geojson;
#[path = "geometry/model.rs"]
mod geometry;
#[path = "geometry/geometry_ops.rs"]
pub mod geometry_ops;
#[path = "geometry/geometry_validation.rs"]
pub mod geometry_validation;
#[cfg(feature = "geopackage")]
#[path = "formats/geopackage.rs"]
mod geopackage;
#[path = "interaction/gesture.rs"]
pub mod gesture;
pub mod gpu_vertex;
pub mod image_compare;
/// Indoor building level metadata and floor selection.
pub mod indoor;
#[path = "interaction/input.rs"]
mod input;
pub mod interaction;
#[path = "interaction/interaction_manager.rs"]
pub mod interaction_manager;
pub mod io;
mod layer;
pub mod layers;
pub mod loading_placeholder;
mod map_state;
pub mod models;
#[path = "formats/mvt.rs"]
pub mod mvt;
#[path = "interaction/picking.rs"]
pub mod picking;
#[path = "tiles/pooled_tile_source.rs"]
mod pooled_tile_source;
#[path = "contracts/precision_invariants.rs"]
pub mod precision_invariants;
#[path = "interaction/query.rs"]
pub mod query;
#[path = "contracts/robustness.rs"]
pub mod robustness;
#[cfg(test)]
#[path = "contracts/robustness_contract.rs"]
mod robustness_contract;
#[cfg(feature = "shapefile")]
#[path = "formats/shapefile_parser.rs"]
pub mod shapefile_parser;
#[path = "geometry/shapes.rs"]
pub mod shapes;
#[path = "geometry/simplify.rs"]
mod simplify;
mod streamed_payload;
pub mod style;
#[cfg(feature = "style-json")]
#[path = "style/style_json.rs"]
pub mod style_json;
#[cfg(test)]
#[path = "contracts/support_contract.rs"]
mod support_contract;
pub mod symbols;
pub mod terrain;
#[path = "geometry/tessellator.rs"]
mod tessellator;
#[path = "tiles/tile_cache.rs"]
mod tile_cache;
#[path = "tiles/tile_lifecycle.rs"]
mod tile_lifecycle;
#[path = "tiles/tile_manager.rs"]
mod tile_manager;
#[path = "tiles/tile_request_coordinator.rs"]
mod tile_request_coordinator;
#[path = "tiles/tile_retry.rs"]
mod tile_retry;
#[path = "tiles/tile_source.rs"]
mod tile_source;
#[path = "tiles/tile_source_http.rs"]
mod tile_source_http;
#[path = "tiles/tile_source_vector_http.rs"]
mod tile_source_vector_http;
#[path = "formats/tilejson.rs"]
pub mod tilejson;
pub mod visualization;
#[cfg(test)]
#[path = "contracts/visualization_contract.rs"]
mod visualization_contract;

pub extern crate self as rustial_math;

// ---------------------------------------------------------------------------
// Re-exports -- Math primitives
// ---------------------------------------------------------------------------

pub use albers::AlbersEqualAreaConic;
pub use bounds::{GeoBounds, WorldBounds};
pub use coord::{GeoCoord, WorldCoord};
pub use crs::{source_xy_to_wgs84, wgs84_to_source_xy, CrsInfo, CrsTransform, CrsTransformError};
pub use elevation::ElevationGrid;
pub use ellipsoid::Ellipsoid;
pub use equal_earth::EqualEarth;
pub use equirectangular::Equirectangular;
pub use frustum::{
    Frustum, Plane, PLANE_BOTTOM, PLANE_FAR, PLANE_LEFT, PLANE_NEAR, PLANE_RIGHT, PLANE_TOP,
};
pub use geodesic::{
    geodesic_destination, geodesic_destination_on, geodesic_distance, geodesic_distance_on,
    GeodesicError, GeodesicResult,
};
pub use globe::Globe;
pub use lambert_conformal::LambertConformalConic;
pub use local_metric_frame::{LocalMetricFrame, LocalMetricFrameError};
pub use mercator::WebMercator;
pub use natural_earth::NaturalEarth;
pub use projection::Projection;
pub use tile::{
    apply_per_tile_lod, cull_tiles_by_horizon, cull_tiles_by_screen_area, geo_to_tile,
    geo_to_tile_checked, tile_bounds_world, tile_screen_pixel_size, tile_to_geo, tile_xy_to_geo,
    true_horizon_distance_m, visible_tiles, visible_tiles_checked, visible_tiles_covering,
    visible_tiles_flat_view, visible_tiles_flat_view_capped,
    visible_tiles_flat_view_capped_with_config,
    visible_tiles_flat_view_distance_capped_with_config, visible_tiles_flat_view_refined_capped,
    visible_tiles_flat_view_refined_capped_with_config, visible_tiles_flat_view_with_config,
    visible_tiles_frustum, visible_tiles_lod, CoveringCamera, CoveringTilesOptions,
    FlatTileSelectionConfig, FlatTileView, FlatViewSelectionStats, TileCoord, TileId,
    EARTH_RADIUS_M, MAX_ZOOM,
};
pub use vertical_perspective::VerticalPerspective;
pub use winkel_tripel::WinkelTripel;

// ---------------------------------------------------------------------------
// Re-exports -- Camera & Input
// ---------------------------------------------------------------------------

pub use camera::{Camera, CameraConstraints, CameraController, CameraMode, MAX_GROUND_PITCH};
pub use camera_animator::{CameraAnimator, EaseToOptions, FlyToOptions};
pub use camera_projection::{
    CameraProjection, ProjectionSupport, TileProjectionMesh, TileProjectionMeshError,
};
pub use free_camera::FreeCamera;
pub use indoor::{IndoorBuilding, IndoorLevel, IndoorLevelError};
pub use input::{InputEvent, TouchContact, TouchPhase};
pub use interaction::{
    InteractionButton, InteractionEvent, InteractionEventKind, InteractionModifiers,
    InteractionTarget, InteractionTargetKind, PointerKind, ScreenPoint,
};
pub use interaction_manager::{InteractionConfig, InteractionManager};
pub use robustness::RobustnessError;

// ---------------------------------------------------------------------------
// Re-exports -- Layer system
// ---------------------------------------------------------------------------

pub use expression::{
    BoolExpression, ExprEvalContext, Expression, NumericExpression, StringExpression,
};
pub use layer::{Layer, LayerId, LayerKind};
pub use layers::{
    line_label_metrics_cache_diagnostics, reset_line_label_metrics_cache_diagnostics,
    BackgroundLayer, CallbackFrameProvider, CircleInstanceData, DynamicImageOverlayLayer,
    FrameData, FrameProvider, FrameProviderFactory, HillshadeLayer, HillshadeParams,
    ImageOverlayData, ImageOverlayLayer, LayerStack, LineCap, LineJoin,
    LineLabelMetricsCacheDiagnostics, MapLabel, MapLabelError, MapLabelLayer, ModelLayer, Opacity,
    Paint, PatternImage, PickGeometryLayer, TileLayer, VectorEditBatch, VectorEditBatchResult,
    VectorEditTransactionResult, VectorElevationMode, VectorFeatureEdit, VectorFeatureEditError,
    VectorFeatureEditSummary, VectorLayer, VectorLayerSnapshot, VectorLayerSnapshotError,
    VectorMeshData, VectorRenderMode, VectorStyle, Width,
};
pub use style::{
    atmospheric_clear_color,
    // Feature-state-driven style resolution helpers.
    circle_style_with_state,
    compute_fog,
    compute_lighting,
    compute_precipitation,
    // Raster-particle flow field visualization.
    compute_raster_particle,
    compute_shadow_cascades,
    compute_sky,
    fill_extrusion_style_with_state,
    fill_style_with_state,
    heatmap_style_with_state,
    line_style_with_state,
    symbol_style_with_state,
    vector_style_with_state,
    AmbientLight,
    BackgroundStyleLayer,
    CanvasSource,
    CircleStyleLayer,
    ComputedDirectionalLight,
    ComputedFog,
    ComputedLighting,
    ComputedPrecipitation,
    ComputedRasterParticle,
    ComputedShadow,
    ComputedSky,
    DirectionalLight,
    FillExtrusionStyleLayer,
    FillStyleLayer,
    FlowField,
    // Fog / atmosphere configuration.
    FogConfig,
    FromFeatureStateProperty,
    GeoJsonSource,
    // Subsurface inspection.
    GroundTranslucency,
    HeatmapStyleLayer,
    HillshadeStyleLayer,
    ImageSource,
    LayerSlot,
    LayerTransitionState,
    // Lighting configuration.
    LightConfig,
    LightingMode,
    LineStyleLayer,
    LinearRgba,
    MapStyle,
    ModelSource,
    ModelStyleLayer,
    // Precipitation / weather.
    PrecipitationConfig,
    PrecipitationType,
    RasterArraySource,
    RasterParticleConfig,
    RasterParticleStyleLayer,
    RasterSource,
    RasterStyleLayer,
    ResolvedTransitions,
    // Shadow map configuration.
    ShadowConfig,
    // Sky / atmosphere configuration.
    SkyConfig,
    SkyType,
    Srgba,
    StyleDocument,
    StyleError,
    StyleEvalContext,
    StyleEvalContextFull,
    StyleLayer,
    StyleLayerId,
    StyleLayerMeta,
    StyleProjection,
    StyleSource,
    StyleSourceId,
    StyleSourceKind,
    StyleValue,
    SymbolStyleLayer,
    TerrainSource,
    // Style transition types.
    TransitionSpec,
    Transitioning,
    VectorStyleLayer,
    VectorTileSource,
    VideoSource,
};
#[cfg(feature = "style-json")]
pub use style_json::{
    audit_style_json_compatibility, ingest_style_json, parse_style_json,
    style_spec_compatibility_matrix, style_spec_compatibility_matrix_markdown,
    StyleCompatibilityEntry, StyleCompatibilityFinding, StyleCompatibilityReport,
    StyleCompatibilityStatus, StyleIngestionBindings, StyleIngestionReport,
    StyleIngestionRequirement, StyleIngestionRequirementKind, StyleIngestionRequirementStatus,
    StyleIngestionResult, StyleSourceRegistry, StyleSpecDocument, StyleSpecError, StyleSpecLayer,
    StyleSpecLayerType, StyleSpecProjection, StyleSpecProjectionType, StyleSpecSource,
    StyleSpecSourceType, StyleSpecTerrain, StyleSpecTransition,
};

// ---------------------------------------------------------------------------
// Re-exports -- Map state & frame output
// ---------------------------------------------------------------------------

pub use event_emitter::{EventEmitter, ListenerId};
pub use loading_placeholder::{LoadingPlaceholder, PlaceholderGenerator, PlaceholderStyle};
pub use map_state::{
    EngineUpdateBreakdownMs, FitBoundsMode, FitBoundsOptions, FitBoundsPadding, FrameBudgetConfig,
    FrameBudgetDiagnostics, FrameOutput, MapState, OriginShifted, TilePipelineDiagnostics,
};

// ---------------------------------------------------------------------------
// Re-exports -- Geometry & vector data
// ---------------------------------------------------------------------------

pub use geometry::{
    Feature, FeatureCollection, Geometry, LineString, MultiLineString, MultiPoint, MultiPolygon,
    Point, Polygon, PropertyValue,
};
pub use geometry_validation::{
    validate_feature, validate_geometry, validate_polygon, GeometryValidationError, RingWinding,
};

pub use cluster::{ClusterOptions, PointCluster};
pub use gesture::GestureRecognizer;

#[cfg(feature = "geojson")]
pub use geojson::{parse_geojson, parse_geojson_in_crs, GeoJsonError};

#[cfg(feature = "shapefile")]
pub use shapefile_parser::{parse_shapefile, ShapefileError};

pub use geometry_ops::{
    bearing, classify_rings, clip_line_to_bbox, clip_polygon_to_bbox, convex_hull, geometry_bbox,
    geometry_centroid, geometry_contains_point, geometry_distance, initial_bearing,
    interpolate_great_circle, line_intersects_polygon, linestring_length, nearest_point_on_line,
    nearest_point_on_segment, point_in_multi_polygon, point_in_polygon, point_in_ring,
    point_to_line_distance, point_to_segment_distance, point_to_segment_distance_sq, polygon_area,
    polygon_intersects_polygon, polylabel, ring_area, segment_intersection, segments_intersect,
    NearestPointResult,
};
pub use simplify::{simplify_douglas_peucker, simplify_polygon_ring};
pub use tessellator::{
    stroke_line, stroke_line_styled, triangulate_polygon, triangulate_polygon_with_holes,
    StrokeLineResult,
};

// ---------------------------------------------------------------------------
// Re-exports -- Tile engine
// ---------------------------------------------------------------------------

pub use pooled_tile_source::{
    PooledRasterTileSourceConfig, PooledTileSource, DEFAULT_RASTER_TILE_URL,
    DEFAULT_RASTER_TILE_USER_AGENT,
};
pub use tile_cache::{TileCache, TileCacheEntry, TileCacheStats};
pub use tile_lifecycle::{
    TileLifecycleDiagnostics, TileLifecycleEvent, TileLifecycleEventKind, TileLifecycleRecord,
};
pub use tile_manager::{
    recommended_expected_visible_tiles, recommended_min_cache_capacity, reserved_cache_headroom,
    TileManager, TileManagerCounters, TilePixelRect, TileSelectionConfig, TileSelectionStats,
    TileTextureRegion, VisibleTile, VisibleTileSet,
};
pub use tile_request_coordinator::{
    CoordinatorConfig, CoordinatorStats, SourcePriority, TileRequestCoordinator,
};
pub use tile_source::{
    DecodedImage, RasterMipChain, RasterMipLevel, RawVectorPayload, RevalidationHint, TileData,
    TileDecoder, TileError, TileFreshness, TileResponse, TileSource, TileSourceDiagnostics,
    TileSourceFailureDiagnostics, VectorTileData,
};
pub use tile_source_http::HttpTileSource;
pub use tile_source_vector_http::HttpVectorTileSource;

// ---------------------------------------------------------------------------
// Re-exports -- I/O
// ---------------------------------------------------------------------------

pub use io::{FetchPool, HttpClient, HttpRequest, HttpResponse, SharedHttpClient};

#[cfg(all(feature = "disk-cache", not(target_arch = "wasm32")))]
pub use io::{DiskCache, DiskCacheError};

// ---------------------------------------------------------------------------
// Re-exports -- Terrain & elevation
// ---------------------------------------------------------------------------

pub use terrain::{
    build_terrain_descriptor, build_terrain_descriptor_with_source, build_terrain_mesh,
    build_terrain_mesh_with_source, decode_rgba_to_elevation_grid, effective_skirt_height,
    elevation_region_in_texture_space, expand_with_clamped_border, interior_dims,
    materialize_terrain_mesh, patch_border_edge, patch_changed_tiles, prepare_hillshade_raster,
    skirt_height, BackfillState, ElevationSource, ElevationSourceDiagnostics,
    ElevationSourceFailureDiagnostics, FlatElevationSource, HttpElevationSource,
    PreparedHillshadeRaster, QuantizedMeshSource, TerrainConfig, TerrainDiagnostics,
    TerrainElevationTexture, TerrainError, TerrainManager, TerrainMeshData, TerrainRgbEncoding,
    NEIGHBOR_OFFSETS,
};

// ---------------------------------------------------------------------------
// Re-exports -- 3D models
// ---------------------------------------------------------------------------

pub use models::{
    import_model, load_gltf_asset, load_obj_asset, model_placement_horizontal_radius,
    prepare_model_draws, process_model_scene, validate_model_placement, AlphaMode, AltitudeMode,
    ModelAsset, ModelAssetIdentity, ModelBounds, ModelFormat, ModelGeometry, ModelGeometryId,
    ModelImage, ModelImageId, ModelImportError, ModelLoadError, ModelMaterialId, ModelNode,
    ModelNodeId, ModelPlacement, ModelPrimitive, ModelProcessError, ModelResources, ModelScene,
    ModelSceneId, ModelTexture, ModelValidationError, PbrMaterial, PreparedModelDraw,
    ProcessedModelPrimitive,
};

// ---------------------------------------------------------------------------
// Re-exports -- Symbols and cartography foundation
// ---------------------------------------------------------------------------

pub use symbols::{
    cross_tile_index::{CrossTileSymbolIndex, SymbolCandidateEntry},
    grid_index::{Aabb2, GridIndex},
    layout_symbol_glyphs, GlyphAtlas, GlyphAtlasEntry, GlyphKey, GlyphProvider, GlyphQuad,
    GlyphRaster, ImageManager, PlacedSymbol, ProceduralGlyphProvider, SpriteImage, SpriteSheet,
    SymbolAnchor, SymbolAssetDependencies, SymbolAssetRegistry, SymbolCandidate,
    SymbolCollisionBox, SymbolIconTextFit, SymbolPlacement, SymbolPlacementConfig,
    SymbolPlacementEngine, SymbolTextJustify, SymbolTextTransform, SymbolWritingMode,
    SYMBOL_ICON_EM_PX,
};

// ---------------------------------------------------------------------------
// Re-exports -- Query API
// ---------------------------------------------------------------------------

pub use query::{
    geometry_intersects_bbox, FeatureState, FeatureStateId, GeoBBox, QueriedFeature, QueryOptions,
};

// ---------------------------------------------------------------------------
// Re-exports -- Picking API
// ---------------------------------------------------------------------------

pub use picking::{
    HitCategory, HitProvenance, NonPickableLayerKind, PickHit, PickOptions, PickQuery, PickResult,
    PickableLayerKind,
};

// ---------------------------------------------------------------------------
// Re-exports -- Visualization primitives
// ---------------------------------------------------------------------------

pub use visualization::{
    AgentInstance, AgentInstanceLayer, AgentInstanceSet, AgentKind, ColorRamp, ColorStop,
    ColumnInstance, ColumnInstanceSet, ConstructionGrid, ConstructionGridColors,
    ConstructionGridLayer, ConstructionGridPlacement, ConstructionGridSpacing, ExtrusionParams,
    GeoGrid, GridExtrusionLayer, GridScalarLayer, HaloInstance, HaloInstanceSet, HaloLayer,
    InstancedColumnLayer, LabeledStop, LegendSpec, MapMarkerInstance, MapMarkerInstanceSet,
    MapMarkerLayer, MarkerAlignment, MarkerGlyph, MarkerSizeMode, NormalizationMode,
    OverlayDepthPolicy, PointCloudLayer, PointInstance, PointInstanceSet, ScalarField2D,
    VisualizationOverlay, CONSTRUCTION_GRID_SHADER_PARAM_ROWS,
};

// ---------------------------------------------------------------------------
// Re-exports -- Image comparison (cross-renderer parity)
// ---------------------------------------------------------------------------

pub use image_compare::{compute_rmse, count_differing_pixels, differing_pixel_fraction};

// ---------------------------------------------------------------------------
// Re-exports -- TileJSON metadata
// ---------------------------------------------------------------------------

#[cfg(feature = "style-json")]
pub use tilejson::{parse_tilejson, parse_tilejson_value};
pub use tilejson::{TileJson, TileJsonError, TileScheme, VectorLayerMeta};

// ---------------------------------------------------------------------------
// Re-exports -- MVT decoder
// ---------------------------------------------------------------------------

pub use mvt::{decode_mvt, DecodedVectorTile, MvtDecodeOptions, MvtError};

// ---------------------------------------------------------------------------
// Re-exports -- Async data pipeline
// ---------------------------------------------------------------------------

pub use async_data::{
    partition_features_by_tile, DataTaskPool, DataTaskResultReceiver, MvtDecodeOutput,
    TerrainCacheKey, TerrainTaskInput, TerrainTaskOutput, VectorBucketKey, VectorCacheKey,
    VectorTaskInput, VectorTaskOutput, VisualizationTaskOutput,
};
// Thread-backed executors; browsers run the engine's synchronous path instead.
#[cfg(not(target_arch = "wasm32"))]
pub use async_data::{AsyncVisualizationPipeline, BoundedThreadDataTaskPool, ThreadDataTaskPool};

// ---------------------------------------------------------------------------
// Compile-time Send + Sync assertions
//
// Every public data type that downstream code may share across threads
// must be Send + Sync.  These zero-cost assertions catch regressions at
// compile time rather than in production.
// ---------------------------------------------------------------------------

const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assertions() {
        // Math primitives
        assert_send_sync::<GeoCoord>();
        assert_send_sync::<WorldCoord>();
        assert_send_sync::<GeoBounds>();
        assert_send_sync::<WorldBounds>();
        assert_send_sync::<Ellipsoid>();
        assert_send_sync::<Frustum>();
        assert_send_sync::<Plane>();
        assert_send_sync::<TileId>();
        assert_send_sync::<TileCoord>();
        assert_send_sync::<FlatTileSelectionConfig>();
        assert_send_sync::<FlatTileView>();
        assert_send_sync::<CoveringCamera>();
        assert_send_sync::<CoveringTilesOptions>();
        assert_send_sync::<GeodesicResult>();
        assert_send_sync::<ElevationGrid>();
        assert_send_sync::<GeodesicError>();
        assert_send_sync::<WebMercator>();
        assert_send_sync::<Equirectangular>();
        assert_send_sync::<Globe>();
        assert_send_sync::<VerticalPerspective>();

        // Camera & input
        assert_send_sync::<Camera>();
        assert_send_sync::<CameraConstraints>();
        assert_send_sync::<CameraMode>();
        assert_send_sync::<CameraProjection>();
        assert_send_sync::<CameraAnimator>();
        assert_send_sync::<InputEvent>();

        // Layer system
        assert_send_sync::<BackgroundLayer>();
        assert_send_sync::<HillshadeLayer>();
        assert_send_sync::<LayerId>();
        assert_send_sync::<LayerStack>();
        assert_send_sync::<TileLayer>();
        assert_send_sync::<VectorLayer>();
        assert_send_sync::<ModelLayer>();
        assert_send_sync::<VectorStyle>();
        assert_send_sync::<VectorMeshData>();
        assert_send_sync::<StyleDocument>();
        assert_send_sync::<MapStyle>();

        // Map state
        assert_send_sync::<MapState>();
        assert_send_sync::<FrameOutput>();
        assert_send_sync::<FeatureState>();
        assert_send_sync::<FeatureStateId>();
        assert_send_sync::<QueriedFeature>();
        assert_send_sync::<QueryOptions>();

        // Picking
        assert_send_sync::<PickQuery>();
        assert_send_sync::<PickOptions>();
        assert_send_sync::<PickHit>();
        assert_send_sync::<PickResult>();

        // Geometry
        assert_send_sync::<Feature>();
        assert_send_sync::<FeatureCollection>();
        assert_send_sync::<Geometry>();
        assert_send_sync::<PropertyValue>();

        // Tile engine
        assert_send_sync::<TileCache>();
        assert_send_sync::<TileCacheEntry>();
        assert_send_sync::<TileCacheStats>();
        assert_send_sync::<TileManager>();
        assert_send_sync::<TileManagerCounters>();
        assert_send_sync::<TilePixelRect>();
        assert_send_sync::<TileSelectionConfig>();
        assert_send_sync::<TileSelectionStats>();
        assert_send_sync::<TilePipelineDiagnostics>();
        assert_send_sync::<TileTextureRegion>();
        assert_send_sync::<VisibleTile>();
        assert_send_sync::<VisibleTileSet>();
        assert_send_sync::<DecodedImage>();
        assert_send_sync::<RasterMipChain>();
        assert_send_sync::<RasterMipLevel>();
        assert_send_sync::<TileData>();
        assert_send_sync::<TileError>();
        assert_send_sync::<TileSourceDiagnostics>();
        assert_send_sync::<PooledTileSource>();
        assert_send_sync::<VectorTileData>();

        // TileJSON
        assert_send_sync::<TileJson>();
        assert_send_sync::<TileJsonError>();
        assert_send_sync::<TileScheme>();
        assert_send_sync::<VectorLayerMeta>();

        // MVT
        assert_send_sync::<MvtDecodeOptions>();
        assert_send_sync::<MvtError>();

        // I/O
        assert_send_sync::<FetchPool>();
        assert_send_sync::<HttpRequest>();
        assert_send_sync::<HttpResponse>();

        // Terrain
        assert_send_sync::<TerrainConfig>();
        assert_send_sync::<TerrainError>();
        assert_send_sync::<TerrainManager>();
        assert_send_sync::<TerrainMeshData>();
        assert_send_sync::<PreparedHillshadeRaster>();
        assert_send_sync::<TerrainRgbEncoding>();
        assert_send_sync::<TerrainSource>();
        assert_send_sync::<VectorTileSource>();
        assert_send_sync::<ImageSource>();
        assert_send_sync::<VideoSource>();
        assert_send_sync::<CanvasSource>();
        assert_send_sync::<GlyphAtlas>();
        assert_send_sync::<GlyphAtlasEntry>();
        assert_send_sync::<GlyphKey>();
        assert_send_sync::<GlyphRaster>();
        assert_send_sync::<ImageManager>();
        assert_send_sync::<PlacedSymbol>();
        assert_send_sync::<ProceduralGlyphProvider>();
        assert_send_sync::<SpriteImage>();
        assert_send_sync::<SpriteSheet>();
        assert_send_sync::<SymbolAnchor>();
        assert_send_sync::<SymbolAssetDependencies>();
        assert_send_sync::<SymbolAssetRegistry>();
        assert_send_sync::<SymbolCandidate>();
        assert_send_sync::<SymbolCollisionBox>();
        assert_send_sync::<SymbolPlacementConfig>();
        assert_send_sync::<SymbolPlacementEngine>();
        assert_send_sync::<SymbolWritingMode>();

        // Models
        assert_send_sync::<ModelAsset>();
        assert_send_sync::<ModelPlacement>();
        assert_send_sync::<PreparedModelDraw>();
        assert_send_sync::<AltitudeMode>();
        assert_send_sync::<AlphaMode>();
        assert_send_sync::<PbrMaterial>();
        assert_send_sync::<ModelImage>();
        assert_send_sync::<GeoJsonSource>();
        assert_send_sync::<ModelSource>();
        assert_send_sync::<PrecipitationConfig>();
        assert_send_sync::<PrecipitationType>();
        assert_send_sync::<ComputedPrecipitation>();

        // Visualization
        assert_send_sync::<GeoGrid>();
        assert_send_sync::<ScalarField2D>();
        assert_send_sync::<ColorRamp>();
        assert_send_sync::<ColorStop>();
        assert_send_sync::<LegendSpec>();
        assert_send_sync::<ColumnInstance>();
        assert_send_sync::<ColumnInstanceSet>();
        assert_send_sync::<PointInstance>();
        assert_send_sync::<PointInstanceSet>();
        assert_send_sync::<GridScalarLayer>();
        assert_send_sync::<GridExtrusionLayer>();
        assert_send_sync::<InstancedColumnLayer>();
        assert_send_sync::<PointCloudLayer>();
        assert_send_sync::<VisualizationOverlay>();
    }
    let _assertions: fn() = assertions;
};
