#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
// ---------------------------------------------------------------------------
//! # Rustial
//!
//! Scientific-grade 2.5D geospatial map library for Rust.
//!
//! This crate is the **curated host API**. Engine internals remain available
//! through [`engine`] when you need them; prefer the modules and prelude below
//! for application code.
//!
//! ## Workspace
//!
//! ```text
//! rustial                          ← curated facade (you are here)
//!   ├── rustial-engine             framework-agnostic map engine
//!   ├── rustial-renderer-wgpu      pure wgpu renderer
//!   ├── rustial-renderer-bevy      Bevy plugin renderer
//!   └── rustial-renderer-scena     Scena renderer
//! ```
//!
//! ## Quick start (Bevy)
//!
//! ```rust,ignore
//! use bevy::prelude::*;
//! use rustial::bevy::prelude::*;
//!
//! App::new()
//!     .add_plugins(default_plugins("my map", (1280, 720)))
//!     .insert_resource(RustialBevyConfig {
//!         center: (51.1, 17.0),
//!         zoom: 10,
//!         ..default()
//!     })
//!     .add_plugins(RustialBevyPlugin)
//!     .add_systems(PreUpdate, my_setup.in_set(RustialSet::Host))
//!     .run();
//! ```
//!
//! ## Quick start (wgpu)
//!
//! ```rust,ignore
//! use rustial::{MapBuilder, MapState};
//! use rustial::wgpu::WgpuMapRenderer;
//!
//! let mut state = MapBuilder::new()
//!     .center(51.1, 17.0)
//!     .zoom(10)
//!     .viewport(1280, 720)
//!     .build();
//! state.update();
//! ```
//!
//! ## Escape hatch
//!
//! [`engine`] re-exports `rustial-engine` in full. Use it for tile sources,
//! style internals, and other advanced surfaces — not as the default import
//! path for application code.
// ---------------------------------------------------------------------------

mod builder;
mod error;
mod projection_bulk;

#[cfg(feature = "terrain-rgb")]
mod terrain_sources;

// Compile the README quick starts as doctests so they cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct WorkspaceReadmeDoctests;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct CrateReadmeDoctests;

// ---------------------------------------------------------------------------
// Escape hatches / sibling crates
// ---------------------------------------------------------------------------

/// Full `rustial-engine` surface (advanced / escape hatch).
pub use rustial_engine as engine;

// ---------------------------------------------------------------------------
// Facade-owned
// ---------------------------------------------------------------------------

pub use builder::MapBuilder;
pub use error::RustialError;
pub use projection_bulk::project_geo_batch;

#[cfg(feature = "terrain-rgb")]
pub use terrain_sources::{
    AwsTerrainSource, MapTilerTerrainSource, MapboxTerrainSource, MAPTILER_API_KEY_ENV,
};

// ---------------------------------------------------------------------------
// Curated modules
// ---------------------------------------------------------------------------

/// Coordinates, projections, geodesy, and tile math.
pub mod math {
    pub use rustial_engine::{
        geodesic_destination, geodesic_destination_on, geodesic_distance, geodesic_distance_on,
        tile_bounds_world, AlbersEqualAreaConic, ElevationGrid, Ellipsoid, EqualEarth,
        Equirectangular, Frustum, GeoBounds, GeoCoord, GeodesicError, GeodesicResult, Globe,
        LambertConformalConic, LocalMetricFrame, LocalMetricFrameError, NaturalEarth, Plane,
        Projection, ProjectionSupport, TileCoord, TileId, TileProjectionMesh,
        TileProjectionMeshError, VerticalPerspective, WebMercator, WinkelTripel, WorldBounds,
        WorldCoord, EARTH_RADIUS_M, MAX_ZOOM,
    };
}

/// Camera, animation, and input events.
pub mod camera {
    pub use rustial_engine::{
        Camera, CameraAnimator, CameraConstraints, CameraController, CameraMode, CameraProjection,
        EaseToOptions, FitBoundsOptions, FitBoundsPadding, FlyToOptions, FreeCamera,
        GestureRecognizer, InputEvent, TouchContact, TouchPhase, MAX_GROUND_PITCH,
    };
}

/// Vector / raster / model layer types and the layer stack.
pub mod layers {
    pub use rustial_engine::{
        BackgroundLayer, DynamicImageOverlayLayer, FrameData, FrameProvider, HillshadeLayer,
        HillshadeParams, ImageOverlayLayer, Layer, LayerId, LayerStack, ModelLayer, TileLayer,
        VectorEditBatch, VectorEditBatchResult, VectorEditTransactionResult, VectorElevationMode,
        VectorFeatureEdit, VectorFeatureEditError, VectorFeatureEditSummary, VectorLayer,
        VectorLayerSnapshot, VectorLayerSnapshotError, VectorMeshData, VectorRenderMode,
        VectorStyle,
    };
}

/// Feature geometry and dataset I/O.
pub mod geometry {
    pub use rustial_engine::{
        bearing, geometry_bbox, geometry_centroid, interpolate_great_circle, linestring_length,
        polygon_area, ring_area, simplify_douglas_peucker, simplify_polygon_ring, stroke_line,
        triangulate_polygon, triangulate_polygon_with_holes, validate_feature, validate_geometry,
        validate_polygon, Feature, FeatureCollection, Geometry, GeometryValidationError,
        LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon, PropertyValue,
        RingWinding,
    };

    #[cfg(feature = "geojson")]
    pub use rustial_engine::{parse_geojson, parse_geojson_in_crs, GeoJsonError};

    #[cfg(feature = "shapefile")]
    pub use rustial_engine::{parse_shapefile, ShapefileError};
}

/// Dataset opening helpers (`open_dataset`, …).
pub use rustial_engine::data;

/// CRS helpers.
pub mod crs {
    pub use rustial_engine::{
        crs, source_xy_to_wgs84, wgs84_to_source_xy, CrsInfo, CrsTransform, CrsTransformError,
    };
}

/// Terrain and elevation sources.
pub mod terrain {
    pub use rustial_engine::{
        build_terrain_mesh, prepare_hillshade_raster, ElevationSource, FlatElevationSource,
        HttpElevationSource, PreparedHillshadeRaster, QuantizedMeshSource, TerrainConfig,
        TerrainError, TerrainManager, TerrainMeshData, TerrainRgbEncoding,
    };
}

/// Immutable model assets, import resources, placements, and prepared draws.
pub mod models {
    pub use rustial_engine::{
        import_model, load_gltf_asset, load_obj_asset, model_placement_horizontal_radius,
        prepare_model_draws, process_model_scene, validate_model_placement, AlphaMode,
        AltitudeMode, ModelAsset, ModelBounds, ModelFormat, ModelGeometry, ModelGeometryId,
        ModelImage, ModelImageId, ModelImportError, ModelLoadError, ModelMaterialId, ModelNode,
        ModelNodeId, ModelPlacement, ModelPrimitive, ModelProcessError, ModelResources, ModelScene,
        ModelSceneId, ModelTexture, ModelValidationError, PbrMaterial, PreparedModelDraw,
        ProcessedModelPrimitive,
    };
}

/// Indoor building levels and active-floor selection.
pub mod indoor {
    pub use rustial_engine::{IndoorBuilding, IndoorLevel, IndoorLevelError};
}

/// Scientific visualization overlays (grids, agents, markers, …).
pub mod visualization {
    pub use rustial_engine::{
        AgentInstance, AgentInstanceLayer, AgentInstanceSet, AgentKind, AltitudeMode, ColorRamp,
        ColorStop, ColumnInstance, ColumnInstanceSet, ConstructionGrid, ConstructionGridColors,
        ConstructionGridLayer, ConstructionGridPlacement, ConstructionGridSpacing, ExtrusionParams,
        GeoGrid, GridExtrusionLayer, GridScalarLayer, HaloInstance, HaloInstanceSet, HaloLayer,
        InstancedColumnLayer, LabeledStop, LegendSpec, MapMarkerInstance, MapMarkerInstanceSet,
        MapMarkerLayer, MarkerAlignment, MarkerGlyph, MarkerSizeMode, NormalizationMode,
        OverlayDepthPolicy, PointCloudLayer, PointInstance, PointInstanceSet, ScalarField2D,
        VisualizationOverlay,
    };
}

/// Style document types (MapLibre-inspired runtime).
pub mod style {
    pub use rustial_engine::{
        AmbientLight, BackgroundStyleLayer, CircleStyleLayer, ComputedDirectionalLight,
        ComputedLighting, ComputedSky, DirectionalLight, FillExtrusionStyleLayer, FillStyleLayer,
        GroundTranslucency, HeatmapStyleLayer, HillshadeStyleLayer, LightConfig, LineStyleLayer,
        MapStyle, RasterStyleLayer, ShadowConfig, SkyConfig, StyleDocument, StyleError, StyleLayer,
        StyleSource, SymbolStyleLayer, VectorStyleLayer,
    };

    #[cfg(feature = "style-json")]
    pub use rustial_engine::{parse_tilejson, parse_tilejson_value};
}

/// Picking and interaction.
pub mod picking {
    pub use rustial_engine::{
        EventEmitter, FeatureState, FeatureStateId, HitCategory, HitProvenance, InteractionButton,
        InteractionConfig, InteractionEvent, InteractionEventKind, InteractionManager,
        InteractionModifiers, InteractionTarget, InteractionTargetKind, ListenerId,
        NonPickableLayerKind, PickHit, PickOptions, PickQuery, PickResult, PickableLayerKind,
        PointerKind, QueriedFeature, QueryOptions, ScreenPoint,
    };
}

/// Map state and per-frame output.
pub mod map {
    pub use rustial_engine::{FrameOutput, MapState};
}

/// Bevy renderer host API.
///
/// Use [`GeoUiMarker`](bevy::GeoUiMarker) to anchor host UI to the map and
/// [`AttributionRoot`](bevy::AttributionRoot) to identify Rustial's attribution UI root.
///
/// ```
/// use rustial::{bevy::GeoUiMarker, GeoCoord};
///
/// // Add this component to the root Bevy Node of a map marker.
/// let marker = GeoUiMarker::new(GeoCoord::from_lat_lon(48.8566, 2.3522));
/// ```
#[cfg(feature = "bevy-renderer")]
pub mod bevy {
    pub use rustial_renderer_bevy::{
        attribution, backends_from_env, components, default_plugins, geo_to_vec3, overlays,
        painter, schedule, AttributionOverlay, AttributionPlugin, AttributionRoot,
        AttributionSources, DebugConfig, GeoAltitudeMode, GeoFrame, GeoFrameAxes, GeoTransform,
        GeoUiLabelRef, GeoUiMarker, GeoUiMarkerOccluder, HillshadeEntity, MapCamera, MapEntity,
        MapInputEnabled, MapStateResource, PainterSet, PerformanceTraceState, PlaceholderEntity,
        RustialBevyConfig, RustialBevyPlugin, RustialDirectionalLight, RustialFillLight,
        RustialSet, SharedHttpClientResource, SymbolGlyphProvider, SymbolIconProvider,
        SymbolIconTexture, SymbolIconTextureError, TerrainEntity,
        TerrainInteractionBuffersResource, TileEntity, TileFetchConfig,
    };

    /// Re-export of the Bevy renderer prelude.
    pub mod prelude {
        pub use rustial_renderer_bevy::prelude::*;
    }
}

/// Pure wgpu renderer.
#[cfg(feature = "wgpu-renderer")]
pub mod wgpu {
    pub use rustial_renderer_wgpu::{
        RenderParams, SymbolIconProvider, SymbolIconTexture, SymbolIconTextureError,
        TerrainInteractionBuffers, WgpuMapRenderer,
    };
}

/// Scena scene-graph renderer.
#[cfg(feature = "scena-renderer")]
pub mod scena {
    pub use rustial_renderer_scena::{
        geo_to_vec3, PainterPass, PainterPlan, PlatformSurface,
        PlatformSurface as ScenaPlatformSurface, ScenaMapRenderer, ScenaRendererError,
        SurfaceEvent, SurfaceEvent as ScenaSurfaceEvent,
    };
}

/// Common imports for application code.
pub mod prelude {
    pub use crate::{
        camera::{
            CameraMode, CameraProjection, EaseToOptions, FitBoundsOptions, FlyToOptions,
            GestureRecognizer, TouchContact, TouchPhase,
        },
        geometry::{Feature, FeatureCollection, Geometry, PropertyValue},
        layers::{Layer, LayerStack, VectorLayer, VectorStyle},
        map::MapState,
        math::{geodesic_distance, GeoCoord, TileId, WebMercator},
        models::{ModelAsset, ModelPlacement, ModelResources, PreparedModelDraw},
        picking::{
            EventEmitter, FeatureState, FeatureStateId, InteractionEvent, InteractionEventKind,
            ListenerId, PickOptions, PickQuery, QueriedFeature, QueryOptions,
        },
        terrain::TerrainConfig,
        visualization::{
            AgentInstance, AgentInstanceSet, AgentKind, AltitudeMode, ColorRamp, GeoGrid,
            HaloInstance, HaloInstanceSet, MapMarkerInstance, MapMarkerInstanceSet, ScalarField2D,
        },
        MapBuilder, RustialError,
    };

    pub use crate::data;

    #[cfg(feature = "bevy-renderer")]
    pub use crate::bevy::prelude::*;

    #[cfg(feature = "wgpu-renderer")]
    pub use crate::wgpu::WgpuMapRenderer;

    #[cfg(feature = "geojson")]
    pub use crate::geometry::parse_geojson;
}

// ---------------------------------------------------------------------------
// Flat re-exports for the types hosts use constantly.
// Prefer modules / prelude for new code; these stay for ergonomic `use rustial::X`.
// ---------------------------------------------------------------------------

pub use camera::{
    Camera, CameraAnimator, CameraConstraints, CameraController, CameraMode, CameraProjection,
    EaseToOptions, FitBoundsOptions, FitBoundsPadding, FlyToOptions, FreeCamera, InputEvent,
};
pub use geometry::{
    bearing, geometry_bbox, geometry_centroid, interpolate_great_circle, linestring_length,
    polygon_area, ring_area, simplify_douglas_peucker, simplify_polygon_ring, stroke_line,
    triangulate_polygon, triangulate_polygon_with_holes, Feature, FeatureCollection, Geometry,
    LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon, PropertyValue,
};
pub use layers::{
    BackgroundLayer, HillshadeLayer, HillshadeParams, ImageOverlayLayer, Layer, LayerId,
    LayerStack, ModelLayer, TileLayer, VectorEditBatch, VectorEditBatchResult,
    VectorEditTransactionResult, VectorElevationMode, VectorFeatureEdit, VectorFeatureEditError,
    VectorFeatureEditSummary, VectorLayer, VectorLayerSnapshot, VectorLayerSnapshotError,
    VectorMeshData, VectorRenderMode, VectorStyle,
};
pub use map::{FrameOutput, MapState};
pub use math::{
    geodesic_destination, geodesic_distance, tile_bounds_world, ElevationGrid, Ellipsoid, Frustum,
    GeoBounds, GeoCoord, Projection, TileCoord, TileId, WebMercator, WorldBounds, WorldCoord,
    EARTH_RADIUS_M, MAX_ZOOM,
};
pub use models::{
    import_model, ModelAsset, ModelFormat, ModelPlacement, ModelResources, PreparedModelDraw,
};
pub use picking::{
    EventEmitter, FeatureState, FeatureStateId, HitCategory, InteractionConfig, InteractionEvent,
    InteractionEventKind, InteractionManager, ListenerId, PickHit, PickOptions, PickQuery,
    PickResult, QueriedFeature, QueryOptions,
};
pub use style::{BackgroundStyleLayer, StyleDocument, StyleLayer};
pub use terrain::{
    ElevationSource, FlatElevationSource, TerrainConfig, TerrainError, TerrainMeshData,
};
pub use visualization::{
    AgentInstance, AgentInstanceSet, AgentKind, AltitudeMode, ColorRamp, ColorStop, ColumnInstance,
    ColumnInstanceSet, ExtrusionParams, GeoGrid, HaloInstance, HaloInstanceSet, MapMarkerInstance,
    MapMarkerInstanceSet, MarkerAlignment, MarkerGlyph, MarkerSizeMode, OverlayDepthPolicy,
    PointCloudLayer, PointInstance, PointInstanceSet, ScalarField2D, VisualizationOverlay,
};

/// Tile I/O types used by custom wgpu hosts.
pub use engine::{DecodedImage, TileData, TileError, TileResponse, TileSource, VisibleTile};

pub use crs::CrsInfo;

#[cfg(feature = "geojson")]
pub use geometry::{parse_geojson, GeoJsonError};

#[cfg(feature = "shapefile")]
pub use geometry::{parse_shapefile, ShapefileError};

#[cfg(feature = "bevy-renderer")]
pub use bevy::{
    backends_from_env, default_plugins, geo_to_vec3, AttributionOverlay, AttributionPlugin,
    AttributionSources, DebugConfig, GeoAltitudeMode, GeoFrame, GeoFrameAxes, GeoTransform,
    MapEntity, MapInputEnabled, MapStateResource, PerformanceTraceState, RustialBevyConfig,
    RustialBevyPlugin, RustialSet, TileFetchConfig,
};

#[cfg(feature = "wgpu-renderer")]
pub use wgpu::{
    RenderParams, SymbolIconProvider, SymbolIconTexture, SymbolIconTextureError,
    TerrainInteractionBuffers, WgpuMapRenderer,
};

#[cfg(feature = "scena-renderer")]
pub use scena::{
    PlatformSurface as ScenaPlatformSurface, ScenaMapRenderer, ScenaRendererError,
    SurfaceEvent as ScenaSurfaceEvent,
};
