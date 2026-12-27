//! Style-spec source entries and runtime source resolution.

use super::*;

/// Source kinds accepted by the JSON style spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StyleSpecSourceType {
    /// Raster tile source.
    #[serde(rename = "raster")]
    Raster,
    /// Raster DEM / terrain source.
    #[serde(rename = "raster-dem")]
    RasterDem,
    /// GeoJSON source.
    #[serde(rename = "geojson")]
    GeoJson,
    /// Vector-tile-like source.
    #[serde(rename = "vector")]
    Vector,
    /// Image source.
    #[serde(rename = "image")]
    Image,
    /// Video source.
    #[serde(rename = "video")]
    Video,
    /// Canvas source.
    #[serde(rename = "canvas")]
    Canvas,
    /// Model source.
    #[serde(rename = "model")]
    Model,
    /// Raster-array source for multi-band flow data.
    #[serde(rename = "raster-array")]
    RasterArray,
}

impl StyleSpecSourceType {
    pub(super) fn runtime_kind(self) -> StyleSourceKind {
        match self {
            StyleSpecSourceType::Raster => StyleSourceKind::Raster,
            StyleSpecSourceType::RasterDem => StyleSourceKind::Terrain,
            StyleSpecSourceType::GeoJson => StyleSourceKind::GeoJson,
            StyleSpecSourceType::Vector => StyleSourceKind::VectorTile,
            StyleSpecSourceType::Image => StyleSourceKind::Image,
            StyleSpecSourceType::Video => StyleSourceKind::Video,
            StyleSpecSourceType::Canvas => StyleSourceKind::Canvas,
            StyleSpecSourceType::Model => StyleSourceKind::Model,
            StyleSpecSourceType::RasterArray => StyleSourceKind::RasterArray,
        }
    }
}

/// Declarative source entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecSource {
    /// Source type.
    #[serde(rename = "type")]
    pub source_type: StyleSpecSourceType,
    /// Optional URL.
    #[serde(default)]
    pub url: Option<String>,
    /// Optional tile URL templates.
    #[serde(default)]
    pub tiles: Vec<String>,
    /// Optional arbitrary metadata.
    #[serde(default)]
    pub metadata: HashMap<String, Value>,
    /// Optional inline data payload, typically GeoJSON.
    #[serde(default)]
    pub data: Option<Value>,
    /// Optional attribution string.
    #[serde(default)]
    pub attribution: Option<String>,
    /// Optional source tile size in pixels.
    #[serde(default, rename = "tileSize")]
    pub tile_size: Option<u16>,
    /// Optional minimum source zoom.
    #[serde(default)]
    pub minzoom: Option<f32>,
    /// Optional maximum source zoom.
    #[serde(default)]
    pub maxzoom: Option<f32>,
    /// Optional geographic source bounds `[west, south, east, north]`.
    #[serde(default)]
    pub bounds: Option<[f64; 4]>,
    /// Optional tile scheme such as `xyz` or `tms`.
    #[serde(default)]
    pub scheme: Option<String>,
    /// Optional georeferenced image/video/canvas coordinates.
    #[serde(default)]
    pub coordinates: Vec<[f64; 2]>,
    /// Whether GeoJSON point clustering is enabled.
    #[serde(default)]
    pub cluster: Option<bool>,
    /// Maximum zoom level at which GeoJSON clusters are generated.
    #[serde(default, rename = "clusterMaxZoom")]
    pub cluster_max_zoom: Option<u8>,
    /// Clustering radius in screen pixels.
    #[serde(default, rename = "clusterRadius")]
    pub cluster_radius: Option<f64>,
    /// Minimum point count required to form a cluster.
    #[serde(default, rename = "clusterMinPoints")]
    pub cluster_min_points: Option<usize>,
    /// Promote a feature property to the stable feature id.
    #[serde(default, rename = "promoteId")]
    pub promote_id: Option<Value>,
    /// Generate stable sequential feature ids when no id exists.
    #[serde(default, rename = "generateId")]
    pub generate_id: Option<bool>,
    /// Whether line metrics are required for line-gradient semantics.
    #[serde(default, rename = "lineMetrics")]
    pub line_metrics: Option<bool>,
    /// GeoJSON/vector tile buffer size in tile units.
    #[serde(default)]
    pub buffer: Option<f64>,
    /// GeoJSON simplification tolerance.
    #[serde(default)]
    pub tolerance: Option<f64>,
    /// Volatile cache hint.
    #[serde(default)]
    pub volatile: Option<bool>,
}

impl StyleSpecSource {
    /// Resolve inline tile metadata and fetched TileJSON for host source
    /// construction. Explicit style options override fetched metadata, matching
    /// MapLibre's `loadTileJson`; attribution HTML is retained verbatim.
    ///
    /// This does not fetch `url` or construct a runtime source. The host owns
    /// those operations. Only tiled source types are accepted.
    pub fn tilejson_metadata(
        &self,
        fetched: Option<&TileJson>,
    ) -> Result<TileJson, crate::TileJsonError> {
        use crate::{TileJsonError, TileScheme};
        if !matches!(
            self.source_type,
            StyleSpecSourceType::Raster
                | StyleSpecSourceType::RasterDem
                | StyleSpecSourceType::Vector
                | StyleSpecSourceType::RasterArray
        ) {
            return Err(TileJsonError::InvalidField {
                field: "type",
                reason: "expected a tiled source".into(),
            });
        }

        let mut metadata = fetched.cloned().unwrap_or_default();
        if !self.tiles.is_empty() {
            metadata.tiles.clone_from(&self.tiles);
        }
        if let Some(attribution) = &self.attribution {
            metadata.attribution = Some(attribution.clone());
        }
        for (field, value, destination) in [
            ("minzoom", self.minzoom, &mut metadata.min_zoom),
            ("maxzoom", self.maxzoom, &mut metadata.max_zoom),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || !(0.0..=30.0).contains(&value) || value.fract() != 0.0 {
                    return Err(TileJsonError::InvalidField {
                        field,
                        reason: "expected an integer zoom in 0..=30".into(),
                    });
                }
                *destination = value as u8;
            }
        }
        if let Some(bounds) = self.bounds {
            metadata.bounds = Some(bounds);
        }
        if let Some(scheme) = &self.scheme {
            metadata.scheme = match scheme.as_str() {
                "xyz" => TileScheme::Xyz,
                "tms" => TileScheme::Tms,
                _ => {
                    return Err(TileJsonError::InvalidField {
                        field: "scheme",
                        reason: "expected xyz or tms".into(),
                    })
                }
            };
        }
        if metadata.tiles.is_empty() {
            return Err(TileJsonError::MissingField("tiles"));
        }
        if metadata.min_zoom > metadata.max_zoom {
            return Err(TileJsonError::InvalidField {
                field: "maxzoom",
                reason: "maxzoom must be >= minzoom".into(),
            });
        }
        Ok(metadata)
    }

    pub(super) fn apply_runtime_options(&self, mut source: StyleSource) -> StyleSource {
        match &mut source {
            StyleSource::Raster(raster) => {
                apply_tile_selection_options(&mut raster.selection, self);
            }
            StyleSource::VectorTile(vector) => {
                apply_tile_selection_options(&mut vector.selection, self);
            }
            StyleSource::Image(image) => {
                apply_tile_selection_options(&mut image.selection, self);
            }
            StyleSource::GeoJson(geojson) => {
                if self.cluster.unwrap_or(false) && !geojson.is_clustered() {
                    let mut options = crate::cluster::ClusterOptions::default();
                    if let Some(max_zoom) = self.cluster_max_zoom {
                        options.max_zoom = max_zoom;
                    }
                    if let Some(radius) = self.cluster_radius {
                        options.radius = radius;
                    }
                    if let Some(min_points) = self.cluster_min_points {
                        options.min_points = min_points.max(1);
                    }
                    *geojson = geojson.clone().with_clustering(options);
                }
            }
            StyleSource::Terrain(_)
            | StyleSource::Video(_)
            | StyleSource::Canvas(_)
            | StyleSource::Model(_)
            | StyleSource::RasterArray(_) => {}
        }
        source
    }
}

fn apply_tile_selection_options(
    selection: &mut crate::tiles::tile_manager::TileSelectionConfig,
    source: &StyleSpecSource,
) {
    if let Some(minzoom) = source.minzoom {
        selection.source_min_zoom = minzoom.floor().clamp(0.0, 22.0) as u8;
    }
    if let Some(maxzoom) = source.maxzoom {
        selection.source_max_zoom = maxzoom.ceil().clamp(0.0, 22.0) as u8;
    }
    if selection.source_min_zoom > selection.source_max_zoom {
        std::mem::swap(
            &mut selection.source_min_zoom,
            &mut selection.source_max_zoom,
        );
    }
}

#[cfg(test)]
mod attribution_metadata_tests {
    use super::*;

    #[test]
    fn explicit_style_metadata_overrides_tilejson_and_reaches_raster_config() {
        let source: StyleSpecSource = serde_json::from_value(serde_json::json!({
            "type": "raster",
            "url": "https://example.org/tiles.json",
            "tiles": ["https://override.example/{z}/{x}/{y}.png"],
            "attribution": "<a href=\"https://override.example\">Override</a>",
            "minzoom": 3, "maxzoom": 17, "scheme": "tms"
        }))
        .unwrap();
        let fetched = TileJson {
            tiles: vec!["https://old.example/{z}/{x}/{y}".into()],
            attribution: Some("Old credits".into()),
            max_zoom: 6,
            ..Default::default()
        };
        let resolved = source.tilejson_metadata(Some(&fetched)).unwrap();
        let config =
            crate::PooledRasterTileSourceConfig::from_style_source(&source, Some(&fetched))
                .unwrap();
        assert_eq!(config.attribution, resolved.attribution);
        assert_eq!(config.attribution, source.attribution);
        assert_eq!((config.source_min_zoom, config.source_max_zoom), (3, 17));
        assert_eq!(
            config.url_template,
            "https://override.example/{z}/{x}/{-y}.png"
        );
        assert_eq!(fetched.max_zoom, 6);
    }

    #[test]
    fn absent_style_attribution_inherits_tilejson_but_explicit_empty_clears() {
        let mut source: StyleSpecSource = serde_json::from_value(serde_json::json!({
            "type": "raster", "url": "https://example.org/tiles.json"
        }))
        .unwrap();
        let mut fetched = TileJson::with_tiles(vec!["https://example.org/{z}/{x}/{y}".into()]);
        fetched.attribution = Some("Provider".into());
        assert_eq!(
            source
                .tilejson_metadata(Some(&fetched))
                .unwrap()
                .attribution,
            fetched.attribution
        );
        source.attribution = Some(String::new());
        assert_eq!(
            source
                .tilejson_metadata(Some(&fetched))
                .unwrap()
                .attribution,
            Some(String::new())
        );
    }

    #[test]
    fn metadata_conversion_rejects_unresolved_or_invalid_sources() {
        let mut source: StyleSpecSource = serde_json::from_value(serde_json::json!({
            "type": "raster", "url": "https://example.org/tiles.json"
        }))
        .unwrap();
        assert!(source.tilejson_metadata(None).is_err());
        source.tiles = vec!["https://example.org/{z}/{x}/{y}".into()];
        source.minzoom = Some(3.5);
        assert!(source.tilejson_metadata(None).is_err());
        source.minzoom = Some(0.0);
        source.scheme = Some("invalid".into());
        assert!(source.tilejson_metadata(None).is_err());
    }
}
