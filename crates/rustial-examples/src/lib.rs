#![deny(unsafe_code)]

use rustial::{AwsTerrainSource, ElevationSource, MapTilerTerrainSource};

pub use rustial::MAPTILER_API_KEY_ENV;

pub mod flyto_showcase;
pub mod visualization_showcase;

#[cfg(feature = "wgpu-examples")]
pub mod wgpu_example;

pub const MAPTILER_MAP_ID_ENV: &str = "MAPTILER_MAP_ID";
pub const DEFAULT_MAPTILER_MAP_ID: &str = "outdoor-v2";

pub fn terrain_elevation_source_from_env() -> Box<dyn ElevationSource> {
    if let Some(source) = maptiler_api_key_from_env().map(MapTilerTerrainSource::new) {
        return Box::new(source);
    }

    log::warn!(
        "{MAPTILER_API_KEY_ENV} is not set; falling back to AWS Terrain Tiles. Set {MAPTILER_API_KEY_ENV} to use MapTiler Terrain-RGB v2."
    );
    Box::new(AwsTerrainSource::new())
}

#[cfg(feature = "bevy-examples")]
pub fn bevy_map_tile_config_from_env() -> rustial::TileFetchConfig {
    let mut config = rustial::TileFetchConfig {
        max_cached: 2_048,
        max_visible_per_frame: 128,
        ..rustial::TileFetchConfig::default()
    };

    let Some(url_template) = maptiler_map_tile_url_template_from_env() else {
        log::warn!(
            "{MAPTILER_API_KEY_ENV} is not set; using the default raster basemap. Set {MAPTILER_API_KEY_ENV} to use MapTiler map tiles."
        );
        return config;
    };

    config.url_template = url_template;
    config.source_min_zoom = 0;
    config.source_max_zoom = 22;
    config
}

pub fn maptiler_map_tile_url_template_from_env() -> Option<String> {
    let api_key = maptiler_api_key_from_env()?;
    let map_id = std::env::var(MAPTILER_MAP_ID_ENV)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| DEFAULT_MAPTILER_MAP_ID.to_owned());

    Some(format!(
        "https://api.maptiler.com/maps/{map_id}/{{z}}/{{x}}/{{y}}.png?key={api_key}"
    ))
}

/// Build shared raster HTTP tile-source config for examples.
///
/// Supported overrides:
/// - `RUSTIAL_TILE_URL`
/// - `RUSTIAL_TILE_USER_AGENT`
/// - `RUSTIAL_TILE_MIN_ZOOM`
/// - `RUSTIAL_TILE_MAX_ZOOM`
/// - `RUSTIAL_TILE_MAX_CONCURRENT`
/// - `RUSTIAL_TILE_MAX_CACHED`
pub fn raster_tile_source_config_from_env() -> rustial_engine::PooledRasterTileSourceConfig {
    let mut config = rustial_engine::PooledRasterTileSourceConfig::default();

    if let Ok(url) = std::env::var("RUSTIAL_TILE_URL") {
        config.url_template = url;
    } else if let Some(url) = maptiler_map_tile_url_template_from_env() {
        config.url_template = url;
        config.source_min_zoom = 0;
        config.source_max_zoom = 22;
    }

    let user_agent = std::env::var("RUSTIAL_TILE_USER_AGENT")
        .ok()
        .filter(|value| !value.trim().is_empty());
    if let Some(user_agent) = user_agent {
        if let Some((_, value)) = config
            .headers
            .iter_mut()
            .find(|(name, _)| name.eq_ignore_ascii_case("User-Agent"))
        {
            *value = user_agent;
        } else {
            config.headers.push(("User-Agent".into(), user_agent));
        }
    }

    config.source_min_zoom = std::env::var("RUSTIAL_TILE_MIN_ZOOM")
        .ok()
        .and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(config.source_min_zoom);
    config.source_max_zoom = std::env::var("RUSTIAL_TILE_MAX_ZOOM")
        .ok()
        .and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(config.source_max_zoom);
    config.max_concurrent = std::env::var("RUSTIAL_TILE_MAX_CONCURRENT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(config.max_concurrent);
    config.max_cached = std::env::var("RUSTIAL_TILE_MAX_CACHED")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(config.max_cached);

    config
}

fn maptiler_api_key_from_env() -> Option<String> {
    std::env::var(MAPTILER_API_KEY_ENV)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}
