//! Minimal headless scena map render.
//!
//! Builds a synthetic raster tile around Wrocław, syncs it through
//! [`ScenaMapRenderer`], and prints the centre pixel of the readback.
//!
//! Run with:
//! `cargo run -p rustial-examples --no-default-features --features scena-examples --bin scena_basic`

use std::sync::Arc;

use rustial::{
    tile_bounds_world, DecodedImage, MapState, ScenaMapRenderer, TileData, TileId, VisibleTile,
    WebMercator, WorldCoord,
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 480;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let tile = TileId::new(10, 562, 340);
    let bounds = tile_bounds_world(&tile);
    let center_world = WorldCoord::new(
        (bounds.min.position.x + bounds.max.position.x) * 0.5,
        (bounds.min.position.y + bounds.max.position.y) * 0.5,
        0.0,
    );
    let center_geo = WebMercator::unproject(&center_world);

    let mut state = MapState::new();
    state.set_viewport(WIDTH, HEIGHT);
    state.set_camera_target(center_geo);
    state.set_camera_distance(8_000.0);
    state.set_camera_pitch(55_f64.to_radians());
    state.set_camera_yaw(15_f64.to_radians());
    state.update_camera(1.0 / 60.0);

    let mut pixels = vec![0u8; 256 * 256 * 4];
    for (i, pixel) in pixels.chunks_exact_mut(4).enumerate() {
        let x = (i % 256) as u8;
        let y = (i / 256) as u8;
        pixel[0] = 80u8.saturating_add(x / 4);
        pixel[1] = 120u8.saturating_add(y / 3);
        pixel[2] = 60u8.saturating_add((x ^ y) & 31);
        pixel[3] = 255;
    }

    state.set_visible_tiles(vec![VisibleTile {
        target: tile,
        actual: tile,
        data: Some(TileData::Raster(DecodedImage::new(
            256,
            256,
            Arc::new(pixels),
        ))),
        fade_opacity: 1.0,
    }]);

    let mut renderer = ScenaMapRenderer::headless(WIDTH, HEIGHT)?;
    renderer.render(&state)?;

    let frame = renderer.frame_rgba8();
    let idx = (((HEIGHT / 2) * WIDTH + (WIDTH / 2)) * 4) as usize;
    let center = &frame[idx..idx + 4];
    println!(
        "scena_basic center_rgba={center:?} lat={} lon={}",
        center_geo.lat, center_geo.lon
    );
    Ok(())
}
