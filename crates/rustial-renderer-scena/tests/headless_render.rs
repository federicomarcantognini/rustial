//! Headless smoke test for the scena map renderer.

use std::sync::Arc;

use rustial_engine::{
    tile_bounds_world, DecodedImage, MapState, TileData, TileId, VisibleTile, WebMercator,
    WorldCoord,
};
use rustial_renderer_scena::ScenaMapRenderer;

#[test]
fn headless_render_draws_visible_tile() {
    let width = 128u32;
    let height = 128u32;
    let tile = TileId::new(5, 16, 16);
    let bounds = tile_bounds_world(&tile);
    let center_world = WorldCoord::new(
        (bounds.min.position.x + bounds.max.position.x) * 0.5,
        (bounds.min.position.y + bounds.max.position.y) * 0.5,
        0.0,
    );
    let center_geo = WebMercator::unproject(&center_world);

    let mut state = MapState::new();
    state.set_viewport(width, height);
    state.set_camera_target(center_geo);
    state.set_camera_distance(1_700_000.0);
    state.set_camera_pitch(55_f64.to_radians());
    state.update_camera(1.0 / 60.0);

    let mut pixels = vec![0u8; 256 * 256 * 4];
    for (i, pixel) in pixels.chunks_exact_mut(4).enumerate() {
        let x = (i % 256) as u8;
        let y = (i / 256) as u8;
        pixel[0] = 200;
        pixel[1] = 40;
        pixel[2] = 40;
        pixel[3] = 255;
        let _ = (x, y);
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

    let mut renderer = ScenaMapRenderer::headless(width, height).expect("headless scena");
    renderer.render(&state).expect("render");

    let frame = renderer.frame_rgba8();
    assert_eq!(frame.len(), (width * height * 4) as usize);

    let mut max_channel = 0u8;
    for chunk in frame.chunks_exact(4) {
        max_channel = max_channel.max(chunk[0]).max(chunk[1]).max(chunk[2]);
    }
    assert!(
        max_channel > 8,
        "expected non-black headless output, max_channel={max_channel}"
    );
}
