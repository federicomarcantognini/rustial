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

    let visible_tile = |rgba: [u8; 4]| VisibleTile {
        target: tile,
        actual: tile,
        data: Some(TileData::Raster(DecodedImage::new(
            1,
            1,
            Arc::new(rgba.to_vec()),
        ))),
        fade_opacity: 1.0,
    };

    let mut renderer = ScenaMapRenderer::headless(width, height).expect("headless scena");
    state.set_visible_tiles(vec![visible_tile([200, 40, 40, 255])]);
    renderer.render(&state).expect("render original imagery");
    let before = renderer.frame_rgba8().to_vec();
    assert_eq!(before.len(), (width * height * 4) as usize);
    state.set_visible_tiles(vec![visible_tile([40, 40, 200, 255])]);
    renderer.render(&state).expect("render replacement imagery");
    assert!(
        before
            .chunks_exact(4)
            .zip(renderer.frame_rgba8().chunks_exact(4))
            .any(|(a, b)| a[0] > a[2].saturating_add(30) && b[2] > b[0].saturating_add(30)),
        "expected a red pixel to become blue without moving the map"
    );
}
