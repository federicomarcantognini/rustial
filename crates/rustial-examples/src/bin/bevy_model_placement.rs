//! Import, validate, place, and prepare a 3D model for rendering.
//!
//! Run with:
//! `cargo run -p rustial-examples --bin bevy_model_placement --features bevy-examples -- path\building.glb`
//!
//! The importer is renderer-independent. The resulting prepared draws are the
//! same records consumed by Rustial's WGPU and Bevy model renderers.

use rustial::models::{import_model, ModelFormat, ModelPlacement, ModelResources};
use rustial::{GeoCoord, MapState};
use std::path::Path;

fn main() {
    let path = std::env::args_os().nth(1).expect("model path is required");
    let path = Path::new(&path);
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default();
    let format = ModelFormat::from_extension(extension).expect("supported model extension");
    let bytes = std::fs::read(path).expect("model file should be readable");

    // External glTF buffers/images and OBJ MTL resources are supplied through
    // ModelResources. This example intentionally uses self-contained inputs.
    let asset = import_model(format, &bytes, &ModelResources::new())
        .expect("model should import and validate");
    let position = GeoCoord::from_lat_lon(48.8566, 2.3522);
    let mut placement = ModelPlacement::new(asset, position);
    placement.scale = 1.0;

    let mut state = MapState::new();
    state.jump_to(position, 1_000.0, Some(0.7), None);
    state.set_model_placements(vec![placement]);
    state.update();

    println!(
        "prepared {} model draws at ({}, {})",
        state.model_draws().len(),
        position.lat,
        position.lon
    );
}
