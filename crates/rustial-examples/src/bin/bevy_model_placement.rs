//! Place a 3D model on the map.
//!
//! Run with: `cargo run -p rustial-examples --bin model_placement`

fn main() {
    println!("rustial model placement example");
    println!();

    // Sketch of the API:
    //
    // ```rust
    // use rustial::{
    //     MapBuilder, ModelInstance, ModelMesh, ModelLayer,
    //     AltitudeMode, GeoCoord, LayerStack,
    // };
    //
    // let mesh = ModelMesh {
    //     positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    //     normals: vec![[0.0, 0.0, 1.0]; 3],
    //     uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    //     indices: vec![0, 1, 2],
    // };
    //
    // let mut instance = ModelInstance::new(
    //     GeoCoord::from_lat_lon(48.8566, 2.3522), // Paris
    //     mesh,
    // );
    // instance.altitude_mode = AltitudeMode::ClampToGround;
    // instance.scale = 100.0;
    //
    // let mut model_layer = ModelLayer::new("models");
    // model_layer.add(instance);
    //
    // let mut layers = LayerStack::new();
    // layers.push(Box::new(model_layer));
    //
    // let state = MapBuilder::new()
    //     .center(48.8566, 2.3522)
    //     .zoom(14)
    //     .layers(layers)
    //     .build();
    // ```
}
