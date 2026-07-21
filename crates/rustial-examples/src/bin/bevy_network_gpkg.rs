//! Bevy app that renders the first layer from `assets/Network.gpkg`.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use bevy::prelude::*;
use rustial::{
    data, default_plugins, FeatureCollection, MapStateResource, RustialBevyConfig,
    RustialBevyPlugin, VectorLayer, VectorStyle,
};
use std::{error::Error, io, path::PathBuf};

const CENTER: (f64, f64) = (51.1, 17.0);

fn main() -> Result<(), Box<dyn Error>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/Network.gpkg");
    let dataset = data::open_dataset(&path)?;
    let layer_name = dataset
        .layers()
        .first()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "GeoPackage has no layers"))?
        .name
        .clone();
    let features = dataset.read_layer(&layer_name)?;

    App::new()
        .add_plugins(default_plugins("rustial - Network.gpkg", (1440, 900)))
        .insert_resource(GpkgLayer(Some((layer_name, features))))
        .insert_resource(RustialBevyConfig {
            center: CENTER,
            zoom: 15,
            pitch: Some(58.0),
            max_pitch: Some(82.0),
            fog: false,
            ..default()
        })
        .add_plugins(RustialBevyPlugin)
        .add_systems(Startup, (add_gpkg_layer, add_light))
        .run();

    Ok(())
}

#[derive(Resource)]
struct GpkgLayer(Option<(String, FeatureCollection)>);

fn add_gpkg_layer(mut state: ResMut<MapStateResource>, mut layer: ResMut<GpkgLayer>) {
    let Some((name, features)) = layer.0.take() else {
        return;
    };

    state.0.push_layer(Box::new(VectorLayer::new(
        name,
        features,
        VectorStyle::line([0.05, 0.78, 0.92, 0.95], 3.0).with_elevation_offset(4.0),
    )));
}

fn add_light(mut commands: Commands) {
    commands.insert_resource(GlobalAmbientLight {
        color: Color::WHITE,
        brightness: 550.0,
        ..default()
    });
}
