//! Bevy app that renders the first layer of a GeoPackage.
//!
//! Run with: `cargo run -p rustial-examples --bin bevy_network_gpkg -- <file.gpkg>`
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use bevy::prelude::*;
use rustial::{
    data, default_plugins, FeatureCollection, MapStateResource, RustialBevyConfig,
    RustialBevyPlugin, VectorLayer, VectorStyle,
};
use std::{error::Error, io, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "usage: bevy_network_gpkg <file.gpkg>",
            )
        })?;
    let dataset = data::open_dataset(&path)?;
    let layer = dataset
        .layers()
        .first()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "GeoPackage has no layers"))?;
    let layer_name = layer.name.clone();
    let center = layer.wgs84_bounds()?.map_or((0.0, 0.0), |bounds| {
        (
            (bounds.south() + bounds.north()) / 2.0,
            (bounds.west() + bounds.east()) / 2.0,
        )
    });
    let features = dataset.read_layer(&layer_name)?;

    App::new()
        .add_plugins(default_plugins("rustial - GeoPackage", (1440, 900)))
        .insert_resource(GpkgLayer(Some((layer_name, features))))
        .insert_resource(RustialBevyConfig {
            center,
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

    state.push_layer(Box::new(VectorLayer::new(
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
