use bevy::asset::AssetPlugin;
use bevy::prelude::*;
use bevy::render::settings::{RenderCreation, WgpuSettings};
use bevy::render::RenderPlugin;
use rustial_renderer_bevy::RustialBevyPlugin;

#[test]
fn rustial_plugin_builds_without_duplicate_required_components() {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin::default(),
        RenderPlugin {
            render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                backends: None,
                ..default()
            })),
            ..default()
        },
    ));
    app.add_plugins(RustialBevyPlugin);
}
