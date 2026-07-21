//! Bevy app demonstrating runtime camera-mode switching via a UI button.
//!
//! Run with: `cargo run -p rustial-examples --bin bevy_camera_switch`
//!
//! A button in the bottom-left corner toggles between **Perspective**
//! and **Orthographic** camera projection.  The built-in Space-bar
//! shortcut continues to work in parallel.
//!
//! Controls (built into the plugin):
//! - Left-drag: pan
//! - Right-drag: rotate (yaw/pitch)
//! - Mouse wheel: zoom
//! - Space: toggle perspective / orthographic
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use bevy::prelude::*;
use rustial::{
    default_plugins, CameraMode, DebugConfig, MapStateResource, RustialBevyConfig,
    RustialBevyPlugin,
};

// ---------------------------------------------------------------------------
// Components
// ---------------------------------------------------------------------------

/// Marker for the camera-mode toggle button.
#[derive(Component)]
struct CameraModeButton;

/// Marker for the button label text.
#[derive(Component)]
struct CameraModeLabel;

// ---------------------------------------------------------------------------
// Systems
// ---------------------------------------------------------------------------

/// Spawn the toggle button UI.
fn spawn_ui(mut commands: Commands) {
    commands
        .spawn(Node {
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            justify_content: JustifyContent::FlexStart,
            align_items: AlignItems::FlexEnd,
            padding: UiRect::all(Val::Px(16.0)),
            ..default()
        })
        .with_children(|parent| {
            parent
                .spawn((
                    Button,
                    Node {
                        padding: UiRect::axes(Val::Px(20.0), Val::Px(12.0)),
                        border_radius: BorderRadius::all(Val::Px(6.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.15, 0.15, 0.15, 0.85)),
                    CameraModeButton,
                ))
                .with_child((
                    Text::new("Perspective"),
                    TextFont {
                        font_size: FontSize::Px(18.0),
                        ..default()
                    },
                    TextColor(Color::WHITE),
                    CameraModeLabel,
                ));
        });
}

/// React to button presses and toggle the camera mode.
fn toggle_camera_mode(
    interaction: Query<&Interaction, (Changed<Interaction>, With<CameraModeButton>)>,
    mut state: ResMut<MapStateResource>,
    mut label: Query<&mut Text, With<CameraModeLabel>>,
) {
    for &interaction in &interaction {
        if interaction == Interaction::Pressed {
            let new_mode = match state.0.camera().mode() {
                CameraMode::Perspective => CameraMode::Orthographic,
                CameraMode::Orthographic => CameraMode::Perspective,
            };
            state.0.set_camera_mode(new_mode);
            if let Ok(mut text) = label.single_mut() {
                *text = Text::new(match new_mode {
                    CameraMode::Perspective => "Perspective",
                    CameraMode::Orthographic => "Orthographic",
                });
            }
        }
    }
}

/// Keep the label in sync when Space-bar toggles the mode.
fn sync_label(state: Res<MapStateResource>, mut label: Query<&mut Text, With<CameraModeLabel>>) {
    if let Ok(mut text) = label.single_mut() {
        let expected = match state.0.camera().mode() {
            CameraMode::Perspective => "Perspective",
            CameraMode::Orthographic => "Orthographic",
        };
        if text.0 != expected {
            *text = Text::new(expected);
        }
    }
}

/// Visual feedback: lighten the button on hover.
#[allow(clippy::type_complexity)]
fn button_visuals(
    mut interaction_query: Query<
        (&Interaction, &mut BackgroundColor),
        (Changed<Interaction>, With<CameraModeButton>),
    >,
) {
    for (&interaction, mut bg) in &mut interaction_query {
        *bg = match interaction {
            Interaction::Pressed => BackgroundColor(Color::srgba(0.30, 0.30, 0.30, 0.9)),
            Interaction::Hovered => BackgroundColor(Color::srgba(0.25, 0.25, 0.25, 0.9)),
            Interaction::None => BackgroundColor(Color::srgba(0.15, 0.15, 0.15, 0.85)),
        };
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    App::new()
        .add_plugins(default_plugins("rustial - Bevy camera switch", (1280, 720)))
        .insert_resource(RustialBevyConfig {
            center: (51.1, 17.0),
            zoom: 10,
            debug: DebugConfig {
                overlay: true,
                log_console: false,
                log_file_txt: false,
                log_file_csv: true,
                log_file_jpg: true,
                ..default()
            },
            ..default()
        })
        .add_plugins(RustialBevyPlugin)
        .add_systems(Startup, spawn_ui)
        .add_systems(Update, (toggle_camera_mode, sync_label, button_visuals))
        .run();
}
