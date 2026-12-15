//! Reusable UI control for choosing an indoor building level.

use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use rustial_engine::IndoorLevel;

/// UI node that builds a row of floor buttons and exposes the selected level.
///
/// Attach this component to a Bevy `Node`. Read `active_level()` from the
/// component and use [`IndoorBuilding::level_filter`](rustial_engine::IndoorBuilding::level_filter)
/// to apply the choice to indoor vector features.
#[derive(Component, Debug, Clone)]
pub struct IndoorFloorPicker {
    building_id: String,
    levels: Vec<IndoorLevel>,
    active_level: Option<i32>,
}

impl IndoorFloorPicker {
    /// Create a picker for one building, preserving the building's floor order.
    pub fn new(building: &rustial_engine::IndoorBuilding) -> Self {
        Self {
            building_id: building.id.clone(),
            levels: building.levels().cloned().collect(),
            active_level: building.active_level(),
        }
    }

    /// Building identifier displayed by this picker.
    pub fn building_id(&self) -> &str {
        &self.building_id
    }

    /// Current selected level.
    pub fn active_level(&self) -> Option<i32> {
        self.active_level
    }

    /// Available levels, ordered by their numeric value.
    pub fn levels(&self) -> &[IndoorLevel] {
        &self.levels
    }

    /// Select a level represented by this picker.
    pub fn select_level(&mut self, value: i32) -> bool {
        if self.levels.iter().any(|level| level.value == value) {
            self.active_level = Some(value);
            true
        } else {
            false
        }
    }
}

#[derive(Component)]
pub(crate) struct IndoorFloorOption {
    picker: Entity,
    level: i32,
}

pub(crate) fn build_floor_pickers(
    mut commands: Commands,
    mut pickers: Query<(Entity, &IndoorFloorPicker, &mut Node), Added<IndoorFloorPicker>>,
) {
    for (entity, picker, mut node) in &mut pickers {
        node.flex_direction = FlexDirection::Row;
        node.align_items = AlignItems::Center;
        commands.entity(entity).with_children(|parent| {
            for level in &picker.levels {
                let label = level
                    .name
                    .clone()
                    .unwrap_or_else(|| level.value.to_string());
                parent
                    .spawn((
                        Button::default(),
                        IndoorFloorOption {
                            picker: entity,
                            level: level.value,
                        },
                        BackgroundColor(unselected_color()),
                        Node {
                            padding: UiRect::axes(px(10.0), px(6.0)),
                            margin: UiRect::right(px(4.0)),
                            ..default()
                        },
                    ))
                    .with_children(|button| {
                        button.spawn((
                            Text::new(label),
                            TextFont {
                                font_size: 14.0.into(),
                                ..default()
                            },
                            TextColor(Color::WHITE),
                        ));
                    });
            }
        });
    }
}

pub(crate) fn update_floor_picker_interaction(
    mut buttons: Query<(&IndoorFloorOption, Option<&Hovered>, &mut BackgroundColor)>,
    pickers: Query<&IndoorFloorPicker>,
) {
    for (option, hovered, mut color) in &mut buttons {
        let selected = pickers
            .get(option.picker)
            .is_ok_and(|picker| picker.active_level == Some(option.level));
        *color = BackgroundColor(if selected {
            Color::srgb(0.12, 0.38, 0.68)
        } else if hovered.is_some_and(|hovered| hovered.0) {
            Color::srgb(0.24, 0.3, 0.38)
        } else {
            unselected_color()
        });
    }
}

pub(crate) fn select_floor(
    event: On<Activate>,
    options: Query<&IndoorFloorOption>,
    mut pickers: Query<&mut IndoorFloorPicker>,
) {
    let Ok(option) = options.get(event.entity) else {
        return;
    };
    if let Ok(mut picker) = pickers.get_mut(option.picker) {
        picker.select_level(option.level);
    }
}

fn unselected_color() -> Color {
    Color::srgb(0.16, 0.18, 0.22)
}
