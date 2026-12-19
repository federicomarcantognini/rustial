//! Opt-in, viewport-local provider credits.
//!
//! Add [`AttributionPlugin`] and insert [`AttributionOverlay`] on the
//! [`MapCamera`]. No camera, window or UI is created until a camera opts in.
//! Credits are plain text, not executable HTML or clickable links. Providers
//! requiring interactive links need a host-owned attribution UI instead.

use crate::{components::MapCamera, MapStateResource};
use bevy::prelude::*;
use std::collections::BTreeMap;

/// Credits for loaded, currently used host-owned sources, keyed by source id.
///
/// Hosts add entries after successful source configuration and remove them when
/// a source is unloaded or no longer used. The plugin automatically combines
/// these with the built-in HTTP source. It cannot infer visibility of arbitrary
/// engine layers from TileJSON alone.
#[derive(Resource, Default, Debug)]
pub struct AttributionSources {
    /// Attribution HTML for each loaded/used source.
    pub attributions: BTreeMap<String, String>,
}

impl AttributionSources {
    /// Register resolved TileJSON credits, or remove stale credits if absent.
    pub fn set_tilejson(
        &mut self,
        source_id: impl Into<String>,
        metadata: &rustial_engine::TileJson,
    ) {
        let source_id = source_id.into();
        if let Some(attribution) = &metadata.attribution {
            self.attributions.insert(source_id, attribution.clone());
        } else {
            self.attributions.remove(&source_id);
        }
    }
}

/// Enables maintenance of attribution UI for opted-in map cameras.
///
/// Requires Bevy's UI/text plugins (normally supplied by `DefaultPlugins`).
/// This plugin does not enable attribution automatically on any camera.
pub struct AttributionPlugin;

impl Plugin for AttributionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AttributionSources>();
        app.add_systems(Update, sync_attribution);
    }
}

/// Opt a [`MapCamera`] into a bottom-right attribution panel.
///
/// Removing this component removes its UI. Setting an empty string hides it.
/// For the built-in HTTP source, `None` follows `TileFetchConfig::attribution`
/// dynamically and combines them with [`AttributionSources`], deduplicated.
/// An explicit override replaces that combined list.
#[derive(Component, Clone, Debug, Default)]
pub struct AttributionOverlay {
    /// Optional credits override, accepting plain text or simple HTML.
    pub attribution: Option<String>,
}

/// Identifies the root UI node spawned by [`AttributionPlugin`].
///
/// Use `With<AttributionRoot>` to find the panel root or
/// `Without<AttributionRoot>` to exclude it from queries on UI roots targeting
/// the same camera. Manage the panel through [`AttributionOverlay`] on the
/// camera, not by changing this component.
#[derive(Component)]
pub struct AttributionRoot(Entity);

#[derive(Component)]
struct AttributionText(Entity);

fn sync_attribution(
    mut commands: Commands,
    (map, ui_scale): (Option<Res<MapStateResource>>, Option<Res<UiScale>>),
    sources: Res<AttributionSources>,
    cameras: Query<(Entity, &Camera, &AttributionOverlay), With<MapCamera>>,
    mut roots: Query<(Entity, &AttributionRoot, &mut Node, &mut Visibility)>,
    mut texts: Query<(&AttributionText, &mut Text)>,
    #[cfg(feature = "http-tiles")] config: Option<Res<crate::TileFetchConfig>>,
) {
    let scale = ui_scale.as_ref().map_or(1.0, |scale| scale.0);
    // The map resource supplies current-frame logical bounds, not the camera's
    // computed target information (which may still describe the previous frame).
    // UiTargetCamera applies the target/viewport origin itself: never add rect.min.
    let size = map.as_ref().map(|map| map.logical_viewport_rect().size());
    for (entity, root, _, _) in &mut roots {
        if cameras.get(root.0).is_err() {
            commands.entity(entity).despawn();
        }
    }
    for (camera_entity, camera, overlay) in &cameras {
        #[cfg(feature = "http-tiles")]
        let builtin = config
            .as_ref()
            .and_then(|config| config.attribution.as_deref());
        #[cfg(not(feature = "http-tiles"))]
        let builtin: Option<&str> = None;
        let credit = match overlay.attribution.as_deref() {
            Some(override_credit) => attribution_text(override_credit),
            None => combined_attribution(
                builtin
                    .into_iter()
                    .chain(sources.attributions.values().map(String::as_str)),
            ),
        };
        let visible = camera.is_active
            && !credit.is_empty()
            && size.is_some_and(|size| size.is_finite() && size.min_element() > 0.0)
            && scale.is_finite()
            && scale > 0.0;
        let viewport_size = if visible {
            size.unwrap_or_default() / scale
        } else {
            Vec2::ZERO
        };
        let visibility = if visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if let Some((_, _, mut node, mut current_visibility)) = roots
            .iter_mut()
            .find(|(_, root, _, _)| root.0 == camera_entity)
        {
            node.width = px(viewport_size.x);
            node.height = px(viewport_size.y);
            *current_visibility = visibility;
            for (owner, mut text) in &mut texts {
                if owner.0 == camera_entity && text.0 != credit {
                    text.0.clone_from(&credit);
                }
            }
        } else {
            commands
                .spawn((
                    AttributionRoot(camera_entity),
                    UiTargetCamera(camera_entity),
                    Node {
                        position_type: PositionType::Absolute,
                        width: px(viewport_size.x),
                        height: px(viewport_size.y),
                        justify_content: JustifyContent::FlexEnd,
                        align_items: AlignItems::FlexEnd,
                        padding: UiRect::all(px(6.0)),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    visibility,
                    GlobalZIndex(100),
                ))
                .with_children(|parent| {
                    parent.spawn((
                        AttributionText(camera_entity),
                        Text::new(credit),
                        TextFont {
                            font_size: 12.0.into(),
                            ..default()
                        },
                        TextColor(Color::BLACK),
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.9)),
                        Node {
                            max_width: percent(100.0),
                            padding: UiRect::axes(px(4.0), px(2.0)),
                            ..default()
                        },
                    ));
                });
        }
    }
}

fn combined_attribution<'a>(credits: impl Iterator<Item = &'a str>) -> String {
    let mut credits: Vec<String> = credits
        .map(attribution_text)
        .filter(|credit| !credit.is_empty())
        .collect();
    credits.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    credits.dedup();
    // MapLibre removes credits already included in a longer credit entry.
    let retained: Vec<&str> = credits
        .iter()
        .enumerate()
        .filter_map(|(index, credit)| {
            (!credits[index + 1..]
                .iter()
                .any(|other| other.contains(credit)))
            .then_some(credit.as_str())
        })
        .collect();
    retained.join(" | ")
}

// No DOM, no HTML execution. Keep common entity-encoded provider names readable.
fn attribution_text(html: &str) -> String {
    let mut plain = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                plain.push(' ');
            }
            _ if !in_tag => plain.push(ch),
            _ => {}
        }
    }
    let mut decoded = String::with_capacity(plain.len());
    let mut rest = plain.as_str();
    while let Some(start) = rest.find('&') {
        decoded.push_str(&rest[..start]);
        rest = &rest[start..];
        let Some(end) = rest.find(';') else { break };
        let entity = &rest[1..end];
        let ch = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "copy" => Some('©'),
            "nbsp" => Some(' '),
            _ => entity
                .strip_prefix("#x")
                .and_then(|value| u32::from_str_radix(value, 16).ok())
                .or_else(|| {
                    entity
                        .strip_prefix('#')
                        .and_then(|value| value.parse().ok())
                })
                .and_then(char::from_u32),
        };
        if let Some(ch) = ch {
            decoded.push(ch);
            rest = &rest[end + 1..];
        } else {
            decoded.push('&');
            rest = &rest[1..];
        }
    }
    decoded.push_str(rest);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustial_engine::MapState;

    fn app() -> App {
        let mut app = App::new();
        let mut state = MapState::new();
        state.set_viewport(640, 360);
        app.insert_resource(MapStateResource::new(state));
        app.add_plugins(AttributionPlugin);
        app
    }

    #[test]
    fn markup_is_readable_plain_text() {
        assert_eq!(
            attribution_text("&copy; <a href=\"https://example.org\">A &amp; B</a> &#169;"),
            "© A & B ©"
        );
        assert_eq!(attribution_text(" &unknown; &#xA9; "), "&unknown; ©");
        assert_eq!(attribution_text("   "), "");
    }

    #[test]
    fn loaded_sources_are_deduplicated_and_removed_live() {
        let mut app = app();
        let metadata = rustial_engine::TileJson {
            attribution: Some("Provider".into()),
            ..default()
        };
        {
            let mut sources = app.world_mut().resource_mut::<AttributionSources>();
            sources.set_tilejson("raster", &metadata);
            sources.set_tilejson("vector", &metadata);
            sources
                .attributions
                .insert("terrain".into(), "Provider &amp; Terrain".into());
        }
        app.world_mut()
            .spawn((MapCamera, Camera::default(), AttributionOverlay::default()));
        app.update();
        let world = app.world_mut();
        assert_eq!(
            world.query::<&Text>().single(world).unwrap().0,
            "Provider & Terrain"
        );
        world
            .resource_mut::<AttributionSources>()
            .attributions
            .remove("terrain");
        app.update();
        let world = app.world_mut();
        assert_eq!(world.query::<&Text>().single(world).unwrap().0, "Provider");
        let mut sources = world.resource_mut::<AttributionSources>();
        sources.set_tilejson("raster", &rustial_engine::TileJson::default());
        sources.attributions.remove("vector");
        app.update();
        let world = app.world_mut();
        assert!(world.query::<&Text>().single(world).unwrap().0.is_empty());
    }

    #[test]
    fn offset_camera_ui_layout_and_render_output_apply_viewport_origin_once() {
        use bevy::app::{HierarchyPropagatePlugin, PropagateSet, TaskPoolPlugin};
        use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
        use bevy::ui::{
            sync_font_size_to_em_size, ui_layout_system,
            ui_surface::UiSurface,
            update::{propagate_ui_target_cameras, update_clipping_system},
            ComputedUiRenderTargetInfo, ComputedUiTargetCamera, UiGlobalTransform,
        };
        let mut app = app();
        let mut state = MapState::new();
        state.set_viewport(400, 300);
        app.insert_resource(MapStateResource::new(state));
        app.add_plugins((
            TaskPoolPlugin::default(),
            HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(PostUpdate),
            HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(PostUpdate),
        ));
        app.init_resource::<UiScale>();
        app.init_resource::<UiSurface>();
        app.init_resource::<bevy::text::TextPipeline>();
        app.init_resource::<bevy::text::FontCx>();
        app.init_resource::<bevy::text::RemSize>();
        app.init_resource::<bevy::text::ScaleCx>();
        app.add_systems(
            PostUpdate,
            (
                propagate_ui_target_cameras,
                sync_font_size_to_em_size,
                ui_layout_system,
                update_clipping_system,
            )
                .chain(),
        );
        app.configure_sets(
            PostUpdate,
            (
                PropagateSet::<ComputedUiTargetCamera>::default()
                    .after(propagate_ui_target_cameras)
                    .before(ui_layout_system),
                PropagateSet::<ComputedUiRenderTargetInfo>::default()
                    .after(propagate_ui_target_cameras)
                    .before(ui_layout_system),
            ),
        );
        let physical_origin = UVec2::new(200, 100);
        app.world_mut().spawn((
            MapCamera,
            Camera {
                viewport: Some(Viewport {
                    physical_position: physical_origin,
                    physical_size: UVec2::new(800, 600),
                    ..default()
                }),
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size: UVec2::new(2000, 1000),
                        scale_factor: 2.0,
                    }),
                    ..default()
                },
                ..default()
            },
            AttributionOverlay {
                attribution: Some("Provider".into()),
            },
        ));
        app.update();
        {
            // Deterministic panel geometry; test positioning without font shaping.
            let world = app.world_mut();
            let mut panel = world
                .query_filtered::<&mut Node, With<AttributionText>>()
                .single_mut(world)
                .unwrap();
            panel.width = px(100.0);
            panel.height = px(20.0);
        }
        app.update();
        let world = app.world_mut();
        let (root, transform) = world
            .query_filtered::<(&ComputedNode, &UiGlobalTransform), With<AttributionRoot>>()
            .single(world)
            .unwrap();
        assert_eq!(root.size(), Vec2::new(800.0, 600.0));
        assert_eq!(transform.affine().translation, Vec2::new(400.0, 300.0));
        let (panel, transform, clip) = world.query_filtered::<(&ComputedNode, &UiGlobalTransform, &CalculatedClip), With<AttributionText>>().single(world).unwrap();
        let viewport_local = Rect::from_center_size(transform.affine().translation, panel.size());
        assert_eq!(viewport_local.min, Vec2::new(588.0, 548.0));
        assert_eq!(viewport_local.max, Vec2::new(788.0, 588.0));
        assert!(clip.rects().is_some());
        // UiCameraView projects local 0..800 / 0..600. RenderUi's camera
        // viewport adds (200,100) exactly once; it is absent from UI layout.
        let target_min = (viewport_local.min + physical_origin.as_vec2()) / 2.0;
        let target_max = (viewport_local.max + physical_origin.as_vec2()) / 2.0;
        assert_eq!(target_min, Vec2::new(394.0, 324.0));
        assert_eq!(target_max, Vec2::new(494.0, 344.0));
    }

    #[test]
    fn plugin_is_opt_in_and_panel_follows_camera_lifecycle() {
        let mut app = app();
        let camera = app.world_mut().spawn((MapCamera, Camera::default())).id();
        app.update();
        assert_eq!(
            app.world_mut()
                .query::<&AttributionRoot>()
                .iter(app.world())
                .count(),
            0
        );
        app.world_mut()
            .entity_mut(camera)
            .insert(AttributionOverlay {
                attribution: Some("Provider".into()),
            });
        app.update();
        let world = app.world_mut();
        let (root, target, node) = world
            .query::<(&AttributionRoot, &UiTargetCamera, &Node)>()
            .single(world)
            .unwrap();
        assert_eq!(root.0, camera);
        assert_eq!(target.0, camera);
        assert_eq!(node.width, px(640.0));
        assert_eq!(node.height, px(360.0));
        assert_eq!(world.query::<&Text>().single(world).unwrap().0, "Provider");
        world.entity_mut(camera).remove::<AttributionOverlay>();
        app.update();
        assert_eq!(
            app.world_mut()
                .query::<&AttributionRoot>()
                .iter(app.world())
                .count(),
            0
        );
        assert_eq!(
            app.world_mut().query::<&Text>().iter(app.world()).count(),
            0
        );
    }

    #[test]
    fn current_map_viewport_wins_over_stale_camera_and_ui_scale_is_applied() {
        use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
        let mut app = app();
        app.insert_resource(UiScale(2.0));
        app.world_mut().spawn((
            MapCamera,
            Camera {
                viewport: Some(Viewport {
                    physical_position: UVec2::new(200, 100),
                    physical_size: UVec2::new(800, 600),
                    ..default()
                }),
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size: UVec2::new(2000, 1000),
                        scale_factor: 2.0,
                    }),
                    ..default()
                },
                ..default()
            },
            AttributionOverlay {
                attribution: Some("Provider".into()),
            },
        ));
        app.update();
        let world = app.world_mut();
        let node = world
            .query_filtered::<&Node, With<AttributionRoot>>()
            .single(world)
            .unwrap();
        // Map's current fallback 640x360, not stale camera's 400x300.
        assert_eq!(node.width, px(320.0));
        assert_eq!(node.height, px(180.0));
        assert_eq!(node.left, Val::Auto);
        let mut resized = MapState::new();
        resized.set_viewport(900, 500);
        world.insert_resource(MapStateResource::new(resized));
        app.update();
        let world = app.world_mut();
        let node = world
            .query_filtered::<&Node, With<AttributionRoot>>()
            .single(world)
            .unwrap();
        assert_eq!(node.width, px(450.0));
        assert_eq!(node.height, px(250.0));
    }

    #[test]
    fn credits_update_and_empty_or_inactive_camera_hides_panel() {
        let mut app = app();
        let camera = app
            .world_mut()
            .spawn((
                MapCamera,
                Camera::default(),
                AttributionOverlay {
                    attribution: Some("First".into()),
                },
            ))
            .id();
        app.update();
        app.world_mut()
            .entity_mut(camera)
            .insert(AttributionOverlay {
                attribution: Some("Second".into()),
            });
        app.update();
        let world = app.world_mut();
        assert_eq!(world.query::<&Text>().single(world).unwrap().0, "Second");
        world
            .entity_mut(camera)
            .get_mut::<Camera>()
            .unwrap()
            .is_active = false;
        app.update();
        let world = app.world_mut();
        assert_eq!(
            *world
                .query_filtered::<&Visibility, With<AttributionRoot>>()
                .single(world)
                .unwrap(),
            Visibility::Hidden
        );
    }

    #[cfg(feature = "http-tiles")]
    #[test]
    fn builtin_attribution_follows_resource_without_natural_earth_fallback() {
        let mut app = app();
        app.insert_resource(crate::TileFetchConfig::default());
        app.world_mut()
            .spawn((MapCamera, Camera::default(), AttributionOverlay::default()));
        app.update();
        let world = app.world_mut();
        assert!(world
            .query::<&Text>()
            .single(world)
            .unwrap()
            .0
            .contains("Natural Earth"));
        world.resource_mut::<crate::TileFetchConfig>().attribution = None;
        app.update();
        let world = app.world_mut();
        assert!(world.query::<&Text>().single(world).unwrap().0.is_empty());
        assert_eq!(
            *world
                .query_filtered::<&Visibility, With<AttributionRoot>>()
                .single(world)
                .unwrap(),
            Visibility::Hidden
        );
    }
}
