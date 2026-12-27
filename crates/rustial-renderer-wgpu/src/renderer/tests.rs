use super::*;
use rustial_engine::{
    symbols::{
        PlacedSymbol, SymbolAnchor, SymbolCollisionBox, SymbolIconTextFit, SymbolPlacement,
        SymbolWritingMode,
    },
    ColorRamp, ColorStop, ColumnInstance, ColumnInstanceSet, GeoCoord, GeoGrid, MapMarkerInstance,
    MapMarkerInstanceSet, ModelBounds, ModelGeometry, ModelMaterialId, ModelNode, ModelNodeId,
    ModelScene, ModelSceneId, ModelTexture, PointInstance, PointInstanceSet, VisualizationOverlay,
};

fn visible_tile_with_fade(fade_opacity: f32) -> VisibleTile {
    let id = TileId::new(3, 4, 2);
    VisibleTile {
        target: id,
        actual: id,
        data: None,
        fade_opacity,
    }
}

fn test_ramp() -> ColorRamp {
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.0, 0.0, 1.0, 0.5],
        },
        ColorStop {
            value: 1.0,
            color: [1.0, 0.0, 0.0, 0.8],
        },
    ])
}

#[test]
fn tile_batch_cache_key_changes_when_fade_opacity_changes() {
    let a = [visible_tile_with_fade(0.25)];
    let b = [visible_tile_with_fade(0.75)];

    let key_a = TileBatchCacheKey::new(
        &a,
        DVec3::ZERO,
        rustial_engine::CameraProjection::WebMercator,
    );
    let key_b = TileBatchCacheKey::new(
        &b,
        DVec3::ZERO,
        rustial_engine::CameraProjection::WebMercator,
    );

    assert_ne!(
        key_a, key_b,
        "tile batch cache key must include fade-sensitive inputs"
    );
}

#[test]
fn tile_batch_cache_key_stays_equal_when_fade_opacity_matches() {
    let a = [visible_tile_with_fade(1.0)];
    let b = [visible_tile_with_fade(1.0)];

    let key_a = TileBatchCacheKey::new(
        &a,
        DVec3::ZERO,
        rustial_engine::CameraProjection::WebMercator,
    );
    let key_b = TileBatchCacheKey::new(
        &b,
        DVec3::ZERO,
        rustial_engine::CameraProjection::WebMercator,
    );

    assert_eq!(key_a, key_b);
}

fn test_symbol(id: &str, text: &str, font_stack: &str) -> PlacedSymbol {
    PlacedSymbol {
        id: id.to_owned(),
        layer_id: None,
        source_id: None,
        source_layer: None,
        source_tile: None,
        feature_id: format!("feature-{id}"),
        feature_index: 0,
        placement: SymbolPlacement::Point,
        anchor: GeoCoord::from_lat_lon(0.0, 0.0),
        world_anchor: [0.0, 0.0, 0.0],
        text: Some(text.to_owned()),
        icon_image: None,
        font_stack: font_stack.to_owned(),
        cross_tile_id: format!("cross-{id}"),
        rotation_rad: 0.0,
        collision_box: SymbolCollisionBox {
            min: [-8.0, -8.0],
            max: [8.0, 8.0],
        },
        anchor_mode: SymbolAnchor::Center,
        writing_mode: SymbolWritingMode::Horizontal,
        offset_px: [0.0, 0.0],
        radial_offset: None,
        text_max_width: None,
        text_line_height: None,
        text_letter_spacing: None,
        icon_text_fit: SymbolIconTextFit::None,
        icon_text_fit_padding: [0.0; 4],
        size_px: 16.0,
        fill_color: [1.0, 1.0, 1.0, 1.0],
        halo_color: [0.0, 0.0, 0.0, 1.0],
        opacity: 1.0,
        occluded_opacity: 0.0,
        visible: true,
        glyph_quads: Vec::new(),
    }
}

#[test]
fn occlusion_symbol_copy_dims_fill_and_halo() {
    let mut symbol = test_symbol("harbor", "Harbor", "Noto Sans");
    symbol.opacity = 0.8;
    symbol.occluded_opacity = 0.25;
    symbol.halo_color[3] = 0.6;

    let dimmed = symbols_for_occlusion(&[symbol]);
    assert_eq!(dimmed.len(), 1);
    assert!((dimmed[0].opacity - 0.2).abs() < f32::EPSILON);
    assert!((dimmed[0].halo_color[3] - 0.15).abs() < f32::EPSILON);
}

fn vector_batch_cache_needs_rebuild(
    previous: Option<&VectorBatchCacheKey>,
    next: &VectorBatchCacheKey,
) -> bool {
    // Cache rebuild is required whenever the compact key changes.
    previous != Some(next)
}

#[test]
fn symbol_atlas_cache_key_ignores_symbol_order_for_same_glyph_set() {
    let a = vec![
        test_symbol("a", "AB", "Inter"),
        test_symbol("b", "C", "Inter"),
    ];
    let b = vec![
        test_symbol("b", "C", "Inter"),
        test_symbol("a", "AB", "Inter"),
    ];

    let key_a = SymbolAtlasCacheKey::new(&a, SymbolProviderRevision(0));
    let key_b = SymbolAtlasCacheKey::new(&b, SymbolProviderRevision(0));

    assert_eq!(key_a, key_b);
}

#[test]
fn symbol_batch_cache_key_changes_for_same_size_symbol_opacity_update() {
    let a = vec![test_symbol("a", "Main St", "Inter")];
    let mut b = a.clone();
    b[0].opacity = 0.4;

    let key_a = SymbolBatchCacheKey::new(
        &a,
        DVec3::ZERO,
        rustial_engine::CameraProjection::WebMercator,
        SymbolAtlasCacheKey::new(&a, SymbolProviderRevision(0)).fingerprint(),
        SymbolProviderRevision(0),
    );
    let key_b = SymbolBatchCacheKey::new(
        &b,
        DVec3::ZERO,
        rustial_engine::CameraProjection::WebMercator,
        SymbolAtlasCacheKey::new(&b, SymbolProviderRevision(0)).fingerprint(),
        SymbolProviderRevision(0),
    );

    assert_ne!(key_a, key_b);
}

#[test]
fn symbol_cache_keys_change_when_provider_revision_changes() {
    let symbols = vec![test_symbol("a", "Main St", "Inter")];
    let atlas_v0 = SymbolAtlasCacheKey::new(&symbols, SymbolProviderRevision(0));
    let atlas_v1 = SymbolAtlasCacheKey::new(&symbols, SymbolProviderRevision(1));
    assert_ne!(atlas_v0, atlas_v1);

    let batch_v0 = SymbolBatchCacheKey::new(
        &symbols,
        DVec3::ZERO,
        rustial_engine::CameraProjection::WebMercator,
        atlas_v0.fingerprint(),
        SymbolProviderRevision(0),
    );
    let batch_v1 = SymbolBatchCacheKey::new(
        &symbols,
        DVec3::ZERO,
        rustial_engine::CameraProjection::WebMercator,
        atlas_v1.fingerprint(),
        SymbolProviderRevision(1),
    );
    assert_ne!(batch_v0, batch_v1);
}

fn simple_vector_mesh() -> VectorMeshData {
    let mut mesh = VectorMeshData {
        layer_name: "roads".to_owned(),
        data_generation: 1,
        batch_index: 0,
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        colors: vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        indices: vec![0, 1, 2],
        ..VectorMeshData::default()
    };
    mesh.refresh_cache_fingerprint();
    mesh
}

fn simple_circle_vector_mesh() -> VectorMeshData {
    let mut mesh = VectorMeshData {
        layer_name: "stations".to_owned(),
        data_generation: 1,
        render_mode: VectorRenderMode::Circle,
        circle_instances: vec![rustial_engine::CircleInstanceData {
            center: [1.0, 2.0, 3.0],
            radius: 10.0,
            color: [0.1, 0.2, 0.3, 0.4],
            stroke_color: [0.5, 0.6, 0.7, 0.8],
            stroke_width: 2.0,
            blur: 0.25,
        }],
        ..VectorMeshData::default()
    };
    mesh.refresh_cache_fingerprint();
    mesh
}

fn simple_model_asset() -> ModelAsset {
    ModelAsset::new(
        vec![ModelScene {
            name: None,
            roots: vec![ModelNodeId::new(0)],
        }],
        Some(ModelSceneId::new(0)),
        vec![ModelNode {
            name: None,
            local_transform: glam::DMat4::IDENTITY,
            geometry: Some(ModelGeometryId::new(0)),
            children: Vec::new(),
        }],
        vec![ModelGeometry {
            name: None,
            primitives: vec![ModelPrimitive {
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                normals: vec![[0.0, 0.0, 1.0]; 3],
                tangents: None,
                texcoords: vec![vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]],
                colors: vec![],
                indices: vec![0, 1, 2],
                material: ModelMaterialId::new(0),
            }],
        }],
        vec![PbrMaterial::default()],
        vec![],
        glam::DMat4::IDENTITY,
    )
    .expect("valid model asset")
}

fn simple_model_draw(transform: Mat4) -> PreparedModelDraw {
    PreparedModelDraw {
        asset: simple_model_asset(),
        placement: 7,
        scene: ModelSceneId::new(0),
        geometry: ModelGeometryId::new(0),
        primitive: 0,
        transform,
        bounds: ModelBounds {
            min: DVec3::ZERO,
            max: DVec3::ONE,
        },
    }
}

#[test]
fn model_asset_clones_retain_stable_allocation_identity() {
    let asset = simple_model_asset();
    let cloned = asset.clone();
    assert!(asset.ptr_eq(&cloned));
}

#[test]
fn prepared_transform_identity_tracks_exact_matrix_changes() {
    let draw = simple_model_draw(Mat4::IDENTITY);
    let exact_a = ModelTransformExactIdentity::new(std::slice::from_ref(&draw));
    let mut changed = draw;
    changed.transform.w_axis.x += 0.0001;
    let exact_b = ModelTransformExactIdentity::new(std::slice::from_ref(&changed));
    assert_ne!(exact_a, exact_b);
}

#[test]
fn model_vertices_honor_each_texture_texcoord_set_and_vertex_color() {
    let mut primitive = simple_model_asset().geometries()[0].primitives[0].clone();
    primitive.texcoords.push(vec![[0.25, 0.5]; 3]);
    primitive.colors.push(vec![[0.25, 0.5, 0.75, 1.0]; 3]);
    let material = PbrMaterial {
        base_color_texture: Some(ModelTexture {
            image: rustial_engine::ModelImageId::new(0),
            texcoord_set: 0,
        }),
        normal_texture: Some(ModelTexture {
            image: rustial_engine::ModelImageId::new(0),
            texcoord_set: 1,
        }),
        ..PbrMaterial::default()
    };
    let vertices = build_model_vertices(&primitive, &material);
    assert_eq!(vertices[0].base_color_uv, [0.0, 0.0]);
    assert_eq!(vertices[0].normal_uv, [0.25, 0.5]);
    assert_eq!(vertices[0].color, [0.25, 0.5, 0.75, 1.0]);
}

fn test_vector_batch_cache_key(meshes: &[VectorMeshData]) -> VectorBatchCacheKey {
    let layers = meshes
        .iter()
        .map(|mesh| vector_mesh_fingerprint(mesh, mesh.compute_cache_fingerprint()))
        .collect();
    VectorBatchCacheKey::new(layers, DVec3::ZERO)
}

#[test]
fn batch_cache_keys_use_exact_sub_centimeter_origin_bits() {
    let origin_a = DVec3::new(10.0, 20.0, 30.0);
    let origin_b = DVec3::new(10.004, 20.0, 30.0);

    let tile_a =
        TileBatchCacheKey::new(&[], origin_a, rustial_engine::CameraProjection::WebMercator);
    let tile_b =
        TileBatchCacheKey::new(&[], origin_b, rustial_engine::CameraProjection::WebMercator);
    assert_ne!(tile_a.origin, tile_b.origin);

    let vector_a = VectorBatchCacheKey::new(Vec::new(), origin_a);
    let vector_b = VectorBatchCacheKey::new(Vec::new(), origin_b);
    assert_ne!(vector_a.origin, vector_b.origin);

    let symbol_a = SymbolBatchCacheKey::new(
        &[],
        origin_a,
        rustial_engine::CameraProjection::WebMercator,
        0,
        SymbolProviderRevision::default(),
    );
    let symbol_b = SymbolBatchCacheKey::new(
        &[],
        origin_b,
        rustial_engine::CameraProjection::WebMercator,
        0,
        SymbolProviderRevision::default(),
    );
    assert_ne!(symbol_a.origin, symbol_b.origin);
    assert_ne!(
        exact_scene_origin_key(origin_a),
        exact_scene_origin_key(origin_b)
    );
}

#[test]
fn vector_batch_cache_key_changes_on_same_size_data_generation_update() {
    let a = vec![simple_vector_mesh()];
    let mut b = a.clone();
    b[0].data_generation = 2;
    // Keep mesh sizes unchanged to guard the prior stale-cache failure.
    assert_eq!(a[0].positions.len(), b[0].positions.len());
    assert_eq!(a[0].indices.len(), b[0].indices.len());

    let key_a = test_vector_batch_cache_key(&a);
    let key_b = test_vector_batch_cache_key(&b);

    assert_ne!(key_a, key_b);
}

#[test]
fn vector_batch_cache_key_changes_on_same_size_vertex_content_update() {
    let a = vec![simple_vector_mesh()];
    let mut b = a.clone();
    b[0].positions[0][0] = 2.0;
    assert_eq!(a[0].positions.len(), b[0].positions.len());
    assert_eq!(a[0].indices.len(), b[0].indices.len());
    assert_eq!(a[0].data_generation, b[0].data_generation);

    let key_a = test_vector_batch_cache_key(&a);
    let key_b = test_vector_batch_cache_key(&b);

    assert_ne!(key_a, key_b);
    assert!(vector_batch_cache_needs_rebuild(Some(&key_a), &key_b));
}

#[test]
fn vector_batch_cache_key_ignores_stale_precomputed_mesh_fingerprint() {
    let a = vec![simple_vector_mesh()];
    let mut b = a.clone();
    // Mutate payload without refreshing `cache_fingerprint`: cache-key
    // generation must still detect the content delta.
    b[0].positions[1][1] += 3.5;
    let key_a = test_vector_batch_cache_key(&a);
    let key_b = test_vector_batch_cache_key(&b);
    assert_ne!(key_a, key_b);
}

#[test]
fn vector_batch_cache_rebuilds_for_each_same_size_circle_field_update() {
    type CircleMutation = fn(&mut rustial_engine::CircleInstanceData);
    let cases: [(&str, CircleMutation); 6] = [
        ("center", |circle| circle.center[0] += 1.0),
        ("radius", |circle| circle.radius += 1.0),
        ("color", |circle| circle.color[0] += 0.1),
        ("stroke_color", |circle| circle.stroke_color[0] += 0.1),
        ("stroke_width", |circle| circle.stroke_width += 1.0),
        ("blur", |circle| circle.blur += 0.1),
    ];

    for (field, update) in cases {
        let a = vec![simple_circle_vector_mesh()];
        let mut b = a.clone();
        update(&mut b[0].circle_instances[0]);
        // Circle payload is part of the precomputed mesh fingerprint.
        b[0].refresh_cache_fingerprint();
        assert_eq!(
            a[0].circle_instances.len(),
            b[0].circle_instances.len(),
            "{field} mutation must preserve circle count"
        );
        assert_eq!(
            a[0].data_generation, b[0].data_generation,
            "{field} mutation must be detected independently of geometry generation"
        );

        let key_a = test_vector_batch_cache_key(&a);
        let key_b = test_vector_batch_cache_key(&b);

        assert_ne!(key_a, key_b, "{field} must invalidate the cache key");
        assert!(
            vector_batch_cache_needs_rebuild(Some(&key_a), &key_b),
            "{field} update must trigger a GPU batch rebuild"
        );
    }
}

#[test]
fn model_transform_fingerprint_changes_for_exact_prepared_matrix_change() {
    let a = vec![simple_model_draw(Mat4::IDENTITY)];
    let mut b = a.clone();
    b[0].transform.w_axis.x += 0.000_1;
    let key_a = WgpuMapRenderer::model_transform_fingerprint(&a);
    let key_b = WgpuMapRenderer::model_transform_fingerprint(&b);
    assert_ne!(key_a, key_b);
}

#[test]
fn model_normal_matrix_is_inverse_transpose_for_nonuniform_scale() {
    let transform = Mat4::from_scale(glam::Vec3::new(2.0, 4.0, 8.0));
    let normal = model_normal_matrix(transform);
    assert_eq!(normal.x_axis.x, 0.5);
    assert_eq!(normal.y_axis.y, 0.25);
    assert_eq!(normal.z_axis.z, 0.125);
}

#[test]
fn select_lru_eviction_keys_evicts_oldest_entries_until_budget_fits() {
    let candidates = vec![
        CacheEvictionCandidate {
            key: 1_u32,
            last_used_epoch: 4,
            bytes: 50,
        },
        CacheEvictionCandidate {
            key: 2_u32,
            last_used_epoch: 1,
            bytes: 40,
        },
        CacheEvictionCandidate {
            key: 3_u32,
            last_used_epoch: 2,
            bytes: 35,
        },
    ];
    let evicted = select_lru_eviction_keys(&candidates, 125, 60);
    assert_eq!(evicted, vec![2, 3]);
}

#[test]
fn material_uniform_encodes_alpha_and_sidedness_flags() {
    let material = PbrMaterial {
        alpha_mode: AlphaMode::Blend,
        double_sided: true,
        shininess: Some(32.0),
        ..PbrMaterial::default()
    };
    let uniform = build_material_uniform(&material);
    assert_ne!(uniform.flags[0] & MaterialFlags::ALPHA_BLEND, 0);
    assert_ne!(uniform.flags[0] & MaterialFlags::DOUBLE_SIDED, 0);
    assert_eq!(uniform.surface[3], 32.0);
}

#[test]
fn diff_column_instance_ranges_tracks_contiguous_changes() {
    let old = vec![
        ColumnInstanceData {
            base_position: [0.0, 0.0, 0.0],
            dimensions: [1.0, 2.0, 0.0, 0.0],
            color: [1.0, 0.0, 0.0, 1.0],
        },
        ColumnInstanceData {
            base_position: [1.0, 0.0, 0.0],
            dimensions: [1.0, 2.0, 0.0, 0.0],
            color: [0.0, 1.0, 0.0, 1.0],
        },
        ColumnInstanceData {
            base_position: [2.0, 0.0, 0.0],
            dimensions: [1.0, 2.0, 0.0, 0.0],
            color: [0.0, 0.0, 1.0, 1.0],
        },
        ColumnInstanceData {
            base_position: [3.0, 0.0, 0.0],
            dimensions: [1.0, 2.0, 0.0, 0.0],
            color: [1.0, 1.0, 0.0, 1.0],
        },
    ];
    let mut new = old.clone();
    new[1].dimensions[1] = 4.0;
    new[2].color = [1.0, 0.0, 1.0, 1.0];

    assert_eq!(diff_column_instance_ranges(&old, &new), vec![1..3]);
}

#[test]
fn diff_column_instance_ranges_splits_disjoint_changes() {
    let old = vec![
        ColumnInstanceData {
            base_position: [0.0, 0.0, 0.0],
            dimensions: [1.0, 2.0, 0.0, 0.0],
            color: [1.0, 0.0, 0.0, 1.0],
        },
        ColumnInstanceData {
            base_position: [1.0, 0.0, 0.0],
            dimensions: [1.0, 2.0, 0.0, 0.0],
            color: [0.0, 1.0, 0.0, 1.0],
        },
        ColumnInstanceData {
            base_position: [2.0, 0.0, 0.0],
            dimensions: [1.0, 2.0, 0.0, 0.0],
            color: [0.0, 0.0, 1.0, 1.0],
        },
    ];
    let mut new = old.clone();
    new[0].dimensions[0] = 3.0;
    new[2].base_position[2] = 5.0;

    assert_eq!(diff_column_instance_ranges(&old, &new), vec![0..1, 2..3]);
}

#[test]
fn marker_local_basis_is_planar_for_stable_projections() {
    let projected = CameraProjection::WebMercator
        .project(&GeoCoord::from_lat_lon(51.5, -0.12))
        .position;

    assert_eq!(
        marker_local_basis(CameraProjection::WebMercator, projected),
        (DVec3::X, DVec3::Y)
    );
    assert_eq!(
        marker_local_basis(CameraProjection::Equirectangular, projected),
        (DVec3::X, DVec3::Y)
    );
}

#[test]
fn marker_local_basis_uses_position_normal_for_globe() {
    let projected = CameraProjection::Globe
        .project(&GeoCoord::from_lat_lon(51.5, -0.12))
        .position;
    let (right, up) = marker_local_basis(CameraProjection::Globe, projected);
    let normal = projected.normalize();

    assert!(right.dot(normal).abs() < 1e-9);
    assert!(up.dot(normal).abs() < 1e-9);
    assert!(right.cross(up).normalize().abs_diff_eq(normal, 1e-9));
}

#[test]
fn marker_render_pass_splits_opaque_from_blended_markers() {
    assert_eq!(
        marker_render_pass(OverlayDepthPolicy::DepthTest, [1.0, 1.0, 1.0, 1.0]),
        MarkerRenderPass::DepthTestOpaque
    );
    assert_eq!(
        marker_render_pass(OverlayDepthPolicy::DepthTest, [1.0, 1.0, 1.0, 0.5]),
        MarkerRenderPass::DepthTestBlend
    );
    assert_eq!(
        marker_render_pass(OverlayDepthPolicy::AlwaysOnTop, [1.0, 1.0, 1.0, 1.0]),
        MarkerRenderPass::AlwaysOnTop
    );
}

#[test]
fn visualization_overlay_visibility_rejects_far_grid() {
    let mut state = MapState::new();
    state.set_viewport(1280, 720);
    state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
    state.set_camera_distance(1_000.0);
    state.update_camera(1.0 / 60.0);

    let overlay = VisualizationOverlay::GridScalar {
        layer_id: LayerId::next(),
        grid: GeoGrid::new(GeoCoord::from_lat_lon(70.0, 120.0), 2, 2, 50.0, 50.0),
        field: rustial_engine::ScalarField2D::from_data(2, 2, vec![1.0; 4]),
        ramp: test_ramp(),
    };

    assert!(!visualization_overlay_intersects_scene_viewport(
        &overlay, &state
    ));
}

#[test]
fn visualization_overlay_visibility_accepts_near_columns() {
    let mut state = MapState::new();
    state.set_viewport(1280, 720);
    state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
    state.set_camera_distance(1_000.0);
    state.update_camera(1.0 / 60.0);

    let overlay = VisualizationOverlay::Columns {
        layer_id: LayerId::next(),
        columns: ColumnInstanceSet::new(vec![ColumnInstance::new(
            GeoCoord::from_lat_lon(0.0, 0.0),
            10.0,
            5.0,
        )]),
        ramp: test_ramp(),
    };

    assert!(visualization_overlay_intersects_scene_viewport(
        &overlay, &state
    ));
}

// The tests above use a camera target at the Web Mercator projection
// origin (0,0), where origin-relative and absolute coordinate spaces
// coincide. That masks bugs in how overlay bounds are built relative to
// `scene_viewport_bounds` (which is always absolute). The tests below
// use a real off-origin location to regression-guard that coordinate
// space mismatch for every overlay kind routed through
// `visualization_overlay_intersects_scene_viewport`.

#[test]
fn grid_visibility_accepts_grid_at_camera_target_far_from_projection_origin() {
    let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
    let mut state = MapState::new();
    state.set_viewport(1280, 720);
    state.set_camera_target(here);
    state.set_camera_distance(1_000.0);
    state.update_camera(1.0 / 60.0);

    let overlay = VisualizationOverlay::GridScalar {
        layer_id: LayerId::next(),
        grid: GeoGrid::new(here, 2, 2, 50.0, 50.0),
        field: rustial_engine::ScalarField2D::from_data(2, 2, vec![1.0; 4]),
        ramp: test_ramp(),
    };

    assert!(
        visualization_overlay_intersects_scene_viewport(&overlay, &state),
        "a grid at the camera target must be inside the viewport"
    );
}

#[test]
fn column_visibility_accepts_column_at_camera_target_far_from_projection_origin() {
    let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
    let mut state = MapState::new();
    state.set_viewport(1280, 720);
    state.set_camera_target(here);
    state.set_camera_distance(1_000.0);
    state.update_camera(1.0 / 60.0);

    let overlay = VisualizationOverlay::Columns {
        layer_id: LayerId::next(),
        columns: ColumnInstanceSet::new(vec![ColumnInstance::new(here, 10.0, 5.0)]),
        ramp: test_ramp(),
    };

    assert!(
        visualization_overlay_intersects_scene_viewport(&overlay, &state),
        "a column at the camera target must be inside the viewport"
    );
}

#[test]
fn point_visibility_accepts_point_at_camera_target_far_from_projection_origin() {
    let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
    let mut state = MapState::new();
    state.set_viewport(1280, 720);
    state.set_camera_target(here);
    state.set_camera_distance(1_000.0);
    state.update_camera(1.0 / 60.0);

    let overlay = VisualizationOverlay::Points {
        layer_id: LayerId::next(),
        points: PointInstanceSet::new(vec![PointInstance::new(here, 4.0)]),
        ramp: test_ramp(),
    };

    assert!(
        visualization_overlay_intersects_scene_viewport(&overlay, &state),
        "a point at the camera target must be inside the viewport"
    );
}

#[test]
fn marker_visibility_accepts_marker_at_camera_target_far_from_projection_origin() {
    let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
    let mut state = MapState::new();
    state.set_viewport(1280, 720);
    state.set_camera_target(here);
    state.set_camera_distance(1_000.0);
    state.update_camera(1.0 / 60.0);

    let overlay = VisualizationOverlay::Markers {
        layer_id: LayerId::next(),
        markers: MapMarkerInstanceSet::new(vec![MapMarkerInstance::from_geo_meters(
            here, 4.0, 4.0,
        )]),
    };

    assert!(
        visualization_overlay_intersects_scene_viewport(&overlay, &state),
        "a marker at the camera target must be inside the viewport"
    );
}
