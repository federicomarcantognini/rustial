//! Hierarchy processing and camera-relative model draw preparation.

use super::{
    ModelAsset, ModelBounds, ModelGeometryId, ModelNodeId, ModelPlacement, ModelPrimitive,
    ModelProcessError, ModelSceneId, PbrMaterial,
};
use crate::camera_projection::CameraProjection;
use glam::{DMat4, DQuat, DVec3, Mat4};
use rustial_math::GeoCoord;

/// A primitive after f64 scene-hierarchy processing.
#[derive(Debug, Clone)]
pub struct ProcessedModelPrimitive {
    /// Geometry containing the primitive.
    pub geometry: ModelGeometryId,
    /// Primitive index within the geometry.
    pub primitive: usize,
    /// Scene-space transform retained at f64 precision.
    pub transform: DMat4,
    /// Scene-space primitive bounds.
    pub bounds: ModelBounds,
}

/// Renderer-neutral draw prepared relative to the camera origin.
#[derive(Debug, Clone)]
pub struct PreparedModelDraw {
    /// Shared source asset.
    pub asset: ModelAsset,
    /// Placement index in the submitted placement slice.
    pub placement: usize,
    /// Selected asset scene.
    pub scene: ModelSceneId,
    /// Geometry containing the primitive.
    pub geometry: ModelGeometryId,
    /// Primitive index within the geometry.
    pub primitive: usize,
    /// Camera-relative transform represented at renderer precision.
    pub transform: Mat4,
    /// Camera-relative primitive bounds at f64 precision.
    pub bounds: ModelBounds,
}

impl PreparedModelDraw {
    /// Return the selected primitive.
    pub fn primitive(&self) -> &ModelPrimitive {
        &self.asset.geometries()[self.geometry.index()].primitives[self.primitive]
    }

    /// Return the material used by the selected primitive.
    pub fn material(&self) -> &PbrMaterial {
        &self.asset.materials()[self.primitive().material.index()]
    }
}

/// Process every mesh primitive visible from a scene while preserving f64 hierarchy math.
pub fn process_model_scene(
    asset: &ModelAsset,
    scene: ModelSceneId,
) -> Result<Vec<ProcessedModelPrimitive>, ModelProcessError> {
    let scene_value = asset
        .scenes()
        .get(scene.index())
        .ok_or(ModelProcessError::SceneOutOfRange(scene.index()))?;
    let mut output = Vec::new();
    for &root in &scene_value.roots {
        visit_node(asset, root, asset.root_transform(), &mut output)?;
    }
    Ok(output)
}

fn visit_node(
    asset: &ModelAsset,
    node_id: ModelNodeId,
    parent: DMat4,
    output: &mut Vec<ProcessedModelPrimitive>,
) -> Result<(), ModelProcessError> {
    let node = asset
        .nodes()
        .get(node_id.index())
        .ok_or(ModelProcessError::NodeOutOfRange(node_id.index()))?;
    let transform = parent * node.local_transform;
    if let Some(geometry_id) = node.geometry {
        let geometry = asset
            .geometries()
            .get(geometry_id.index())
            .ok_or(ModelProcessError::GeometryOutOfRange(geometry_id.index()))?;
        for (primitive_index, primitive) in geometry.primitives.iter().enumerate() {
            output.push(ProcessedModelPrimitive {
                geometry: geometry_id,
                primitive: primitive_index,
                transform,
                bounds: primitive_bounds(primitive, transform),
            });
        }
    }
    for &child in &node.children {
        visit_node(asset, child, transform, output)?;
    }
    Ok(())
}

fn primitive_bounds(primitive: &ModelPrimitive, transform: DMat4) -> ModelBounds {
    let mut bounds = ModelBounds::empty();
    for position in &primitive.positions {
        let point = transform.transform_point3(DVec3::new(
            position[0] as f64,
            position[1] as f64,
            position[2] as f64,
        ));
        bounds.include(point);
    }
    bounds
}

/// Prepare all placement primitive draws in camera-relative meter space.
pub fn prepare_model_draws(
    placements: &[ModelPlacement],
    projection: CameraProjection,
    camera_origin: DVec3,
    mut terrain_elevation: impl FnMut(&GeoCoord) -> Option<f64>,
) -> Result<Vec<PreparedModelDraw>, ModelProcessError> {
    if !camera_origin.is_finite() {
        return Err(ModelProcessError::NonFiniteCameraOrigin);
    }
    let mut output = Vec::new();
    for (placement_index, placement) in placements.iter().enumerate() {
        super::validation::validate_placement(placement)?;
        let scene = placement
            .scene_id()
            .ok_or(ModelProcessError::MissingScene(placement_index))?;
        let processed = process_model_scene(&placement.asset, scene)?;
        let altitude = placement.resolve_altitude(terrain_elevation(&placement.position));
        if !altitude.is_finite() {
            return Err(ModelProcessError::NonFiniteAltitude(placement_index));
        }
        let mut resolved = placement.position;
        resolved.alt = altitude;
        let world_position = projection.project(&resolved).position;
        if !world_position.is_finite() {
            return Err(ModelProcessError::NonFiniteWorldPosition(placement_index));
        }
        let relative = world_position - camera_origin;
        let basis = placement_basis(projection, &placement.position);
        let placement_rotation = DQuat::from_rotation_z(placement.heading)
            * DQuat::from_rotation_x(placement.pitch)
            * DQuat::from_rotation_y(placement.roll);
        let placement_matrix = DMat4::from_translation(relative)
            * basis
            * DMat4::from_quat(placement_rotation)
            * DMat4::from_scale(DVec3::splat(placement.scale));

        for primitive in processed {
            let matrix = placement_matrix * primitive.transform;
            let transform = mat4_from_relative_dmat4(matrix, placement_index)?;
            let bounds = relative_bounds(&primitive.bounds, placement_matrix);
            output.push(PreparedModelDraw {
                asset: placement.asset.clone(),
                placement: placement_index,
                scene,
                geometry: primitive.geometry,
                primitive: primitive.primitive,
                transform,
                bounds,
            });
        }
    }
    Ok(output)
}

fn placement_basis(projection: CameraProjection, position: &GeoCoord) -> DMat4 {
    if projection != CameraProjection::Globe {
        return DMat4::IDENTITY;
    }
    let lat = position.lat.to_radians();
    let lon = position.lon.to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    let east = DVec3::new(-sin_lon, cos_lon, 0.0);
    let north = DVec3::new(-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat);
    let up = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
    DMat4::from_cols(
        east.extend(0.0),
        north.extend(0.0),
        up.extend(0.0),
        DVec3::ZERO.extend(1.0),
    )
}

fn mat4_from_relative_dmat4(matrix: DMat4, placement: usize) -> Result<Mat4, ModelProcessError> {
    if !matrix.is_finite() {
        return Err(ModelProcessError::NonFiniteTransform(placement));
    }
    let result = Mat4::from_cols_array(&matrix.to_cols_array().map(|value| value as f32));
    if !result.is_finite() {
        return Err(ModelProcessError::UnrepresentableTransform(placement));
    }
    Ok(result)
}

fn relative_bounds(bounds: &ModelBounds, placement: DMat4) -> ModelBounds {
    let mut result = ModelBounds::empty();
    for x in [bounds.min.x, bounds.max.x] {
        for y in [bounds.min.y, bounds.max.y] {
            for z in [bounds.min.z, bounds.max.z] {
                result.include(placement.transform_point3(DVec3::new(x, y, z)));
            }
        }
    }
    result
}

/// Return a conservative horizontal picking radius in meters for a placement.
pub fn model_placement_horizontal_radius(
    placement: &ModelPlacement,
) -> Result<f64, ModelProcessError> {
    super::validation::validate_placement(placement)?;
    let scene = placement
        .scene_id()
        .ok_or(ModelProcessError::MissingScene(0))?;
    let mut bounds = ModelBounds::empty();
    for primitive in process_model_scene(&placement.asset, scene)? {
        bounds.include(primitive.bounds.min);
        bounds.include(primitive.bounds.max);
    }
    if bounds.is_empty() {
        return Err(ModelProcessError::EmptyScene(scene.index()));
    }
    let half_x = (bounds.max.x - bounds.min.x) * 0.5;
    let half_y = (bounds.max.y - bounds.min.y) * 0.5;
    Ok(half_x.hypot(half_y) * placement.scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        ModelAsset, ModelGeometry, ModelGeometryId, ModelMaterialId, ModelNode, ModelNodeId,
        ModelPrimitive, ModelScene, ModelSceneId, PbrMaterial,
    };

    fn test_asset() -> ModelAsset {
        ModelAsset::new(
            vec![ModelScene {
                name: None,
                roots: vec![ModelNodeId::new(0)],
            }],
            Some(ModelSceneId::new(0)),
            vec![
                ModelNode {
                    name: Some("root".into()),
                    local_transform: DMat4::from_translation(DVec3::new(0.125, 0.25, 0.5)),
                    geometry: Some(ModelGeometryId::new(0)),
                    children: vec![ModelNodeId::new(1)],
                },
                ModelNode {
                    name: Some("child".into()),
                    local_transform: DMat4::from_translation(DVec3::new(2.0, 3.0, 4.0)),
                    geometry: Some(ModelGeometryId::new(0)),
                    children: Vec::new(),
                },
            ],
            vec![ModelGeometry {
                name: None,
                primitives: vec![
                    triangle(ModelMaterialId::new(0)),
                    triangle(ModelMaterialId::new(0)),
                ],
            }],
            vec![PbrMaterial::default()],
            Vec::new(),
            DMat4::IDENTITY,
        )
        .expect("valid process-test asset")
    }

    fn triangle(material: ModelMaterialId) -> ModelPrimitive {
        ModelPrimitive {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            tangents: None,
            texcoords: Vec::new(),
            colors: Vec::new(),
            indices: vec![0, 1, 2],
            material,
        }
    }

    #[test]
    fn processes_every_primitive_at_f64_hierarchy_precision() {
        let processed = process_model_scene(&test_asset(), ModelSceneId::new(0)).unwrap();
        assert_eq!(processed.len(), 4);
        let root = processed[0].transform.w_axis.truncate();
        let child = processed[2].transform.w_axis.truncate();
        assert!((root - DVec3::new(0.125, 0.25, 0.5)).length() < 1.0e-12);
        assert!((child - DVec3::new(2.125, 3.25, 4.5)).length() < 1.0e-12);
    }

    #[test]
    fn prepared_draws_subtract_the_camera_origin_before_f32_conversion() {
        let placement = ModelPlacement::new(
            test_asset(),
            GeoCoord::new(51.500_000_123, -0.120_000_456, 123.456),
        );
        let world = CameraProjection::WebMercator
            .project(&placement.position)
            .position;
        let draws = prepare_model_draws(
            std::slice::from_ref(&placement),
            CameraProjection::WebMercator,
            world,
            |_| None,
        )
        .unwrap();
        assert_eq!(draws.len(), 4);
        assert_eq!(draws[0].transform.w_axis.x, 0.125);
        assert_eq!(draws[0].transform.w_axis.y, 0.25);
        assert_eq!(draws[0].transform.w_axis.z, 0.5);
    }
}
