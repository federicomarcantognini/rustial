//! Validation for imported model assets and placements.

use super::asset::RawModelAssetData;
use super::{ModelNodeId, ModelPlacement, ModelValidationError};
use std::collections::HashSet;

fn finite_f32(value: f32) -> bool {
    value.is_finite()
}

pub(crate) fn validate_asset_data(data: &RawModelAssetData) -> Result<(), ModelValidationError> {
    if data.geometries.is_empty() {
        return Err(ModelValidationError::NoGeometry);
    }
    if data.materials.is_empty() {
        return Err(ModelValidationError::NoMaterials);
    }
    if !data.root_transform.is_finite() {
        return Err(ModelValidationError::NonFinite(
            "asset root transform".into(),
        ));
    }

    if let Some(scene) = data.default_scene {
        check_index(scene.index(), data.scenes.len(), "default scene")?;
    }
    for (scene_index, scene) in data.scenes.iter().enumerate() {
        let mut visited = HashSet::new();
        let mut visiting = HashSet::new();
        for root in &scene.roots {
            validate_node_graph(data, *root, &mut visiting, &mut visited, scene_index)?;
        }
    }
    let mut referenced_nodes = HashSet::new();
    for scene in &data.scenes {
        for root in &scene.roots {
            collect_nodes(data, *root, &mut referenced_nodes)?;
        }
    }
    for (node_index, node) in data.nodes.iter().enumerate() {
        if !node.local_transform.is_finite() {
            return Err(ModelValidationError::NonFinite(format!(
                "node {node_index} transform"
            )));
        }
        if let Some(geometry) = node.geometry {
            check_index(geometry.index(), data.geometries.len(), "node geometry")?;
        }
        for child in &node.children {
            check_index(child.index(), data.nodes.len(), "child node")?;
        }
        if !referenced_nodes.contains(&ModelNodeId::new(node_index)) {
            let mut visiting = HashSet::new();
            let mut visited = HashSet::new();
            validate_node_graph(
                data,
                ModelNodeId::new(node_index),
                &mut visiting,
                &mut visited,
                usize::MAX,
            )?;
        }
    }
    for (image_index, image) in data.images.iter().enumerate() {
        let expected = (image.width as usize)
            .checked_mul(image.height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| ModelValidationError::Image {
                image: image_index,
                reason: "dimensions overflow".into(),
            })?;
        if image.width == 0 || image.height == 0 || image.data.len() != expected {
            return Err(ModelValidationError::Image {
                image: image_index,
                reason: "expected non-zero RGBA8 dimensions and width * height * 4 bytes".into(),
            });
        }
    }

    for (geometry_index, geometry) in data.geometries.iter().enumerate() {
        if geometry.primitives.is_empty() {
            return Err(ModelValidationError::Geometry {
                geometry: geometry_index,
                primitive: 0,
                reason: "geometry contains no primitives".into(),
            });
        }
        for (primitive_index, primitive) in geometry.primitives.iter().enumerate() {
            validate_primitive(data, geometry_index, primitive_index, primitive)?;
        }
    }
    for (material_index, material) in data.materials.iter().enumerate() {
        validate_material(data, material_index, material)?;
    }
    Ok(())
}

fn validate_node_graph(
    data: &RawModelAssetData,
    node_id: ModelNodeId,
    visiting: &mut HashSet<ModelNodeId>,
    visited: &mut HashSet<ModelNodeId>,
    scene_index: usize,
) -> Result<(), ModelValidationError> {
    check_index(node_id.index(), data.nodes.len(), "node")?;
    if !visiting.insert(node_id) {
        return Err(ModelValidationError::HierarchyCycle {
            scene: scene_index,
            node: node_id.index(),
        });
    }

    if visited.contains(&node_id) {
        visiting.remove(&node_id);
        return Ok(());
    }
    let node = &data.nodes[node_id.index()];
    if !node.local_transform.is_finite() {
        return Err(ModelValidationError::NonFinite(format!(
            "node {} transform",
            node_id.index()
        )));
    }
    if let Some(geometry) = node.geometry {
        check_index(geometry.index(), data.geometries.len(), "node geometry")?;
    }
    for child in &node.children {
        validate_node_graph(data, *child, visiting, visited, scene_index)?;
    }
    visiting.remove(&node_id);
    visited.insert(node_id);
    Ok(())
}

fn collect_nodes(
    data: &RawModelAssetData,
    node_id: ModelNodeId,
    output: &mut HashSet<ModelNodeId>,
) -> Result<(), ModelValidationError> {
    check_index(node_id.index(), data.nodes.len(), "node")?;
    if !output.insert(node_id) {
        return Ok(());
    }
    for child in &data.nodes[node_id.index()].children {
        collect_nodes(data, *child, output)?;
    }
    Ok(())
}

fn validate_primitive(
    data: &RawModelAssetData,
    geometry: usize,
    primitive: usize,
    value: &super::ModelPrimitive,
) -> Result<(), ModelValidationError> {
    let fail = |reason: &str| ModelValidationError::Geometry {
        geometry,
        primitive,
        reason: reason.into(),
    };
    if value.positions.len() < 3 {
        return Err(fail("primitive has fewer than three vertices"));
    }
    let vertex_count = value.positions.len();
    if value.normals.len() != vertex_count {
        return Err(fail("normal count does not match position count"));
    }
    if value
        .tangents
        .as_ref()
        .is_some_and(|values| values.len() != vertex_count)
    {
        return Err(fail("tangent count does not match position count"));
    }
    for (set, values) in value.texcoords.iter().enumerate() {
        if values.len() != vertex_count {
            return Err(fail(&format!(
                "texture-coordinate set {set} count does not match position count"
            )));
        }
    }
    for (set, values) in value.colors.iter().enumerate() {
        if values.len() != vertex_count {
            return Err(fail(&format!(
                "colour set {set} count does not match position count"
            )));
        }
    }
    if value.indices.len() < 3 || !value.indices.len().is_multiple_of(3) {
        return Err(fail(
            "triangle index count must be non-zero and divisible by three",
        ));
    }
    if value
        .positions
        .iter()
        .any(|p| !p.iter().all(|v| finite_f32(*v)))
        || value
            .normals
            .iter()
            .any(|n| !n.iter().all(|v| finite_f32(*v)))
        || value.tangents.as_ref().is_some_and(|values| {
            values
                .iter()
                .any(|tangent| !tangent.iter().all(|v| finite_f32(*v)))
        })
        || value
            .texcoords
            .iter()
            .flatten()
            .any(|uv| !uv.iter().all(|v| finite_f32(*v)))
        || value
            .colors
            .iter()
            .flatten()
            .any(|color| !color.iter().all(|v| finite_f32(*v)))
    {
        return Err(fail("primitive contains non-finite values"));
    }
    check_index(
        value.material.index(),
        data.materials.len(),
        "primitive material",
    )
    .map_err(|_| fail("material reference is out of range"))?;
    let material = &data.materials[value.material.index()];
    for texture in [
        material.base_color_texture,
        material.normal_texture,
        material.metallic_roughness_texture,
        material.occlusion_texture,
        material.emissive_texture,
        material.ambient_texture,
        material.specular_texture,
        material.shininess_texture,
        material.opacity_texture,
    ]
    .into_iter()
    .flatten()
    {
        let set = texture.texcoord_set as usize;
        if value.texcoords.get(set).is_none() {
            return Err(fail(&format!(
                "material references missing texture-coordinate set {set}"
            )));
        }
    }
    for &index in &value.indices {
        if index as usize >= vertex_count {
            return Err(fail("triangle index is out of range"));
        }
    }
    for triangle in value.indices.chunks_exact(3) {
        let a = glam::Vec3::from(value.positions[triangle[0] as usize]);
        let b = glam::Vec3::from(value.positions[triangle[1] as usize]);
        let c = glam::Vec3::from(value.positions[triangle[2] as usize]);
        if (b - a).cross(c - a).length_squared() <= 1.0e-12 {
            return Err(fail("degenerate triangle"));
        }
    }
    Ok(())
}

fn validate_material(
    data: &RawModelAssetData,
    material_index: usize,
    material: &super::PbrMaterial,
) -> Result<(), ModelValidationError> {
    let invalid = material
        .base_color_factor
        .iter()
        .chain(material.emissive_factor.iter())
        .chain(
            [
                material.metallic_factor,
                material.roughness_factor,
                material.emissive_strength,
                material.alpha_cutoff,
            ]
            .iter(),
        )
        .any(|value| !value.is_finite())
        || material
            .base_color_factor
            .iter()
            .any(|value| !(0.0..=1.0).contains(value))
        || !(0.0..=1.0).contains(&material.metallic_factor)
        || !(0.0..=1.0).contains(&material.roughness_factor)
        || !(0.0..=1.0).contains(&material.alpha_cutoff)
        || material.emissive_factor.iter().any(|value| *value < 0.0)
        || material
            .ambient_factor
            .iter()
            .chain(material.specular_factor.iter())
            .any(|value| !value.is_finite() || *value < 0.0)
        || material
            .shininess
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        || material.emissive_strength < 0.0;
    if invalid {
        return Err(ModelValidationError::Material {
            material: material_index,
            reason: "non-finite value or invalid PBR range".into(),
        });
    }
    for texture in [
        material.base_color_texture,
        material.normal_texture,
        material.metallic_roughness_texture,
        material.occlusion_texture,
        material.emissive_texture,
        material.ambient_texture,
        material.specular_texture,
        material.shininess_texture,
        material.opacity_texture,
    ]
    .into_iter()
    .flatten()
    {
        check_index(texture.image.index(), data.images.len(), "material image").map_err(|_| {
            ModelValidationError::Material {
                material: material_index,
                reason: "image reference is out of range".into(),
            }
        })?;
    }
    Ok(())
}

fn check_index(index: usize, len: usize, kind: &'static str) -> Result<(), ModelValidationError> {
    if index < len {
        Ok(())
    } else {
        Err(ModelValidationError::Reference { kind, index, len })
    }
}

pub(crate) fn validate_placement(placement: &ModelPlacement) -> Result<(), ModelValidationError> {
    let values = [
        placement.position.lat,
        placement.position.lon,
        placement.position.alt,
        placement.heading,
        placement.pitch,
        placement.roll,
        placement.scale,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ModelValidationError::NonFinite("model placement".into()));
    }
    if placement.scale <= 0.0 {
        return Err(ModelValidationError::Placement(
            "scale must be positive".into(),
        ));
    }
    if !(-90.0..=90.0).contains(&placement.position.lat)
        || !(-180.0..=180.0).contains(&placement.position.lon)
    {
        return Err(ModelValidationError::Placement(
            "position latitude or longitude is out of range".into(),
        ));
    }
    Ok(())
}

/// Validate an already-constructed placement.
pub fn validate_model_placement(placement: &ModelPlacement) -> Result<(), ModelValidationError> {
    validate_placement(placement)
}
