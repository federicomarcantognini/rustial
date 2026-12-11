//! In-memory glTF and OBJ model loaders.

use super::{ModelAsset, ModelResources, ModelValidationError};
use thiserror::Error;

/// Failure while loading a format-specific model asset.
#[derive(Debug, Clone, Error)]
pub enum ModelLoadError {
    /// Source syntax or container structure is malformed.
    #[error("model parse error: {0}")]
    Parse(String),
    /// A referenced external buffer, material, or image is absent.
    #[error("missing model resource: {0}")]
    MissingResource(String),
    /// A supported format contains a geometry feature Rustial cannot process.
    #[error("unsupported model geometry: {0}")]
    UnsupportedGeometry(String),
    /// The constructed asset failed strict validation.
    #[error(transparent)]
    Validation(#[from] ModelValidationError),
    /// The requested loader Cargo feature is disabled.
    #[error("{0} model loader feature is disabled")]
    FeatureDisabled(&'static str),
}

#[cfg(not(feature = "gltf"))]
/// Load a glTF or GLB asset.
pub fn load_gltf_asset(
    _bytes: &[u8],
    _resources: &ModelResources,
) -> Result<ModelAsset, ModelLoadError> {
    Err(ModelLoadError::FeatureDisabled("gltf"))
}

#[cfg(not(feature = "obj"))]
/// Load an OBJ asset.
pub fn load_obj_asset(
    _bytes: &[u8],
    _resources: &ModelResources,
) -> Result<ModelAsset, ModelLoadError> {
    Err(ModelLoadError::FeatureDisabled("obj"))
}

#[cfg(feature = "gltf")]
mod gltf_loader {
    use super::ModelLoadError;
    use crate::models::{
        AlphaMode, ModelAsset, ModelGeometry, ModelGeometryId, ModelImage, ModelImageId,
        ModelMaterialId, ModelNode, ModelNodeId, ModelPrimitive, ModelResources, ModelScene,
        ModelSceneId, ModelTexture, PbrMaterial,
    };
    use glam::{DMat4, DQuat, DVec3, DVec4};
    use std::collections::BTreeSet;

    pub fn load(bytes: &[u8], resources: &ModelResources) -> Result<ModelAsset, ModelLoadError> {
        let probe = gltf::Gltf::from_slice_without_validation(bytes)
            .map_err(|error| ModelLoadError::Parse(error.to_string()))?;
        reject_unsupported_extensions(&probe.document)?;
        let gltf::Gltf { document, blob } = gltf::Gltf::from_slice(bytes)
            .map_err(|error| ModelLoadError::Parse(error.to_string()))?;
        reject_unsupported_extensions(&document)?;
        let buffers = load_buffers(&document, blob, resources)?;
        let images = load_images(&document, &buffers, resources)?;
        let mut materials: Vec<PbrMaterial> = document
            .materials()
            .map(|material| extract_material(&document, &material))
            .collect();
        let default_material = ModelMaterialId::new(materials.len());
        materials.push(PbrMaterial::default());
        let geometries = load_geometries(&document, &buffers, default_material)?;
        let nodes = load_nodes(&document)?;
        let scenes: Vec<ModelScene> = document
            .scenes()
            .map(|scene| ModelScene {
                name: scene.name().map(str::to_owned),
                roots: scene
                    .nodes()
                    .map(|node| ModelNodeId::new(node.index()))
                    .collect(),
            })
            .collect();
        let default_scene = document
            .default_scene()
            .map(|scene| ModelSceneId::new(scene.index()));
        ModelAsset::new(
            scenes,
            default_scene,
            nodes,
            geometries,
            materials,
            images,
            gltf_to_engine_root(),
        )
        .map_err(Into::into)
    }

    fn reject_unsupported_extensions(document: &gltf::Document) -> Result<(), ModelLoadError> {
        let geometry_extensions = [
            "KHR_draco_mesh_compression",
            "EXT_meshopt_compression",
            "KHR_mesh_quantization",
        ];
        for extension in document
            .extensions_used()
            .chain(document.extensions_required())
        {
            if geometry_extensions.contains(&extension) {
                return Err(ModelLoadError::UnsupportedGeometry(extension.to_owned()));
            }
        }
        for mesh in document.meshes() {
            if mesh
                .extensions()
                .is_some_and(|extensions| !extensions.is_empty())
            {
                return Err(ModelLoadError::UnsupportedGeometry(format!(
                    "mesh extension on mesh {}",
                    mesh.index()
                )));
            }
            for primitive in mesh.primitives() {
                if primitive
                    .extensions()
                    .is_some_and(|extensions| !extensions.is_empty())
                {
                    return Err(ModelLoadError::UnsupportedGeometry(format!(
                        "primitive extension on mesh {} primitive {}",
                        mesh.index(),
                        primitive.index()
                    )));
                }
            }
        }
        Ok(())
    }

    fn load_buffers(
        document: &gltf::Document,
        mut blob: Option<Vec<u8>>,
        resources: &ModelResources,
    ) -> Result<Vec<gltf::buffer::Data>, ModelLoadError> {
        let mut output = Vec::with_capacity(document.buffers().len());
        for buffer in document.buffers() {
            let data = match buffer.source() {
                gltf::buffer::Source::Bin => blob
                    .take()
                    .map(gltf::buffer::Data)
                    .ok_or_else(|| ModelLoadError::MissingResource("GLB BIN chunk".into()))?,
                gltf::buffer::Source::Uri(uri) if uri.starts_with("data:") => {
                    gltf::buffer::Data::from_source_and_blob(buffer.source(), None, &mut blob)
                        .map_err(|error| ModelLoadError::Parse(error.to_string()))?
                }
                gltf::buffer::Source::Uri(uri) => {
                    let bytes = resources
                        .get(uri)
                        .ok_or_else(|| ModelLoadError::MissingResource(uri.to_owned()))?;
                    gltf::buffer::Data(bytes.to_vec())
                }
            };
            if data.len() < buffer.length() {
                return Err(ModelLoadError::Parse(format!(
                    "buffer {} is {} bytes, expected at least {}",
                    buffer.index(),
                    data.len(),
                    buffer.length()
                )));
            }
            output.push(data);
        }
        Ok(output)
    }

    fn load_images(
        document: &gltf::Document,
        buffers: &[gltf::buffer::Data],
        resources: &ModelResources,
    ) -> Result<Vec<ModelImage>, ModelLoadError> {
        document
            .images()
            .map(|source| match source.source() {
                gltf::image::Source::View { view, .. } => {
                    let buffer = buffers.get(view.buffer().index()).ok_or_else(|| {
                        ModelLoadError::MissingResource(format!(
                            "image {} buffer {}",
                            source.index(),
                            view.buffer().index()
                        ))
                    })?;
                    let end = view
                        .offset()
                        .checked_add(view.length())
                        .ok_or_else(|| ModelLoadError::Parse("image view overflow".into()))?;
                    let encoded = buffer.get(view.offset()..end).ok_or_else(|| {
                        ModelLoadError::Parse("image view is out of range".into())
                    })?;
                    decode_image(encoded, source.name().map(str::to_owned), source.index())
                }
                gltf::image::Source::Uri { uri, .. } if uri.starts_with("data:") => {
                    let encoded = decode_data_uri(uri)?;
                    decode_image(&encoded, source.name().map(str::to_owned), source.index())
                }
                gltf::image::Source::Uri { uri, .. } => {
                    let encoded = resources
                        .get(uri)
                        .ok_or_else(|| ModelLoadError::MissingResource(uri.to_owned()))?;
                    decode_image(
                        encoded,
                        Some(source.name().unwrap_or(uri).to_owned()),
                        source.index(),
                    )
                }
            })
            .collect()
    }

    fn decode_image(
        encoded: &[u8],
        name: Option<String>,
        index: usize,
    ) -> Result<ModelImage, ModelLoadError> {
        let decoded = image::load_from_memory(encoded)
            .map_err(|error| ModelLoadError::Parse(format!("image {index}: {error}")))?;
        let rgba = decoded.to_rgba8();
        Ok(ModelImage::new(
            rgba.width(),
            rgba.height(),
            rgba.into_raw().into_boxed_slice(),
            name,
        ))
    }

    fn decode_data_uri(uri: &str) -> Result<Vec<u8>, ModelLoadError> {
        let (_, encoded) = uri
            .split_once(",")
            .ok_or_else(|| ModelLoadError::Parse("malformed data URI".into()))?;
        base64::decode(encoded).map_err(|error| ModelLoadError::Parse(error.to_string()))
    }

    fn load_geometries(
        document: &gltf::Document,
        buffers: &[gltf::buffer::Data],
        default_material: ModelMaterialId,
    ) -> Result<Vec<ModelGeometry>, ModelLoadError> {
        document
            .meshes()
            .map(|mesh| {
                if mesh.weights().is_some() {
                    return Err(ModelLoadError::UnsupportedGeometry(format!(
                        "morph weights on mesh {}",
                        mesh.index()
                    )));
                }
                let primitives = mesh
                    .primitives()
                    .map(|primitive| {
                        load_primitive(&primitive, buffers, default_material, mesh.index())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(ModelGeometry {
                    name: mesh.name().map(str::to_owned),
                    primitives,
                })
            })
            .collect()
    }

    fn load_primitive(
        primitive: &gltf::Primitive<'_>,
        buffers: &[gltf::buffer::Data],
        default_material: ModelMaterialId,
        mesh_index: usize,
    ) -> Result<ModelPrimitive, ModelLoadError> {
        if primitive.mode() != gltf::mesh::Mode::Triangles {
            return Err(ModelLoadError::UnsupportedGeometry(format!(
                "mesh {mesh_index} primitive {} is not triangles",
                primitive.index()
            )));
        }
        let mut texcoord_sets = BTreeSet::new();
        let mut color_sets = BTreeSet::new();
        for (semantic, _) in primitive.attributes() {
            match semantic {
                gltf::Semantic::Positions | gltf::Semantic::Normals | gltf::Semantic::Tangents => {}
                gltf::Semantic::TexCoords(set) => {
                    texcoord_sets.insert(set);
                }
                gltf::Semantic::Colors(set) => {
                    color_sets.insert(set);
                }
                _ => {
                    return Err(ModelLoadError::UnsupportedGeometry(format!(
                        "mesh {mesh_index} primitive {} uses {semantic:?}",
                        primitive.index()
                    )));
                }
            }
        }
        if primitive.morph_targets().next().is_some() {
            return Err(ModelLoadError::UnsupportedGeometry(format!(
                "mesh {mesh_index} primitive {} has morph targets",
                primitive.index()
            )));
        }
        let reader =
            primitive.reader(|buffer| buffers.get(buffer.index()).map(|data| data.0.as_slice()));
        let positions: Vec<[f32; 3]> = reader
            .read_positions()
            .ok_or_else(|| {
                ModelLoadError::UnsupportedGeometry(format!(
                    "mesh {mesh_index} primitive {} has no POSITION",
                    primitive.index()
                ))
            })?
            .collect();
        let indices: Vec<u32> = reader
            .read_indices()
            .map(|values| values.into_u32().collect())
            .unwrap_or_else(|| (0..positions.len() as u32).collect());
        let normals = if let Some(values) = reader.read_normals() {
            values.collect()
        } else {
            generate_normals(&positions, &indices)?
        };
        let tangents = reader
            .read_tangents()
            .map(|values| values.collect::<Vec<_>>());
        let max_texcoord_set = texcoord_sets.iter().next_back().copied();
        let mut texcoords = Vec::new();
        if let Some(max) = max_texcoord_set {
            texcoords.resize_with(max as usize + 1, || vec![[0.0, 0.0]; positions.len()]);
            for set in texcoord_sets {
                texcoords[set as usize] = reader
                    .read_tex_coords(set)
                    .ok_or_else(|| ModelLoadError::Parse(format!("missing TEXCOORD_{set} reader")))?
                    .into_f32()
                    .collect();
            }
        }
        let mut colors = vec![
            vec![[1.0, 1.0, 1.0, 1.0]; positions.len()];
            color_sets
                .iter()
                .next_back()
                .map_or(0, |value| *value as usize + 1)
        ];
        for set in color_sets {
            colors[set as usize] = reader
                .read_colors(set)
                .ok_or_else(|| ModelLoadError::Parse(format!("missing COLOR_{set} reader")))?
                .into_rgba_f32()
                .collect();
        }
        let material = primitive
            .material()
            .index()
            .map(ModelMaterialId::new)
            .unwrap_or(default_material);
        Ok(ModelPrimitive {
            positions,
            normals,
            tangents,
            texcoords,
            colors,
            indices,
            material,
        })
    }

    fn load_nodes(document: &gltf::Document) -> Result<Vec<ModelNode>, ModelLoadError> {
        document
            .nodes()
            .map(|node| {
                if node.skin().is_some() {
                    return Err(ModelLoadError::UnsupportedGeometry(format!(
                        "skinning on node {}",
                        node.index()
                    )));
                }
                if node.weights().is_some() {
                    return Err(ModelLoadError::UnsupportedGeometry(format!(
                        "morph weights on node {}",
                        node.index()
                    )));
                }
                if node
                    .extensions()
                    .is_some_and(|extensions| !extensions.is_empty())
                {
                    return Err(ModelLoadError::UnsupportedGeometry(format!(
                        "node extension on node {}",
                        node.index()
                    )));
                }
                let local_transform = match node.transform() {
                    gltf::scene::Transform::Matrix { matrix } => {
                        DMat4::from_cols_array_2d(&matrix.map(|column| column.map(f64::from)))
                    }
                    gltf::scene::Transform::Decomposed {
                        translation,
                        rotation,
                        scale,
                    } => {
                        let quaternion = DQuat::from_xyzw(
                            rotation[0] as f64,
                            rotation[1] as f64,
                            rotation[2] as f64,
                            rotation[3] as f64,
                        );
                        DMat4::from_scale_rotation_translation(
                            DVec3::new(scale[0] as f64, scale[1] as f64, scale[2] as f64),
                            quaternion,
                            DVec3::new(
                                translation[0] as f64,
                                translation[1] as f64,
                                translation[2] as f64,
                            ),
                        )
                    }
                };
                Ok(ModelNode {
                    name: node.name().map(str::to_owned),
                    local_transform,
                    geometry: node.mesh().map(|mesh| ModelGeometryId::new(mesh.index())),
                    children: node
                        .children()
                        .map(|child| ModelNodeId::new(child.index()))
                        .collect(),
                })
            })
            .collect()
    }

    fn extract_material(document: &gltf::Document, material: &gltf::Material<'_>) -> PbrMaterial {
        let pbr = material.pbr_metallic_roughness();
        PbrMaterial {
            name: material.name().map(str::to_owned),
            base_color_factor: pbr.base_color_factor(),
            metallic_factor: pbr.metallic_factor(),
            roughness_factor: pbr.roughness_factor(),
            emissive_factor: material.emissive_factor(),
            emissive_strength: material.emissive_strength().unwrap_or(1.0),
            alpha_mode: match material.alpha_mode() {
                gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                gltf::material::AlphaMode::Mask => AlphaMode::Mask,
                gltf::material::AlphaMode::Blend => AlphaMode::Blend,
            },
            alpha_cutoff: material.alpha_cutoff().unwrap_or(0.5),
            double_sided: material.double_sided(),
            base_color_texture: pbr
                .base_color_texture()
                .and_then(|info| texture_reference(document, info.texture(), info.tex_coord())),
            normal_texture: material
                .normal_texture()
                .and_then(|info| texture_reference(document, info.texture(), info.tex_coord())),
            metallic_roughness_texture: pbr
                .metallic_roughness_texture()
                .and_then(|info| texture_reference(document, info.texture(), info.tex_coord())),
            occlusion_texture: material
                .occlusion_texture()
                .and_then(|info| texture_reference(document, info.texture(), info.tex_coord())),
            emissive_texture: material
                .emissive_texture()
                .and_then(|info| texture_reference(document, info.texture(), info.tex_coord())),
            ambient_factor: [0.0; 3],
            specular_factor: [0.0; 3],
            ambient_texture: None,
            specular_texture: None,
            shininess: None,
            shininess_texture: None,
            opacity_texture: None,
        }
    }

    fn texture_reference(
        document: &gltf::Document,
        texture: gltf::Texture<'_>,
        texcoord_set: u32,
    ) -> Option<ModelTexture> {
        let image = document.as_json().textures[texture.index()].source.value();
        Some(ModelTexture {
            image: ModelImageId::new(image),
            texcoord_set,
        })
    }

    fn gltf_to_engine_root() -> DMat4 {
        DMat4::from_cols(
            DVec4::new(1.0, 0.0, 0.0, 0.0),
            DVec4::new(0.0, 0.0, 1.0, 0.0),
            DVec4::new(0.0, -1.0, 0.0, 0.0),
            DVec4::W,
        )
    }

    fn generate_normals(
        positions: &[[f32; 3]],
        indices: &[u32],
    ) -> Result<Vec<[f32; 3]>, ModelLoadError> {
        if !indices.len().is_multiple_of(3)
            || indices
                .iter()
                .any(|index| *index as usize >= positions.len())
        {
            return Err(ModelLoadError::Parse(
                "invalid triangle indices while generating normals".into(),
            ));
        }
        let mut normals = vec![glam::Vec3::ZERO; positions.len()];
        for triangle in indices.chunks_exact(3) {
            let a = glam::Vec3::from(positions[triangle[0] as usize]);
            let b = glam::Vec3::from(positions[triangle[1] as usize]);
            let c = glam::Vec3::from(positions[triangle[2] as usize]);
            let normal = (b - a).cross(c - a);
            for &index in triangle {
                normals[index as usize] += normal;
            }
        }
        Ok(normals
            .into_iter()
            .map(|normal| normal.normalize_or(glam::Vec3::Z).to_array())
            .collect())
    }
}

#[cfg(feature = "gltf")]
/// Load every mesh, primitive, scene node, material, and image from glTF/GLB bytes.
pub fn load_gltf_asset(
    bytes: &[u8],
    resources: &ModelResources,
) -> Result<ModelAsset, ModelLoadError> {
    gltf_loader::load(bytes, resources)
}

#[cfg(feature = "obj")]
mod obj_loader {
    use super::ModelLoadError;
    use crate::models::{
        ModelAsset, ModelGeometry, ModelGeometryId, ModelImage, ModelImageId, ModelMaterialId,
        ModelNode, ModelNodeId, ModelPrimitive, ModelResources, ModelScene, ModelSceneId,
        ModelTexture, PbrMaterial,
    };
    use glam::DMat4;
    use std::collections::{HashMap, HashSet};

    pub fn load(bytes: &[u8], resources: &ModelResources) -> Result<ModelAsset, ModelLoadError> {
        let source = std::str::from_utf8(bytes)
            .map_err(|error| ModelLoadError::Parse(format!("OBJ is not UTF-8: {error}")))?;
        let mut material_libraries = Vec::new();
        let mut used_materials = HashSet::new();
        for line in source.lines() {
            let line = line.trim();
            if let Some(value) = line.strip_prefix("mtllib") {
                material_libraries.extend(
                    value
                        .split_whitespace()
                        .filter(|part| !part.is_empty())
                        .map(str::to_owned),
                );
            } else if let Some(value) = line.strip_prefix("usemtl") {
                let name = value.trim();
                if !name.is_empty() {
                    used_materials.insert(name.to_owned());
                }
            }
        }
        for library in &material_libraries {
            if resources.get(library).is_none() {
                return Err(ModelLoadError::MissingResource(library.clone()));
            }
        }
        let mut cursor = std::io::Cursor::new(bytes);
        let (models, source_materials) = tobj::load_obj_buf(
            &mut cursor,
            &tobj::LoadOptions {
                triangulate: true,
                single_index: true,
                ..Default::default()
            },
            |path| {
                let names = path.to_string_lossy();
                let mut materials = Vec::new();
                let mut material_map = HashMap::new();
                for name in names.split_whitespace() {
                    let bytes = resources.get(name).ok_or(tobj::LoadError::OpenFileFailed)?;
                    let mut cursor = std::io::Cursor::new(bytes);
                    let (loaded, loaded_map) = tobj::load_mtl_buf(&mut cursor)?;
                    let offset = materials.len();
                    materials.extend(loaded);
                    for (name, index) in loaded_map {
                        material_map.insert(name, index + offset);
                    }
                }
                Ok((materials, material_map))
            },
        )
        .map_err(|error| ModelLoadError::Parse(error.to_string()))?;
        let source_materials =
            source_materials.map_err(|error| ModelLoadError::Parse(error.to_string()))?;
        let loaded_names: HashSet<&str> = source_materials
            .iter()
            .map(|material| material.name.as_str())
            .collect();
        if let Some(missing) = used_materials
            .iter()
            .find(|name| !loaded_names.contains(name.as_str()))
        {
            return Err(ModelLoadError::MissingResource(format!(
                "OBJ material {missing}"
            )));
        }
        if models.is_empty() {
            return Err(ModelLoadError::UnsupportedGeometry(
                "OBJ contains no models or groups".into(),
            ));
        }
        let mut image_names = HashMap::new();
        let mut images = Vec::new();
        for material in &source_materials {
            for texture in [
                material.ambient_texture.as_deref(),
                material.diffuse_texture.as_deref(),
                material.normal_texture.as_deref(),
                material.shininess_texture.as_deref(),
                material.specular_texture.as_deref(),
                material.dissolve_texture.as_deref(),
                material.unknown_param.get("map_Ke").map(String::as_str),
            ]
            .into_iter()
            .flatten()
            {
                if image_names.contains_key(texture) {
                    continue;
                }
                let encoded = resources
                    .get(texture)
                    .ok_or_else(|| ModelLoadError::MissingResource(texture.to_owned()))?;
                let decoded = image::load_from_memory(encoded).map_err(|error| {
                    ModelLoadError::Parse(format!("texture {texture}: {error}"))
                })?;
                let rgba = decoded.to_rgba8();
                let id = ModelImageId::new(images.len());
                images.push(ModelImage::new(
                    rgba.width(),
                    rgba.height(),
                    rgba.into_raw().into_boxed_slice(),
                    Some(texture.to_owned()),
                ));
                image_names.insert(texture.to_owned(), id);
            }
        }
        let mut materials: Vec<PbrMaterial> = source_materials
            .iter()
            .map(|material| convert_material(material, &image_names))
            .collect();
        let default_material = ModelMaterialId::new(materials.len());
        materials.push(PbrMaterial::default());
        let mut geometries = Vec::with_capacity(models.len());
        let mut nodes = Vec::with_capacity(models.len());
        for (index, model) in models.iter().enumerate() {
            let vertex_count = model.mesh.positions.len() / 3;
            if model.mesh.positions.len() % 3 != 0 {
                return Err(ModelLoadError::Parse(format!(
                    "OBJ model {} has a partial position",
                    model.name
                )));
            }
            if model.mesh.normals.is_empty() {
                if !model.mesh.normal_indices.is_empty() {
                    return Err(ModelLoadError::Parse(format!(
                        "OBJ model {} has invalid normal indices",
                        model.name
                    )));
                }
            } else if model.mesh.normals.len() / 3 != vertex_count {
                return Err(ModelLoadError::Parse(format!(
                    "OBJ model {} has mismatched normal data",
                    model.name
                )));
            }
            if !model.mesh.texcoords.is_empty() && model.mesh.texcoords.len() / 2 != vertex_count {
                return Err(ModelLoadError::Parse(format!(
                    "OBJ model {} has mismatched texture-coordinate data",
                    model.name
                )));
            }
            let positions = chunks_3(&model.mesh.positions);
            let indices = model.mesh.indices.clone();
            let normals = if model.mesh.normals.is_empty() {
                generate_normals(&positions, &indices)?
            } else {
                chunks_3(&model.mesh.normals)
            };
            let texcoords = if model.mesh.texcoords.is_empty() {
                Vec::new()
            } else {
                model
                    .mesh
                    .texcoords
                    .chunks_exact(2)
                    .map(|values| [values[0], values[1]])
                    .collect()
            };
            let material = model
                .mesh
                .material_id
                .map(ModelMaterialId::new)
                .unwrap_or(default_material);
            geometries.push(ModelGeometry {
                name: Some(model.name.clone()),
                primitives: vec![ModelPrimitive {
                    positions,
                    normals,
                    tangents: None,
                    texcoords: if texcoords.is_empty() {
                        Vec::new()
                    } else {
                        vec![texcoords]
                    },
                    colors: Vec::new(),
                    indices,
                    material,
                }],
            });
            let geometry = ModelGeometryId::new(index);
            nodes.push(ModelNode {
                name: Some(model.name.clone()),
                local_transform: DMat4::IDENTITY,
                geometry: Some(geometry),
                children: Vec::new(),
            });
        }
        let roots = (0..nodes.len()).map(ModelNodeId::new).collect();
        ModelAsset::new(
            vec![ModelScene {
                name: Some("OBJ".into()),
                roots,
            }],
            Some(ModelSceneId::new(0)),
            nodes,
            geometries,
            materials,
            images,
            DMat4::IDENTITY,
        )
        .map_err(Into::into)
    }

    fn convert_material(
        source: &tobj::Material,
        images: &HashMap<String, ModelImageId>,
    ) -> PbrMaterial {
        let diffuse = source.diffuse.unwrap_or([0.8, 0.8, 0.8]);
        let alpha = source.dissolve.unwrap_or(1.0);
        let texture = |name: Option<&str>| {
            name.map(|name| ModelTexture {
                image: images[name],
                texcoord_set: 0,
            })
        };
        PbrMaterial {
            name: Some(source.name.clone()),
            base_color_factor: [diffuse[0], diffuse[1], diffuse[2], alpha],
            metallic_factor: 0.0,
            roughness_factor: source
                .shininess
                .map_or(1.0, |shininess| (2.0 / (shininess.max(0.0) + 2.0)).sqrt()),
            emissive_factor: source.emissive.unwrap_or([0.0; 3]),
            emissive_strength: 1.0,
            alpha_mode: if alpha < 1.0 || source.dissolve_texture.is_some() {
                crate::models::AlphaMode::Blend
            } else {
                crate::models::AlphaMode::Opaque
            },
            alpha_cutoff: 0.5,
            double_sided: true,
            base_color_texture: texture(source.diffuse_texture.as_deref()),
            normal_texture: texture(source.normal_texture.as_deref()),
            metallic_roughness_texture: None,
            occlusion_texture: None,
            emissive_texture: texture(source.unknown_param.get("map_Ke").map(String::as_str)),
            ambient_factor: source.ambient.unwrap_or([0.0; 3]),
            ambient_texture: texture(source.ambient_texture.as_deref()),
            specular_factor: source.specular.unwrap_or([0.0; 3]),
            specular_texture: texture(source.specular_texture.as_deref()),
            shininess: source.shininess,
            shininess_texture: texture(source.shininess_texture.as_deref()),
            opacity_texture: texture(source.dissolve_texture.as_deref()),
        }
    }

    fn chunks_3(values: &[f32]) -> Vec<[f32; 3]> {
        values
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect()
    }

    fn generate_normals(
        positions: &[[f32; 3]],
        indices: &[u32],
    ) -> Result<Vec<[f32; 3]>, ModelLoadError> {
        if !indices.len().is_multiple_of(3)
            || indices
                .iter()
                .any(|index| *index as usize >= positions.len())
        {
            return Err(ModelLoadError::Parse(
                "invalid OBJ triangle indices while generating normals".into(),
            ));
        }
        let mut normals = vec![glam::Vec3::ZERO; positions.len()];
        for triangle in indices.chunks_exact(3) {
            let a = glam::Vec3::from(positions[triangle[0] as usize]);
            let b = glam::Vec3::from(positions[triangle[1] as usize]);
            let c = glam::Vec3::from(positions[triangle[2] as usize]);
            let normal = (b - a).cross(c - a);
            for &index in triangle {
                normals[index as usize] += normal;
            }
        }
        Ok(normals
            .into_iter()
            .map(|normal| normal.normalize_or(glam::Vec3::Z).to_array())
            .collect())
    }
}

#[cfg(feature = "obj")]
/// Load every OBJ model/group and referenced MTL material resource.
pub fn load_obj_asset(
    bytes: &[u8],
    resources: &ModelResources,
) -> Result<ModelAsset, ModelLoadError> {
    obj_loader::load(bytes, resources)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ModelFormat;

    #[test]
    fn ifc_is_explicitly_unsupported() {
        let error = super::super::import_model(ModelFormat::Ifc, b"IFC", &ModelResources::new())
            .expect_err("IFC must not be imported natively");
        assert!(matches!(
            error,
            super::super::ModelImportError::UnsupportedFormat(ModelFormat::Ifc)
        ));
    }

    #[cfg(feature = "obj")]
    #[test]
    fn obj_import_preserves_all_groups_and_rejects_missing_mtl() {
        let obj = b"mtllib scene.mtl\no first\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl red\nf 1 2 3\no second\nv 0 0 0\nv 0 1 0\nv 1 0 0\nusemtl blue\nf 4 5 6\n";
        assert!(matches!(
            load_obj_asset(obj, &ModelResources::new()),
            Err(ModelLoadError::MissingResource(_))
        ));
        let mut resources = ModelResources::new();
        resources.insert(
            "scene.mtl",
            b"newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n".to_vec(),
        );
        let asset = load_obj_asset(obj, &resources).expect("load complete OBJ");
        assert_eq!(asset.geometries().len(), 2);
        assert_eq!(asset.materials().len(), 3);
        assert_eq!(asset.nodes().len(), 2);
    }

    #[cfg(feature = "gltf")]
    #[test]
    fn gltf_imports_all_meshes_primitives_materials_images_and_nodes() {
        let mut geometry = Vec::new();
        for value in [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
        ] {
            geometry.extend_from_slice(&value.to_le_bytes());
        }
        let png = base64::decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        )
        .unwrap();
        let json = br#"{
          "asset":{"version":"2.0"},
          "buffers":[{"uri":"geometry.bin","byteLength":60}],
          "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24}],
          "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
            {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}
          ],
          "images":[{"uri":"first.png"},{"uri":"second.png"}],
          "textures":[{"source":0},{"source":1}],
          "materials":[
            {"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}},
            {"pbrMetallicRoughness":{"baseColorTexture":{"index":1}}}
          ],
          "meshes":[
            {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":0},{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":1}]},
            {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":1}]}
          ],
          "nodes":[
            {"translation":[2,3,4],"children":[1]},
            {"mesh":0},
            {"mesh":1}
          ],
          "scenes":[{"nodes":[0,2]}],
          "scene":0
        }"#;
        assert!(load_gltf_asset(json, &ModelResources::new()).is_err());
        let mut resources = ModelResources::new();
        resources.insert("geometry.bin", geometry.into_boxed_slice());
        resources.insert("first.png", png.clone().into_boxed_slice());
        resources.insert("second.png", png.into_boxed_slice());
        let asset = load_gltf_asset(json, &resources).unwrap();
        assert_eq!(asset.geometries().len(), 2);
        assert_eq!(asset.geometries()[0].primitives.len(), 2);
        assert_eq!(asset.images().len(), 2);
        assert_eq!(asset.materials().len(), 3);
        assert_eq!(asset.nodes().len(), 3);
        let draws = crate::models::process_model_scene(&asset, crate::models::ModelSceneId::new(0))
            .unwrap();
        assert_eq!(draws.len(), 3);
        assert!((draws[0].transform.w_axis.x - 2.0).abs() < 1.0e-12);
        assert!((draws[0].transform.w_axis.y - -4.0).abs() < 1.0e-12);
        assert!((draws[0].transform.w_axis.z - 3.0).abs() < 1.0e-12);
    }

    #[cfg(feature = "gltf")]
    #[test]
    fn gltf_rejects_non_finite_geometry() {
        let mut geometry = Vec::new();
        for value in [f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            geometry.extend_from_slice(&value.to_le_bytes());
        }
        let json = br#"{
          "asset":{"version":"2.0"},
          "buffers":[{"uri":"geometry.bin","byteLength":36}],
          "bufferViews":[{"buffer":0,"byteLength":36}],
          "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
          "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
          "nodes":[{"mesh":0}],
          "scenes":[{"nodes":[0]}],
          "scene":0
        }"#;
        let mut resources = ModelResources::new();
        resources.insert("geometry.bin", geometry.into_boxed_slice());
        assert!(matches!(
            load_gltf_asset(json, &resources),
            Err(ModelLoadError::Validation(_))
        ));
    }

    #[cfg(feature = "gltf")]
    #[test]
    fn gltf_rejects_unsupported_geometry_extensions() {
        let json = br#"{
          "asset":{"version":"2.0"},
          "extensionsUsed":["KHR_draco_mesh_compression"],
          "extensionsRequired":["KHR_draco_mesh_compression"],
          "scenes":[{"nodes":[]}],
          "scene":0
        }"#;
        assert!(matches!(
            load_gltf_asset(json, &ModelResources::new()),
            Err(ModelLoadError::UnsupportedGeometry(_))
        ));
    }

    #[cfg(feature = "obj")]
    #[test]
    fn obj_resolves_all_material_texture_resources() {
        let obj = b"mtllib scene.mtl\nvt 0 0\nvt 1 0\nvt 0 1\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl textured\nf 1/1 2/2 3/3\n";
        let mut resources = ModelResources::new();
        resources.insert(
            "scene.mtl",
            b"newmtl textured\nKd 1 1 1\nmap_Kd diffuse.png\n".to_vec(),
        );
        resources.insert(
            "diffuse.png",
            base64::decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
            )
            .unwrap()
            .into_boxed_slice(),
        );
        let asset = load_obj_asset(obj, &resources).unwrap();
        assert!(asset.materials()[0].base_color_texture.is_some());
        assert_eq!(asset.images().len(), 1);
    }

    #[cfg(feature = "obj")]
    #[test]
    fn obj_rejects_missing_texture_resources() {
        let obj =
            b"mtllib scene.mtl\nvt 0 0\nvt 1 0\nvt 0 1\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl textured\nf 1/1 2/2 3/3\n";
        let mut resources = ModelResources::new();
        resources.insert(
            "scene.mtl",
            b"newmtl textured\nKd 1 1 1\nmap_Kd missing.png\n".to_vec(),
        );
        assert!(matches!(
            load_obj_asset(obj, &resources),
            Err(ModelLoadError::MissingResource(resource)) if resource == "missing.png"
        ));
    }
}
