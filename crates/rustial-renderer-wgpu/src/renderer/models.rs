//! 3D model asset caches (geometry, materials, images, transforms) and
//! model draw encoding.

use super::*;

// ---------------------------------------------------------------------------
// Stable model asset caches
// ---------------------------------------------------------------------------

pub(super) const DEFAULT_MODEL_GEOMETRY_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;
pub(super) const DEFAULT_MODEL_MATERIAL_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;
pub(super) const DEFAULT_MODEL_IMAGE_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;

pub(super) type ModelAssetCacheId = usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ModelGeometryCacheKey {
    pub(super) asset: ModelAssetCacheId,
    pub(super) geometry: ModelGeometryId,
    pub(super) primitive: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ModelMaterialCacheKey {
    pub(super) asset: ModelAssetCacheId,
    pub(super) material: ModelMaterialId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct ModelImageCacheKey {
    pub(super) asset: ModelAssetCacheId,
    pub(super) image: ModelImageId,
}

pub(super) struct CachedModelGeometry {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
    pub(super) gpu_bytes: usize,
    pub(super) last_used_epoch: u64,
}

pub(super) struct CachedModelImage {
    pub(super) _texture: wgpu::Texture,
    pub(super) view: wgpu::TextureView,
    pub(super) gpu_bytes: usize,
    pub(super) last_used_epoch: u64,
}

pub(super) struct CachedModelMaterial {
    pub(super) _uniform_buffer: wgpu::Buffer,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) image_keys: Vec<ModelImageCacheKey>,
    pub(super) gpu_bytes: usize,
    pub(super) last_used_epoch: u64,
}

pub(super) struct CachedModelTransforms {
    pub(super) _buffer: wgpu::Buffer,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) stride: usize,
    pub(super) draw_count: usize,
    pub(super) fingerprint: u64,
    pub(super) exact_identity: ModelTransformExactIdentity,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ModelTransformExactIdentity {
    pub(super) transforms: Vec<[[u32; 4]; 4]>,
}

impl ModelTransformExactIdentity {
    pub(super) fn new(draws: &[PreparedModelDraw]) -> Self {
        Self {
            transforms: draws
                .iter()
                .map(|draw| {
                    draw.transform
                        .to_cols_array_2d()
                        .map(|column| column.map(f32::to_bits))
                })
                .collect(),
        }
    }
}

impl WgpuMapRenderer {
    pub(super) fn model_asset_id(&self, asset: &ModelAsset) -> Option<ModelAssetCacheId> {
        self.model_assets
            .iter()
            .position(|cached| cached.ptr_eq(asset))
    }

    pub(super) fn intern_model_asset(&mut self, asset: &ModelAsset) -> ModelAssetCacheId {
        if let Some(index) = self.model_asset_id(asset) {
            return index;
        }
        self.model_assets.push(asset.clone());
        self.model_assets.len() - 1
    }

    pub(super) fn render_models<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        draws: &[PreparedModelDraw],
    ) {
        let Some(cached_transforms) = &self.cached_model_transforms else {
            return;
        };
        if cached_transforms.draw_count != draws.len() {
            return;
        }
        pass.set_bind_group(0, &self.model_uniform_bind_group, &[]);
        pass.set_bind_group(2, &self.shadow_receiver_bind_group, &[]);

        let mut opaque: Vec<usize> = (0..draws.len())
            .filter(|&index| !matches!(draws[index].material().alpha_mode, AlphaMode::Blend))
            .collect();
        let mut blend: Vec<usize> = (0..draws.len())
            .filter(|&index| matches!(draws[index].material().alpha_mode, AlphaMode::Blend))
            .collect();
        blend.sort_by(|&a, &b| {
            let center_a = draws[a].bounds.min + (draws[a].bounds.max - draws[a].bounds.min) * 0.5;
            let center_b = draws[b].bounds.min + (draws[b].bounds.max - draws[b].bounds.min) * 0.5;
            center_b
                .length_squared()
                .total_cmp(&center_a.length_squared())
        });
        opaque.extend(blend);
        for draw_index in opaque {
            let draw = &draws[draw_index];
            let Some(asset_id) = self.model_asset_id(&draw.asset) else {
                continue;
            };
            let geometry_key = ModelGeometryCacheKey {
                asset: asset_id,
                geometry: draw.geometry,
                primitive: draw.primitive,
            };
            let material_key = ModelMaterialCacheKey {
                asset: asset_id,
                material: draw.primitive().material,
            };
            let Some(geometry) = self.model_geometry_cache.get(&geometry_key) else {
                continue;
            };
            let Some(material) = self.model_material_cache.get(&material_key) else {
                continue;
            };
            let draw_material = draw.material();
            pass.set_pipeline(
                self.model_pipeline
                    .pipeline_for(draw_material.alpha_mode, draw_material.double_sided),
            );
            pass.set_bind_group(
                1,
                &cached_transforms.bind_group,
                &[(draw_index * cached_transforms.stride) as u32],
            );
            pass.set_bind_group(3, &material.bind_group, &[]);
            pass.set_vertex_buffer(0, geometry.vertex_buffer.slice(..));
            pass.set_index_buffer(geometry.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..geometry.index_count, 0, 0..1);
        }
    }

    /// Cache all primitive geometry referenced by prepared model draws.
    pub fn cache_model_geometries(&mut self, device: &wgpu::Device, draws: &[PreparedModelDraw]) {
        for draw in draws {
            let asset_id = self.intern_model_asset(&draw.asset);
            let key = ModelGeometryCacheKey {
                asset: asset_id,
                geometry: draw.geometry,
                primitive: draw.primitive,
            };
            if let Some(cached) = self.model_geometry_cache.get_mut(&key) {
                cached.last_used_epoch = self.model_cache_epoch;
                continue;
            }
            let primitive = draw.primitive();
            let vertices = build_model_vertices(primitive, draw.material());
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cached_model_primitive_vb"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cached_model_primitive_ib"),
                contents: bytemuck::cast_slice(&primitive.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            let gpu_bytes = vertices.len() * std::mem::size_of::<ModelVertex>()
                + primitive.indices.len() * std::mem::size_of::<u32>();
            self.model_geometry_cache.insert(
                key,
                CachedModelGeometry {
                    vertex_buffer,
                    index_buffer,
                    index_count: primitive.indices.len() as u32,
                    gpu_bytes,
                    last_used_epoch: self.model_cache_epoch,
                },
            );
            self.model_geometry_cache_bytes =
                self.model_geometry_cache_bytes.saturating_add(gpu_bytes);
        }
    }

    pub(super) fn cache_model_images(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        draws: &[PreparedModelDraw],
    ) {
        let mut keys = Vec::new();
        for draw in draws {
            let Some(asset_id) = self.model_asset_id(&draw.asset) else {
                continue;
            };
            for texture in model_material_textures(draw.material())
                .into_iter()
                .flatten()
            {
                keys.push(ModelImageCacheKey {
                    asset: asset_id,
                    image: texture.image,
                });
            }
        }
        keys.sort_unstable();
        keys.dedup();
        for key in keys {
            if let Some(cached) = self.model_image_cache.get_mut(&key) {
                cached.last_used_epoch = self.model_cache_epoch;
                continue;
            }
            let image = &self.model_assets[key.asset].images()[key.image.index()];
            let texture = upload_model_image(device, queue, image);
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let gpu_bytes = image.width.saturating_mul(image.height).saturating_mul(4) as usize;
            self.model_image_cache.insert(
                key,
                CachedModelImage {
                    _texture: texture,
                    view,
                    gpu_bytes,
                    last_used_epoch: self.model_cache_epoch,
                },
            );
            self.model_image_cache_bytes = self.model_image_cache_bytes.saturating_add(gpu_bytes);
        }
    }

    /// Cache material uniforms and bind groups referenced by prepared draws.
    pub fn cache_model_materials(&mut self, device: &wgpu::Device, draws: &[PreparedModelDraw]) {
        for draw in draws {
            let Some(asset_id) = self.model_asset_id(&draw.asset) else {
                continue;
            };
            let material_id = draw.primitive().material;
            let key = ModelMaterialCacheKey {
                asset: asset_id,
                material: material_id,
            };
            if let Some(cached) = self.model_material_cache.get_mut(&key) {
                cached.last_used_epoch = self.model_cache_epoch;
                continue;
            }
            let material = draw.material();
            let image_keys: Vec<_> = model_material_textures(material)
                .into_iter()
                .flatten()
                .map(|texture| ModelImageCacheKey {
                    asset: asset_id,
                    image: texture.image,
                })
                .collect();
            let uniform = build_material_uniform(material);
            let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("model_material_ubo"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let texture_view = |texture: Option<rustial_engine::ModelTexture>| {
                texture
                    .and_then(|texture| {
                        self.model_image_cache
                            .get(&ModelImageCacheKey {
                                asset: asset_id,
                                image: texture.image,
                            })
                            .map(|image| &image.view)
                    })
                    .unwrap_or(&self.model_placeholder_texture_view)
            };
            let views = [
                texture_view(material.base_color_texture),
                texture_view(material.normal_texture),
                texture_view(material.metallic_roughness_texture),
                texture_view(material.occlusion_texture),
                texture_view(material.emissive_texture),
                texture_view(material.ambient_texture),
                texture_view(material.specular_texture),
                texture_view(material.shininess_texture),
                texture_view(material.opacity_texture),
            ];
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }];
            entries.extend(
                views
                    .iter()
                    .enumerate()
                    .map(|(index, view)| wgpu::BindGroupEntry {
                        binding: index as u32 + 1,
                        resource: wgpu::BindingResource::TextureView(view),
                    }),
            );
            entries.push(wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::Sampler(&self.model_material_sampler),
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("model_material_bg"),
                layout: &self.model_pipeline.material_bind_group_layout,
                entries: &entries,
            });
            let gpu_bytes = std::mem::size_of::<MaterialUniform>();
            self.model_material_cache.insert(
                key,
                CachedModelMaterial {
                    _uniform_buffer: uniform_buffer,
                    bind_group,
                    image_keys,
                    gpu_bytes,
                    last_used_epoch: self.model_cache_epoch,
                },
            );
            self.model_material_cache_bytes =
                self.model_material_cache_bytes.saturating_add(gpu_bytes);
        }
    }

    /// Configure byte budgets for cached model geometry, materials, and images.
    pub fn set_model_cache_budgets(
        &mut self,
        geometry_budget_bytes: usize,
        material_budget_bytes: usize,
        image_budget_bytes: usize,
    ) {
        self.model_geometry_cache_budget_bytes = geometry_budget_bytes;
        self.model_material_cache_budget_bytes = material_budget_bytes;
        self.model_image_cache_budget_bytes = image_budget_bytes;
        self.prune_model_cache_to_budget();
    }

    /// Return current model-cache memory diagnostics.
    pub fn model_cache_diagnostics(&self) -> ModelCacheDiagnostics {
        ModelCacheDiagnostics {
            geometry_bytes: self.model_geometry_cache_bytes,
            material_bytes: self.model_material_cache_bytes,
            image_bytes: self.model_image_cache_bytes,
            geometry_budget_bytes: self.model_geometry_cache_budget_bytes,
            material_budget_bytes: self.model_material_cache_budget_bytes,
            image_budget_bytes: self.model_image_cache_budget_bytes,
            geometry_entries: self.model_geometry_cache.len(),
            material_entries: self.model_material_cache.len(),
            image_entries: self.model_image_cache.len(),
            geometry_evictions_last_frame: self.model_geometry_evictions_last_frame,
            material_evictions_last_frame: self.model_material_evictions_last_frame,
            image_evictions_last_frame: self.model_image_evictions_last_frame,
        }
    }

    pub(super) fn prune_model_cache_to_budget(&mut self) {
        let geometry_candidates: Vec<CacheEvictionCandidate<ModelGeometryCacheKey>> = self
            .model_geometry_cache
            .iter()
            .map(|(key, entry)| CacheEvictionCandidate {
                key: *key,
                last_used_epoch: entry.last_used_epoch,
                bytes: entry.gpu_bytes,
            })
            .collect();
        for key in select_lru_eviction_keys(
            &geometry_candidates,
            self.model_geometry_cache_bytes,
            self.model_geometry_cache_budget_bytes,
        ) {
            if let Some(entry) = self.model_geometry_cache.remove(&key) {
                self.model_geometry_cache_bytes = self
                    .model_geometry_cache_bytes
                    .saturating_sub(entry.gpu_bytes);
                self.model_geometry_evictions_last_frame += 1;
            }
        }
        let material_candidates: Vec<CacheEvictionCandidate<ModelMaterialCacheKey>> = self
            .model_material_cache
            .iter()
            .map(|(key, entry)| CacheEvictionCandidate {
                key: *key,
                last_used_epoch: entry.last_used_epoch,
                bytes: entry.gpu_bytes,
            })
            .collect();
        for key in select_lru_eviction_keys(
            &material_candidates,
            self.model_material_cache_bytes,
            self.model_material_cache_budget_bytes,
        ) {
            if let Some(entry) = self.model_material_cache.remove(&key) {
                self.model_material_cache_bytes = self
                    .model_material_cache_bytes
                    .saturating_sub(entry.gpu_bytes);
                self.model_material_evictions_last_frame += 1;
            }
        }
        let referenced_images: std::collections::HashSet<_> = self
            .model_material_cache
            .values()
            .flat_map(|entry| entry.image_keys.iter().copied())
            .collect();
        let image_candidates: Vec<CacheEvictionCandidate<ModelImageCacheKey>> = self
            .model_image_cache
            .iter()
            .filter(|(key, _)| !referenced_images.contains(key))
            .map(|(key, entry)| CacheEvictionCandidate {
                key: *key,
                last_used_epoch: entry.last_used_epoch,
                bytes: entry.gpu_bytes,
            })
            .collect();
        for key in select_lru_eviction_keys(
            &image_candidates,
            self.model_image_cache_bytes,
            self.model_image_cache_budget_bytes,
        ) {
            if let Some(entry) = self.model_image_cache.remove(&key) {
                self.model_image_cache_bytes =
                    self.model_image_cache_bytes.saturating_sub(entry.gpu_bytes);
                self.model_image_evictions_last_frame += 1;
            }
        }
    }

    pub(super) fn cache_model_transforms(
        &mut self,
        device: &wgpu::Device,
        draws: &[PreparedModelDraw],
    ) {
        let min_alignment = device.limits().min_uniform_buffer_offset_alignment as usize;
        let stride =
            std::mem::size_of::<ModelTransformUniform>().div_ceil(min_alignment) * min_alignment;
        let fingerprint = Self::model_transform_fingerprint(draws);
        let exact_identity = ModelTransformExactIdentity::new(draws);
        if let Some(cached) = &self.cached_model_transforms {
            if cached.fingerprint == fingerprint
                && cached.draw_count == draws.len()
                && cached.exact_identity == exact_identity
            {
                return;
            }
        }
        let mut bytes = vec![0_u8; stride * draws.len()];
        for (index, draw) in draws.iter().enumerate() {
            let uniform = ModelTransformUniform {
                transform: draw.transform.to_cols_array_2d(),
                normal_matrix: model_normal_matrix(draw.transform).to_cols_array_2d(),
            };
            let offset = index * stride;
            bytes[offset..offset + std::mem::size_of::<ModelTransformUniform>()]
                .copy_from_slice(bytemuck::bytes_of(&uniform));
        }
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("model_draw_transforms"),
            contents: &bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("model_draw_transform_bg"),
                layout: &self.model_pipeline.model_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(
                            std::mem::size_of::<ModelTransformUniform>() as u64
                        ),
                    }),
                }],
            });
        self.cached_model_transforms = Some(CachedModelTransforms {
            _buffer: buffer,
            bind_group,
            stride,
            draw_count: draws.len(),
            fingerprint,
            exact_identity,
        });
    }

    pub(super) fn model_transform_fingerprint(draws: &[PreparedModelDraw]) -> u64 {
        let mut fingerprint = draws.len() as u64;
        for draw in draws {
            for value in draw.transform.to_cols_array() {
                fingerprint = fingerprint
                    .rotate_left(5)
                    .wrapping_mul(0x9E3779B1)
                    .wrapping_add(value.to_bits() as u64);
            }
        }
        fingerprint
    }
}

pub(super) fn build_material_uniform(mat: &PbrMaterial) -> MaterialUniform {
    let mut flags = 0_u32;
    if mat.base_color_texture.is_some() {
        flags |= MaterialFlags::HAS_BASE_COLOR_TEX;
    }
    if mat.normal_texture.is_some() {
        flags |= MaterialFlags::HAS_NORMAL_TEX;
    }
    if mat.metallic_roughness_texture.is_some() {
        flags |= MaterialFlags::HAS_METALLIC_ROUGHNESS_TEX;
    }
    if mat.occlusion_texture.is_some() {
        flags |= MaterialFlags::HAS_OCCLUSION_TEX;
    }
    if mat.emissive_texture.is_some() {
        flags |= MaterialFlags::HAS_EMISSIVE_TEX;
    }
    if mat.ambient_texture.is_some() {
        flags |= MaterialFlags::HAS_AMBIENT_TEX;
    }
    if mat.specular_texture.is_some() {
        flags |= MaterialFlags::HAS_SPECULAR_TEX;
    }
    if mat.shininess_texture.is_some() {
        flags |= MaterialFlags::HAS_SHININESS_TEX;
    }
    if mat.opacity_texture.is_some() {
        flags |= MaterialFlags::HAS_OPACITY_TEX;
    }
    if matches!(mat.alpha_mode, AlphaMode::Mask) {
        flags |= MaterialFlags::ALPHA_MASK;
    }
    if matches!(mat.alpha_mode, AlphaMode::Blend) {
        flags |= MaterialFlags::ALPHA_BLEND;
    }
    if mat.double_sided {
        flags |= MaterialFlags::DOUBLE_SIDED;
    }

    MaterialUniform {
        base_color_factor: mat.base_color_factor,
        emissive_factor: [
            mat.emissive_factor[0],
            mat.emissive_factor[1],
            mat.emissive_factor[2],
            mat.emissive_strength,
        ],
        ambient_factor: [
            mat.ambient_factor[0],
            mat.ambient_factor[1],
            mat.ambient_factor[2],
            0.0,
        ],
        specular_factor: [
            mat.specular_factor[0],
            mat.specular_factor[1],
            mat.specular_factor[2],
            0.0,
        ],
        surface: [
            mat.metallic_factor,
            mat.roughness_factor,
            mat.alpha_cutoff,
            mat.shininess.unwrap_or(-1.0),
        ],
        flags: [flags, 0, 0, 0],
    }
}

pub(super) fn model_material_textures(
    material: &PbrMaterial,
) -> [Option<rustial_engine::ModelTexture>; 9] {
    [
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
}

pub(super) fn build_model_vertices(
    primitive: &ModelPrimitive,
    material: &PbrMaterial,
) -> Vec<ModelVertex> {
    let uv = |texture: Option<rustial_engine::ModelTexture>, vertex: usize| {
        texture
            .and_then(|texture| primitive.texcoords.get(texture.texcoord_set as usize))
            .and_then(|values| values.get(vertex))
            .copied()
            .unwrap_or([0.0, 0.0])
    };
    primitive
        .positions
        .iter()
        .enumerate()
        .map(|(index, position)| ModelVertex {
            position: *position,
            normal: primitive.normals[index],
            color: primitive
                .colors
                .first()
                .and_then(|colors| colors.get(index))
                .copied()
                .unwrap_or([1.0; 4]),
            base_color_uv: uv(material.base_color_texture, index),
            normal_uv: uv(material.normal_texture, index),
            metallic_roughness_uv: uv(material.metallic_roughness_texture, index),
            occlusion_uv: uv(material.occlusion_texture, index),
            emissive_uv: uv(material.emissive_texture, index),
            ambient_uv: uv(material.ambient_texture, index),
            specular_uv: uv(material.specular_texture, index),
            shininess_uv: uv(material.shininess_texture, index),
            opacity_uv: uv(material.opacity_texture, index),
        })
        .collect()
}

pub(super) fn model_normal_matrix(transform: Mat4) -> Mat4 {
    let normal = Mat3::from_mat4(transform).inverse().transpose();
    if normal.is_finite() {
        Mat4::from_mat3(normal)
    } else {
        Mat4::IDENTITY
    }
}

pub(super) fn upload_model_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: &ModelImage,
) -> wgpu::Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: image.name.as_deref(),
        size: wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let unpadded_bytes_per_row = image.width as usize * 4;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(256) * 256;
    let upload;
    let data = if padded_bytes_per_row == unpadded_bytes_per_row {
        image.data.as_ref()
    } else {
        upload = {
            let mut padded = vec![0_u8; padded_bytes_per_row * image.height as usize];
            for row in 0..image.height as usize {
                let source = row * unpadded_bytes_per_row;
                let destination = row * padded_bytes_per_row;
                padded[destination..destination + unpadded_bytes_per_row]
                    .copy_from_slice(&image.data[source..source + unpadded_bytes_per_row]);
            }
            padded
        };
        &upload
    };
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded_bytes_per_row as u32),
            rows_per_image: Some(image.height),
        },
        wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
    );
    texture
}
