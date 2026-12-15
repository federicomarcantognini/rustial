//! Bevy `Image` construction and parent-texture cropping.

use super::cache::{UploadedRasterTexture, UploadedTextureKey, UploadedTileTextures};
use super::RGBA_CHANNELS;
use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use rustial_engine::{DecodedImage, RasterMipChain, TileId, TilePixelRect};
use std::sync::Arc;

pub(crate) fn get_or_create_uploaded_image(
    images: &mut Assets<Image>,
    texture_cache: &mut UploadedTileTextures,
    texture_key: UploadedTextureKey,
    img: &DecodedImage,
    target_tile: TileId,
    actual_tile: TileId,
) -> Option<Handle<Image>> {
    if let Some(texture) = texture_cache.handles.get(&texture_key) {
        if texture.matches(img) {
            return Some(texture.handle.clone());
        }
    }

    let expected_len = (img.width as usize)
        .saturating_mul(img.height as usize)
        .saturating_mul(RGBA_CHANNELS as usize);

    if img.width == 0 || img.height == 0 || img.data.len() != expected_len {
        log::warn!(
            "texture_upload: skipping tile {:?} -- invalid image \
             ({}x{}, {} bytes, expected {})",
            target_tile,
            img.width,
            img.height,
            img.data.len(),
            expected_len,
        );
        return None;
    }

    let (final_data, final_width, final_height) = if actual_tile != target_tile {
        match crop_parent_texture(img, target_tile, actual_tile) {
            Some(cropped) => cropped,
            None => {
                log::trace!(
                    "texture_upload: skipping tile {:?} -- ancestor {:?} too distant to crop",
                    target_tile,
                    actual_tile,
                );
                return None;
            }
        }
    } else {
        // Exact tile path.  Prefer the mip chain that was precomputed on the
        // background decode worker: building the Bevy image is then a cheap
        // byte copy instead of a per-pixel sRGB->linear downsample on the
        // critical frame path.  Only fall back to an on-demand build when no
        // chain was attached (e.g. non-HTTP tile sources).
        let image = match img.mip_chain.as_ref() {
            Some(chain) => build_bevy_image_from_mip_chain(img.width, img.height, chain),
            None => match build_mipped_bevy_image(img.width, img.height, img.data.to_vec()) {
                Ok(image) => image,
                Err(err) => {
                    log::warn!(
                        "texture_upload: failed to build mip chain for tile {:?}: {}",
                        target_tile,
                        err,
                    );
                    return None;
                }
            },
        };
        let handle = images.add(image);
        texture_cache
            .handles
            .insert(texture_key, UploadedRasterTexture::new(handle.clone(), img));
        return Some(handle);
    };

    // Fallback (cropped parent) tiles are temporary stand-ins that will be
    // replaced once the exact tile loads, so a single-level texture is
    // sufficient and much cheaper than a mip chain.
    let image = build_single_level_bevy_image(final_width, final_height, final_data);

    let handle = images.add(image);
    texture_cache
        .handles
        .insert(texture_key, UploadedRasterTexture::new(handle.clone(), img));
    Some(handle)
}

/// Build a Bevy [`Image`] with a full mip chain from a **precomputed**
/// [`RasterMipChain`].
///
/// This is the hot path during fly-to tile bursts: the expensive per-pixel
/// sRGB->linear downsample already ran on the background decode worker, so
/// here we only flatten the chain into the image's byte buffer.
pub(crate) fn build_bevy_image_from_mip_chain(
    width: u32,
    height: u32,
    chain: &RasterMipChain,
) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.mip_level_count = chain.level_count();
    image.data = Some(chain.to_bytes());
    image.sampler = mipped_tile_sampler();
    image
}

/// Shared sampler descriptor for mip-chained tile textures.
pub(crate) fn mipped_tile_sampler() -> bevy::image::ImageSampler {
    bevy::image::ImageSampler::Descriptor(bevy::image::ImageSamplerDescriptor {
        address_mode_u: bevy::image::ImageAddressMode::ClampToEdge,
        address_mode_v: bevy::image::ImageAddressMode::ClampToEdge,
        mag_filter: bevy::image::ImageFilterMode::Linear,
        min_filter: bevy::image::ImageFilterMode::Linear,
        mipmap_filter: bevy::image::ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..Default::default()
    })
}

pub(crate) fn build_mipped_bevy_image(
    width: u32,
    height: u32,
    data: Vec<u8>,
) -> Result<Image, rustial_engine::TileError> {
    let decoded = DecodedImage::new(width, height, Arc::new(data));
    let mip_chain = decoded.build_mip_chain_rgba8()?;

    let mut image = Image::new_uninit(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.mip_level_count = mip_chain.level_count();
    image.data = Some(mip_chain.into_bytes());
    image.sampler = mipped_tile_sampler();
    Ok(image)
}

/// Build a single-level (no mip chain) Bevy Image from raw RGBA8 data.
///
/// Used for fallback (parent-cropped) textures that are temporary
/// stand-ins.  Skipping the mip chain avoids the per-pixel sRGB
/// downsample cost, making fallback texture creation near-instant.
pub(crate) fn build_single_level_bevy_image(width: u32, height: u32, data: Vec<u8>) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.data = Some(data);
    image.sampler = bevy::image::ImageSampler::Descriptor(bevy::image::ImageSamplerDescriptor {
        address_mode_u: bevy::image::ImageAddressMode::ClampToEdge,
        address_mode_v: bevy::image::ImageAddressMode::ClampToEdge,
        mag_filter: bevy::image::ImageFilterMode::Linear,
        min_filter: bevy::image::ImageFilterMode::Linear,
        ..Default::default()
    });
    image
}

/// Crop a parent tile's RGBA8 texture to the sub-region that corresponds
/// to the child tile.
///
/// When a terrain entity at zoom `z` uses a parent fallback at zoom
/// `pz`, the parent texture covers a `2^(z-pz)` times larger area.
/// This function extracts the pixel rectangle within the parent texture
/// that maps to the child tile's geographic extent.
///
/// Returns `(pixel_data, width, height)` or `None` if the parameters
/// are invalid (e.g., child zoom <= parent zoom, image too small).
pub(crate) fn crop_parent_texture(
    parent_img: &rustial_engine::DecodedImage,
    child: TileId,
    parent: TileId,
) -> Option<(Vec<u8>, u32, u32)> {
    let crop = TilePixelRect::from_tiles(&child, &parent, parent_img.width, parent_img.height)?;
    if crop.width == parent_img.width
        && crop.height == parent_img.height
        && crop.x == 0
        && crop.y == 0
    {
        return Some((
            parent_img.data.to_vec(),
            parent_img.width,
            parent_img.height,
        ));
    }

    let channels = RGBA_CHANNELS as usize;
    let src_stride = parent_img.width as usize * channels;
    let dst_stride = crop.width as usize * channels;

    let mut out = vec![0u8; crop.height as usize * dst_stride];
    for row in 0..crop.height as usize {
        let src_row = (crop.y as usize + row) * src_stride + crop.x as usize * channels;
        let dst_row = row * dst_stride;
        out[dst_row..dst_row + dst_stride]
            .copy_from_slice(&parent_img.data[src_row..src_row + dst_stride]);
    }

    Some((out, crop.width, crop.height))
}
