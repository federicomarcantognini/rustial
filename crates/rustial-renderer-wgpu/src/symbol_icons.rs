//! Host-provided sprite images used by the WGPU symbol renderer.

use rustial_engine::{DecodedImage, SpriteImage, TileError};
use std::collections::HashMap;
use std::sync::Arc;

/// Validated image data and sprite crop for one placed-symbol icon.
#[derive(Debug, Clone)]
pub struct SymbolIconTexture {
    /// Decoded source image, shared by every sprite crop that uses this sheet.
    pub(crate) image: Arc<DecodedImage>,
    /// Sprite rectangle within the source image.
    pub(crate) sprite: SpriteImage,
    /// Whether the sprite's red channel contains a linear signed-distance field.
    pub(crate) sdf: bool,
}

impl SymbolIconTexture {
    /// Create an icon registration from decoded image and sprite-sheet metadata.
    pub fn from_sprite(
        image: Arc<DecodedImage>,
        sprite: SpriteImage,
        sdf: bool,
    ) -> Result<Self, SymbolIconTextureError> {
        image.validate_rgba8()?;
        if sprite.pixel_size[0] == 0 || sprite.pixel_size[1] == 0 {
            return Err(SymbolIconTextureError::EmptySprite);
        }
        let Some(right) = sprite.origin[0].checked_add(sprite.pixel_size[0]) else {
            return Err(SymbolIconTextureError::SpriteOutsideTexture);
        };
        let Some(bottom) = sprite.origin[1].checked_add(sprite.pixel_size[1]) else {
            return Err(SymbolIconTextureError::SpriteOutsideTexture);
        };
        if right > image.width || bottom > image.height {
            return Err(SymbolIconTextureError::SpriteOutsideTexture);
        }
        Ok(Self { image, sprite, sdf })
    }

    /// Create an icon registration for a standalone image.
    pub fn standalone(image: Arc<DecodedImage>, sdf: bool) -> Result<Self, SymbolIconTextureError> {
        let sprite = SpriteImage::new("", [image.width, image.height]);
        Self::from_sprite(image, sprite, sdf)
    }
}

/// Invalid image data or sprite metadata for a symbol icon.
#[derive(Debug, thiserror::Error)]
pub enum SymbolIconTextureError {
    /// The decoded image is not a valid RGBA8 image.
    #[error(transparent)]
    InvalidImage(#[from] TileError),
    /// Sprite rectangles must have non-zero dimensions.
    #[error("symbol sprite dimensions must be non-zero")]
    EmptySprite,
    /// The sprite rectangle is outside its source texture.
    #[error("symbol sprite rectangle lies outside its source texture")]
    SpriteOutsideTexture,
}

/// Host-loaded textures for resolving placed-symbol `icon-image` ids.
///
/// The application remains responsible for sprite fetching and decoding.
/// Register decoded images before rendering the corresponding frame.
#[derive(Debug, Clone, Default)]
pub struct SymbolIconProvider {
    icons: HashMap<String, SymbolIconTexture>,
}

impl SymbolIconProvider {
    /// Register or replace a loaded icon by its style `icon-image` id.
    pub fn register(&mut self, id: impl Into<String>, icon: SymbolIconTexture) {
        self.icons.insert(id.into(), icon);
    }

    /// Remove an icon image registration.
    pub fn remove(&mut self, id: &str) -> Option<SymbolIconTexture> {
        self.icons.remove(id)
    }

    /// Look up a registered icon.
    pub fn get(&self, id: &str) -> Option<&SymbolIconTexture> {
        self.icons.get(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_sprite_crop_and_rgba_payload() {
        let image = Arc::new(DecodedImage::new(4, 4, Arc::new(vec![255; 4 * 4 * 4])));
        let sprite = SpriteImage::new("marker", [2, 2]).with_origin([1, 1]);
        assert!(SymbolIconTexture::from_sprite(image.clone(), sprite, false).is_ok());

        let outside = SpriteImage::new("outside", [2, 2]).with_origin([3, 0]);
        assert!(matches!(
            SymbolIconTexture::from_sprite(image.clone(), outside, false),
            Err(SymbolIconTextureError::SpriteOutsideTexture)
        ));

        let invalid_image = Arc::new(DecodedImage::new(4, 4, Arc::new(vec![0; 3])));
        assert!(matches!(
            SymbolIconTexture::standalone(invalid_image, false),
            Err(SymbolIconTextureError::InvalidImage(_))
        ));
    }
}
