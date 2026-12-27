//! Buffer initialization that survives device loss.

use wgpu::util::BufferInitDescriptor;

/// Non-panicking replacement for [`wgpu::util::DeviceExt::create_buffer_init`].
///
/// The upstream helper `expect`s the mapped range, so a lost device turns into
/// a panic in the middle of a frame. This version logs the failure and returns
/// the buffer already destroyed: later use surfaces as a regular device error
/// instead of exposing uninitialized contents.
pub(crate) trait DeviceBufferInit {
    fn create_buffer_init(&self, descriptor: &BufferInitDescriptor<'_>) -> wgpu::Buffer;
}

impl DeviceBufferInit for wgpu::Device {
    fn create_buffer_init(&self, descriptor: &BufferInitDescriptor<'_>) -> wgpu::Buffer {
        if descriptor.contents.is_empty() {
            return self.create_buffer(&wgpu::BufferDescriptor {
                label: descriptor.label,
                size: 0,
                usage: descriptor.usage,
                mapped_at_creation: false,
            });
        }

        let unpadded_size = descriptor.contents.len() as wgpu::BufferAddress;
        let align_mask = wgpu::COPY_BUFFER_ALIGNMENT - 1;
        let padded_size =
            ((unpadded_size + align_mask) & !align_mask).max(wgpu::COPY_BUFFER_ALIGNMENT);

        let buffer = self.create_buffer(&wgpu::BufferDescriptor {
            label: descriptor.label,
            size: padded_size,
            usage: descriptor.usage,
            mapped_at_creation: true,
        });

        match buffer.get_mapped_range_mut(..) {
            Ok(mut view) => view
                .slice(..descriptor.contents.len())
                .copy_from_slice(descriptor.contents),
            Err(error) => {
                log::error!(
                    "buffer initialization failed ({:?}): {error}",
                    descriptor.label
                );
                buffer.destroy();
                return buffer;
            }
        }
        buffer.unmap();
        buffer
    }
}
