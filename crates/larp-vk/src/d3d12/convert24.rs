//! Depth between `D24_UNORM` and `D32_SFLOAT`, for a `D24_UNORM_S8_UINT`
//! texture whose image is `D32_SFLOAT_S8_UINT` ([`crate::d3d12::texture`]'s
//! stand-in).

use ash::vk;

use crate::d3d12::resource::Resource;
use crate::d3d12::texture::{Image, Shared};

/// The compute pipeline that converts words of a buffer.
pub struct Converter {}

impl Converter {
    pub fn destroy(self, _device: &ash::Device) {}
}

/// A copy of the depth plane between `buffer` and a stand-in `image`.
#[allow(clippy::too_many_arguments)]
pub fn copy(
    _shared: &Shared,
    device: &ash::Device,
    command: vk::CommandBuffer,
    image: &Image,
    layout: vk::ImageLayout,
    buffer: &Resource,
    regions: &[vk::BufferImageCopy],
    to_image: bool,
) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::error!("d3d12 on vulkan: a D24 depth copy is not converted yet (said once)")
    });
    // SAFETY: recording; the buffer and image are live, the regions inside
    // both, the image in `layout`.
    unsafe {
        if to_image {
            device.cmd_copy_buffer_to_image(command, buffer.buffer, image.raw, layout, regions)
        } else {
            device.cmd_copy_image_to_buffer(command, image.raw, layout, buffer.buffer, regions)
        }
    }
}
