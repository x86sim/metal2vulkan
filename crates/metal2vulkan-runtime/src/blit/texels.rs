//! A copy of a texture's texels into a buffer by the runtime's own kernel
//! ([`BlitCommandEncoder::copy_texels_to_buffer`]), for a consumer that knows its driver's
//! `vkCmdCopyImageToBuffer` to be slow. Intel's Direct3D 12 driver under Dozen takes 1.8 ms of GPU
//! time to copy a 1206 x 2622 `BGRA8Unorm` target into a buffer of any kind of memory, and this
//! kernel 0.4 ms (a Core Ultra 7 155U, both in one run).

use super::{buffer_copy, sides, BlitCommandEncoder, BufferLayout, Lies, Side, TexturePlace};
use crate::buffer::{Buffer, BufferObject};
use crate::counters::Metric;
use crate::error::{Error, Refusal};
use crate::over::Reached;
use crate::own::SampleRun;
use crate::pipeline::PUSH_STAGES;
use crate::record::Reach;
use crate::texture::{Texture, TextureObject};
use ash::vk;
use metal2vulkan::metal::{PixelFormat, TextureType};
use metal2vulkan::pipeline::{OwnKernel, SampleBytes, TexelOrder};
use std::sync::Arc;

impl BlitCommandEncoder {
    /// No Metal counterpart: [`copy_from_texture_to_buffer`](Self::copy_from_texture_to_buffer),
    /// the same bytes and no other, by one dispatch of the runtime's own kernel, which reads the
    /// texels through the texture's element of set 1. It is for a consumer that measured its
    /// driver's copy command to be slower; the runtime picks it for none. The kernel takes the
    /// first level of a single-sample 2D `RGBA8Unorm` or `BGRA8Unorm` texture made with
    /// `ShaderRead` usage; any other copy is recorded as
    /// [`copy_from_texture_to_buffer`](Self::copy_from_texture_to_buffer) records it. Those the
    /// kernel makes count in [`Metrics::texel_copies`](crate::Metrics::texel_copies).
    ///
    /// Err: as [`copy_from_texture_to_buffer`](Self::copy_from_texture_to_buffer)'s;
    /// [`Error::Translation`] or [`Error::Vulkan`] where the kernel's pipeline cannot be made.
    pub fn copy_texels_to_buffer(
        &mut self,
        source: &Texture,
        from: TexturePlace,
        size: [u32; 3],
        destination: &Buffer,
        layout: BufferLayout,
    ) -> Result<(), Error> {
        if !source.is_of(&self.core) || !destination.is_of(&self.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let d = source.descriptor();
        let order = match d.pixel_format {
            PixelFormat::RGBA8Unorm => Some(TexelOrder::Rgba),
            PixelFormat::BGRA8Unorm => Some(TexelOrder::Bgra),
            _ => None,
        };
        let plain = d.texture_type == TextureType::Type2D
            && (from.level, from.slice) == (0, 0)
            && !source.memoryless()
            && source.texel_buffer().is_none();
        let element = match plain {
            true => source.sampled_element()?,
            false => None,
        };
        let (Some(order), Some(element)) = (order, element) else {
            return self.copy_from_texture_to_buffer(source, from, size, destination, layout);
        };
        let (vk_buffer, base) = destination.device_range();
        let lies = Lies {
            buffer: vk_buffer,
            base,
            len: destination.length(),
            layout,
        };
        let side = Side::of(source);
        let Some(copy) = buffer_copy(&side, from, size, lies, false)? else {
            return Ok(());
        };
        let ([x, y, _], [width, height, _]) = (copy.placed.origin, copy.placed.size);
        let row = match height {
            1 => Ok(0),
            _ => u32::try_from(layout.bytes_per_row),
        };
        // A copy between bytes that meet goes in slabs, which the command's form cuts.
        let (Ok(row), false) = (row, side.rows.is_some()) else {
            return self.copy_from_texture_to_buffer(source, from, size, destination, layout);
        };
        let core = Arc::clone(&self.core);
        let pipeline = core.own.pipeline(&core, OwnKernel::TexelsToBytes(order))?;
        let block = SampleRun {
            address: BufferObject::gpu_address(destination) + layout.offset,
            row,
            origin: [x, y],
            size: [width, height],
            samples: 1,
            element,
            slice: 0,
            bit: 0,
        }
        .block();
        let [across, down] = SampleBytes::TEXELS;
        let groups = [width.div_ceil(across), height.div_ceil(down)];
        // SAFETY: the pipeline is the device's own kernel; the texture's element is its own; the
        // region lies in the texture and its rows in the buffer's device range (`buffer_copy`).
        unsafe { self.kernel_into_buffer(source, destination, pipeline, &block, groups)? };
        self.building().count(Metric::TexelCopies);
        Ok(())
    }

    /// Records a dispatch of `groups` workgroups of `pipeline`, a kernel of the runtime's own that
    /// reads `texture` through its element of set 1's sampled-image array and stores into `buffer`
    /// at its device address, as `block`, its parameter block, says: after a barrier that orders
    /// every earlier command, and before one that makes its writes visible to every later one, as
    /// a copy command is recorded.
    ///
    /// Err: [`Error::Vulkan`] where the command buffer cannot record.
    ///
    /// # Safety
    ///
    /// `pipeline` is the device's own kernel, of its layout. The element `block` names is
    /// `texture`'s, which names the image's home layout. What the kernel reads lies in the
    /// texture, and what it stores in the buffer's device range.
    unsafe fn kernel_into_buffer(
        &mut self,
        texture: &Texture,
        buffer: &Buffer,
        pipeline: vk::Pipeline,
        block: &[u8],
        groups: [u32; 2],
    ) -> Result<(), Error> {
        let core = Arc::clone(&self.core);
        let building = self.building();
        let touched = sides((texture, Reached::Texture(texture.object())), buffer, false);
        let command = building.touch(&touched)?;
        let placed = building.write_ring_placed(block)?;
        let push = placed.address.to_le_bytes();
        let device = &core.device;
        // SAFETY: the command buffer records outside any rendering and keeps the texture and the
        // buffer until it retires; the pipeline's one push field lies in the layout's push range;
        // its block lies in the ring, which the command buffer keeps; the rest is the caller's
        // contract.
        unsafe {
            building.order(command, &[], Metric::BlitBarriers);
            building.bind_compute(&core, command, pipeline);
            if building.push_needed(&push) {
                device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
            }
            device.cmd_dispatch(command, groups[0], groups[1], 1);
        }
        building.barrier(command, Reach::Commands, Metric::BlitBarriers);
        Ok(())
    }
}
