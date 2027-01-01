//! ASTC textures on a device without their format (`FormatEmulation::Decoded`), as NVIDIA's and
//! AMD's desktop GPUs are, and in Apple's 4x2 and 8x4 footprints, which no Vulkan format has.
//!
//! Such a texture holds two images. Its own is of the texels Metal's decode of its blocks gives
//! (`metal2vulkan::bind::AstcDecode`): 8-bit codes, an `_HDR` format's halves. Shaders sample and
//! read it as any texture's, through the texture's elements, views and swizzle. Its blocks lie in
//! a texture of the runtime's own ([`Blocks`]), of `RGBA32Uint`, a texel a block, whose slices are
//! the texture's and whose one level holds every level of blocks side by side. Every copy into or
//! out of the texture, `replace_region` and `get_bytes` are that texture's, of whole blocks, so
//! the bytes read back are the bytes written, and each write is followed by the region's decode
//! ([`Decode`]) into the texture's own image, on the GPU, where the write is: in the blit's command
//! buffer, or in the upload that carries the host's bytes.
//!
//! The decode is the runtime's own kernel (`OwnKernel::AstcDecode`), which reaches memory by
//! address alone: the region's blocks are copied into a scratch block, the kernel writes their
//! texels after them, and those are copied into the image, a band of the region at a time
//! ([`BAND_TEXELS`]). Metal copies none of this; it is the last form of a device that has no other.

use super::{Image, Placed, Region, Texture, TextureDescriptor, TextureInner};
use crate::blit::TexturePlace;
use crate::counters::{home_moves, Metric, Site};
use crate::device::{Core, Device};
use crate::error::Error;
use crate::memory::{Block, MemoryClass};
use crate::pipeline::PUSH_STAGES;
use crate::submit::Held;
use ash::vk;
use metal2vulkan::bind::AstcDecode;
use metal2vulkan::metal::format::FormatEmulation;
use metal2vulkan::metal::{PixelFormat, TextureType, TextureUsage};
use metal2vulkan::pipeline::{AstcDecodeBlock, OwnKernel};
use std::sync::Arc;

/// The most texels one band has, where a row of blocks is no more, and about the most that one
/// `vkQueueSubmit2` of a command buffer decodes ([`Building::decodes`](crate::command::Building)).
/// Windows ends a device whose one submission runs for some seconds, as visionOS's 8184x8184 texture
/// did on an integrated GPU, which decodes some 16 million texels a second; the scratch is no larger
/// than a band needs, either. (Tests cut their small textures, too.)
pub(crate) const BAND_TEXELS: u32 = if cfg!(test) { 1 << 10 } else { 4 << 20 };

/// How the blocks of a texture of `pf` held as `emulation` decode into its image; `None` for a
/// texture of any other format, or of an ASTC format the device holds itself.
pub(super) fn decoded(pf: PixelFormat, emulation: FormatEmulation) -> Option<AstcDecode> {
    (AstcDecode::of(pf)).filter(|_| emulation == FormatEmulation::Decoded)
}

/// An ASTC texture's blocks, where its own image holds their decode (the module docs).
pub(super) struct Blocks {
    decode: AstcDecode,
    store: Arc<TextureInner>,
}

/// A region of an ASTC texture in blocks.
pub(crate) struct BlockRegion {
    /// The texture that holds the blocks, of one level.
    pub(crate) store: Texture,
    /// The region's blocks there, and their slice.
    pub(crate) region: Region,
    pub(crate) slice: u32,
    /// The region's texels in the texture's own image.
    placed: Placed,
    decode: AstcDecode,
}

/// The first block of level `level` of a texture of `d` in its blocks' one level: the first level
/// at the corner, and each later one below it, after the last. Level 1 is the highest of those.
fn level_at(d: &TextureDescriptor, decode: AstcDecode, level: u32) -> [u32; 2] {
    match level {
        0 => [0, 0],
        _ => [
            (1..level).map(|l| level_blocks(d, decode, l)[0]).sum(),
            level_blocks(d, decode, 0)[1],
        ],
    }
}

/// The blocks across and down level `level` of a texture of `d`.
fn level_blocks(d: &TextureDescriptor, decode: AstcDecode, level: u32) -> [u32; 2] {
    [
        (d.width >> level).max(1).div_ceil(decode.width),
        (d.height >> level).max(1).div_ceil(decode.height),
    ]
}

impl Blocks {
    /// The blocks of a texture of `d`, zero until written.
    ///
    /// Err: as [`Device::new_texture_for_views`].
    pub(super) fn new(
        device: &Device,
        d: &TextureDescriptor,
        decode: AstcDecode,
    ) -> Result<Blocks, Error> {
        let levels = d.mipmap_level_count;
        let [across, down] = level_blocks(d, decode, 0);
        let (width, height) = match levels {
            1 => (across, down),
            _ => (
                across.max(level_at(d, decode, levels)[0]),
                down + level_blocks(d, decode, 1)[1],
            ),
        };
        let format = PixelFormat::RGBA32Uint;
        let mut s = TextureDescriptor::new(TextureType::Type2DArray, format, width, height);
        s.array_length = super::slices(d);
        s.usage = TextureUsage::SHADER_READ;
        s.storage_mode = d.storage_mode;
        let store = device.new_texture_for_views(&s)?.inner;
        Ok(Blocks { decode, store })
    }

    /// What the texture's own image is cleared to as it is made, as its blocks are zero then: the
    /// texel of an error block, opaque magenta, and of an `_HDR` format a NaN in every channel.
    pub(super) fn unwritten(&self) -> vk::ClearColorValue {
        let float32 = match self.decode.hdr {
            true => [f32::NAN; 4],
            false => [1.0, 0.0, 1.0, 1.0],
        };
        vk::ClearColorValue { float32 }
    }
}

impl Texture {
    /// Its blocks, its own or a view's parent's; `None` for a texture whose own image holds its
    /// bytes, any other.
    fn blocks(&self) -> Option<(&TextureInner, &Blocks)> {
        let root = (self.inner.view.as_ref()).map_or(&*self.inner, |view| &view.parent);
        Some((root, root.blocks.as_deref()?))
    }

    /// Whether its blocks lie apart from its image (the module docs), so that a copy of its bytes
    /// is one of [`block_region`](Self::block_region)'s.
    pub(crate) fn holds_blocks(&self) -> bool {
        self.block_extent().is_some()
    }

    /// The texels of one of its blocks, where they lie apart from its image.
    pub(crate) fn block_extent(&self) -> Option<[u32; 2]> {
        self.blocks()
            .map(|(_, blocks)| blocks.decode.block_extent())
    }

    /// `region` of `level` and `slice` in blocks, checked as [`place`](super::place) checks a
    /// copy's: `None` for an empty region, and for a texture whose blocks lie in its image.
    ///
    /// Err: [`Refusal::TextureRegion`](crate::Refusal::TextureRegion).
    pub(crate) fn block_region(
        &self,
        region: Region,
        level: u32,
        slice: u32,
    ) -> Result<Option<BlockRegion>, Error> {
        let Some((root, blocks)) = self.blocks() else {
            return Ok(None);
        };
        let (inner, decode) = (&self.inner, blocks.decode);
        let block = decode.block_extent();
        let placed = super::place(&inner.descriptor, inner.base(), block, region, level, slice)?;
        let Some(placed) = placed else {
            return Ok(None);
        };
        let [x, y] = level_at(&root.descriptor, decode, placed.level);
        let [bw, bh] = block;
        Ok(Some(BlockRegion {
            store: Texture {
                inner: Arc::clone(&blocks.store),
                device: self.device.clone(),
            },
            region: Region {
                origin: [x + placed.origin[0] / bw, y + placed.origin[1] / bh, 0],
                size: [placed.size[0].div_ceil(bw), placed.size[1].div_ceil(bh), 1],
            },
            slice: placed.layer,
            placed,
            decode,
        }))
    }

    /// Records the decode of `at`'s blocks, which an upload recorded before it wrote, into the
    /// upload of the next commit.
    ///
    /// Err: as [`Decode::new`]; [`Error::Quiesced`].
    pub(super) fn decode_uploaded(&self, at: &BlockRegion) -> Result<(), Error> {
        let core = &self.inner.core;
        let decode = Decode::new(self, at)?;
        let held = [
            Held::Texture(Arc::clone(at.store.inner.imaged())),
            Held::Texture(Arc::clone(self.inner.imaged())),
            Held::Block(Arc::clone(&decode.scratch)),
        ];
        let bytes = decode.scratch.memory.len;
        core.work.upload(core, None, held, |device, command| {
            // SAFETY: recording under the work lock, the upload holding both images, each moved
            // home, and the scratch; the kernel is of the device's layout, its push field in the
            // layout's push range.
            for band in decode.bands() {
                let moves = unsafe {
                    decode.record(core, command, &band, |pipeline, push| {
                        let compute = vk::PipelineBindPoint::COMPUTE;
                        device.cmd_bind_pipeline(command, compute, pipeline);
                        device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, push);
                    })
                };
                core.counters
                    .count_by(Metric::UploadBarriers, Decode::BARRIERS);
                core.counters.count_by(Metric::HomeMoves, moves);
            }
            core.counters.count(Metric::AstcDecodes);
        })?;
        // The scratch is held by the uploads not yet submitted alone, and counts against their
        // bytes.
        core.work.released(bytes);
        Ok(())
    }
}

/// The decode of a region's blocks into its texture's image (the module docs), ready to record:
/// all that can fail has been made.
pub(crate) struct Decode<'a> {
    texture: &'a Texture,
    at: &'a BlockRegion,
    pipeline: vk::Pipeline,
    /// The kernel's parameter block ([`AstcDecodeBlock`]), then the blocks, then the texels.
    scratch: Arc<Block>,
    /// The first texel's byte in the scratch.
    texels_at: u64,
    /// The rows of blocks of each band but the last, which may be lower.
    band: u32,
}

/// Some rows of a decode's blocks, and their texels ([`Decode::bands`]).
pub(crate) struct Band {
    blocks: Placed,
    texels: Placed,
}

impl Band {
    /// How many texels it decodes.
    pub(crate) fn texels(&self) -> u64 {
        let [width, height, _] = self.texels.size.map(u64::from);
        width * height
    }
}

impl BlockRegion {
    /// Where the region's blocks lie in [`store`](Self::store), as a blit names it.
    pub(crate) fn place(&self) -> TexturePlace {
        TexturePlace {
            slice: self.slice,
            level: 0,
            origin: self.region.origin,
        }
    }
}

impl<'a> Decode<'a> {
    /// The barriers a band's decode records.
    pub(crate) const BARRIERS: u64 = 4;

    /// The decode's bands, in order: the blocks and the texels of each.
    pub(crate) fn bands(&self) -> impl Iterator<Item = Band> + '_ {
        let (region, placed) = (&self.at.region, &self.at.placed);
        let [_, block_height] = self.at.decode.block_extent();
        // `rows` rows from `first` on, or as many as are left.
        let part = |origin: [u32; 3], [width, height, depth]: [u32; 3], first: u32, rows: u32| {
            let [x, y, z] = origin;
            ([x, y + first, z], [width, rows.min(height - first), depth])
        };
        (0..region.size[1])
            .step_by(self.band as usize)
            .map(move |first| {
                let (origin, size) = part(region.origin, region.size, first, self.band);
                let blocks = Placed {
                    level: 0,
                    layer: self.at.slice,
                    origin,
                    size,
                };
                let (first, rows) = (first * block_height, self.band * block_height);
                let (origin, size) = part(placed.origin, placed.size, first, rows);
                let texels = Placed {
                    level: placed.level,
                    layer: placed.layer,
                    origin,
                    size,
                };
                Band { blocks, texels }
            })
    }

    /// The decode of `at`, a region of `texture`.
    ///
    /// Err: [`Error::Translation`] or [`Error::Vulkan`] where the kernel cannot be made; what a
    /// block's take returns.
    pub(crate) fn new(texture: &'a Texture, at: &'a BlockRegion) -> Result<Decode<'a>, Error> {
        let core = &texture.inner.core;
        let pipeline = (core.own).pipeline(core, OwnKernel::AstcDecode(at.decode))?;
        let [_, block_height] = at.decode.block_extent();
        let ([across, down, _], [width, height, _]) = (at.region.size, at.placed.size);
        let band = (BAND_TEXELS / width.saturating_mul(block_height)).clamp(1, down);
        let area = |width: u32, height: u32| u64::from(width) * u64::from(height);
        let blocks = area(across, band) * u64::from(AstcDecode::BLOCK_BYTES);
        let texels_at = u64::from(AstcDecodeBlock::BLOCKS_AT) + blocks;
        let texel = u64::from(at.decode.texel_bytes());
        let len = texels_at + area(width, height.min(band * block_height)) * texel;
        let memory = core.take_memory(MemoryClass::Private, len, Site::Texture)?;
        Ok(Decode {
            texture,
            at,
            pipeline,
            scratch: Arc::new(Block::new(memory, Arc::clone(core))),
            texels_at,
            band,
        })
    }

    /// The texture whose image it writes.
    pub(crate) fn texture(&self) -> &Texture {
        self.texture
    }

    /// The memory the decode works in, which what records it keeps until it retires, with the
    /// texture.
    pub(crate) fn scratch(&self) -> &Arc<Block> {
        &self.scratch
    }

    /// Records the decode of `band` into `command`, after every earlier command's writes to the
    /// blocks and the scratch, its texels visible to every later command; `bind` binds the pipeline it is given and pushes the
    /// bytes. Answers the moves its barriers make that
    /// [`Metrics::home_moves`](crate::Metrics::home_moves) counts.
    ///
    /// # Safety
    ///
    /// `command` is recording outside any render pass, and keeps both images, each at home between
    /// its commands, and the scratch until it retires.
    pub(crate) unsafe fn record(
        &self,
        core: &Core,
        command: vk::CommandBuffer,
        Band { blocks, texels }: &Band,
        bind: impl FnOnce(vk::Pipeline, &[u8]),
    ) -> u64 {
        use vk::AccessFlags2 as Access;
        use vk::ImageLayout as Layout;
        use vk::PipelineStageFlags2 as Stage;
        let device = &core.device;
        let color = vk::ImageAspectFlags::COLOR;
        let (texture, store) = (&self.texture.inner, &self.at.store.inner);
        let (buffer, base) = self.scratch.memory.range(0);
        let [width, height, _] = texels.size;
        let header = [width, height, self.texels_at as u32, 0];
        let header = header.map(u32::to_le_bytes).concat();
        let address = (self.scratch.memory.info().gpu_address)
            .expect("a Private block of the pool's has an address");
        let region = |offset: u64, placed: &Placed| vk::BufferImageCopy {
            buffer_offset: base + offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: placed.layers(color),
            image_offset: placed.offset(),
            image_extent: placed.extent(),
        };
        let (read, write) = (Layout::TRANSFER_SRC_OPTIMAL, Layout::TRANSFER_DST_OPTIMAL);
        let away = [
            store.away(blocks, read, Access::TRANSFER_READ),
            texture.away_into(texels, color),
        ];
        let back = [store.back(blocks, read), texture.back(texels, write)];
        let between = |from: (Stage, Access), to: (Stage, Access)| {
            [vk::MemoryBarrier2::default()
                .src_stage_mask(from.0)
                .src_access_mask(from.1)
                .dst_stage_mask(to.0)
                .dst_access_mask(to.1)]
        };
        let compute = Stage::COMPUTE_SHADER;
        let filled = between(
            (Stage::ALL_TRANSFER, Access::TRANSFER_WRITE),
            (compute, Access::SHADER_STORAGE_READ),
        );
        let again = between(
            (Stage::COPY, Access::TRANSFER_READ),
            (Stage::ALL_TRANSFER, Access::TRANSFER_WRITE),
        );
        let decoded = between(
            (compute, Access::SHADER_STORAGE_WRITE),
            (Stage::COPY, Access::TRANSFER_READ),
        );
        let (from, into): (&Image, &Image) = (store.imaged(), texture.imaged());
        let groups = |texels: u32| texels.div_ceil(AstcDecodeBlock::WORKGROUP);
        // SAFETY: the caller's contract; each region lies in its image and, tight, in the scratch,
        // which `new` took for the block, the blocks and the texels, on a multiple of 16; the
        // kernel reads and writes there alone.
        unsafe {
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default()
                    .memory_barriers(&again)
                    .image_memory_barriers(&away),
            );
            device.cmd_update_buffer(command, buffer, base, &header);
            device.cmd_copy_image_to_buffer(
                command,
                from.image,
                from.copy_layout(read),
                buffer,
                &[region(AstcDecodeBlock::BLOCKS_AT.into(), blocks)],
            );
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().memory_barriers(&filled),
            );
            bind(self.pipeline, &address.to_le_bytes());
            device.cmd_dispatch(command, groups(width), groups(height), 1);
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().memory_barriers(&decoded),
            );
            device.cmd_copy_buffer_to_image(
                command,
                buffer,
                into.image,
                into.copy_layout(write),
                &[region(self.texels_at, texels)],
            );
            device.cmd_pipeline_barrier2(
                command,
                &vk::DependencyInfo::default().image_memory_barriers(&back),
            );
        }
        home_moves(&away) + home_moves(&back)
    }
}
