//! `BlitCommandEncoder::copy_texels_to_buffer` against `copy_from_texture_to_buffer`, on every
//! device of the cfg's kind: the same bytes of the region, and every other byte of the buffer kept.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::run;
    use crate::tests::labels::Label;
    use crate::{
        BufferLayout, Error, IndexClass, MemoryClass, PixelFormat, StorageMode, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage,
    };

    const SIZE: [u32; 2] = [131, 45];

    /// A region: its origin and size, and where its rows lie in the buffer.
    struct Case {
        origin: [u32; 2],
        size: [u32; 2],
        offset: u64,
        bytes_per_row: u64,
    }

    /// Whole levels, each remainder of a width by the kernel's four texels an invocation, single
    /// rows and columns, origins inside a workgroup, offsets off its vectors' alignment and rows
    /// with bytes between. A format the kernel does not take goes by the command, uncounted.
    #[test]
    fn every_device_copies_the_command_s_bytes_by_the_kernel() {
        each_device(Label::TexelCopies, |name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let [width, height] = SIZE;
            let len = u64::from(width + 9) * 4 * u64::from(height + 1);
            let shared = || {
                let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
                (device.new_buffer(block.id, 0, len, None)).expect("a buffer")
            };
            let bytes = |buffer: &crate::Buffer| {
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive and `len` bytes long; no pending work reaches it
                // where this is called, and each slice goes before the next command buffer.
                unsafe { std::slice::from_raw_parts_mut(contents.as_ptr(), len as usize) }
            };
            let (from, by_command, by_kernel) = (shared(), shared(), shared());
            for (n, byte) in (0u32..).zip(bytes(&from)) {
                *byte = (n.wrapping_mul(2_654_435_761) >> 23) as u8;
            }
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 3)).expect("a grant");
            let mut cases = vec![Case {
                origin: [0, 0],
                size: SIZE,
                offset: 0,
                bytes_per_row: u64::from(width) * 4,
            }];
            for size in [[1, 1], [2, 9], [3, 8], [4, 1], [5, 7], [33, 17], [64, 45]] {
                for (origin, offset, gap) in [([0, 0], 0, 0), ([7, 0], 4, 12), ([66, 0], 20, 36)] {
                    let bytes_per_row = u64::from(size[0]) * 4 + gap;
                    cases.push(Case {
                        origin,
                        size,
                        offset,
                        bytes_per_row,
                    });
                }
            }
            cases.push(Case {
                origin: [130, 44],
                size: [1, 1],
                offset: 8,
                bytes_per_row: 4,
            });
            let queue = device.new_command_queue(1).expect("a queue");
            for (index, format) in (first..).zip([
                PixelFormat::BGRA8Unorm,
                PixelFormat::RGBA8Unorm,
                PixelFormat::R32Float,
            ]) {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, height);
                d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
                d.storage_mode = StorageMode::Private;
                let texture = (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: u64::from(width) * 4,
                    bytes_per_image: 0,
                };
                let whole = [width, height, 1];
                ok(blit.copy_from_buffer(&from, layout, whole, &texture, TexturePlace::default()));
                blit.end_encoding();
                run(name, &command_buffer);
                let kernels = match format {
                    PixelFormat::R32Float => 0,
                    _ => 1,
                };
                for case in &cases {
                    for buffer in [&by_command, &by_kernel] {
                        bytes(buffer).fill(0xee);
                    }
                    let layout = BufferLayout {
                        offset: case.offset,
                        bytes_per_row: case.bytes_per_row,
                        bytes_per_image: 0,
                    };
                    let place = TexturePlace {
                        slice: 0,
                        level: 0,
                        origin: [case.origin[0], case.origin[1], 0],
                    };
                    let size = [case.size[0], case.size[1], 1];
                    let before = device.counters().metrics().texel_copies;
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
                    ok(blit.copy_from_texture_to_buffer(
                        &texture,
                        place,
                        size,
                        &by_command,
                        layout,
                    ));
                    ok(blit.copy_texels_to_buffer(&texture, place, size, &by_kernel, layout));
                    blit.end_encoding();
                    run(name, &command_buffer);
                    let made = device.counters().metrics().texel_copies - before;
                    let (want, got) = (bytes(&by_command), bytes(&by_kernel));
                    let at = (got.iter().zip(want.iter())).position(|(got, want)| got != want);
                    let [x, y] = case.origin;
                    assert!(
                        at.is_none() && made == kernels,
                        "{name}: {format:?} {:?} at ({x}, {y}): byte {at:?}, {made} by the kernel",
                        case.size,
                    );
                }
            }
            println!("{name}: {} copies the same bytes", 3 * cases.len());
        });
    }
}
