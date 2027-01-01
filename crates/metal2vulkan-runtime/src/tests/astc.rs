//! ASTC textures, on every device of the cfg's kind and under the validation layer: a device
//! without the format holds the blocks and their decode (`crate::texture`'s `astc`), and one with
//! it the device's own image, and both answer the same here.
//!
//! Each texture is written as Metal writes one, by `replace_region`, by blits from a buffer and
//! from another texture, whole levels and parts of them, and through views, beside a model of its
//! blocks on the CPU. After the writes, in the command buffer of the last blit, a copy of every
//! level and slice to a buffer is the model's blocks, byte for byte, and a kernel's read of every
//! texel is Metal's decode of them (`metal2vulkan::bind::AstcDecode`): an `_HDR` texel's bits, a
//! linear channel within half an 8-bit code and the device decode's own bound, and an sRGB one
//! within them of the code it decodes, as the device's sRGB decode may be off it.
//!
//! `llvm-as` assembles the kernel; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::Buffers;
    use crate::{
        BlitCommandEncoder, BufferLayout, CommandQueue, ComputePipelineDescriptor,
        ComputePipelineState, Device, DispatchType, FunctionDescriptor, HeapRange, HostBytes,
        IndexClass, Library, MemoryClass, PixelFormat, Region, StageSource, StorageMode, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use ash::vk;
    use metal2vulkan::bind::AstcDecode;
    use metal2vulkan_devtools::llvm_assemble_text;
    use std::cell::Cell;

    /// Thread `i` reads the 2D array at the `i`th 16 bytes of `at` (`x`, `y`, slice, level) and
    /// writes the texel to the `i`th 16 bytes of `out`.
    const KERNEL: &str = r#"; Owned synthetic kernel.
source_filename = "astc.metal"

define void @astc_read(ptr addrspace(1) %t, ptr addrspace(1) noundef %at, ptr addrspace(1) noundef %out, i32 noundef %gid) {
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %z = zext i32 %gid to i64
  %pa = getelementptr inbounds <4 x i32>, ptr addrspace(1) %at, i64 %z
  %a = load <4 x i32>, ptr addrspace(1) %pa, align 16
  %xy = shufflevector <4 x i32> %a, <4 x i32> poison, <2 x i32> <i32 0, i32 1>
  %f = extractelement <4 x i32> %a, i64 2
  %l = extractelement <4 x i32> %a, i64 3
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d_array.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> %xy, i32 %f, <2 x i32> zeroinitializer, i32 %l, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %po = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %z
  store <4 x float> %v, ptr addrspace(1) %po, align 16
  ret void
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d_array.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, i32, <2 x i32>, i32, i32)

!air.kernel = !{!0}
!air.version = !{!7}
!air.language_version = !{!8}
!0 = !{ptr @astc_read, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d_array<float, read>", !"air.arg_name", !"t"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"at"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!7 = !{i32 2, i32 8, i32 0}
!8 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// `count` seeded blocks: random bits, most of them error blocks and the rest of every mode,
    /// and every fourth an LDR void-extent block of a random colour.
    fn seeded_blocks(seed: u64, count: usize) -> Vec<[u8; 16]> {
        let mut state = seed | 1;
        let mut next = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        (0..count)
            .map(|index| {
                let (low, high) = (next(), next());
                let low = match index % 4 {
                    3 => 0xffff_ffff_ffff_fdfc,
                    _ => low,
                };
                (u128::from(low) | u128::from(high) << 64).to_le_bytes()
            })
            .collect()
    }

    /// A rectangle of blocks: its first block and its blocks, across and down.
    type Rect = ([usize; 2], [usize; 2]);

    /// The blocks a texture holds: of each slice's each level, row-major.
    struct Model {
        decode: AstcDecode,
        size: [u32; 2],
        slices: Vec<Vec<Vec<[u8; 16]>>>,
    }

    impl Model {
        fn new(d: &TextureDescriptor, slices: u32) -> Model {
            let decode = AstcDecode::of(d.pixel_format).expect("an ASTC format");
            let mut model = Model {
                decode,
                size: [d.width, d.height],
                slices: Vec::new(),
            };
            let levels: Vec<_> = (0..d.mipmap_level_count)
                .map(|level| {
                    let [across, down] = model.blocks(level);
                    vec![[0; 16]; across * down]
                })
                .collect();
            model.slices = vec![levels; slices as usize];
            model
        }

        fn extent(&self, level: u32) -> [u32; 2] {
            self.size.map(|side| (side >> level).max(1))
        }

        /// The blocks across and down level `level`.
        fn blocks(&self, level: u32) -> [usize; 2] {
            let ([w, h], [bw, bh]) = (self.extent(level), self.decode.block_extent());
            [w.div_ceil(bw) as usize, h.div_ceil(bh) as usize]
        }

        /// The texels of `rect` of level `level`, stopping at the level's edge.
        fn region(&self, level: u32, ([x, y], [across, down]): Rect) -> Region {
            let ([w, h], [bw, bh]) = (self.extent(level), self.decode.block_extent());
            let (x0, y0) = (x as u32 * bw, y as u32 * bh);
            Region {
                origin: [x0, y0, 0],
                size: [
                    (across as u32 * bw).min(w - x0),
                    (down as u32 * bh).min(h - y0),
                    1,
                ],
            }
        }

        fn write(&mut self, slice: u32, level: u32, (at, size): Rect, blocks: &[[u8; 16]]) {
            let across = self.blocks(level)[0];
            let held = &mut self.slices[slice as usize][level as usize];
            for (row, blocks) in blocks.chunks(size[0]).enumerate() {
                held[(at[1] + row) * across + at[0]..][..size[0]].copy_from_slice(blocks);
            }
        }

        fn read(&self, slice: u32, level: u32, (at, size): Rect) -> Vec<[u8; 16]> {
            let across = self.blocks(level)[0];
            let held = &self.slices[slice as usize][level as usize];
            (at[1]..at[1] + size[1])
                .flat_map(|row| held[row * across + at[0]..][..size[0]].to_vec())
                .collect()
        }

        /// Every slice and level.
        fn levels(&self) -> Vec<(u32, u32)> {
            let levels = self.slices[0].len() as u32;
            (0..self.slices.len() as u32)
                .flat_map(|slice| (0..levels).map(move |level| (slice, level)))
                .collect()
        }
    }

    /// Whether `read` answers Metal's `value` in channel `channel` as the module says.
    fn answers(decode: AstcDecode, channel: usize, read: f32, value: f32) -> bool {
        if decode.hdr {
            return read.to_bits() == value.to_bits() || (read.is_nan() && value.is_nan());
        }
        // An sRGB channel's linear value back in its codes' space.
        let encoded = |v: f32| match decode.srgb && channel < 3 {
            true if v > 0.0031308 => 1.055 * v.powf(1.0 / 2.4) - 0.055,
            true => 12.92 * v,
            false => v,
        };
        (encoded(read) - encoded(value)).abs() <= 1.0 / 510.0 + 1.0 / 2048.0
    }

    struct Run<'a> {
        name: &'a str,
        device: &'a Device,
        queue: CommandQueue,
        state: ComputePipelineState,
        next: Cell<u32>,
    }

    impl Run<'_> {
        fn index(&self) -> Option<u32> {
            Some(self.next.replace(self.next.get() + 1))
        }

        /// Writes `blocks` over `rect` of `slice` and `level` of `texture` by `replace_region`, its
        /// rows apart.
        fn replace(
            &self,
            (texture, model): (&Texture, &mut Model),
            (slice, level, rect): (u32, u32, Rect),
            seed: u64,
        ) {
            let [across, down] = rect.1;
            let blocks = seeded_blocks(seed, across * down);
            let pitch = across + 1;
            let mut bytes = vec![0xEE; pitch * down * 16];
            for (row, blocks) in blocks.chunks(across).enumerate() {
                bytes[row * pitch * 16..][..across * 16].copy_from_slice(&blocks.concat());
            }
            let region = model.region(level, rect);
            let bytes = HostBytes::from(&bytes[..]);
            (texture.replace_region(region, level, slice, bytes, pitch as u64 * 16, 0))
                .unwrap_or_else(|error| panic!("{}: {error}", self.name));
            model.write(slice, level, rect, &blocks);
        }

        /// Records `blit` into a command buffer, then the read of `texture`'s every texel and the
        /// copy of its every block, and holds both to `model`.
        fn check(
            &self,
            what: &str,
            texture: &Texture,
            model: &Model,
            blit: impl FnOnce(&mut BlitCommandEncoder, &mut Buffers),
        ) {
            let name = format!("{}: {:?}: {what}", self.name, model.decode);
            let (levels, d) = (model.levels(), texture.descriptor());
            let points: Vec<[u32; 4]> = (levels.iter())
                .flat_map(|&(slice, level)| {
                    let [w, h] = model.extent(level);
                    (0..w * h).map(move |i| [i % w, i / w, slice, level])
                })
                .collect();
            let mut buffers = Buffers::sized(self.device, 4 << 20);
            let words: Vec<u8> = (points.iter().flatten())
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let at = buffers.of(self.device, &words);
            let out = buffers.of(self.device, &vec![0; words.len()]);
            let view = (texture.new_texture_view(
                d.pixel_format,
                TextureType::Type2DArray,
                0..d.mipmap_level_count,
                0..model.slices.len() as u32,
                self.index(),
            ))
            .unwrap_or_else(|error| panic!("{name}: a view: {error}"));
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            blit(&mut encoder, &mut buffers);
            let copied: Vec<_> = (levels.iter())
                .map(|&(slice, level)| {
                    let blocks = model.blocks(level);
                    let row = blocks[0] as u64 * 16;
                    let buffer = buffers.of(self.device, &vec![0; row as usize * blocks[1]]);
                    let region = model.region(level, ([0, 0], blocks));
                    let from = TexturePlace {
                        slice,
                        level,
                        origin: [0; 3],
                    };
                    let layout = BufferLayout {
                        offset: 0,
                        bytes_per_row: row,
                        bytes_per_image: 0,
                    };
                    (encoder.copy_from_texture_to_buffer(
                        texture,
                        from,
                        region.size,
                        &buffer,
                        layout,
                    ))
                    .unwrap_or_else(|error| panic!("{name}: a copy out: {error}"));
                    buffer
                })
                .collect();
            encoder.end_encoding();
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder
                .set_compute_pipeline_state(&self.state)
                .expect("a state");
            encoder.set_texture(Some(&view), 0).expect("the texture");
            encoder.set_buffer(Some(&at), 0, 0).expect("at");
            encoder.set_buffer(Some(&out), 0, 1).expect("out");
            (encoder.dispatch_threads([points.len() as u32, 1, 1], [32, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(&name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let bytes = |buffer: &crate::Buffer| {
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the work that wrote the buffer completed, its writes the host's.
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), buffer.length() as usize) }
            };
            for (&(slice, level), buffer) in levels.iter().zip(&copied) {
                let held = model.slices[slice as usize][level as usize].concat();
                assert!(
                    bytes(buffer) == held,
                    "{name}: slice {slice}, level {level}: the blocks copied out"
                );
                if d.storage_mode == StorageMode::Shared {
                    let blocks = model.blocks(level);
                    let mut read = vec![0; held.len()];
                    let region = model.region(level, ([0, 0], blocks));
                    (texture.get_bytes(&mut read, blocks[0] as u64 * 16, 0, region, level, slice))
                        .unwrap_or_else(|error| panic!("{name}: get_bytes: {error}"));
                    assert!(
                        read == held,
                        "{name}: slice {slice}, level {level}: get_bytes"
                    );
                }
            }
            let want = levels.iter().flat_map(|&(slice, level)| {
                let ([w, h], held) = (model.extent(level), &model.slices[slice as usize]);
                let blocks = held[level as usize].concat();
                (model.decode).decode(&blocks, [w, h, 1])
            });
            let float = |b: &[u8; 4]| f32::from_le_bytes(*b);
            let want: Vec<u8> = want.collect();
            let texels = bytes(&out).as_chunks::<4>().0.iter().map(float);
            let want = want.as_chunks::<4>().0.iter().map(float);
            for (i, (read, value)) in texels.zip(want).enumerate() {
                assert!(
                    answers(model.decode, i % 4, read, value),
                    "{name}: texel {:?} channel {}: {read}, Metal's {value}",
                    points[i / 4],
                    i % 4,
                );
            }
        }
    }

    /// Runs `body` on each device with the kernel made and texture indices granted, and holds the
    /// device to its form: it decodes where it has no ASTC format, and there alone.
    fn each_run(body: impl Fn(&Run<'_>)) {
        let bitcode = llvm_assemble_text(KERNEL);
        let library = Library::from_air(&bitcode).expect("the library");
        each_device(|name, _, device| {
            let function = library.function("astc_read").expect("the kernel");
            let source = StageSource::Function(FunctionDescriptor::new(function));
            let state = (device
                .new_compute_pipeline_state(&ComputePipelineDescriptor::new(source), |samplers| {
                    Ok(vec![0; samplers.len()])
                }))
            .unwrap_or_else(|error| panic!("{name}: the kernel: {error}"));
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 64)).expect("a grant");
            body(&Run {
                name,
                device: &device,
                queue: device.new_command_queue(1).expect("a queue"),
                state,
                next: Cell::new(first),
            });
            // A device may have the format of one profile and not of the other.
            let has = |format| !device.core().format_features(format).1.is_empty();
            let ldr = has(vk::Format::ASTC_4X4_UNORM_BLOCK);
            let hdr = has(vk::Format::ASTC_4X4_SFLOAT_BLOCK);
            let decodes = device.counters().metrics().astc_decodes;
            assert!(ldr || decodes != 0, "{name}: no decode");
            assert!(!(ldr && hdr) || decodes == 0, "{name}: {decodes}");
        });
    }

    fn descriptor(
        format: PixelFormat,
        [width, height]: [u32; 2],
        (texture_type, slices): (TextureType, u32),
        storage_mode: StorageMode,
    ) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(texture_type, format, width, height);
        d.mipmap_level_count = 32 - width.max(height).leading_zeros();
        d.array_length = slices;
        d.usage = TextureUsage::SHADER_READ;
        d.storage_mode = storage_mode;
        d
    }

    /// Every write of a texture of an extent of no whole blocks, with every level down to one
    /// texel, in each profile.
    #[test]
    fn every_device_reads_an_astc_texture_as_its_blocks_decode() {
        each_run(|run| {
            let device = run.device;
            for (n, format) in [
                PixelFormat::ASTC4x4LDR,
                PixelFormat::ASTC4x4SRGB,
                PixelFormat::ASTC8x6LDR,
                PixelFormat::ASTC12x12SRGB,
                PixelFormat::ASTC5x4HDR,
            ]
            .into_iter()
            .enumerate()
            {
                let seed = 1000 * n as u64;
                let make = |mode| {
                    let d = descriptor(format, [70, 45], (TextureType::Type2DArray, 2), mode);
                    let texture = (device.new_texture(&d, run.index()))
                        .unwrap_or_else(|error| panic!("{}: {format:?}: {error}", run.name));
                    (texture, Model::new(&d, 2))
                };
                // The host's writes: every level whole, then a part of one.
                let (shared, mut model) = make(StorageMode::Shared);
                for (slice, level) in model.levels() {
                    let whole = ([0, 0], model.blocks(level));
                    let at = (slice, level, whole);
                    run.replace(
                        (&shared, &mut model),
                        at,
                        seed + u64::from(8 * slice + level),
                    );
                }
                let part = ([1, 1], [2, 2]);
                run.replace((&shared, &mut model), (1, 0, part), seed + 90);
                run.check("replace_region", &shared, &model, |_, _| ());
                // Blits into a Private texture: each level from the first, then a part of one from
                // a buffer, its rows apart, a part of one level into another's, and two blocks by two
                // into the last one, which alone is inside the texture.
                let (private, mut copied) = make(StorageMode::Private);
                run.check("nothing written", &private, &copied, |_, _| ());
                let place = |slice, level, origin| TexturePlace {
                    slice,
                    level,
                    origin,
                };
                let (to, from) = (([3, 1], [2, 2]), ([0, 0], [1, 1]));
                let blocks = seeded_blocks(seed + 91, 4);
                for (slice, level) in copied.levels() {
                    let whole = ([0, 0], copied.blocks(level));
                    copied.write(slice, level, whole, &model.read(slice, level, whole));
                }
                copied.write(0, 0, to, &blocks);
                let moved = copied.read(0, 1, from);
                copied.write(1, 0, from, &moved);
                let last = (copied.blocks(0).map(|count| count - 1), [1, 1]);
                copied.write(1, 0, last, &model.read(1, 0, from));
                run.check("blits", &private, &copied, |encoder, buffers| {
                    let done = |copy: Result<(), crate::Error>| {
                        copy.unwrap_or_else(|error| panic!("{}: {format:?}: {error}", run.name))
                    };
                    for (slice, level) in model.levels() {
                        let size = model.region(level, ([0, 0], model.blocks(level))).size;
                        let at = place(slice, level, [0; 3]);
                        done(encoder.copy_from_texture(&shared, at, size, &private, at));
                    }
                    let rows = blocks
                        .chunks(2)
                        .map(|row| [row.concat(), vec![0; 48]].concat());
                    let bytes = [vec![0; 16], rows.collect::<Vec<_>>().concat()].concat();
                    let layout = BufferLayout {
                        offset: 16,
                        bytes_per_row: 80,
                        bytes_per_image: 0,
                    };
                    let region = model.region(0, to);
                    let at = place(0, 0, region.origin);
                    let buffer = buffers.of(device, &bytes);
                    done(encoder.copy_from_buffer(&buffer, layout, region.size, &private, at));
                    let size = model.region(1, from).size;
                    let (at, onto) = (place(0, 1, [0; 3]), place(1, 0, [0; 3]));
                    done(encoder.copy_from_texture(&private, at, size, &private, onto));
                    let size = model.region(0, ([0, 0], [2, 2])).size;
                    let (at, onto) = (place(1, 0, [0; 3]), model.region(0, last).origin);
                    let onto = place(1, 0, onto);
                    done(encoder.copy_from_texture(&shared, at, size, &private, onto));
                });
            }
        });
    }

    /// A cube, a texture written through a view of one of its slices and levels, one read through
    /// a view of its other colour space, and one placed in a heap.
    #[test]
    fn every_device_reads_an_astc_texture_through_its_views_and_from_a_heap() {
        each_run(|run| {
            let (device, name) = (run.device, run.name);
            let format = PixelFormat::ASTC6x6LDR;
            let fill = |texture: &Texture, model: &mut Model, seed: u64| {
                for (slice, level) in model.levels() {
                    let whole = ([0, 0], model.blocks(level));
                    let seed = seed + u64::from(8 * slice + level);
                    run.replace((texture, model), (slice, level, whole), seed);
                }
            };
            let d = descriptor(
                format,
                [40, 40],
                (TextureType::Cube, 1),
                StorageMode::Shared,
            );
            let cube = (device.new_texture_for_views(&d))
                .unwrap_or_else(|error| panic!("{name}: a cube: {error}"));
            let mut model = Model::new(&d, 6);
            fill(&cube, &mut model, 300);
            let face =
                (cube.new_texture_view(format, TextureType::Type2D, 1..2, 4..5, run.index()))
                    .unwrap_or_else(|error| panic!("{name}: a face: {error}"));
            // The view's level 0 is the cube's level 1 of face 4.
            let mut seen = Model::new(face.descriptor(), 1);
            let whole = ([0, 0], seen.blocks(0));
            run.replace((&face, &mut seen), (0, 0, whole), 400);
            model.write(4, 1, whole, &seen.read(0, 0, whole));
            run.check("a cube and its face", &cube, &model, |_, _| ());
            // Its other colour space reads the codes of its own profile's decode.
            let srgb = PixelFormat::ASTC6x6SRGB;
            (cube.new_texture_view(srgb, TextureType::Cube, 0..1, 0..6, run.index()))
                .unwrap_or_else(|error| panic!("{name}: an sRGB view: {error}"));

            let d = descriptor(
                format,
                [40, 28],
                (TextureType::Type2D, 1),
                StorageMode::Private,
            );
            let fit = (device.heap_texture_size_and_align(&d))
                .unwrap_or_else(|error| panic!("{name}: the heap's answer: {error}"));
            let block = (device.take_block(MemoryClass::Private, fit.size.max(fit.align)))
                .unwrap_or_else(|error| panic!("{name}: a block: {error}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: block.len,
            };
            let placed = (device.new_heap_texture(&d, run.index(), heap, 0))
                .unwrap_or_else(|error| panic!("{name}: a heap's texture: {error}"));
            let mut model = Model::new(&d, 1);
            let blocks = seeded_blocks(500, model.blocks(0).iter().product());
            model.write(0, 0, ([0, 0], model.blocks(0)), &blocks);
            // The levels no copy writes hold what the runtime made them of: they are not read.
            model.slices[0].truncate(1);
            let row = model.blocks(0)[0] as u64 * 16;
            run.check("a heap's texture", &placed, &model, |encoder, buffers| {
                let buffer = buffers.of(device, &blocks.concat());
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: row,
                    bytes_per_image: 0,
                };
                (encoder.copy_from_buffer(
                    &buffer,
                    layout,
                    [40, 28, 1],
                    &placed,
                    TexturePlace::default(),
                ))
                .unwrap_or_else(|error| panic!("{name}: a copy in: {error}"));
            });
        });
    }
}
