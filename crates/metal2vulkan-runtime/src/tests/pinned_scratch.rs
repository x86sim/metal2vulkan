//! A kernel the translator emulates the simdgroups of for its registers' sake
//! (`lower::simd::widest_pin`), given all of the device's threadgroup memory: beside the emulation's
//! scratch it does not fit, and Metal runs it. It runs on the device's own subgroups
//! (`LoweringInputs::pinned_simdgroups`), and gives what it gives with less memory set. The kernel is
//! LLVM text written here (`llvm-as`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::Buffers;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library, StageSource,
    };
    use metal2vulkan_devtools::llvm_assemble_text;
    use std::fmt::Write;

    const THREADS: u32 = 64;
    /// Values each thread holds at once, and the steps that change every one.
    const HELD: u32 = 40;
    const STEPS: u32 = 16;

    /// Thread `t` starts value `k` at `100 k + t`. Step `s` makes each `3 v + x + s`, `x` the value
    /// before it, for value 0 the last one of the thread's simdgroup mate `t ^ (s % 31 + 1)`. The sum
    /// goes through `%a`, where another thread reads it, to `out`.
    fn kernel() -> String {
        let mut text = String::from(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @held(ptr addrspace(3) %a, ptr addrspace(1) %out, i32 %t) {
entry:
"#,
        );
        for k in 0..HELD {
            writeln!(text, "  %v0_{k} = add i32 %t, {}", 100 * k).unwrap();
        }
        for s in 0..STEPS {
            let (mate, last, next) = (s % 31 + 1, HELD - 1, s + 1);
            writeln!(
                text,
                "  %m{s} = tail call i32 @air.simd_shuffle_xor.u.i32(i32 %v{s}_{last}, i16 {mate})"
            )
            .unwrap();
            for k in 0..HELD {
                let before = match k {
                    0 => format!("%m{s}"),
                    _ => format!("%v{s}_{}", k - 1),
                };
                writeln!(text, "  %x{s}_{k} = mul i32 %v{s}_{k}, 3\n  %y{s}_{k} = add i32 %x{s}_{k}, {before}\n  %v{next}_{k} = add i32 %y{s}_{k}, {s}").unwrap();
            }
        }
        writeln!(text, "  %s0 = add i32 %v{STEPS}_0, 0").unwrap();
        for k in 1..HELD {
            writeln!(text, "  %s{k} = add i32 %s{}, %v{STEPS}_{k}", k - 1).unwrap();
        }
        writeln!(text, "  %sum = add i32 %s{}, 0", HELD - 1).unwrap();
        text + r#"  %pa = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %t
  store i32 %sum, ptr addrspace(3) %pa, align 4
  tail call void @air.wg.barrier(i32 2, i32 1)
  %u = xor i32 %t, 63
  %pb = getelementptr inbounds i32, ptr addrspace(3) %a, i32 %u
  %w = load i32, ptr addrspace(3) %pb, align 4
  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %u
  store i32 %w, ptr addrspace(1) %po, align 4
  ret void
}

declare void @air.wg.barrier(i32, i32)
declare i32 @air.simd_shuffle_xor.u.i32(i32, i16)

!air.kernel = !{!0}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @held, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
"#
    }

    /// What each thread sums, worked out here.
    fn sums() -> Vec<u32> {
        let mut held: Vec<Vec<u32>> = (0..THREADS)
            .map(|t| (0..HELD).map(|k| 100 * k + t).collect())
            .collect();
        for s in 0..STEPS {
            held = (0..THREADS)
                .map(|t| {
                    let mate = held[(t ^ (s % 31 + 1)) as usize][HELD as usize - 1];
                    let own = &held[t as usize];
                    (0..own.len())
                        .map(|k| {
                            let before = if k == 0 { mate } else { own[k - 1] };
                            own[k].wrapping_mul(3).wrapping_add(before).wrapping_add(s)
                        })
                        .collect()
                })
                .collect();
        }
        (held.iter())
            .map(|own| own.iter().fold(0_u32, |sum, &v| sum.wrapping_add(v)))
            .collect()
    }

    #[test]
    fn every_device_runs_a_kernel_of_many_values_with_all_its_threadgroup_memory() {
        let library = Library::from_air(&llvm_assemble_text(&kernel())).expect("the library");
        let function = library.function("held").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let sums = sums();
        each_device(|name, _, device| {
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::sized(&device, 256);
            let queue = device.new_command_queue(1).expect("a queue");
            let all = device.core().limits.max_shared_memory / 16 * 16;
            for length in [256, all, 256] {
                let out = buffers.of(&device, &[0; 4 * THREADS as usize]);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                (encoder.set_threadgroup_memory_length(length, 0)).expect("a length");
                encoder.set_buffer(Some(&out), 0, 0).expect("a buffer");
                (encoder.dispatch_threadgroups([1, 1, 1], [THREADS, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {length} bytes: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
                let words = out.contents().expect("a Shared buffer").cast::<u32>();
                // SAFETY: the buffer holds a word for each thread, and its work completed.
                let got = unsafe { std::slice::from_raw_parts(words.as_ptr(), sums.len()) };
                assert_eq!(got, &sums[..], "{name}: {length} bytes");
            }
            println!("{name}: 256 and {all} bytes of threadgroup memory: the same sums");
        });
    }
}
