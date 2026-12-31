//! A kernel whose loads reach past its buffer with lanes it does not read, on every device of the
//! cfg's kind: it loads a `<4 x float>` at the address of each `half4` of a constant table and
//! reads the first two lanes, as Metal's compiler leaves `MPSCNNConvolution`'s bias. The last
//! `half4`'s load reaches 8 bytes past the table, and what is read of it is right
//! (`metal2vulkan_air`'s `canon::lanes`). The kernel is LLVM text written here (`llvm-as`).

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::Buffers;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, Library, StageSource,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    /// `half4`s in the table.
    const ENTRIES: u32 = 6;

    /// Thread `t` writes the two words of the table's entry `t` to `out[2 * t]` and the word after.
    const KERNEL: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @tail(ptr addrspace(2) %table, ptr addrspace(1) %out, i32 %t) {
entry:
  %h = shl i32 %t, 2
  %at = zext i32 %h to i64
  %p = getelementptr inbounds half, ptr addrspace(2) %table, i64 %at
  %v = load <4 x float>, ptr addrspace(2) %p, align 8
  %low = shufflevector <4 x float> %v, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %w = bitcast <2 x float> %low to <2 x i32>
  %i = zext i32 %t to i64
  %q = getelementptr inbounds <2 x i32>, ptr addrspace(1) %out, i64 %i
  store <2 x i32> %w, ptr addrspace(1) %q, align 8
  ret void
}

!air.kernel = !{!0}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @tail, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"table"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"uint2", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    #[test]
    fn every_device_reads_the_last_entry_of_a_table_through_a_longer_load() {
        let bitcode = llvm_assemble_text(KERNEL);
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("tail").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device(|name, _, device| {
            let state = device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let words = ENTRIES * 2;
            let mut buffers = Buffers::sized(&device, 4096);
            let table: Vec<u8> = (1..=words).flat_map(u32::to_le_bytes).collect();
            let table = buffers.of(&device, &table);
            let out = buffers.of(&device, &vec![0xEE; words as usize * 4]);
            let contents = out.contents().expect("a Shared buffer").cast::<u32>();
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            encoder.set_compute_pipeline_state(&state).expect("a state");
            encoder.set_buffer(Some(&table), 0, 0).expect("a buffer");
            encoder.set_buffer(Some(&out), 0, 1).expect("a buffer");
            (encoder.dispatch_threadgroups([ENTRIES, 1, 1], [1, 1, 1])).expect("a dispatch");
            encoder.end_encoding();
            ran(name, &command_buffer);
            // SAFETY: the buffer holds `words` words, and its work completed.
            let read = |at: u32| unsafe { contents.as_ptr().add(at as usize).read_volatile() };
            let got: Vec<u32> = (0..words).map(read).collect();
            assert_eq!(got, (1..=words).collect::<Vec<u32>>(), "{name}");
            println!("{name}: every entry read, the last through a load past the table");
        });
    }
}
