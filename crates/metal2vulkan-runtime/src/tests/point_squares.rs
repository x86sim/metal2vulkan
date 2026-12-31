//! Points of a size: `[[point_coord]]` and `[[primitive_id]]` at every pixel they cover.
//!
//! Under a device cfg, on every device of the cfg's kind, of AIR written here ([`POINTS`]):
//!
//! - two points of `[[point_size]]` 8 over a 16 by 8 target: every texel reads the coordinate of its
//!   centre in its point's square, from the square's upper left corner on the target whichever way up
//!   the viewport is, and its point's place in the draw as its primitive ID;
//! - two triangles filled as their vertices (`TriangleFillMode::Points`) where the device draws them:
//!   each pixel drawn reads its triangle's place.
//!
//! A device that draws either through a geometry shader of its driver's own (Mesa's Dozen: Direct3D 12
//! has points of one pixel alone) hands both values on through it.

/// `square_point` places vertex `vid` at the centre of the target's left or right half, 8 pixels wide;
/// `corner` places it at pixel `(2 vid, 1)`, or `(2 vid, 6)` for the second of three. `across` returns
/// its `[[point_coord]]`, its `[[primitive_id]]` and one; `owner` its `[[primitive_id]]` and one.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
const POINTS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float>, float }> @square_point(i32 %vid) {
  %f = tail call float @air.convert.f.f32.u.i32(i32 %vid)
  %x = fadd float %f, -5.000000e-01
  %p = insertelement <4 x float> <float undef, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float %x, i64 0
  %o = insertvalue <{ <4 x float>, float }> undef, <4 x float> %p, 0
  %out = insertvalue <{ <4 x float>, float }> %o, float 8.000000e+00, 1
  ret <{ <4 x float>, float }> %out
}

define <4 x float> @corner(i32 %vid) {
  %f = tail call float @air.convert.f.f32.u.i32(i32 %vid)
  %across = fmul float %f, 2.500000e-01
  %x = fadd float %across, -9.375000e-01
  %of = urem i32 %vid, 3
  %second = icmp eq i32 %of, 1
  %y = select i1 %second, float -6.250000e-01, float 6.250000e-01
  %p0 = insertelement <4 x float> <float undef, float undef, float 0.000000e+00, float 1.000000e+00>, float %x, i64 0
  %p = insertelement <4 x float> %p0, float %y, i64 1
  ret <4 x float> %p
}

define <4 x float> @across(<2 x float> %at, i32 %id) {
  %f = tail call float @air.convert.f.f32.u.i32(i32 %id)
  %x = extractelement <2 x float> %at, i64 0
  %y = extractelement <2 x float> %at, i64 1
  %c0 = insertelement <4 x float> <float undef, float undef, float undef, float 1.000000e+00>, float %x, i64 0
  %c1 = insertelement <4 x float> %c0, float %y, i64 1
  %c = insertelement <4 x float> %c1, float %f, i64 2
  ret <4 x float> %c
}

define <4 x float> @owner(i32 %id) {
  %f = tail call float @air.convert.f.f32.u.i32(i32 %id)
  %c = insertelement <4 x float> <float 0.000000e+00, float 0.000000e+00, float undef, float 1.000000e+00>, float %f, i64 2
  ret <4 x float> %c
}

declare float @air.convert.f.f32.u.i32(i32)

!air.vertex = !{!0, !6}
!air.fragment = !{!8, !13}
!air.version = !{!20}
!air.language_version = !{!21}

!0 = !{ptr @square_point, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{!"air.point_size", !"air.arg_type_name", !"float", !"air.arg_name", !"size"}
!4 = !{!5}
!5 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!6 = !{ptr @corner, !7, !4}
!7 = !{!2}
!8 = !{ptr @across, !9, !11}
!9 = !{!10}
!10 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!11 = !{!12, !15}
!12 = !{i32 0, !"air.point_coord", !"air.arg_type_name", !"float2", !"air.arg_name", !"at"}
!13 = !{ptr @owner, !9, !14}
!14 = !{!16}
!15 = !{i32 1, !"air.primitive_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!16 = !{i32 0, !"air.primitive_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::POINTS;
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{pass, stage, state, texels_of};
    use crate::tests::skips::skipped;
    use crate::{
        ColorAttachmentDescriptor, Device, Library, PixelFormat, PrimitiveType,
        RenderCommandEncoder, RenderPipelineDescriptor, StorageMode, TextureDescriptor,
        TextureType, TextureUsage, TriangleFillMode, Viewport,
    };
    use metal2vulkan::metal::PrimitiveTopologyClass;
    use metal2vulkan_devtools::llvm_assemble_text;

    const WIDE: u32 = 16;
    const HIGH: u32 = 8;

    fn described(
        vertex: &str,
        fragment: &str,
        class: PrimitiveTopologyClass,
    ) -> RenderPipelineDescriptor {
        let library = Library::from_air(&llvm_assemble_text(POINTS)).expect("the library");
        let mut d = RenderPipelineDescriptor::new(stage(&library, vertex));
        d.fragment = Some(stage(&library, fragment));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        d.input_primitive_topology = class;
        d
    }

    /// The target's texels, row by row, after a pass over zeros that `body` draws, the viewport the
    /// target's, turned over where `turned`.
    fn drawn(
        name: &str,
        device: &Device,
        d: &RenderPipelineDescriptor,
        turned: bool,
        body: impl FnOnce(&mut RenderCommandEncoder),
    ) -> Vec<[f32; 4]> {
        let state = state(name, device, d);
        let mut t =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Float, WIDE, HIGH);
        t.usage = TextureUsage::RENDER_TARGET;
        t.storage_mode = StorageMode::Shared;
        let color = (device.new_texture_for_views(&t)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut into = pass(&color, None);
        into.color_attachments[0].clear_color = crate::ClearColor::new(0.0, 0.0, 0.0, 0.0);
        let mut e = (command_buffer.render_command_encoder(&into))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        e.set_render_pipeline_state(&state)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let high = f64::from(HIGH);
        e.set_viewport(Viewport {
            origin_x: 0.0,
            origin_y: if turned { high } else { 0.0 },
            width: f64::from(WIDE),
            height: if turned { -high } else { high },
            znear: 0.0,
            zfar: 1.0,
        })
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        body(&mut e);
        e.end_encoding();
        ran(name, &command_buffer);
        let bytes = texels_of(&color, 0, 0, (WIDE * HIGH * 16) as usize);
        let word = |b: &[u8], c: usize| f32::from_le_bytes(b[4 * c..4 * c + 4].try_into().unwrap());
        (bytes.chunks(16))
            .map(|b| [word(b, 0), word(b, 1), word(b, 2), word(b, 3)])
            .collect()
    }

    #[test]
    fn every_device_reads_a_wide_point_s_coordinate_and_primitive_id() {
        let d = described("square_point", "across", PrimitiveTopologyClass::Point);
        each_device(|name, _, device| {
            for turned in [false, true] {
                let texels = drawn(name, &device, &d, turned, |e| {
                    (e.draw_primitives(PrimitiveType::Point, 0, 2, 1, 0))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                });
                for (i, got) in texels.iter().enumerate() {
                    let (x, y) = (i as u32 % WIDE, i as u32 / WIDE);
                    let centre = |at: u32| (at as f32 + 0.5) / 8.0;
                    let want = [centre(x % 8), centre(y), (x / 8) as f32, 1.0];
                    let near = got
                        .iter()
                        .zip(want)
                        .all(|(g, w)| (g - w).abs() < 1.0 / 256.0);
                    assert!(
                        near,
                        "{name}: turned {turned}: ({x}, {y}): {got:?}, not {want:?}"
                    );
                }
            }
            println!("{name}: 128 texels of two points, both ways up");
        });
    }

    #[test]
    fn every_device_reads_the_primitive_id_of_a_triangle_filled_as_points() {
        let d = described("corner", "owner", PrimitiveTopologyClass::Triangle);
        each_device(|name, _, device| {
            if !device.supports_triangle_fill_mode(TriangleFillMode::Points) {
                skipped(name, "no triangles drawn as their vertices");
                return;
            }
            let texels = drawn(name, &device, &d, false, |e| {
                e.set_triangle_fill_mode(TriangleFillMode::Points)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                (e.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
            });
            for (i, got) in texels.iter().enumerate() {
                let (x, y) = (i as u32 % WIDE, i as u32 / WIDE);
                let vertex = x / 2;
                let row = if vertex % 3 == 1 { 6 } else { 1 };
                let want = match x % 2 == 0 && vertex < 6 && y == row {
                    true => [0.0, 0.0, (vertex / 3) as f32, 1.0],
                    false => [0.0; 4],
                };
                assert_eq!(*got, want, "{name}: ({x}, {y})");
            }
        });
    }
}
