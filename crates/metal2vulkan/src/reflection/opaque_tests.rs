//! The pipelines that only paint opaque, plainly placed triangles are told from their code, and
//! each way out of that rule answers `None`.

use super::OpaqueShape;
use crate::budget::Budget;
use crate::library::Library;
use crate::metal::{ColorWriteMask, PixelFormat, VertexFormat};
use crate::pipeline::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
    VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
};

const HEAD: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
"#;

const TAIL: &str = r#"
!air.version = !{!20}
!air.language_version = !{!21}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// `position = matrix * attribute(0)`, the colour of attribute 3 passed on. `{body}` stands
/// before the return of `%24`.
const VERTEX: &str = r#"
%struct.m = type { [4 x <4 x float>] }
declare float @air.fract.f32(float)
define <{ <4 x float>, <4 x float> }> @place(<4 x float> %0, <4 x float> %3, ptr addrspace(2) %4) {
  %6 = getelementptr inbounds %struct.m, ptr addrspace(2) %4, i64 0, i32 0, i64 0
  %7 = load <4 x float>, ptr addrspace(2) %6, align 16
  %8 = getelementptr inbounds %struct.m, ptr addrspace(2) %4, i64 0, i32 0, i64 1
  %9 = load <4 x float>, ptr addrspace(2) %8, align 16
  %10 = getelementptr inbounds %struct.m, ptr addrspace(2) %4, i64 0, i32 0, i64 2
  %11 = load <4 x float>, ptr addrspace(2) %10, align 16
  %12 = getelementptr inbounds %struct.m, ptr addrspace(2) %4, i64 0, i32 0, i64 3
  %13 = load <4 x float>, ptr addrspace(2) %12, align 16
  %14 = shufflevector <4 x float> %0, <4 x float> undef, <4 x i32> zeroinitializer
  %15 = fmul fast <4 x float> %7, %14
  %16 = shufflevector <4 x float> %0, <4 x float> undef, <4 x i32> <i32 1, i32 1, i32 1, i32 1>
  %17 = fmul fast <4 x float> %9, %16
  %18 = fadd fast <4 x float> %17, %15
  %19 = shufflevector <4 x float> %0, <4 x float> undef, <4 x i32> <i32 2, i32 2, i32 2, i32 2>
  %20 = fmul fast <4 x float> %11, %19
  %21 = fadd fast <4 x float> %18, %20
  %22 = shufflevector <4 x float> %0, <4 x float> undef, <4 x i32> <i32 3, i32 3, i32 3, i32 3>
  %23 = fmul fast <4 x float> %13, %22
  %24 = fadd fast <4 x float> %21, %23
  {body}
  %r0 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %p, 0
  %r1 = insertvalue <{ <4 x float>, <4 x float> }> %r0, <4 x float> %3, 1
  ret <{ <4 x float>, <4 x float> }> %r1
}
!air.vertex = !{!0}
!0 = !{ptr @place, !1, !2}
!1 = !{!3, !4}
!2 = !{!5, !6, !7}
!3 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!4 = !{!"air.vertex_output", !"generated(5colorDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!5 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"at"}
!6 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 3, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"tint"}
!7 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 64, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 64, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4x4", !"air.arg_name", !"m"}
"#;
const PLACED: &str = "%p = fadd fast <4 x float> %21, %23";

/// Returns its colour; `{body}` stands before.
const FRAGMENT: &str = r#"
declare void @air.discard_fragment()
define <4 x float> @paint(<4 x float> %0, <4 x float> %1) {
  {body}
  ret <4 x float> %1
}
!air.fragment = !{!0}
!0 = !{ptr @paint, !1, !2}
!1 = !{!3}
!2 = !{!4, !5}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"p"}
!5 = !{i32 1, {role}, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
"#;
const VARYING: &str =
    r#"!"air.fragment_input", !"generated(5colorDv4_f)", !"air.center", !"air.perspective""#;

/// `None` where `llvm-as` is missing.
fn function(text: &str, name: &str) -> Option<FunctionDescriptor> {
    let text = format!("{HEAD}{text}{TAIL}");
    let bitcode = match metal2vulkan_devtools::llvm_assemble_text(&text) {
        Ok(bitcode) => bitcode,
        Err(metal2vulkan_devtools::AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return None;
        }
        Err(metal2vulkan_devtools::AssembleError::Rejected(why)) => {
            panic!("llvm-as rejected the module: {why}")
        }
    };
    let library = Library::from_air(&bitcode).expect("the module decodes");
    Some(FunctionDescriptor::new(
        library.function(name).expect("the function"),
    ))
}

fn pipeline(vertex: &str, fragment: &str, role: &str) -> Option<RenderPipelineDescriptor> {
    let vertex = function(&VERTEX.replace("{body}", vertex), "place")?;
    let text = FRAGMENT.replace("{body}", fragment).replace("{role}", role);
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(vertex));
    d.fragment = Some(StageSource::Function(function(&text, "paint")?));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::BGRA8Unorm));
    let mut v = VertexDescriptor::new();
    v.layouts
        .insert(1, VertexBufferLayoutDescriptor::new(Some(48)));
    for (i, offset) in [(0, 0), (3, 32)] {
        let a = VertexAttributeDescriptor::new(VertexFormat::Float4, offset, 1);
        v.attributes.insert(i, a);
    }
    d.vertex_descriptor = Some(v);
    Some(d)
}

fn shape(d: &RenderPipelineDescriptor) -> Option<OpaqueShape> {
    d.opaque_shape(&Budget::standard()).expect("both decode")
}

#[test]
fn a_matrix_times_an_attribute_under_a_returned_colour_is_an_opaque_shape() {
    let Some(d) = pipeline(PLACED, "", VARYING) else {
        return;
    };
    let expected = OpaqueShape {
        vertices: 1,
        offset: 0,
        stride: 48,
        matrix: 2,
        matrix_offset: 0,
    };
    assert_eq!(shape(&d), Some(expected));
}

#[test]
fn a_position_that_is_anything_else_is_none() {
    let moved = [
        // An offset past the product, a component taken from elsewhere, and a term twice.
        "%p = fadd fast <4 x float> %24, %3",
        "%p = shufflevector <4 x float> %24, <4 x float> %3, <4 x i32> <i32 0, i32 1, i32 6, i32 3>",
        "%p = fadd fast <4 x float> %21, %20",
        "%p = shufflevector <4 x float> %24, <4 x float> undef, <4 x i32> <i32 1, i32 0, i32 2, i32 3>",
        "%q = call float @air.fract.f32(float 1.0)\n  %p = fadd fast <4 x float> %21, %23",
    ];
    for body in moved {
        let Some(d) = pipeline(body, "", VARYING) else {
            return;
        };
        assert_eq!(shape(&d), None, "{body}");
    }
}

#[test]
fn a_fragment_that_may_leave_a_pixel_or_reads_the_target_is_none() {
    let discard = "call void @air.discard_fragment()";
    let fetch = r#"!"air.render_target", i32 0"#;
    for (body, role) in [(discard, VARYING), ("", fetch)] {
        let Some(d) = pipeline(PLACED, body, role) else {
            return;
        };
        assert_eq!(shape(&d), None, "{body}{role}");
    }
}

#[test]
fn a_state_that_keeps_what_was_there_is_none() {
    let Some(d) = pipeline(PLACED, "", VARYING) else {
        return;
    };
    let changes: [fn(&mut RenderPipelineDescriptor); 8] = [
        |d| d.color_attachments[0].as_mut().unwrap().blending_enabled = true,
        |d| d.color_attachments[0].as_mut().unwrap().write_mask = ColorWriteMask::RED,
        |d| d.color_attachments[1] = d.color_attachments[0],
        |d| d.depth_format = Some(PixelFormat::Depth32Float),
        |d| d.raster_sample_count = 4,
        |d| d.alpha_to_coverage = true,
        |d| d.private.sample_mask = 0,
        |d| d.fragment = None,
    ];
    for (i, change) in changes.iter().enumerate() {
        let mut d = d.clone();
        change(&mut d);
        assert_eq!(shape(&d), None, "change {i}");
    }
}
