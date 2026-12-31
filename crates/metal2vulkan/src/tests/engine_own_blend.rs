//! A fragment function that lays its colour over the one it reads and returns the sum
//! (`air::canon::own_blend`): on a device that blends by a second output and does not order such
//! reads, color 0 blends by one and that output's color, added, and nothing is fetched; on every
//! other device, and where the pipeline blends the sum itself, the function fetches color 0.
//!
//! The function is the owned fixture `engine/dfk_dead_fetch`'s `dfk_branch` with its product made
//! `src + (1 - src.a) * dst`. No GPU is used.

use crate::budget::Budget;
use crate::device::Device;
use crate::device::VkFeature;
use crate::library::Library;
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::testing::{description, engine_dir, fetched_colors};
use crate::spirv::testing::{check_words_valid, committed_profiles};
use crate::vk;

/// The fixture with `dfk_branch` laying `src` over the colour whatever its constant.
fn library() -> Library {
    let text = std::fs::read_to_string(engine_dir().join("dfk_dead_fetch.ll")).expect("fixture");
    let (head, rest) = text
        .split_once("define <4 x half> @dfk_branch(")
        .expect("the function");
    let (body, tail) = rest.split_once("\n}\n").expect("its end");
    let from = body.find("  %13 = load i8").expect("what follows its load");
    let over = "  %13 = extractelement <4 x half> %12, i64 3
  %14 = fsub fast half 0xH3C00, %13
  %15 = insertelement <4 x half> poison, half %14, i64 0
  %16 = shufflevector <4 x half> %15, <4 x half> poison, <4 x i32> zeroinitializer
  %17 = fmul fast <4 x half> %16, %1
  %18 = fadd fast <4 x half> %17, %12
  ret <4 x half> %18";
    let body = &body[..from];
    let text = format!("{head}define <4 x half> @dfk_branch({body}{over}\n}}\n{tail}");
    Library::from_air(&metal2vulkan_devtools::llvm_assemble_text(&text)).expect("library")
}

#[test]
fn a_functions_own_blend_is_the_devices_where_it_orders_no_reads() {
    let library = library();
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let (mut own, mut fetched) = (0, 0);
    for (stem, _) in committed_profiles().expect("profiles") {
        let dev = Device::from_queries(description(&stem).expect("description")).expect("device");
        let fields = dev.profile().fields();
        let features = &fields.enabled.features;
        let ordered = features.contains(&VkFeature::ShaderTileImageColorReadAccess)
            || features.contains(&VkFeature::RasterizationOrderColorAttachmentAccess);
        for format in [
            PixelFormat::BGRA8Unorm,
            PixelFormat::BGRA8UnormSRGB,
            PixelFormat::RGBA16Float,
        ] {
            for blended in [false, true] {
                let what = format!("{stem} {format:?} blended {blended}");
                let mut d = RenderPipelineDescriptor::new(function("dfk_vertex"));
                d.fragment = Some(function("dfk_branch"));
                let mut color = ColorAttachmentDescriptor::new(format);
                color.blending_enabled = blended;
                d.color_attachments[0] = Some(color);
                let pipe = (dev.compile_render_pipeline(&d, &Budget::standard()))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                for s in &pipe.stages {
                    check_words_valid(&s.spirv, &pipe.requirements, dev.profile())
                        .unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                }
                let color = pipe.graphics.color_attachments[0].expect("color 0");
                let takes = fields.fragment.dual_src_blend && !ordered && !blended;
                assert_eq!(fetched_colors(&pipe).is_empty(), takes, "{what}");
                match takes {
                    true => {
                        let b = color.blend.unwrap_or_else(|| panic!("{what}: no blend"));
                        let (one, k) = (vk::BlendFactor::ONE, vk::BlendFactor::SRC1_COLOR);
                        assert_eq!(
                            (b.src_color, b.dst_color, b.color_op),
                            (one, k, vk::BlendOp::ADD),
                            "{what}"
                        );
                        own += 1;
                    }
                    false => fetched += 1,
                }
            }
        }
    }
    assert!(own > 0 && fetched > 0, "{own} blend, {fetched} fetch");
}

/// What reads the sum itself, or takes the blend's place, keeps the function's own: a private alpha
/// test, whose alpha is the sum's, a private logic operation, alpha to coverage, and another
/// attachment beside color 0.
#[test]
fn a_pipeline_that_needs_the_sum_keeps_the_functions_blend() {
    let library = library();
    let function = |name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    let mut desc = description("lavapipe").expect("description");
    desc.features
        .remove(&VkFeature::RasterizationOrderColorAttachmentAccess);
    let dev = Device::from_queries(desc).expect("device");
    let of = |format: PixelFormat| {
        let mut d = RenderPipelineDescriptor::new(function("dfk_vertex"));
        d.fragment = Some(function("dfk_branch"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
        d
    };
    let own = |d: &RenderPipelineDescriptor, what: &str| {
        let pipe = (dev.compile_render_pipeline(d, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        fetched_colors(&pipe).is_empty()
    };
    assert!(own(&of(PixelFormat::BGRA8Unorm), "alone"));
    let changes: [(&str, fn(&mut RenderPipelineDescriptor)); 4] = [
        ("an alpha test", |d| {
            d.private.alpha_test_enabled = true;
            d.private.alpha_test_function = 6;
        }),
        ("a logic operation", |d| {
            d.private.logic_operation_enabled = true;
            d.private.logic_operation = 6;
        }),
        ("alpha to coverage", |d| d.alpha_to_coverage = true),
        ("another attachment", |d| {
            d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::BGRA8Unorm));
        }),
    ];
    for (what, change) in changes {
        let mut d = of(PixelFormat::BGRA8Unorm);
        change(&mut d);
        assert!(!own(&d, what), "{what}");
    }
}
