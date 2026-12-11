//! Handles read from an untyped argument buffer, and handles and words read through no object
//! (`memory::handles`' module documentation).
//!
//! - A `const constant void*` buffer, which AIR states no layout for, holds textures and samplers
//!   at the offsets a frontend's linked `[[visible]]` function reads them at (the function was
//!   linked into the entry, so the entry loads them itself). Each is a heap lookup; loads of one
//!   offset are one heap class, whose access its texture operations' access qualifiers state.
//!   Operations of one offset stating a sampled and a storage access are refused typed.
//! - A frontend folds the members of a buffer a function constant removed into literal addresses
//!   (`inttoptr`) and keeps their loads behind a guard the program never takes. A handle loaded
//!   through such an address, or through a null one, is a heap lookup of the access its operations
//!   state, and a word loaded through one reads the literal device address.
//!
//! `llvm-as` assembles the fixtures; without it the tests skip visibly.

use std::sync::atomic::{AtomicU64, Ordering};

use super::engine_handles::{has_sampled_heap, uses};
use crate::error::{Error, Feature, Needs, Unsupported};
use crate::library::FunctionArtifact;
use crate::pipeline::testing::{compile, link_and_validate, llvm_assemble, AssembleError};
use crate::spirv::testing::committed_profiles;

const DATALAYOUT: &str = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32";

fn assemble(name: &str, body: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let text = format!(
        "target datalayout = \"{DATALAYOUT}\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n{body}"
    );
    let dir = std::env::temp_dir().join(format!(
        "m2v-untyped-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, &text).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}\n{text}"),
    }
}

fn unsupported(e: Error) -> Unsupported {
    match e {
        Error::Unsupported(u) => u,
        other => panic!("expected Unsupported, got {other}"),
    }
}

/// The uses of heap lookup `base`, whatever memory its resource ID's load reaches.
fn lookups(a: &FunctionArtifact, base: &str) -> u32 {
    ["", ".psb", ".psb_and_view"]
        .iter()
        .map(|q| uses(a, &format!("{base}{q}")))
        .sum()
}

/// A kernel whose `void` buffer 0 holds a texture at 0, a sampler at 8 and a `float` at 16, as
/// `struct { texture2d<float> t; sampler s; float gain; }` laid out by a linked `[[visible]]`
/// function; `@@SECOND@@` is the operation on a second load of the texture.
const UNTYPED: &str = r#"define void @untyped(ptr addrspace(2) %raw, ptr addrspace(1) %out, i32 %gid) {
  %t = load ptr addrspace(1), ptr addrspace(2) %raw, align 8
  %ps = getelementptr inbounds i8, ptr addrspace(2) %raw, i64 8
  %s = load ptr addrspace(2), ptr addrspace(2) %ps, align 8
  %pg = getelementptr inbounds i8, ptr addrspace(2) %raw, i64 16
  %gain = load float, ptr addrspace(2) %pg, align 8
  %r = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x float> <float 0.5, float 0.5>, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.0, float 0.0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %r, 0
  %x = extractelement <4 x float> %c, i64 0
  %y = fmul float %x, %gain
  %t2 = load ptr addrspace(1), ptr addrspace(2) %raw, align 8
@@SECOND@@
  %o = getelementptr inbounds float, ptr addrspace(1) %out, i32 %gid
  store float %y, ptr addrspace(1) %o, align 4
  ret void
}
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)
!air.kernel = !{!0}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{ptr @untyped, !1, !2}
!1 = !{}
!2 = !{!3, !7, !8}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"void", !"air.arg_name", !"raw"}
!7 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!8 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Textures and a sampler of an untyped buffer are heap lookups wherever the profile has a sampled
/// heap: two loads of one offset, a sample and a width query, and the sampler's lookup.
#[test]
fn untyped_argument_buffer_handles_are_heap_lookups() {
    let text = UNTYPED.replace(
        "@@SECOND@@",
        "  %w = call i32 @air.get_width_texture_2d(ptr addrspace(1) %t2, i32 0)",
    );
    let Some(bc) = assemble("untyped", &text) else {
        return;
    };
    let mut compiled = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        match compile(&bc, "untyped", &p) {
            Ok(a) => {
                assert!(has_sampled_heap(&p), "{stem}");
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} untyped: L3: {e}"));
                assert_eq!(lookups(&a, "access.handle.lookup"), 2, "{stem}");
                assert_eq!(lookups(&a, "access.handle.sampler_lookup"), 1, "{stem}");
                compiled.push(stem);
            }
            Err(e) => {
                let u = unsupported(e);
                assert!(matches!(u.needs, Needs::AnyOf(_)), "{stem}: {u:?}");
            }
        }
    }
    for stem in [
        "lavapipe",
        "moltenvk-m3",
        "amd-780m-radv",
        "nvidia-rtx5080-laptop",
    ] {
        assert!(compiled.contains(&stem.to_string()), "{stem}: {compiled:?}");
    }
}

/// Loads of one offset whose operations state a sampled (`sample`) and a storage (`write`) access
/// are refused typed: the offset holds one texture of one access.
#[test]
fn an_untyped_offset_of_two_accesses_is_refused() {
    let text = UNTYPED.replace(
        "@@SECOND@@",
        "  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %t2, <2 x i32> zeroinitializer, <4 x float> zeroinitializer, i32 0, i32 2)",
    );
    let Some(bc) = assemble("untyped_two", &text) else {
        return;
    };
    let p = crate::pipeline::testing::profile("moltenvk-m3").expect("profile");
    let u = unsupported(compile(&bc, "untyped", &p).expect_err("refused"));
    assert_eq!(
        (u.feature, u.needs),
        (Feature::ArgumentBufferTextures, Needs::NotImplemented)
    );
}

/// A kernel whose guarded branch reads a light buffer a function constant removed: the frontend
/// folded its members into literal addresses (a pointer at 272 to an array of textures, a word at
/// 192), and a texture through a null argument buffer's member.
const NOWHERE: &str = r#"define void @nowhere(ptr addrspace(2) %raw, ptr addrspace(1) %out, i32 %gid, ptr addrspace(2) %flagp) {
entry:
  %s = load ptr addrspace(2), ptr addrspace(2) %raw, align 8
  %flag = load i32, ptr addrspace(2) %flagp, align 4
  %on = icmp ne i32 %flag, 0
  br i1 %on, label %guarded, label %done
guarded:
  %maps = load ptr addrspace(1), ptr addrspace(1) inttoptr (i64 272 to ptr addrspace(1)), align 16
  %pm = getelementptr inbounds i8, ptr addrspace(1) %maps, i64 8
  %t = load ptr addrspace(1), ptr addrspace(1) %pm, align 8
  %r = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x float> <float 0.5, float 0.5>, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.0, float 0.0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %r, 0
  %x = extractelement <4 x float> %c, i64 0
  %pn = getelementptr inbounds i8, ptr addrspace(2) null, i64 24
  %n = load ptr addrspace(1), ptr addrspace(2) %pn, align 8
  %w = call i32 @air.get_width_texture_2d(ptr addrspace(1) %n, i32 0)
  %k = load i32, ptr addrspace(1) inttoptr (i64 192 to ptr addrspace(1)), align 64
  %kw = add i32 %k, %w
  %kf = uitofp i32 %kw to float
  %y = fadd float %x, %kf
  br label %done
done:
  %v = phi float [ %y, %guarded ], [ 0.0, %entry ]
  %o = getelementptr inbounds float, ptr addrspace(1) %out, i32 %gid
  store float %v, ptr addrspace(1) %o, align 4
  ret void
}
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
!air.kernel = !{!0}
!air.version = !{!9}
!air.language_version = !{!10}
!0 = !{ptr @nowhere, !1, !2}
!1 = !{}
!2 = !{!3, !7, !8, !11}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"void", !"air.arg_name", !"raw"}
!7 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!8 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!11 = !{i32 3, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"flag"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// The guarded reads through no object compile wherever the profile has a sampled heap: the
/// literal addresses are the null pointer displaced (`memory::provenance`), so the texture through
/// the literal light buffer and the one through the null argument buffer are the null handle, read
/// from no memory, and the word through its literal address is zero (`access::absent`).
#[test]
fn reads_through_no_object_compile() {
    let Some(bc) = assemble("nowhere", NOWHERE) else {
        return;
    };
    let mut compiled = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        match compile(&bc, "nowhere", &p) {
            Ok(a) => {
                assert!(has_sampled_heap(&p), "{stem}");
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} nowhere: L3: {e}"));
                assert_eq!(lookups(&a, "access.handle.lookup"), 0, "{stem}");
                assert_eq!(uses(&a, "access.handle.null_load"), 2, "{stem}");
                assert_eq!(uses(&a, "access.absent_read"), 1, "{stem}");
                compiled.push(stem);
            }
            Err(e) => {
                let u = unsupported(e);
                assert!(matches!(u.needs, Needs::AnyOf(_)), "{stem}: {u:?}");
            }
        }
    }
    for stem in [
        "lavapipe",
        "moltenvk-m3",
        "amd-780m-radv",
        "nvidia-rtx5080-laptop",
    ] {
        assert!(compiled.contains(&stem.to_string()), "{stem}: {compiled:?}");
    }
}
