//! What a vertex function's position is a product of (`canon::placed`).

use super::*;
use crate::abi::{OutputBinding, OutputRole, UserKey};
use crate::canon::placed::{product, Product};
use crate::ir::InstKind;

/// The parameters of the functions here: an attribute, another, the matrix.
const PLACE: u32 = 0;
const OTHER: u32 = 1;
const MATRIX: u32 = 2;

struct Types {
    /// What the function returns.
    ret: TypeId,
    /// The first attribute.
    place: TypeId,
    v4: TypeId,
    i64t: TypeId,
    matrix: TypeId,
}

/// A vertex function of `[[attribute(3)]]`, `[[attribute(5)]]` and `constant` memory at
/// `[[buffer(7)]]`, whose `body` answers the position; it returns it beside the second attribute.
fn vertex(body: impl FnOnce(&mut FunctionBuilder<'_>, &Types) -> Value) -> Entry {
    sized(Size::None, body)
}

/// The point size a function here writes.
#[derive(Clone, Copy)]
enum Size {
    None,
    Constant(f32),
    /// A lane of the second attribute.
    Computed,
}

/// [`vertex`], or one that returns a point size too.
fn sized(size: Size, body: impl FnOnce(&mut FunctionBuilder<'_>, &Types) -> Value) -> Entry {
    taking(4, size, body)
}

/// [`sized`], its first attribute of `lanes` lanes.
fn taking(
    lanes: u32,
    size: Size,
    body: impl FnOnce(&mut FunctionBuilder<'_>, &Types) -> Value,
) -> Entry {
    let mut m = ModuleBuilder::new();
    let float = m.float();
    let v4 = m.vector(float, 4);
    let place = m.vector(float, lanes);
    let ret = m.struct_ty(&[v4, v4, float]);
    let t = Types {
        ret,
        place,
        v4,
        i64t: m.int(64),
        matrix: m.array(v4, 4),
    };
    let constant = m.ptr(AddrSpace::Constant);
    let fty = m.fn_ty(ret, &[place, v4, constant]);
    let mut f = m.define("k", fty);
    let v = body(&mut f, &t);
    let mut out = Value::Const(f.module().constant(ret, Const::Undef));
    let zero = f.module().const_int(t.i64t, 0);
    let side = match size {
        Size::None => Value::Const(f.module().constant(float, Const::Undef)),
        Size::Constant(side) => {
            let bits = Const::Float(u64::from(side.to_bits()));
            Value::Const(f.module().constant(float, bits))
        }
        Size::Computed => {
            let vec = arg(OTHER);
            f.push(float, InstKind::ExtractElement { vec, idx: zero })
        }
    };
    for (at, val) in [(0, v), (1, arg(OTHER)), (2, side)] {
        let kind = InstKind::InsertValue {
            agg: out,
            val,
            indices: [at].into(),
        };
        out = f.push(ret, kind);
    }
    f.ret(Some(out));
    let k = f.finish();
    let module = m.finish().unwrap();
    let slot = |n| Slot {
        index: AbiInt::Const(n),
        count: AbiInt::Const(1),
    };
    let attribute = |n| ParamRole::VertexInput { location: slot(n) };
    let matrix = ParamRole::Buffer(BufferArg {
        location: slot(7),
        access: Access::Read,
        space: AddrSpace::Constant,
        buffer_size: Some(64),
        layout: None,
        raster_order_group: None,
    });
    let params = vec![
        binding(PLACE, attribute(3)),
        binding(OTHER, attribute(5)),
        binding(MATRIX, matrix),
    ];
    let mut ep = kernel(k, params);
    ep.stage = Stage::Vertex { patch: None };
    let output = |(field, role)| OutputBinding {
        field,
        role,
        shared: false,
        predicate: None,
        ty: ArgTypeInfo::default(),
        name: None,
    };
    let roles = [
        OutputRole::Position { invariant: false },
        OutputRole::VertexOutput(UserKey(b"color".as_slice().into())),
    ];
    ep.outputs = (0..).zip(roles).map(output).collect();
    if !matches!(size, Size::None) {
        ep.outputs.push(output((2, OutputRole::PointSize)));
    }
    let abi = abi(vec![ep], Vec::new());
    specialize(module, &abi, &request(&[]), &mut meter()).unwrap()
}

fn of(e: &Entry) -> Option<Product> {
    product(e, &mut meter()).unwrap()
}

/// Column `at` of the matrix `skip` bytes into the buffer.
fn column(f: &mut FunctionBuilder<'_>, t: &Types, skip: u64, at: u64) -> Value {
    let step = |f: &mut FunctionBuilder<'_>, src_ty, base, indices: &[u64]| {
        let indices = (indices.iter())
            .map(|&i| f.module().const_int(t.i64t, i))
            .collect();
        let ptr = f.module().ptr(AddrSpace::Constant);
        let kind = InstKind::Gep {
            src_ty,
            base,
            indices,
            inbounds: true,
        };
        f.push(ptr, kind)
    };
    let i8t = f.module().int(8);
    let base = match skip {
        0 => arg(MATRIX),
        _ => step(f, i8t, arg(MATRIX), &[skip]),
    };
    let ptr = step(f, t.matrix, base, &[0, at]);
    f.push(t.v4, InstKind::load(ptr, Align::from_bytes(16)))
}

fn splat(f: &mut FunctionBuilder<'_>, t: &Types, v: Value, lane: u32) -> Value {
    let ty = if v == arg(PLACE) { t.place } else { t.v4 };
    let poison = Value::Const(f.module().constant(ty, Const::Poison));
    let kind = InstKind::ShuffleVector {
        a: v,
        b: poison,
        mask: [Some(lane); 4].into(),
    };
    f.push(t.v4, kind)
}

fn fbin(f: &mut FunctionBuilder<'_>, t: &Types, op: BinOp, a: Value, b: Value) -> Value {
    let kind = InstKind::BinOp {
        op,
        flags: Default::default(),
        fmf: FastMath::default(),
        a,
        b,
    };
    f.push(t.v4, kind)
}

/// Column `at` times lane `lane` of attribute `v`.
fn term(
    f: &mut FunctionBuilder<'_>,
    t: &Types,
    skip: u64,
    v: u32,
    (at, lane): (u64, u32),
) -> Value {
    let (column, scale) = (column(f, t, skip, at), splat(f, t, arg(v), lane));
    fbin(f, t, BinOp::FMul, column, scale)
}

/// The sum of `terms` of the position's attribute, each a column and the lane it is scaled by.
fn sum(f: &mut FunctionBuilder<'_>, t: &Types, skip: u64, terms: &[(u64, u32)]) -> Value {
    let mut out = term(f, t, skip, PLACE, terms[0]);
    for &next in &terms[1..] {
        let next = term(f, t, skip, PLACE, next);
        out = fbin(f, t, BinOp::FAdd, next, out);
    }
    out
}

const WHOLE: [(u64, u32); 4] = [(0, 0), (1, 1), (2, 2), (3, 3)];

#[test]
fn a_matrix_times_an_attribute_is_the_product() {
    let found = |offset| {
        Some(Product {
            buffer: 7,
            offset,
            attribute: 3,
            point_size: Some(1.0_f32.to_bits()),
        })
    };
    assert_eq!(of(&vertex(|f, t| sum(f, t, 0, &WHOLE))), found(0));
    assert_eq!(of(&vertex(|f, t| sum(f, t, 48, &WHOLE))), found(48));
    // In any order, and as multiply-adds.
    let mixed = [(2, 2), (0, 0), (3, 3), (1, 1)];
    assert_eq!(of(&vertex(|f, t| sum(f, t, 0, &mixed))), found(0));
    let fused = vertex(|f, t| {
        let mut out = sum(f, t, 0, &WHOLE[..1]);
        for &(at, lane) in &WHOLE[1..] {
            let (column, scale) = (column(f, t, 0, at), splat(f, t, arg(PLACE), lane));
            out = air_call(f, "air.fma.v4f32", t.v4, &[t.v4; 3], &[scale, column, out]);
        }
        out
    });
    assert_eq!(of(&fused), found(0));
}

#[test]
fn anything_else_is_none() {
    // A column twice, one short, one too many, a transposed product, one past the matrix.
    for terms in [
        &[(0, 0), (1, 1), (2, 2), (2, 2)][..],
        &WHOLE[..3],
        &[(0, 0), (1, 1), (2, 2), (3, 3), (3, 3)],
        &[(1, 0), (0, 1), (2, 2), (3, 3)],
        &[(0, 0), (1, 1), (2, 2), (4, 3)],
    ] {
        assert_eq!(of(&vertex(|f, t| sum(f, t, 0, terms))), None, "{terms:?}");
    }
    // The attribute as it is; the product moved; one lane of another attribute; one taken away.
    assert_eq!(of(&vertex(|_, _| arg(PLACE))), None);
    let moved = vertex(|f, t| {
        let v = sum(f, t, 0, &WHOLE);
        fbin(f, t, BinOp::FAdd, v, arg(OTHER))
    });
    assert_eq!(of(&moved), None);
    for (op, attribute) in [(BinOp::FAdd, OTHER), (BinOp::FSub, PLACE)] {
        let e = vertex(|f, t| {
            let v = sum(f, t, 0, &WHOLE[..3]);
            let last = term(f, t, 0, attribute, WHOLE[3]);
            fbin(f, t, op, v, last)
        });
        assert_eq!(of(&e), None, "{op:?}");
    }
}

#[test]
fn a_function_that_clips_or_picks_its_viewport_has_none() {
    let whole = vertex(|f, t| sum(f, t, 0, &WHOLE));
    for role in [
        OutputRole::ViewportArrayIndex,
        OutputRole::RenderTargetArrayIndex,
        OutputRole::ClipDistance { array_size: None },
    ] {
        let mut e = whole.clone();
        e.ep.outputs[1].role = role;
        assert_eq!(of(&e), None);
    }
}

/// A point size is told where it is one constant: 1 where the function writes none.
#[test]
fn a_point_size_is_told_where_it_is_constant() {
    let of = |size| {
        let e = sized(size, |f, t| sum(f, t, 0, &WHOLE));
        of(&e).map(|product| product.point_size.map(f32::from_bits))
    };
    assert_eq!(of(Size::None), Some(Some(1.0)));
    assert_eq!(of(Size::Constant(1.0)), Some(Some(1.0)));
    assert_eq!(of(Size::Constant(12.5)), Some(Some(12.5)));
    assert_eq!(of(Size::Computed), Some(None));
}

/// A matrix column whose read is volatile, an attribute that isn't four `float`s, and a function that
/// returns in two places.
#[test]
fn what_only_looks_like_the_product_is_none() {
    let volatile = |volatile| {
        vertex(|f, t| {
            let v = sum(f, t, 0, &WHOLE[..3]);
            let three = f.module().const_int(t.i64t, 3);
            let ptr = f.module().ptr(AddrSpace::Constant);
            let at = InstKind::Gep {
                src_ty: t.v4,
                base: arg(MATRIX),
                indices: [three].into(),
                inbounds: true,
            };
            let mut load = InstKind::load(f.push(ptr, at), Align::from_bytes(16));
            if let InstKind::Load { volatile: is, .. } = &mut load {
                *is = volatile;
            }
            let (column, scale) = (f.push(t.v4, load), splat(f, t, arg(PLACE), 3));
            let last = fbin(f, t, BinOp::FMul, column, scale);
            fbin(f, t, BinOp::FAdd, v, last)
        })
    };
    assert!(of(&volatile(false)).is_some());
    assert_eq!(of(&volatile(true)), None);

    assert!(of(&taking(4, Size::None, |f, t| sum(f, t, 0, &WHOLE))).is_some());
    assert_eq!(
        of(&taking(5, Size::None, |f, t| sum(f, t, 0, &WHOLE))),
        None
    );

    let twice = vertex(|f, t| {
        let bit = f.module().int(1);
        let n = f.push(t.i64t, InstKind::load(arg(MATRIX), Align::from_bytes(8)));
        let zero = f.module().const_int(t.i64t, 0);
        let pred = crate::ir::IntPredicate::Eq;
        let c = f.push(
            bit,
            InstKind::ICmp {
                pred,
                a: n,
                b: zero,
            },
        );
        let (early, late) = (f.block(), f.block());
        f.cond_br(c, early, late);
        f.switch_to(early);
        let none = Value::Const(f.module().constant(t.ret, Const::Undef));
        f.ret(Some(none));
        f.switch_to(late);
        sum(f, t, 0, &WHOLE)
    });
    assert_eq!(of(&twice), None);
}
