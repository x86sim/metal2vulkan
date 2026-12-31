//! A fragment function's own blend over the colour it reads (`canon::own_blend`): run before and
//! after, what it returns first plus the colour times what it returns second is what it returned.

use super::*;
use crate::abi::{OutputBinding, OutputRole};
use crate::canon::own_blend::{split, splits};
use crate::intrinsics::{Math, MathFn};
use crate::ir::{BlockId, Callee, Constant, Idx, InstKind};

/// The parameters of the functions here: the colour read, one to lay over it, a coverage, a
/// condition.
const READ: u32 = 0;
const OVER: u32 = 1;
const COVERAGE: u32 = 2;
const WHICH: u32 = 3;

struct Types {
    float: TypeId,
    color: TypeId,
    i32t: TypeId,
}

/// `fragment float4 k(float4 read [[color(0)]], float4 over, float coverage, bool which)`, whose
/// `body` answers the colour returned, its block current at the end.
fn entry(body: impl FnOnce(&mut FunctionBuilder<'_>, &Types) -> Value) -> Entry {
    entry_of(false, body)
}

/// [`entry`], or one that returns a colour for attachment 4 beside it where `two`.
fn entry_of(two: bool, body: impl FnOnce(&mut FunctionBuilder<'_>, &Types) -> Value) -> Entry {
    let mut m = ModuleBuilder::new();
    let float = m.float();
    let t = Types {
        float,
        color: m.vector(float, 4),
        i32t: m.int(32),
    };
    let i1 = m.int(1);
    let ret = match two {
        true => m.struct_ty(&[t.color, t.color]),
        false => t.color,
    };
    let fty = m.fn_ty(ret, &[t.color, t.color, t.float, i1]);
    let mut f = m.define("k", fty);
    let v = body(&mut f, &t);
    f.ret(Some(v));
    let k = f.finish();
    let module = m.finish().unwrap();
    let read = ParamRole::ColorInput {
        index: AbiInt::Const(0),
        raster_order_group: None,
    };
    let mut ep = kernel(k, vec![binding(READ, read)]);
    ep.stage = Stage::Fragment {
        early_fragment_tests: false,
    };
    let output = |(field, attachment)| OutputBinding {
        field,
        role: OutputRole::RenderTarget {
            attachment: AbiInt::Const(attachment),
            index: 0,
            raster_order_group: None,
        },
        shared: false,
        predicate: None,
        ty: ArgTypeInfo::default(),
        name: None,
    };
    let fields: &[(u32, u32)] = if two { &[(0, 0), (1, 4)] } else { &[(0, 0)] };
    ep.outputs = fields.iter().copied().map(output).collect();
    let abi = abi(vec![ep], Vec::new());
    let mut e = specialize(module, &abi, &request(&[]), &mut meter()).unwrap();
    e.ep.params.retain(|p| p.param == READ);
    e
}

fn fbin(f: &mut FunctionBuilder<'_>, ty: TypeId, op: BinOp, a: Value, b: Value) -> Value {
    let kind = InstKind::BinOp {
        op,
        flags: Default::default(),
        fmf: FastMath::default(),
        a,
        b,
    };
    f.push(ty, kind)
}

fn float(f: &mut FunctionBuilder<'_>, t: &Types, v: f32) -> Value {
    let c = (f.module()).constant(t.float, Const::Float(u64::from(v.to_bits())));
    Value::Const(c)
}

/// `v` in every lane.
fn splat(f: &mut FunctionBuilder<'_>, t: &Types, v: Value) -> Value {
    let poison = Value::Const(f.module().constant(t.color, Const::Poison));
    let zero = f.module().const_int(t.i32t, 0);
    let one = f.push(
        t.color,
        InstKind::InsertElement {
            vec: poison,
            elt: v,
            idx: zero,
        },
    );
    shuffle(f, t, one, poison, [0; 4])
}

fn shuffle(f: &mut FunctionBuilder<'_>, t: &Types, a: Value, b: Value, lanes: [u32; 4]) -> Value {
    let mask = lanes.map(Some).into();
    f.push(t.color, InstKind::ShuffleVector { a, b, mask })
}

/// `1 - coverage` in every lane.
fn uncovered(f: &mut FunctionBuilder<'_>, t: &Types) -> Value {
    let one = float(f, t, 1.0);
    let v = fbin(f, t.float, BinOp::FSub, one, arg(COVERAGE));
    splat(f, t, v)
}

/// `a * b + c`.
fn muladd(f: &mut FunctionBuilder<'_>, t: &Types, [a, b, c]: [Value; 3]) -> Value {
    let ty = t.color;
    air_call(f, "air.fma.v4f32", ty, &[ty; 3], &[a, b, c])
}

/// A value of a run: the lanes of a number or vector, or a struct's fields.
#[derive(Clone, Debug)]
enum Ran {
    Lanes(Vec<f32>),
    Fields(Vec<Ran>),
}

impl Ran {
    fn lanes(&self) -> &[f32] {
        match self {
            Ran::Lanes(l) => l,
            Ran::Fields(_) => panic!("a struct"),
        }
    }
}

/// What `e` returns of a colour `read` with `over` laid over it by `coverage`, `which` way.
fn run(e: &Entry, read: [f32; 4], over: [f32; 4], coverage: f32, which: bool) -> Ran {
    let body = e.module.func(e.func).unwrap().body.as_ref().unwrap();
    let mut ran: BTreeMap<InstId, Ran> = BTreeMap::new();
    let consts = e.module.consts();
    fn constant(e: &Entry, c: &Constant) -> Ran {
        let lanes = e.module.types().lanes(c.ty).unwrap_or(1) as usize;
        match &c.value {
            Const::Float(bits) => Ran::Lanes(vec![f32::from_bits(*bits as u32)]),
            Const::Aggregate(of) => Ran::Lanes(
                (of.iter())
                    .map(|&c| constant(e, e.module.consts().get(c).unwrap()).lanes()[0])
                    .collect(),
            ),
            Const::Null => Ran::Lanes(vec![0.0; lanes]),
            _ if matches!(e.module.types().get(c.ty), Some(Type::Struct { .. })) => {
                Ran::Fields(vec![Ran::Lanes(Vec::new()); 3])
            }
            _ => Ran::Lanes(vec![f32::NAN; lanes]),
        }
    }
    let (mut at, mut from) = (BlockId::new(0), BlockId::new(0));
    loop {
        let mut next = None;
        for (i, inst) in body.block_insts(at) {
            let value = |v: Value| match v {
                Value::Arg(a) => Ran::Lanes(match a.raw() {
                    READ => read.to_vec(),
                    OVER => over.to_vec(),
                    COVERAGE => vec![coverage],
                    _ => vec![f32::from(u8::from(which))],
                }),
                Value::Const(c) => constant(e, consts.get(c).unwrap()),
                Value::Inst(i) => ran[&i].clone(),
            };
            let index = |v: Value| match v {
                Value::Const(c) => match consts.get(c).unwrap().value {
                    Const::Int(n) => n as usize,
                    _ => 0,
                },
                _ => panic!("an index of the run"),
            };
            let each = |vs: &[Value], f: &dyn Fn(&[f32]) -> f32| {
                let vs: Vec<Ran> = vs.iter().map(|&v| value(v)).collect();
                let n = vs[0].lanes().len();
                let lane = |l: usize| f(&vs.iter().map(|v| v.lanes()[l]).collect::<Vec<_>>());
                Ran::Lanes((0..n).map(lane).collect())
            };
            let of = match &inst.kind {
                InstKind::BinOp { op, a, b, .. } => each(&[*a, *b], &|v| match op {
                    BinOp::FAdd => v[0] + v[1],
                    BinOp::FSub => v[0] - v[1],
                    BinOp::FMul => v[0] * v[1],
                    BinOp::FDiv => v[0] / v[1],
                    other => panic!("{other:?}"),
                }),
                InstKind::FNeg { v, .. } => each(&[*v], &|v| -v[0]),
                InstKind::Select { c, t, f, .. } => match value(*c).lanes()[0] == 0.0 {
                    true => value(*f),
                    false => value(*t),
                },
                InstKind::Phi { incoming, .. } => {
                    value(incoming.iter().find(|(_, b)| *b == from).unwrap().0)
                }
                InstKind::ExtractElement { vec, idx } => {
                    Ran::Lanes(vec![value(*vec).lanes()[index(*idx)]])
                }
                InstKind::InsertElement { vec, elt, idx } => {
                    let mut lanes = value(*vec).lanes().to_vec();
                    lanes[index(*idx)] = value(*elt).lanes()[0];
                    Ran::Lanes(lanes)
                }
                InstKind::ShuffleVector { a, b, mask } => {
                    let both = [value(*a).lanes(), value(*b).lanes()].concat();
                    Ran::Lanes(mask.iter().map(|l| both[l.unwrap() as usize]).collect())
                }
                InstKind::ExtractValue { agg, indices } => match value(*agg) {
                    Ran::Fields(fields) => fields[indices[0] as usize].clone(),
                    Ran::Lanes(_) => panic!("no struct"),
                },
                InstKind::InsertValue { agg, val, indices } => {
                    let Ran::Fields(mut fields) = value(*agg) else {
                        panic!("no struct")
                    };
                    fields[indices[0] as usize] = value(*val);
                    Ran::Fields(fields)
                }
                InstKind::Call(call) => match call.callee {
                    Callee::Air {
                        op: AirIntrinsic::Math(Math { f: MathFn::Fma, .. }),
                        ..
                    } => each(&call.args, &|v| v[0] * v[1] + v[2]),
                    Callee::Air { .. } => each(&call.args[..2], &|v| {
                        v[0] + (v[1] - v[0]) * value(call.args[2]).lanes()[0]
                    }),
                    _ => panic!("a call"),
                },
                InstKind::Ret(Some(v)) => return value(*v),
                InstKind::Br { dest, .. } => {
                    next = Some(*dest);
                    continue;
                }
                InstKind::CondBr { c, t, f, .. } => {
                    next = Some(if value(*c).lanes()[0] != 0.0 { *t } else { *f });
                    continue;
                }
                other => panic!("{other:?}"),
            };
            ran.insert(i, of);
        }
        (from, at) = (at, next.expect("a block that ends"));
    }
}

/// Whether [`split`] takes `e` for floats and for normalized codes; and where it does, that the
/// device's blend of what it then returns is what it returned.
fn taken(e: &Entry) -> [bool; 2] {
    let takes = [false, true].map(|n| splits(e, 0, n, &mut meter()).unwrap());
    if takes[0] {
        let own = split(e.clone(), 0, &mut meter()).unwrap();
        assert!(own.ep.params.is_empty(), "it reads no colour");
        let RenderTargets(first, second) = targets(&own);
        for read in [[0.0; 4], [0.25, 0.5, 0.75, 1.0], [2.0, -1.0, 8.0, 0.5]] {
            for (coverage, which) in [(0.0, true), (0.25, false), (1.0, true), (0.75, true)] {
                let over = [0.5, 0.125, 0.0, 0.25];
                let want = run(e, read, over, coverage, which);
                let (want, kept) = match want {
                    Ran::Fields(mut fields) => (fields.remove(0), Some(fields.remove(0))),
                    want => (want, None),
                };
                // The colour is not among what it reads: any stands in for it.
                let Ran::Fields(got) = run(&own, [f32::NAN; 4], over, coverage, which) else {
                    panic!("one output")
                };
                if let Some(kept) = kept {
                    assert_eq!(got[1].lanes(), kept.lanes());
                }
                for lane in 0..4 {
                    let blended = got[first].lanes()[lane] + got[second].lanes()[lane] * read[lane];
                    let want = want.lanes()[lane];
                    assert!((blended - want).abs() < 1e-5, "{blended} for {want}");
                }
            }
        }
    }
    takes
}

/// The fields of colour 0's first and second output.
struct RenderTargets(usize, usize);

fn targets(e: &Entry) -> RenderTargets {
    let field = |of: u32| {
        let is = |o: &&OutputBinding| matches!(o.role, OutputRole::RenderTarget { attachment: AbiInt::Const(0), index, .. } if index == of);
        e.ep.outputs.iter().find(is).unwrap().field as usize
    };
    RenderTargets(field(0), field(1))
}

/// A function that returns more than the colour: each output keeps its field, whether it is computed
/// before the colour or after it, and one computed from the colour read stays the function's.
#[test]
fn other_outputs_stay_in_their_fields() {
    let e = |of_read: bool| {
        entry_of(true, |f, t| {
            let k = uncovered(f, t);
            let v = muladd(f, t, [k, arg(READ), arg(OVER)]);
            let other = match of_read {
                true => fbin(f, t.color, BinOp::FMul, arg(READ), arg(OVER)),
                false => arg(OVER),
            };
            let both = f.module().struct_ty(&[t.color, t.color]);
            let mut agg = Value::Const(f.module().constant(both, Const::Undef));
            for (at, val) in [(1, other), (0, v)] {
                let indices = [at].into();
                agg = f.push(both, InstKind::InsertValue { agg, val, indices });
            }
            agg
        })
    };
    assert_eq!(taken(&e(false)), [true, true]);
    assert_eq!(taken(&e(true)), [false, false]);
}

/// Metal's source over, written as the compositor's shaders write it: a multiply-add that adds the
/// colour laid over, and the colour as it was where the function lays nothing over it.
#[test]
fn a_colour_laid_over_is_the_devices_blend() {
    let e = entry(|f, t| {
        let k = uncovered(f, t);
        muladd(f, t, [k, arg(READ), arg(OVER)])
    });
    assert_eq!(taken(&e), [true, true]);

    // The product and the sum apart.
    let e = entry(|f, t| {
        let k = uncovered(f, t);
        let v = fbin(f, t.color, BinOp::FMul, k, arg(READ));
        fbin(f, t.color, BinOp::FAdd, arg(OVER), v)
    });
    assert_eq!(taken(&e), [true, true]);

    let e = entry(|f, t| {
        let (over, end) = (f.block(), f.block());
        let first = BlockId::new(0);
        f.cond_br(arg(WHICH), over, end);
        f.switch_to(over);
        let k = uncovered(f, t);
        let v = muladd(f, t, [arg(READ), k, arg(OVER)]);
        f.br(end);
        f.switch_to(end);
        let incoming = [(v, over), (arg(READ), first)].into();
        let fmf = FastMath::default();
        f.push(t.color, InstKind::Phi { incoming, fmf })
    });
    assert_eq!(taken(&e), [true, true]);
}

/// Sums whose parts leave `[0, 1]` are the device's into floats alone: it clamps both before it
/// blends into normalized codes.
#[test]
fn other_sums_are_the_devices_into_floats() {
    let sums: [fn(&mut FunctionBuilder<'_>, &Types) -> Value; 5] = [
        // The colour, less another.
        |f, t| fbin(f, t.color, BinOp::FSub, arg(READ), arg(OVER)),
        // Another, less a multiple of the colour.
        |f, t| {
            let v = fbin(f, t.color, BinOp::FMul, arg(READ), arg(OVER));
            fbin(f, t.color, BinOp::FSub, arg(OVER), v)
        },
        // The colour on both sides of a sum.
        |f, t| {
            let v = fbin(f, t.color, BinOp::FMul, arg(OVER), arg(READ));
            fbin(f, t.color, BinOp::FAdd, v, arg(READ))
        },
        |f, t| {
            let v = f.push(
                t.color,
                InstKind::FNeg {
                    v: arg(READ),
                    fmf: FastMath::default(),
                },
            );
            let by = splat(f, t, arg(COVERAGE));
            muladd(f, t, [v, by, arg(OVER)])
        },
        // Its lanes taken apart and put back in their places, one of them left out.
        |f, t| {
            let k = splat(f, t, arg(COVERAGE));
            let v = fbin(f, t.color, BinOp::FMul, arg(READ), k);
            shuffle(f, t, v, arg(OVER), [0, 1, 6, 3])
        },
    ];
    for (n, sum) in sums.into_iter().enumerate() {
        assert_eq!(taken(&entry(sum)), [true, false], "sum {n}");
    }
}

/// A value the function computed from the colour and left none of it in weighs the colour as any
/// other does, on either side of a product.
#[test]
fn a_value_that_kept_nothing_of_the_colour_weighs_it() {
    let kept: fn(&mut FunctionBuilder<'_>, &Types) -> Value =
        |f, t| shuffle(f, t, arg(READ), arg(OVER), [4, 5, 6, 7]);
    let sums: [fn(&mut FunctionBuilder<'_>, &Types, Value) -> Value; 4] = [
        |f, t, v| fbin(f, t.color, BinOp::FMul, v, arg(READ)),
        |f, t, v| fbin(f, t.color, BinOp::FMul, arg(READ), v),
        |f, t, v| muladd(f, t, [v, arg(READ), arg(OVER)]),
        // One lane of the colour written over, read back and spread.
        |f, t, _| {
            let lane = f.module().const_int(t.i32t, 3);
            let vec = f.push(
                t.color,
                InstKind::InsertElement {
                    vec: arg(READ),
                    elt: arg(COVERAGE),
                    idx: lane,
                },
            );
            let a = f.push(t.float, InstKind::ExtractElement { vec, idx: lane });
            let a = splat(f, t, a);
            fbin(f, t.color, BinOp::FMul, a, arg(READ))
        },
    ];
    for (n, sum) in sums.into_iter().enumerate() {
        let e = entry(|f, t| {
            let v = kept(f, t);
            sum(f, t, v)
        });
        assert_eq!(taken(&e), [true, false], "sum {n}");
    }
}

/// What is no sum of the colour's own lanes stays the function's.
#[test]
fn anything_else_stays_the_functions() {
    let others: [fn(&mut FunctionBuilder<'_>, &Types) -> Value; 5] = [
        // The colour times itself.
        |f, t| fbin(f, t.color, BinOp::FMul, arg(READ), arg(READ)),
        |f, t| fbin(f, t.color, BinOp::FDiv, arg(OVER), arg(READ)),
        // Another lane of the colour, and a sum of two.
        |f, t| shuffle(f, t, arg(READ), arg(READ), [2, 1, 0, 3]),
        |f, t| {
            let v = shuffle(f, t, arg(READ), arg(READ), [2, 1, 0, 3]);
            fbin(f, t.color, BinOp::FAdd, v, arg(READ))
        },
        // A coverage that is the colour's own.
        |f, t| {
            let lane = f.module().const_int(t.i32t, 3);
            let kind = InstKind::ExtractElement {
                vec: arg(READ),
                idx: lane,
            };
            let a = f.push(t.float, kind);
            let a = splat(f, t, a);
            muladd(f, t, [a, arg(READ), arg(OVER)])
        },
    ];
    for (n, other) in others.into_iter().enumerate() {
        assert_eq!(taken(&entry(other)), [false, false], "function {n}");
    }
}
