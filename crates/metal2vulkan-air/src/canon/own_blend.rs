//! A blend a fragment function makes itself.
//!
//! A function may read the colour its pixel holds (`[[color(n)]]`) only to blend its own over it
//! and return the sum. Where every lane it returns to that colour is `S + K * D`, with `D` the same
//! lane of what it read and neither `S` nor `K` computed from it, [`split`] has it return `S` there
//! and `K` as the colour's second output (`[[color(n), index(1)]]`), and read nothing: a blend of
//! factors one and the second output's colour, added, is then the same sum. The device orders its
//! blends by primitive, as Metal orders the reads.
//!
//! The function is followed from the colour it reads. Each value computed from it is a sum of the
//! same form, whose `S` and `K` are built in its place: of a sum, a difference, a product with or a
//! quotient by a value that is not, a multiply-add, a mix by such a value, a choice, a PHI, a
//! conversion between float widths, and moves of lanes and fields. Anything else computed from the
//! colour (a comparison, a clamp, a store, a branch) leaves the function as it is.
//!
//! A device clamps both `S` and `K` to `[0, 1]` before it blends into an attachment of normalized
//! codes, where the function's sum was clamped alone. Into one [`splits`] takes only what is laid
//! over the colour: a `K` of one minus a coverage, beside any `S`, or the colour as it was. A
//! colour out of `[0, 1]` laid over it is then clamped before the sum and not after it.

use crate::abi::{AbiInt, OutputBinding, OutputRole, ParamRole};
use crate::budget::Meter;
use crate::error::{invariant, Error};
use crate::intrinsics::{AirIntrinsic, LlvmFloatOp, LlvmIntrinsic, Math, MathFn};
use crate::ir::{BinOp, Body, Callee, CastOp, Const, Constant, FastMath, Idx, Inst, InstId};
use crate::ir::{InstKind, IntFlags, Module, ModuleParts, Type, TypeId, Value};

use super::rewrite::{expand, Becomes, Renamed};
use super::Entry;

/// The most lanes a colour has.
const LANES: usize = 4;

/// Of each lane of a value (its one, of a scalar), the lane of the read colour it is a sum over;
/// `None` for one computed from none.
type Over = [Option<u8>; LANES];

/// Where the function reads the colour and where it returns to it.
struct Places {
    /// The LLVM parameter that holds the colour.
    param: u32,
    /// The returned struct's field, and whether the function returns a struct.
    field: u32,
}

/// Whether [`split`] takes `e`: it reads colour `color`, of an attachment of `normalized` codes or of
/// floats, for a blend of its own alone (the module docs).
pub fn splits(e: &Entry, color: u32, normalized: bool, m: &mut Meter) -> Result<bool, Error> {
    match places(e, color) {
        Some(at) => Ok(followed(e, &at, m)?.is_some_and(|over| !normalized || laid(e, &at, &over))),
        None => Ok(false),
    }
}

/// `e`, which [`splits`] takes, with its blend over colour `color` made the device's (the module
/// docs).
pub fn split(mut e: Entry, color: u32, m: &mut Meter) -> Result<Entry, Error> {
    let at = places(&e, color).ok_or_else(|| invariant("no blend of its own"))?;
    let over = followed(&e, &at, m)?.ok_or_else(|| invariant("no blend of its own"))?;
    let mut parts = e.module.into_parts();
    let body = (parts.funcs.get(e.func).and_then(|f| f.body.clone()))
        .ok_or_else(|| invariant("the entry has no body"))?;
    let params = super::rewrite::entry_params(&parts, e.func)?.to_vec();
    let (ret, fields) = returned(&mut parts, (e.func, at.field), m)?;
    let mut cx = Cx {
        parts: &mut parts,
        body: &body,
        params: &params,
        at: &at,
        over: &over,
        factor: vec![None; body.insts.len()],
        ret,
        fields,
    };
    let out = expand(&body, &mut cx, emit, m)?;
    drop(body);
    (parts.funcs.get_mut(e.func))
        .ok_or_else(|| invariant("entry out of range"))?
        .set_body(out, m);
    e.module = Module::new(parts, m)?;
    let first = (e.ep.outputs.iter())
        .find(|o| writes(o) == Some((color, 0)))
        .cloned()
        .ok_or_else(|| invariant("the colour's output"))?;
    e.ep.outputs.push(OutputBinding {
        field: ret.second,
        role: OutputRole::RenderTarget {
            attachment: AbiInt::Const(color),
            index: 1,
            raster_order_group: None,
        },
        ..first
    });
    e.ep.params.retain(|p| p.param != at.param);
    Ok(e)
}

/// The colour and the dual-source index `o` writes.
fn writes(o: &OutputBinding) -> Option<(u32, u32)> {
    match o.role {
        OutputRole::RenderTarget {
            attachment: AbiInt::Const(a),
            index,
            ..
        } => Some((a, index)),
        _ => None,
    }
}

/// Where `e` reads and writes `color`, if that is the one colour it reads and it writes no second
/// output for it. What it writes to others stays, as a pipeline that takes the blend attaches none.
fn places(e: &Entry, color: u32) -> Option<Places> {
    let mut read = e.ep.params.iter().filter_map(|p| match p.role {
        ParamRole::ColorInput {
            index: AbiInt::Const(c),
            ..
        } => Some((c, p.param)),
        ParamRole::ColorInput { .. } => Some((u32::MAX, p.param)),
        _ => None,
    });
    let mut written = (e.ep.outputs.iter())
        .filter_map(|o| writes(o).map(|(to, index)| (to, index, o.field)))
        .filter(|&(to, ..)| to == color);
    match (read.next(), read.next(), written.next(), written.next()) {
        (Some((r, param)), None, Some((_, 0, field)), None) if r == color => {
            Some(Places { param, field })
        }
        _ => None,
    }
}

/// Of each instruction of `e` computed from the colour, the lanes it is a sum over (of a struct, of
/// its field that is returned to the colour); `None` where the function does anything else with it.
fn followed(e: &Entry, at: &Places, m: &mut Meter) -> Result<Option<Vec<Option<Over>>>, Error> {
    let Some(body) = e.module.func(e.func).and_then(|f| f.body.as_ref()) else {
        return Ok(None);
    };
    let of = Of { e, at };
    let mut over: Vec<Option<Over>> = vec![None; body.insts.len()];
    // Whether an instruction reads the colour at all, through back edges too.
    let mut reads = vec![false; body.insts.len()];
    loop {
        let mut more = false;
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let mut any = false;
            inst.kind.for_each_value(|v| {
                any |= match v {
                    Value::Arg(a) => a.raw() == at.param,
                    Value::Inst(o) => reads.get(o.index()).copied().unwrap_or(false),
                    Value::Const(_) => false,
                };
            });
            if let Some(r) = reads.get_mut(i.index()).filter(|r| any && !**r) {
                (*r, more) = (true, true);
            }
        }
        if !more {
            break;
        }
    }
    if !reads.contains(&true) {
        return Ok(None);
    }
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        if !reads.get(i.index()).copied().unwrap_or(false) {
            continue;
        }
        // One read ahead of its place (round a loop) has no sum yet.
        let mut early = false;
        inst.kind.for_each_value(|v| {
            if let Value::Inst(o) = v {
                let read = reads.get(o.index()).copied().unwrap_or(false);
                early |= read && over.get(o.index()).is_none_or(Option::is_none);
            }
        });
        if early {
            return Ok(None);
        }
        match of.sum(inst, &over) {
            Some(lanes) => {
                if let Some(at) = over.get_mut(i.index()) {
                    *at = Some(lanes);
                }
            }
            None => return Ok(None),
        }
    }
    Ok(Some(over))
}

/// Whether each value of `e` that is computed from the colour, and so what it returns, is something
/// laid over it: `S + (1 - x) * D`, or the colour itself, each lane its own.
fn laid(e: &Entry, at: &Places, over: &[Option<Over>]) -> bool {
    let Some(body) = e.module.func(e.func).and_then(|f| f.body.as_ref()) else {
        return false;
    };
    let of = Of { e, at };
    let one = |v: Value| match v {
        Value::Const(c) => of.is_one(c),
        _ => false,
    };
    // Whether a value is one minus another, in every lane.
    let complement = |v: Value| {
        let mut v = v;
        for _ in 0..8 {
            let Value::Inst(i) = v else { return false };
            v = match body.insts.get(i).map(|i| &i.kind) {
                Some(&InstKind::BinOp {
                    op: BinOp::FSub, a, ..
                }) => return one(a),
                Some(&InstKind::Cast {
                    op: CastOp::FPExt | CastOp::FPTrunc,
                    v,
                }) => v,
                // A splat of a scalar.
                Some(InstKind::ShuffleVector { a, mask, .. })
                    if mask.iter().all(|&l| l == Some(0)) =>
                {
                    *a
                }
                Some(&InstKind::InsertElement { elt, idx, .. }) if of.index(idx) == Some(0) => elt,
                _ => return false,
            };
        }
        false
    };
    let free = |v: Value| of.lanes(v, over) == Over::default();
    let read = |v: Value| matches!(v, Value::Arg(a) if a.raw() == at.param);
    // Whether a value is the colour times one minus another.
    let uncovered = |a: Value, b: Value| read(a) && complement(b) || read(b) && complement(a);
    let product = |v: Value| match v {
        Value::Inst(i) => matches!(
            body.insts.get(i).map(|i| &i.kind),
            Some(&InstKind::BinOp { op: BinOp::FMul, a, b, .. }) if uncovered(a, b)
        ),
        _ => false,
    };
    (body.insts.iter().zip(over))
        .filter(|(_, over)| over.is_some())
        .all(|((_, inst), _)| match &inst.kind {
            InstKind::Freeze(_)
            | InstKind::Cast { .. }
            | InstKind::Select { .. }
            | InstKind::Phi { .. }
            | InstKind::ExtractElement { .. }
            | InstKind::InsertElement { .. }
            | InstKind::ShuffleVector { .. }
            | InstKind::InsertValue { .. }
            | InstKind::Ret(_) => true,
            &InstKind::BinOp { op, a, b, .. } => match op {
                BinOp::FMul => uncovered(a, b),
                BinOp::FAdd => product(a) && free(b) || product(b) && free(a),
                _ => false,
            },
            InstKind::Call(call) => match (ternary(&call.callee), call.args.as_ref()) {
                (Some(Ternary::MulAdd), &[a, b, c]) => free(c) && uncovered(a, b),
                (Some(Ternary::Mix), &[a, b, _]) => read(a) && free(b),
                _ => false,
            },
            _ => false,
        })
}

/// The function a value is followed in.
struct Of<'e> {
    e: &'e Entry,
    at: &'e Places,
}

/// The two operands of a multiply-add's product and the one it adds, or a mix's.
#[derive(Clone, Copy)]
enum Ternary {
    /// `a * b + c`.
    MulAdd,
    /// `a + (b - a) * c`.
    Mix,
}

/// What `callee` computes of three operands.
fn ternary(callee: &Callee) -> Option<Ternary> {
    match callee {
        Callee::Llvm {
            op:
                LlvmIntrinsic::Float {
                    op: LlvmFloatOp::FMulAdd | LlvmFloatOp::Fma,
                    ..
                },
            ..
        } => Some(Ternary::MulAdd),
        Callee::Air {
            op: AirIntrinsic::Math(Math { f: MathFn::Fma, .. }),
            ..
        } => Some(Ternary::MulAdd),
        Callee::Air {
            op: AirIntrinsic::Math(Math { f: MathFn::Mix, .. }),
            ..
        } => Some(Ternary::Mix),
        _ => None,
    }
}

impl Of<'_> {
    fn lanes(&self, v: Value, over: &[Option<Over>]) -> Over {
        match v {
            Value::Arg(a) if a.raw() == self.at.param => {
                let n = (self.e.module.value_ty(self.e.func, v))
                    .and_then(|t| self.e.module.types().lanes(t))
                    .unwrap_or(1);
                std::array::from_fn(|i| (i < n as usize).then_some(i as u8))
            }
            Value::Inst(i) => (over.get(i.index()).copied().flatten()).unwrap_or_default(),
            _ => Over::default(),
        }
    }

    /// Whether constant `c` is one, in every lane.
    fn is_one(&self, c: crate::ir::ConstId) -> bool {
        let consts = self.e.module.consts();
        match consts.get(c) {
            Some(Constant {
                value: Const::Aggregate(lanes),
                ..
            }) => lanes.iter().all(|&l| self.is_one(l)),
            Some(&Constant {
                ty,
                value: Const::Float(bits),
            }) => Some(bits) == self.e.module.types().get(ty).and_then(one_bits),
            _ => false,
        }
    }

    fn index(&self, v: Value) -> Option<usize> {
        let Value::Const(c) = v else { return None };
        match self.e.module.consts().get(c)?.value {
            Const::Int(n) => usize::try_from(n).ok().filter(|&n| n < LANES),
            Const::Null => Some(0),
            _ => None,
        }
    }

    /// The lanes the value of `inst` is a sum over, `None` where it is no such sum.
    fn sum(&self, inst: &Inst, over: &[Option<Over>]) -> Option<Over> {
        let lanes = |v: Value| self.lanes(v, over);
        let free = |v: Value| lanes(v) == Over::default();
        // Of a sum of two: each lane over one lane of the colour at most.
        let both = |a: Over, b: Over| -> Option<Over> {
            let mut out = Over::default();
            for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
                *o = match (a, b) {
                    (Some(a), Some(b)) if a != b => return None,
                    (a, b) => a.or(b),
                };
            }
            Some(out)
        };
        let product = |a: Value, b: Value| match (free(a), free(b)) {
            (_, true) => Some(lanes(a)),
            (true, _) => Some(lanes(b)),
            _ => None,
        };
        match &inst.kind {
            InstKind::FNeg { v, .. } | InstKind::Freeze(v) => Some(lanes(*v)),
            InstKind::Cast {
                op: CastOp::FPExt | CastOp::FPTrunc,
                v,
            } => Some(lanes(*v)),
            InstKind::BinOp { op, a, b, .. } => match op {
                BinOp::FAdd | BinOp::FSub => both(lanes(*a), lanes(*b)),
                BinOp::FMul => product(*a, *b),
                BinOp::FDiv if free(*b) => Some(lanes(*a)),
                _ => None,
            },
            InstKind::Select { c, t, f, .. } if free(*c) => both(lanes(*t), lanes(*f)),
            InstKind::Phi { incoming, .. } => {
                (incoming.iter()).try_fold(Over::default(), |sum, &(v, _)| both(sum, lanes(v)))
            }
            InstKind::ExtractElement { vec, idx } => {
                let lane = *lanes(*vec).get(self.index(*idx)?)?;
                Some([lane, None, None, None])
            }
            InstKind::InsertElement { vec, elt, idx } => {
                let mut out = lanes(*vec);
                *out.get_mut(self.index(*idx)?)? = *lanes(*elt).first()?;
                Some(out)
            }
            InstKind::ShuffleVector { a, b, mask } if mask.len() <= LANES => {
                let n = (self.e.module.value_ty(self.e.func, *a))
                    .and_then(|t| self.e.module.types().lanes(t))? as usize;
                let (a, b) = (lanes(*a), lanes(*b));
                let mut out = Over::default();
                for (o, from) in out.iter_mut().zip(mask.iter()) {
                    *o = match from.map(|f| f as usize) {
                        None => None,
                        Some(f) if f < n => *a.get(f)?,
                        Some(f) => *b.get(f - n)?,
                    };
                }
                Some(out)
            }
            InstKind::InsertValue { agg, val, indices } => match indices.as_ref() {
                [f] if *f == self.at.field => Some(lanes(*val)),
                [f, ..] if *f != self.at.field && free(*val) => Some(lanes(*agg)),
                _ => None,
            },
            InstKind::Call(call) => match (ternary(&call.callee)?, call.args.as_ref()) {
                (Ternary::MulAdd, [a, b, c]) => both(product(*a, *b)?, lanes(*c)),
                (Ternary::Mix, [a, b, c]) if free(*c) => both(lanes(*a), lanes(*b)),
                _ => None,
            },
            // What it returns to the colour: each lane over its own.
            InstKind::Ret(Some(v)) => (lanes(*v).iter().enumerate())
                .all(|(i, o)| o.is_none_or(|o| usize::from(o) == i))
                .then(Over::default),
            _ => None,
        }
    }
}

/// What the function returns once it returns the factor too.
#[derive(Clone, Copy)]
struct Returned {
    /// The struct.
    ty: TypeId,
    /// The factor's field and type.
    second: u32,
    color: TypeId,
    /// The fields the function returned in a struct before, 0 for a colour it returned alone.
    fields: u32,
}

/// Gives function `func` of `parts` a return type with a field more, of its colour's type.
fn returned(
    parts: &mut ModuleParts,
    (func, field): (crate::ir::FuncId, u32),
    m: &mut Meter,
) -> Result<(Returned, Vec<TypeId>), Error> {
    let f = (parts.funcs.get(func)).ok_or_else(|| invariant("entry out of range"))?;
    let Some(Type::Function {
        ret,
        params,
        vararg,
    }) = parts.types.get(f.ty).cloned()
    else {
        return Err(invariant("the entry's type is not a function"));
    };
    let (mut fields, own) = match parts.types.get(ret) {
        Some(Type::Struct { fields, .. }) => (fields.to_vec(), fields.to_vec()),
        _ => (vec![ret], Vec::new()),
    };
    let color = *(fields.get(field as usize)).ok_or_else(|| invariant("no output"))?;
    let second = u32::try_from(fields.len()).map_err(|_| invariant("output fields"))?;
    fields.push(color);
    let ty = parts.types.intern(
        Type::Struct {
            fields: fields.into(),
            packed: false,
            name: None,
        },
        m,
    )?;
    let fty = parts.types.intern(
        Type::Function {
            ret: ty,
            params,
            vararg,
        },
        m,
    )?;
    (parts.funcs.get_mut(func))
        .ok_or_else(|| invariant("entry out of range"))?
        .ty = fty;
    let returned = Returned {
        ty,
        second,
        color,
        fields: own.len() as u32,
    };
    Ok((returned, own))
}

/// What [`emit`] builds with.
struct Cx<'a> {
    parts: &'a mut ModuleParts,
    body: &'a Body,
    params: &'a [TypeId],
    at: &'a Places,
    over: &'a [Option<Over>],
    /// Each old instruction's factor `K` in the new body, a colour's vector for a struct.
    factor: Vec<Option<Value>>,
    ret: Returned,
    /// The types of the fields the function returned in a struct before.
    fields: Vec<TypeId>,
}

impl Cx<'_> {
    fn constant(&mut self, ty: TypeId, value: Const, m: &mut Meter) -> Result<Value, Error> {
        let c = self.parts.consts.intern(Constant { ty, value }, m)?;
        Ok(Value::Const(c))
    }

    fn zero(&mut self, ty: TypeId, m: &mut Meter) -> Result<Value, Error> {
        self.constant(ty, Const::Null, m)
    }

    /// One, in every lane of `ty`.
    fn one(&mut self, ty: TypeId, m: &mut Meter) -> Result<Value, Error> {
        let scalar = self.parts.types.scalar(ty);
        let bits = (self.parts.types.get(scalar).and_then(one_bits))
            .ok_or_else(|| invariant("a colour that is no float"))?;
        let one = (self.parts.consts).intern(
            Constant {
                ty: scalar,
                value: Const::Float(bits),
            },
            m,
        )?;
        match self.parts.types.get(ty) {
            Some(Type::Vector { len, .. }) => {
                let lanes = vec![one; *len as usize].into_boxed_slice();
                self.constant(ty, Const::Aggregate(lanes), m)
            }
            _ => Ok(Value::Const(one)),
        }
    }

    /// The type of the factor of a value of type `ty`: its own, and the colour's of a struct.
    fn color_of(&self, ty: TypeId) -> TypeId {
        match self.parts.types.get(ty) {
            Some(Type::Struct { .. }) => self.ret.color,
            _ => ty,
        }
    }

    fn is_null(&self, v: Value) -> bool {
        matches!(v, Value::Const(c) if self.parts.consts.get(c).is_some_and(|c| c.value == Const::Null))
    }

    fn read(&self, v: Value) -> bool {
        matches!(v, Value::Arg(a) if a.raw() == self.at.param)
    }

    /// The type of old operand `v`.
    fn ty(&self, v: Value) -> Result<TypeId, Error> {
        let ty = match v {
            Value::Arg(a) => self.params.get(a.index()).copied(),
            Value::Const(c) => self.parts.consts.ty(c),
            Value::Inst(i) => self.body.insts.get(i).map(|i| i.ty),
        };
        ty.ok_or_else(|| invariant("the type of an operand"))
    }

    /// `S` of old operand `v`.
    fn rest(&mut self, v: Value, to: &Renamed, m: &mut Meter) -> Result<Value, Error> {
        match self.read(v) {
            true => {
                let ty = self.ty(v)?;
                self.zero(ty, m)
            }
            false => Ok(to.value(v)),
        }
    }

    /// `K` of old operand `v`, `None` for zero.
    fn factor(&mut self, v: Value, m: &mut Meter) -> Result<Option<Value>, Error> {
        match v {
            v if self.read(v) => {
                let ty = self.ty(v)?;
                self.one(ty, m).map(Some)
            }
            // One that is over none of the colour's lanes weighs what it is multiplied by, and is
            // weighed by nothing itself.
            Value::Inst(i) if self.over.get(i.index()) == Some(&Some(Over::default())) => Ok(None),
            Value::Inst(i) => Ok(self.factor.get(i.index()).copied().flatten()),
            _ => Ok(None),
        }
    }

    /// `K` of old operand `v`, in a value of type `ty`.
    fn factor_in(&mut self, v: Value, ty: TypeId, m: &mut Meter) -> Result<Value, Error> {
        match self.factor(v, m)? {
            Some(k) => Ok(k),
            None => self.zero(ty, m),
        }
    }

    /// `k * by`, `by` itself where `k` is one.
    fn times(
        &mut self,
        out: &mut Body,
        (ty, fmf): (TypeId, FastMath),
        (k, by): (Value, Value),
        m: &mut Meter,
    ) -> Result<Value, Error> {
        match k == self.one(ty, m)? {
            true => Ok(by),
            false => push(out, ty, bin(BinOp::FMul, k, by, fmf), m),
        }
    }
}

/// The bits of one in the float type `ty`.
fn one_bits(ty: &Type) -> Option<u64> {
    match ty {
        Type::Half => Some(0x3C00),
        Type::Float => Some(0x3F80_0000),
        Type::Double => Some(0x3FF0_0000_0000_0000),
        _ => None,
    }
}

/// Appends `kind` to `out`.
fn push(out: &mut Body, ty: TypeId, kind: InstKind, m: &mut Meter) -> Result<Value, Error> {
    out.push_inst(Inst { ty, kind }, m).map(Value::Inst)
}

fn bin(op: BinOp, a: Value, b: Value, fmf: FastMath) -> InstKind {
    InstKind::BinOp {
        op,
        flags: IntFlags::default(),
        fmf,
        a,
        b,
    }
}

/// Builds what old instruction `i` becomes: `S` in its place and `K` beside it (the module docs).
fn emit(
    cx: &mut Cx<'_>,
    out: &mut Body,
    (i, inst): (InstId, &Inst),
    to: &Renamed,
    m: &mut Meter,
) -> Result<Becomes, Error> {
    if let InstKind::Ret(Some(v)) = inst.kind {
        return returns(cx, out, v, to, m);
    }
    if cx.over.get(i.index()).copied().flatten().is_none() {
        return Ok(Becomes::Itself);
    }
    let ty = inst.ty;
    // `S`, and `K` where it is not zero.
    let (rest, factor) = match &inst.kind {
        InstKind::FNeg { v, fmf } => {
            let (s, k) = (cx.rest(*v, to, m)?, cx.factor(*v, m)?);
            let mut neg = |x| push(out, ty, InstKind::FNeg { v: x, fmf: *fmf }, m);
            let k = k.map(&mut neg).transpose()?;
            (if cx.is_null(s) { s } else { neg(s)? }, k)
        }
        InstKind::Freeze(v) => {
            let (s, k) = (cx.rest(*v, to, m)?, cx.factor(*v, m)?);
            let mut hold = |x| push(out, ty, InstKind::Freeze(x), m);
            (hold(s)?, k.map(hold).transpose()?)
        }
        InstKind::Cast { op, v } => {
            let (s, k) = (cx.rest(*v, to, m)?, cx.factor(*v, m)?);
            let from = cx.ty(*v)?;
            let one = cx.one(from, m)?;
            let k = match k {
                Some(k) if k == one => Some(cx.one(ty, m)?),
                Some(k) => Some(push(out, ty, InstKind::Cast { op: *op, v: k }, m)?),
                None => None,
            };
            let s = match cx.is_null(s) {
                true => cx.zero(ty, m)?,
                false => push(out, ty, InstKind::Cast { op: *op, v: s }, m)?,
            };
            (s, k)
        }
        InstKind::BinOp { op, a, b, fmf, .. } => {
            let (sa, sb) = (cx.rest(*a, to, m)?, cx.rest(*b, to, m)?);
            let (ka, kb) = (cx.factor(*a, m)?, cx.factor(*b, m)?);
            let of = |a, b| bin(*op, a, b, *fmf);
            match op {
                BinOp::FAdd | BinOp::FSub => {
                    let mut sum = |a: Option<Value>, b: Option<Value>| match (a, b) {
                        (Some(a), Some(b)) => push(out, ty, of(a, b), m).map(Some),
                        (None, Some(b)) if *op == BinOp::FSub => {
                            push(out, ty, InstKind::FNeg { v: b, fmf: *fmf }, m).map(Some)
                        }
                        (a, b) => Ok(a.or(b)),
                    };
                    let k = sum(ka, kb)?;
                    let s = sum(
                        (!cx.is_null(sa)).then_some(sa),
                        (!cx.is_null(sb)).then_some(sb),
                    )?;
                    (s.map_or_else(|| cx.zero(ty, m), Ok)?, k)
                }
                BinOp::FMul => {
                    let k = match (ka, kb) {
                        (Some(k), _) => Some(cx.times(out, (ty, *fmf), (k, sb), m)?),
                        (_, Some(k)) => Some(cx.times(out, (ty, *fmf), (k, sa), m)?),
                        _ => None,
                    };
                    match cx.is_null(sa) || cx.is_null(sb) {
                        true => (cx.zero(ty, m)?, k),
                        false => (push(out, ty, of(sa, sb), m)?, k),
                    }
                }
                _ => {
                    let k = ka.map(|k| push(out, ty, of(k, sb), m)).transpose()?;
                    match cx.is_null(sa) {
                        true => (sa, k),
                        false => (push(out, ty, of(sa, sb), m)?, k),
                    }
                }
            }
        }
        InstKind::Select { c, t, f, fmf } => {
            let c = to.value(*c);
            let of = |t, f| InstKind::Select { c, t, f, fmf: *fmf };
            let k = cx.color_of(ty);
            let (kt, kf) = (cx.factor_in(*t, k, m)?, cx.factor_in(*f, k, m)?);
            let k = push(out, k, of(kt, kf), m)?;
            let (st, sf) = (cx.rest(*t, to, m)?, cx.rest(*f, to, m)?);
            (push(out, ty, of(st, sf), m)?, Some(k))
        }
        InstKind::Phi { incoming, fmf } => {
            let k = cx.color_of(ty);
            let (mut rests, mut factors) = (Vec::new(), Vec::new());
            for &(v, from) in incoming.iter() {
                rests.push((cx.rest(v, to, m)?, from));
                factors.push((cx.factor_in(v, k, m)?, from));
            }
            let of = |incoming: Vec<_>| InstKind::Phi {
                incoming: incoming.into(),
                fmf: *fmf,
            };
            let k = push(out, k, of(factors), m)?;
            (push(out, ty, of(rests), m)?, Some(k))
        }
        InstKind::ExtractElement { vec, idx } => {
            let idx = *idx;
            let of = |vec| InstKind::ExtractElement { vec, idx };
            let k = (cx.factor(*vec, m)?).map(|k| push(out, ty, of(k), m));
            let (s, k) = (cx.rest(*vec, to, m)?, k.transpose()?);
            match cx.is_null(s) {
                true => (cx.zero(ty, m)?, k),
                false => (push(out, ty, of(s), m)?, k),
            }
        }
        InstKind::InsertElement { vec, elt, idx } => {
            let idx = *idx;
            let of = |vec, elt| InstKind::InsertElement { vec, elt, idx };
            let lane = cx.ty(*elt)?;
            let (kv, ke) = (cx.factor_in(*vec, ty, m)?, cx.factor_in(*elt, lane, m)?);
            let k = push(out, ty, of(kv, ke), m)?;
            let (sv, se) = (cx.rest(*vec, to, m)?, cx.rest(*elt, to, m)?);
            (push(out, ty, of(sv, se), m)?, Some(k))
        }
        InstKind::ShuffleVector { a, b, mask } => {
            let of = |a, b| InstKind::ShuffleVector {
                a,
                b,
                mask: mask.clone(),
            };
            let from = cx.ty(*a)?;
            let (ka, kb) = (cx.factor_in(*a, from, m)?, cx.factor_in(*b, from, m)?);
            let k = push(out, ty, of(ka, kb), m)?;
            let (sa, sb) = (cx.rest(*a, to, m)?, cx.rest(*b, to, m)?);
            (push(out, ty, of(sa, sb), m)?, Some(k))
        }
        InstKind::InsertValue { agg, val, indices } => {
            let k = match indices.as_ref() {
                [f] if *f == cx.at.field => cx.factor(*val, m)?,
                _ => cx.factor(*agg, m)?,
            };
            let kind = InstKind::InsertValue {
                agg: cx.rest(*agg, to, m)?,
                val: cx.rest(*val, to, m)?,
                indices: indices.clone(),
            };
            (push(out, ty, kind, m)?, k)
        }
        InstKind::Call(call) => {
            let (Some(what), &[a, b, c]) = (ternary(&call.callee), call.args.as_ref()) else {
                return Err(invariant("a call that is not followed"));
            };
            let of = |args: [Value; 3]| {
                let mut call = call.clone();
                call.args = args.into();
                InstKind::Call(call)
            };
            let s = [cx.rest(a, to, m)?, cx.rest(b, to, m)?, cx.rest(c, to, m)?];
            let (ka, kb) = (cx.factor(a, m)?, cx.factor(b, m)?);
            match what {
                Ternary::Mix => {
                    let zero = cx.zero(ty, m)?;
                    let k = of([ka.unwrap_or(zero), kb.unwrap_or(zero), s[2]]);
                    let k = push(out, ty, k, m)?;
                    (push(out, ty, of(s), m)?, Some(k))
                }
                Ternary::MulAdd => {
                    let how = (ty, call.fmf);
                    let k = match (ka, kb) {
                        (Some(k), _) => Some(cx.times(out, how, (k, s[1]), m)?),
                        (_, Some(k)) => Some(cx.times(out, how, (k, s[0]), m)?),
                        _ => None,
                    };
                    let k = match (k, cx.factor(c, m)?) {
                        (Some(k), Some(c)) => {
                            Some(push(out, ty, bin(BinOp::FAdd, k, c, call.fmf), m)?)
                        }
                        (k, c) => k.or(c),
                    };
                    match cx.is_null(s[0]) || cx.is_null(s[1]) {
                        true => (s[2], k),
                        false => (push(out, ty, of(s), m)?, k),
                    }
                }
            }
        }
        _ => return Err(invariant("an instruction that is not followed")),
    };
    if let Some(slot) = cx.factor.get_mut(i.index()) {
        *slot = factor;
    }
    Ok(Becomes::Value(rest))
}

/// The return of old value `v`: its `S` in the fields it had, and its `K` in the one after them.
fn returns(
    cx: &mut Cx<'_>,
    out: &mut Body,
    v: Value,
    to: &Renamed,
    m: &mut Meter,
) -> Result<Becomes, Error> {
    let Returned {
        ty,
        second,
        color,
        fields,
    } = cx.ret;
    let (s, k) = (cx.rest(v, to, m)?, cx.factor_in(v, color, m)?);
    let mut all = cx.constant(ty, Const::Undef, m)?;
    let mut put = |val: Value, at: u32, out: &mut Body, m: &mut Meter| {
        let kind = InstKind::InsertValue {
            agg: all,
            val,
            indices: [at].into(),
        };
        all = push(out, ty, kind, m)?;
        Ok::<(), Error>(())
    };
    match fields {
        0 => put(s, 0, out, m)?,
        _ => {
            let own = cx.fields.clone();
            for (at, field) in (0..fields).zip(own) {
                let kind = InstKind::ExtractValue {
                    agg: s,
                    indices: [at].into(),
                };
                let val = push(out, field, kind, m)?;
                put(val, at, out, m)?;
            }
        }
    }
    put(k, second, out, m)?;
    let void = cx.parts.types.intern(Type::Void, m)?;
    push(out, void, InstKind::Ret(Some(all)), m)?;
    Ok(Becomes::Nothing)
}
