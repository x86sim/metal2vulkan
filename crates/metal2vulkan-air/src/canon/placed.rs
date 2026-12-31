//! Where a vertex function puts its vertices, where that is a matrix times an attribute.
//!
//! [`product`] answers for a function whose `[[position]]` is exactly `m * v`: `m` the sixteen
//! `float`s at one place of a `constant` buffer it binds, by columns, and `v` one attribute of its
//! stage input. The host can then compute where a draw's vertices lie from the bytes the draw
//! reads. It answers for nothing else: neither a position moved or chosen between two, nor one of
//! a function that writes a clip distance, a layer or a viewport.

use crate::abi::{AbiInt, OutputRole, ParamRole, Slot, Stage};
use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{AirIntrinsic, LlvmFloatOp, LlvmIntrinsic, Math, MathFn};
use crate::ir::gep::Step;
use crate::ir::layout::TypeLayouts;
use crate::ir::{AddrSpace, BinOp, Body, Callee, Const, InstKind, Type, Value};

use super::Entry;

/// The position `m * v` of a vertex function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Product {
    /// The `[[buffer(n)]]` that holds `m`.
    pub buffer: u32,
    /// Where `m` begins in it, in bytes from its bind.
    pub offset: u32,
    /// The `[[attribute(n)]]` that is `v`.
    pub attribute: u32,
    /// The bits of the `[[point_size]]` it writes at every vertex, those of 1 where it writes none;
    /// `None` where it computes one.
    pub point_size: Option<u32>,
}

/// The most values looked through from the position on.
const STEPS: usize = 256;

/// What the position of vertex function `e` is the product of, where it is one (the module docs).
pub fn product(e: &Entry, m: &mut Meter) -> Result<Option<Product>, Error> {
    let Stage::Vertex { patch: None } = e.ep.stage else {
        return Ok(None);
    };
    let (mut position, mut size) = (None, None);
    for o in &e.ep.outputs {
        match o.role {
            OutputRole::Position { .. } => position = Some(o.field),
            OutputRole::PointSize => size = Some(o.field),
            OutputRole::VertexOutput(_) => {}
            _ => return Ok(None),
        }
    }
    let body = e.module.func(e.func).and_then(|f| f.body.as_ref());
    let (Some(position), Some(body)) = (position, body) else {
        return Ok(None);
    };
    let mut returned = None;
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        if let InstKind::Ret(v) = inst.kind {
            if returned.replace(v).is_some() {
                return Ok(None);
            }
        }
    }
    let Some(Some(v)) = returned else {
        return Ok(None);
    };
    let layouts = TypeLayouts::new(e.module.data_layout(), e.module.types(), m)?;
    let mut of = Of {
        e,
        body,
        layouts: &layouts,
        left: STEPS,
    };
    let point_size = match size {
        Some(size) => of.field(v, size).and_then(|v| of.constant(v)),
        None => Some(1.0_f32.to_bits()),
    };
    let product = of.field(v, position).and_then(|v| of.product(v));
    Ok(product.map(|product| Product {
        point_size,
        ..product
    }))
}

/// The function a value is followed in.
struct Of<'e> {
    e: &'e Entry,
    body: &'e Body,
    layouts: &'e TypeLayouts,
    left: usize,
}

impl<'e> Of<'e> {
    /// What `v` is, through PHIs of one value, and the instruction that makes it; `None` past
    /// [`STEPS`] and for a PHI of several.
    fn inst(&mut self, mut v: Value) -> Option<(Value, Option<&'e InstKind>)> {
        loop {
            self.left = self.left.checked_sub(1)?;
            let Value::Inst(i) = v else {
                return Some((v, None));
            };
            let kind = &self.body.insts.get(i)?.kind;
            let InstKind::Phi { incoming, .. } = kind else {
                return Some((v, Some(kind)));
            };
            let (first, _) = *incoming.first()?;
            if incoming.iter().any(|&(other, _)| other != first) {
                return None;
            }
            v = first;
        }
    }

    /// Field `at` of the struct `v`, as the insertions that build it put it there.
    fn field(&mut self, mut v: Value, at: u32) -> Option<Value> {
        loop {
            let InstKind::InsertValue { agg, val, indices } = self.inst(v)?.1? else {
                return None;
            };
            match **indices {
                [i] if i == at => return Some(*val),
                [_] => v = *agg,
                _ => return None,
            }
        }
    }

    /// The product `v` is: a sum, in any order, of each column of the matrix times its lane of the
    /// attribute.
    fn product(&mut self, v: Value) -> Option<Product> {
        let mut columns: [Option<Product>; 4] = [None; 4];
        let mut sum = vec![v];
        while let Some(v) = sum.pop() {
            let (a, b) = match self.inst(v)?.1? {
                InstKind::BinOp {
                    op: BinOp::FAdd,
                    a,
                    b,
                    ..
                } => {
                    sum.extend([*a, *b]);
                    continue;
                }
                InstKind::BinOp {
                    op: BinOp::FMul,
                    a,
                    b,
                    ..
                } => (*a, *b),
                InstKind::Call(call) if fuses(&call.callee) => {
                    let &[a, b, c] = call.args.as_ref() else {
                        return None;
                    };
                    sum.push(c);
                    (a, b)
                }
                _ => return None,
            };
            let ((attribute, lane), column) = match self.lane(a) {
                Some(lane) => (lane, b),
                None => (self.lane(b)?, a),
            };
            let (buffer, at) = self.column(column)?;
            let place = columns.get_mut(lane as usize)?;
            if place.is_some() {
                return None;
            }
            *place = Some(Product {
                buffer,
                offset: at.checked_sub(16 * lane)?,
                attribute,
                point_size: None,
            });
        }
        let first = columns[0]?;
        (columns == [Some(first); 4]).then_some(first)
    }

    /// The bits of the `float` constant `v` is.
    fn constant(&mut self, v: Value) -> Option<u32> {
        let (Value::Const(c), _) = self.inst(v)? else {
            return None;
        };
        let c = self.e.module.consts().get(c)?;
        match (self.e.module.types().get(c.ty)?, &c.value) {
            (Type::Float, &Const::Float(bits)) => u32::try_from(bits).ok(),
            _ => None,
        }
    }

    /// The attribute, and its lane, that `v` holds in each of its own four.
    fn lane(&mut self, v: Value) -> Option<(u32, u32)> {
        let Some(InstKind::ShuffleVector { a, mask, .. }) = self.inst(v)?.1 else {
            return None;
        };
        let lane = (*mask.first()?).filter(|&lane| lane < 4)?;
        if mask.len() != 4 || mask.iter().any(|&l| l != Some(lane)) {
            return None;
        }
        let (a, _) = self.inst(*a)?;
        match self.param(a)? {
            ParamRole::VertexInput { location } if self.four_floats(a) => {
                Some((only(location)?, lane))
            }
            _ => None,
        }
    }

    /// The buffer, and the byte of it, that `v` is the four `float`s at.
    fn column(&mut self, v: Value) -> Option<(u32, u32)> {
        let (v, kind) = self.inst(v)?;
        let &InstKind::Load {
            mut ptr,
            volatile: false,
            atomic: None,
            ..
        } = kind?
        else {
            return None;
        };
        if !self.four_floats(v) {
            return None;
        }
        let mut at = 0_u64;
        loop {
            let (base, kind) = self.inst(ptr)?;
            match kind {
                Some(InstKind::Gep {
                    src_ty,
                    base,
                    indices,
                    ..
                }) => {
                    for step in self.e.module.gep_steps(self.layouts, *src_ty, indices) {
                        let by = match step? {
                            Step::Field(offset) => offset,
                            Step::Elements { konst, elem, .. } => {
                                let size = self.layouts.alloc_size(elem)?;
                                u64::try_from(konst?).ok()?.checked_mul(size)?
                            }
                        };
                        at = at.checked_add(by)?;
                    }
                    ptr = *base;
                }
                Some(_) => return None,
                None => {
                    return match self.param(base)? {
                        ParamRole::Buffer(b) if b.space == AddrSpace::Constant => {
                            Some((only(&b.location)?, u32::try_from(at).ok()?))
                        }
                        _ => None,
                    }
                }
            }
        }
    }

    /// What the parameter `v` is.
    fn param(&self, v: Value) -> Option<&'e ParamRole> {
        let Value::Arg(a) = v else { return None };
        let mut params = self.e.ep.params.iter();
        params.find(|p| p.param == a.raw()).map(|p| &p.role)
    }

    /// Whether `v` is a `float4`.
    fn four_floats(&self, v: Value) -> bool {
        let types = self.e.module.types();
        let ty = self.e.module.value_ty(self.e.func, v);
        ty.is_some_and(|ty| {
            types.lanes(ty) == Some(4) && types.get(types.scalar(ty)) == Some(&Type::Float)
        })
    }
}

/// Whether `callee` computes `a * b + c` of its three operands.
fn fuses(callee: &Callee) -> bool {
    matches!(
        callee,
        Callee::Llvm {
            op: LlvmIntrinsic::Float {
                op: LlvmFloatOp::FMulAdd | LlvmFloatOp::Fma,
                ..
            },
            ..
        } | Callee::Air {
            op: AirIntrinsic::Math(Math { f: MathFn::Fma, .. }),
            ..
        }
    )
}

/// The index of a slot of one argument.
fn only(slot: &Slot) -> Option<u32> {
    match (&slot.index, &slot.count) {
        (AbiInt::Const(index), AbiInt::Const(1)) => Some(*index),
        _ => None,
    }
}
