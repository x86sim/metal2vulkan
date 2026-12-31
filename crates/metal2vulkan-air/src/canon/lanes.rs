//! Vector loads of buffer memory as long as the lanes read of them.
//!
//! A load reads whole what Metal's compiler joined for two uses, one of which the bound function
//! constants then cut: `MPSCNNConvolution`'s Winograd kernel loads its bias as a `<4 x float>` at
//! the address of a `half4` and, for `half` weights, reads the first two lanes, so at the last
//! `half4` of the buffer the load reaches 8 bytes past it. On Apple's GPUs the lanes inside arrive;
//! here an access's bounds are checked whole, and the bias read 0. After SCCP, [`narrow`] makes each
//! such load one of the lanes up to the last one read, at least two, and builds the vector of them
//! with `poison` in the others, which nothing reads.
//!
//! What is narrowed: a non-volatile, non-atomic load of a vector in `device` or `constant` memory
//! that only `extractelement`s at a constant lane and `shufflevector`s read.

use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{AddrSpace, Body, Const, Constant, Idx, Inst, InstId, InstKind, ModuleParts};
use crate::ir::{Type, TypeId, Value};

use super::pieces::literal;
use super::rewrite::{self, filled, invariant, scoped, Becomes};

/// The fewest lanes a load is narrowed to: a vector stays one.
const FEWEST: u32 = 2;

/// `body` with its loads narrowed, of an entry of parameter types `params`.
pub(super) fn narrow(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Body, Error> {
    scoped(m, |m, held| {
        // One past the last lane read of each instruction's value: `u32::MAX` where it is read some
        // other way.
        let mut read: Vec<u32> = filled(m, held, body.insts.len(), 0)?;
        let mut reads = |v: Value, lanes: u32| {
            if let Value::Inst(i) = v {
                if let Some(slot) = read.get_mut(i.index()) {
                    *slot = (*slot).max(lanes);
                }
            }
        };
        let lanes_of = |parts: &ModuleParts, v: Value| {
            let ty = body.value_ty(&parts.consts, params, v)?;
            match parts.types.get(ty)? {
                Type::Vector { len, .. } => Some(*len),
                _ => None,
            }
        };
        for inst in body.insts.values() {
            m.tick(1)?;
            match &inst.kind {
                InstKind::ExtractElement { vec, idx } => {
                    let lane = literal(parts, *idx).and_then(|lane| u32::try_from(lane).ok());
                    reads(*vec, lane.map_or(u32::MAX, |lane| lane.saturating_add(1)));
                }
                InstKind::ShuffleVector { a, b, mask } => match lanes_of(parts, *a) {
                    Some(first) => {
                        for &lane in mask.iter().flatten() {
                            match lane.checked_sub(first) {
                                None => reads(*a, lane + 1),
                                Some(lane) => reads(*b, lane.saturating_add(1)),
                            }
                        }
                    }
                    None => inst.kind.for_each_value(|v| reads(v, u32::MAX)),
                },
                kind => kind.for_each_value(|v| reads(v, u32::MAX)),
            }
        }
        // The lanes each load is narrowed to.
        let to = |parts: &ModuleParts, i: InstId, inst: &Inst| -> Option<u32> {
            let InstKind::Load {
                ptr,
                volatile: false,
                atomic: None,
                range: None,
                ..
            } = &inst.kind
            else {
                return None;
            };
            let Some(&Type::Vector { len, .. }) = parts.types.get(inst.ty) else {
                return None;
            };
            let lanes = read.get(i.index()).copied().filter(|&lanes| lanes != 0)?;
            let lanes = lanes.max(FEWEST);
            let space = body.value_ty(&parts.consts, params, *ptr)?;
            let buffer = matches!(
                parts.types.get(space),
                Some(Type::Ptr {
                    space: AddrSpace::Device | AddrSpace::Constant,
                    ..
                })
            );
            (lanes < len && buffer).then_some(lanes)
        };
        if !(body.insts.iter()).any(|(i, inst)| to(parts, i, inst).is_some()) {
            return Ok(None);
        }
        let out = rewrite::expand(
            &body,
            parts,
            |parts, out, (i, inst), renamed, m| {
                let Some(lanes) = to(parts, i, inst) else {
                    return Ok(Becomes::Itself);
                };
                let Some(&Type::Vector { elem, len }) = parts.types.get(inst.ty) else {
                    return Err(invariant("a narrowed load of no vector"));
                };
                let ty = parts.types.intern(Type::Vector { elem, len: lanes }, m)?;
                let poison = Constant {
                    ty,
                    value: Const::Poison,
                };
                let poison = Value::Const(parts.consts.intern(poison, m)?);
                let kind = renamed.kind(&inst.kind);
                let load = Value::Inst(out.push_inst(Inst { ty, kind }, m)?);
                let mask = (0..len)
                    .map(|lane| (lane < lanes).then_some(lane))
                    .collect();
                let kind = InstKind::ShuffleVector {
                    a: load,
                    b: poison,
                    mask,
                };
                let whole = out.push_inst(Inst { ty: inst.ty, kind }, m)?;
                Ok(Becomes::Value(Value::Inst(whole)))
            },
            m,
        )?;
        Ok(Some(out))
    })
    .map(|out| match out {
        Some(out) => {
            body.release(m);
            out
        }
        None => body,
    })
}
