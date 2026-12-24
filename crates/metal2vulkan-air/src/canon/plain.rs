//! Entries that do no more than place their vertices or return a colour, told from their code.
//!
//! A consumer that knows where a pipeline's shapes land before a GPU runs it can leave out what an
//! opaque one hides. Two questions answer it. [`placed_vertices`]: is the position of each vertex
//! one `constant` 4 x 4 matrix times one vertex attribute, and nothing else? [`returns_color`]:
//! does a fragment function return its one colour for every fragment, and do nothing else?
//!
//! Each answers of the code as decoded, with no name looked at, and says no wherever it meets
//! something it does not follow. A `no` is never wrong, only unhelpful.

use crate::abi::{AbiInt, Access, EntryPoint, OutputRole, ParamRole, Slot, Stage};
use crate::budget::Meter;
use crate::error::Error;
use crate::ir::id::Idx;
use crate::ir::inst::{BinOp, InstKind, Value};
use crate::ir::layout::TypeLayouts;
use crate::ir::module::{Body, ModuleParts};
use crate::ir::types::Type;

use super::pieces::gep_offset;

/// Where a vertex function's positions come from: the matrix at byte `offset` of `buffer`, its
/// columns first, times the four components of `attribute`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedVertices {
    /// The `[[attribute(n)]]`, a `float4`.
    pub attribute: u32,
    /// The `[[buffer(n)]]` that holds the matrix.
    pub buffer: u32,
    /// The matrix's first byte in it.
    pub offset: u64,
}

/// The most instructions followed: the functions this is about have some twenty.
const MAX_INSTS: usize = 256;

/// The one block of `body`, when it is that simple.
fn straight(body: &Body) -> bool {
    body.blocks.len() == 1 && body.insts.len() <= MAX_INSTS
}

/// Whether `kind` may do more than compute a value.
fn acts(kind: &InstKind) -> bool {
    matches!(
        kind,
        InstKind::Store { .. }
            | InstKind::AtomicRmw { .. }
            | InstKind::CmpXchg { .. }
            | InstKind::Fence(_)
            | InstKind::Call(_)
            | InstKind::Unreachable
    ) || matches!(kind, InstKind::Load { volatile, atomic, .. } if *volatile || atomic.is_some())
}

/// The index of a slot of one argument.
fn index(slot: Slot) -> Option<u32> {
    match (slot.index, slot.count) {
        (AbiInt::Const(i), AbiInt::Const(0 | 1)) => Some(i),
        _ => None,
    }
}

/// Whether fragment function `ep` returns one colour, to attachment 0, for every fragment, and
/// does nothing else: no discard, no depth or coverage of its own, no memory written, and nothing
/// read of a texture or an attachment, whose contents an earlier draw may have made.
pub fn returns_color(parts: &ModuleParts, ep: &EntryPoint) -> bool {
    let color = match ep.outputs.as_slice() {
        [o] => {
            let role = OutputRole::RenderTarget {
                attachment: AbiInt::Const(0),
                index: 0,
                raster_order_group: None,
            };
            o.role == role && !o.shared && o.predicate.is_none()
        }
        _ => false,
    };
    let params = ep.params.iter().all(|p| {
        p.predicate.is_none()
            && match &p.role {
                ParamRole::Buffer(b) => b.access == Access::Read,
                ParamRole::Builtin(_) | ParamRole::FragmentInput(_) => true,
                _ => false,
            }
    });
    let body = parts.funcs.get(ep.func).and_then(|f| f.body.as_ref());
    matches!(ep.stage, Stage::Fragment { .. })
        && color
        && params
        && body.is_some_and(|b| straight(b) && !b.insts.iter().any(|(_, i)| acts(&i.kind)))
}

/// One component of a value, as far as it is followed.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Lane {
    /// Component `1` of attribute `0`.
    Attribute(u32, u32),
    /// The float at byte `1` of buffer `0`.
    Buffer(u32, u64),
    /// A sum of products of a buffer's float and an attribute's component: `(attribute,
    /// component, buffer, byte)`.
    Sum(Vec<(u32, u32, u32, u64)>),
    Unknown,
}

/// A value, as far as it is followed.
#[derive(Clone, Debug)]
enum Known {
    Lanes(Vec<Lane>),
    /// An address: byte `1` of buffer `0`.
    Address(u32, u64),
    Fields(Vec<Known>),
    Unknown,
}

impl Known {
    fn lanes(&self) -> &[Lane] {
        match self {
            Known::Lanes(l) => l,
            _ => &[],
        }
    }
}

fn product(a: &Lane, b: &Lane) -> Lane {
    match (a, b) {
        (Lane::Attribute(at, c), Lane::Buffer(b, x))
        | (Lane::Buffer(b, x), Lane::Attribute(at, c)) => Lane::Sum(vec![(*at, *c, *b, *x)]),
        _ => Lane::Unknown,
    }
}

fn sum(a: &Lane, b: &Lane) -> Lane {
    match (a, b) {
        (Lane::Sum(a), Lane::Sum(b)) if a.len() + b.len() <= 4 => {
            Lane::Sum(a.iter().chain(b).copied().collect())
        }
        _ => Lane::Unknown,
    }
}

/// Where vertex function `ep`'s positions come from, when they are a matrix times an attribute
/// and the function does nothing else to where a primitive lands: no point size, clip distance,
/// layer or viewport of its own, and no memory written.
pub fn placed_vertices(
    parts: &ModuleParts,
    ep: &EntryPoint,
    m: &mut Meter,
) -> Result<Option<PlacedVertices>, Error> {
    let mut position = None;
    for o in &ep.outputs {
        match o.role {
            OutputRole::Position { .. } if position.is_none() => position = Some(o.field),
            OutputRole::VertexOutput(_) => {}
            _ => return Ok(None),
        }
        if o.predicate.is_some() {
            return Ok(None);
        }
    }
    let body = parts.funcs.get(ep.func).and_then(|f| f.body.as_ref());
    let (Stage::Vertex { patch: None }, Some(position), Some(body)) = (ep.stage, position, body)
    else {
        return Ok(None);
    };
    if !straight(body) || body.insts.iter().any(|(_, i)| acts(&i.kind)) {
        return Ok(None);
    }
    let float4 = |ty| {
        matches!(parts.types.get(ty), Some(Type::Vector { elem, len: 4 })
            if matches!(parts.types.get(*elem), Some(Type::Float)))
    };
    let of_type = |param: u32| match parts.types.get(parts.funcs.get(ep.func)?.ty)? {
        Type::Function { params, .. } => params.get(param as usize).copied(),
        _ => None,
    };
    let mut args = Vec::new();
    m.reserve(&mut args, ep.params.len())?;
    for p in &ep.params {
        args.push(match &p.role {
            _ if p.predicate.is_some() => Known::Unknown,
            ParamRole::VertexInput { location } => match index(*location) {
                Some(a) if of_type(p.param).is_some_and(float4) => {
                    Known::Lanes((0..4).map(|c| Lane::Attribute(a, c)).collect())
                }
                _ => Known::Unknown,
            },
            ParamRole::Buffer(b) if b.access == Access::Read => match index(b.location) {
                Some(slot) => Known::Address(slot, 0),
                None => Known::Unknown,
            },
            _ => Known::Unknown,
        });
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let mut values: Vec<Known> = Vec::new();
    m.reserve(&mut values, body.insts.len())?;
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        let get = |v: Value| match v {
            Value::Arg(a) => {
                let at = ep.params.iter().position(|p| p.param as usize == a.index());
                at.and_then(|i| args.get(i))
            }
            Value::Inst(i) => values.get(i.index()),
            Value::Const(_) => None,
        };
        let known = match &inst.kind {
            InstKind::Gep {
                src_ty,
                base,
                indices,
                ..
            } => match (get(*base), gep_offset(parts, &layouts, *src_ty, indices)) {
                (Some(Known::Address(b, at)), Some(by)) => match at.checked_add(by) {
                    Some(at) => Known::Address(*b, at),
                    None => Known::Unknown,
                },
                _ => Known::Unknown,
            },
            InstKind::Load { ptr, .. } if float4(inst.ty) => match get(*ptr) {
                Some(Known::Address(b, at)) => {
                    Known::Lanes((0..4).map(|c| Lane::Buffer(*b, at + 4 * c)).collect())
                }
                _ => Known::Unknown,
            },
            InstKind::ShuffleVector { a, b, mask } => {
                let a = get(*a).map(Known::lanes).unwrap_or_default();
                let b = get(*b).map(Known::lanes).unwrap_or_default();
                // The second operand's lanes follow the first's, whose number only its type tells
                // where it is not followed: a lane past the first is then not followed either.
                let lane = |i: &Option<u32>| {
                    let i = (*i)? as usize;
                    a.get(i).or_else(|| b.get(i.checked_sub(a.len())?)).cloned()
                };
                match a.is_empty() {
                    true => Known::Unknown,
                    false => Known::Lanes(
                        mask.iter()
                            .map(|i| lane(i).unwrap_or(Lane::Unknown))
                            .collect(),
                    ),
                }
            }
            InstKind::BinOp { op, a, b, .. } => {
                let of = match op {
                    BinOp::FMul => product,
                    BinOp::FAdd => sum,
                    _ => |_: &Lane, _: &Lane| Lane::Unknown,
                };
                let (a, b) = (get(*a), get(*b));
                let pairs = (a.map(Known::lanes).unwrap_or_default().iter())
                    .zip(b.map(Known::lanes).unwrap_or_default());
                Known::Lanes(pairs.map(|(a, b)| of(a, b)).collect())
            }
            InstKind::InsertValue { agg, val, indices } => {
                let mut fields = match get(*agg) {
                    Some(Known::Fields(f)) => f.clone(),
                    _ => Vec::new(),
                };
                match indices[..] {
                    [i] if i < 64 => {
                        let i = i as usize;
                        if fields.len() <= i {
                            fields.resize_with(i + 1, || Known::Unknown);
                        }
                        if let Some(f) = fields.get_mut(i) {
                            *f = get(*val).cloned().unwrap_or(Known::Unknown);
                        }
                        Known::Fields(fields)
                    }
                    _ => Known::Unknown,
                }
            }
            InstKind::Ret(Some(v)) => {
                let position = match get(*v) {
                    Some(Known::Fields(f)) => f.get(position as usize),
                    // A function that returns its position alone.
                    Some(v) if ep.outputs.len() == 1 => Some(v),
                    _ => None,
                };
                return Ok(position.and_then(|p| transform(p.lanes())));
            }
            _ => Known::Unknown,
        };
        values.push(known);
    }
    Ok(None)
}

/// The matrix and attribute whose product `lanes` is.
fn transform(lanes: &[Lane]) -> Option<PlacedVertices> {
    let Some(Lane::Sum(first)) = lanes.first() else {
        return None;
    };
    let &(attribute, _, buffer, offset) = first.iter().min_by_key(|t| t.3)?;
    let placed = PlacedVertices {
        attribute,
        buffer,
        offset,
    };
    let row = |(i, lane): (usize, &Lane)| {
        let Lane::Sum(terms) = lane else {
            return false;
        };
        let term = |j: u32| {
            (
                attribute,
                j,
                buffer,
                offset + 16 * u64::from(j) + 4 * i as u64,
            )
        };
        terms.len() == 4 && (0..4).all(|j| terms.contains(&term(j)))
    };
    (lanes.len() == 4 && lanes.iter().enumerate().all(row)).then_some(placed)
}
