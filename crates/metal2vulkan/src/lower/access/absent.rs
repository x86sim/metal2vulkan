//! x86Sim: a load of a value through a buffer the pipeline's function constants removed.
//!
//! The front end folds the members of a buffer a function constant removed into literal addresses
//! (`memory::provenance` reads them as the null pointer displaced) behind a guard the run never
//! takes. A load of a value (not a pointer) through such a constant, which can only be null, reads
//! zero: the zero of its result's type, fetched from no memory.

use crate::air::ir::{Inst, InstId, InstKind, Type, Value, ValueId};
use crate::error::Error;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::DemoteTy;
use crate::spirv::ir::Constant;

/// A load through a constant pointer that can only be null: zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbsentRead {
    /// The lowered representation of the load's result.
    pub result: DemoteTy,
}

impl AbsentRead {
    /// The census name.
    pub fn name(&self) -> &'static str {
        "access.absent_read"
    }

    /// An upper estimate of the SPIR-V words one read emits: none, the zero is a constant.
    pub fn words(&self) -> u32 {
        0
    }
}

/// Select the read of `inst` when it loads a value through a constant device or constant pointer
/// that can only be null, `None` otherwise.
pub fn select(cx: &mut SelectCx<'_>, at: InstId, inst: &Inst) -> Result<Option<AbsentRead>, Error> {
    let InstKind::Load {
        ptr: ptr @ Value::Const(_),
        volatile: false,
        atomic: None,
        ..
    } = &inst.kind
    else {
        return Ok(None);
    };
    let pointer = matches!(cx.entry.module.types().get(inst.ty), Some(Type::Ptr { .. }));
    if pointer || !super::pointer::only_null(cx, *ptr) {
        return Ok(None);
    }
    let result = cx.lowered_repr(Value::Inst(at), inst.ty)?;
    Ok(Some(AbsentRead { result }))
}

/// Emit absent read `s`, whose result is `vid`: define the result as zero.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    vid: ValueId,
    s: &AbsentRead,
) -> BResult<()> {
    let Some(ty) = crate::lower::arith::spirv_type(fb.module(), &s.result)? else {
        return Err(cx.fail("an absent read without a lowered result type"));
    };
    let zero = fb.module().constant(Constant::Null { ty })?;
    let zero = fb.module().const_value(zero)?;
    cx.define(vid, zero);
    Ok(())
}
