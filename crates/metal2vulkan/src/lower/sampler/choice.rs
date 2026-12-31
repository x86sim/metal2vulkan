//! One sampling for a switch-at-use over constexpr samplers.
//!
//! A sampling through one of several constexpr samplers is planned as a switch-at-use, one arm a
//! sampler ([`Switch`]). Where the arms are one sampling but for the sampler
//! ([`Switch::sampler_picks`]), the sampler is the same over a fragment's quad (another function's
//! workgroup) and the function holds [`CHOSEN_USES`] such switches or more, each is emitted as that
//! one sampling: its sampler is the element of the set-1 sampler array at the index the handle
//! names, selected among the candidates' pushed indices, and a handle that names none of them reads
//! the null arm's value. The plan is the switch's either way: the bindings, push fields and facts
//! of every arm.
//!
//! What emission reads of the sampler goes through [`chosen`]: its element
//! (`emit::identity_sampler_element`) and its word (`chroma::sampler_word`), which the function
//! reads where the candidates' differ. A `BGR10_XR_sRGB` texture's filter knows its constexpr
//! sampler's word as it is emitted (`xr_srgb::site`), so such a slot keeps the switch there.

use crate::lower::emit::EmitCx;
use crate::lower::texture::{Prelude, Switch};
use crate::memory::handles::CHOSEN_USES;
use crate::pipeline::sym::SamplerRef;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::BinOp;

use super::Source;

/// The sampler one emitted sampling takes for the arms of a switch.
#[derive(Clone, Debug)]
pub(crate) struct Choice {
    /// The sampler the emitted sampling names: the first arm's.
    of: [u64; 2],
    handle: SValue,
    /// Each candidate's handle index and state words.
    samplers: Vec<(u32, [u64; 2])>,
}

/// Where the sampling being emitted takes one of several constexpr samplers for `sampler`, what
/// `read` answers of the one the handle names.
pub(super) fn chosen(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sampler: [u64; 2],
    read: impl Fn(&mut EmitCx<'_>, &mut FunctionBuilder<'_>, [u64; 2]) -> BResult<SValue>,
) -> BResult<Option<SValue>> {
    let Some(choice) = cx.sampler_choice.clone().filter(|c| c.of == sampler) else {
        return Ok(None);
    };
    let mut out = None;
    for (literal, words) in choice.samplers {
        let v = read(cx, fb, words)?;
        out = Some(match out {
            None => v,
            Some(other) => {
                let literal = fb.u32_value(literal)?;
                let is = fb.binary(BinOp::IEqual, choice.handle, literal)?;
                fb.select(is, v, other)?
            }
        });
    }
    Ok(out)
}

/// The state words of the samplers the sampling being emitted may take for `sampler`.
pub(super) fn candidates(cx: &EmitCx<'_>, sampler: [u64; 2]) -> Vec<[u64; 2]> {
    match cx.sampler_choice.as_ref().filter(|c| c.of == sampler) {
        Some(choice) => choice.samplers.iter().map(|(_, words)| *words).collect(),
        None => vec![sampler],
    }
}

/// Switch `sw` as one sampling with the hoisted gradients `grads` (the module docs), its null arm's
/// value `null`; `None` where it stays a switch.
pub(crate) fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sw: &Switch,
    grads: Option<(SValue, SValue)>,
    null: &crate::lower::texture::NullLeaf<'_>,
) -> BResult<Option<SValue>> {
    if !sw.alike || cx.plan.families.sampler.picks < CHOSEN_USES || sw.prelude == Prelude::Arms {
        return Ok(None);
    }
    let (&[handle], Some((one, samplers))) = (sw.handles.as_slice(), sw.sampler_picks()) else {
        return Ok(None);
    };
    let Some(&(_, of)) = samplers.first() else {
        return Ok(None);
    };
    if let Source::Combined(key) = one.source {
        let slot = cx.plan.families.texture.slots.get(&key.texture);
        if slot.is_some_and(|slot| slot.xr_srgb) {
            return Ok(None);
        }
    }
    let handle = cx.operand(fb, handle)?;
    let mut named = None;
    for &(literal, _) in &samplers {
        let literal = fb.u32_value(literal)?;
        let is = fb.binary(BinOp::IEqual, handle, literal)?;
        named = Some(match named {
            None => is,
            Some(other) => fb.binary(BinOp::LogicalOr, other, is)?,
        });
    }
    cx.sampler_choice = Some(Choice {
        of,
        handle,
        samplers,
    });
    let value = super::sampling_value(cx, fb, one, grads);
    cx.sampler_choice = None;
    let value = value?;
    match (named, null(cx, fb)?.as_slice()) {
        (Some(named), &[zero]) => Ok(Some(fb.select(named, value, zero)?)),
        _ => Err(cx.fail("a sampling through a chosen sampler without its null value")),
    }
}

/// Sampling source `source` with its constexpr sampler taken out, and the sampler's state words.
pub(super) fn without_sampler(source: Source) -> Option<(Source, [u64; 2])> {
    let none = SamplerRef::Slot(0);
    match source {
        Source::Combined(key) => match key.sampler {
            SamplerRef::Constexpr(words) => {
                let key = super::BindingKey {
                    sampler: none,
                    ..key
                };
                Some((Source::Combined(key), words))
            }
            SamplerRef::Slot(_) => None,
        },
        Source::Heap { handle, key } => match key.sampler {
            SamplerRef::Constexpr(words) => {
                let key = super::HeapKey {
                    sampler: none,
                    ..key
                };
                Some((Source::Heap { handle, key }, words))
            }
            SamplerRef::Slot(_) => None,
        },
        _ => None,
    }
}
