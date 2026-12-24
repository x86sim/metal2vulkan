//! Whether a pipeline only paints opaque shapes, and where their corners come from.

use crate::air::canon::plain::{placed_vertices, returns_color};
use crate::budget::Meter;
use crate::error::Error;
use crate::metal::{ColorWriteMask, VertexFormat, VertexStepFunction};
use crate::pipeline::{compile, RenderPipelineDescriptor, StageSource};

/// What a draw of a pipeline paints, where that is only opaque triangles: each pixel a triangle
/// covers takes the fragment function's colour whatever was there, nothing else is written, and a
/// vertex's clip position is a `constant` matrix times four floats of its vertex buffer. So what
/// the target held under the triangles before is seen by nobody.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpaqueShape {
    /// The vertex buffer that holds the positions, each four floats.
    pub vertices: u32,
    /// The first vertex's position in it, in bytes.
    pub offset: u32,
    /// The bytes from one vertex to the next.
    pub stride: u32,
    /// The vertex function's `[[buffer(n)]]` that holds the matrix, sixteen floats, its columns
    /// first.
    pub matrix: u32,
    /// The matrix's first byte in it.
    pub matrix_offset: u64,
}

impl RenderPipelineDescriptor {
    /// No Metal counterpart: the opaque triangles that are all a draw of this pipeline paints
    /// ([`OpaqueShape`]), `None` where it may do anything else or its code is not followed. It is
    /// for a consumer that leaves out draws an opaque one hides, as Apple's GPUs shade no hidden
    /// opaque fragment. It decodes the functions' AIR under `budget` and compiles nothing; a stage
    /// compiled already answers `None`.
    ///
    /// Err: the decode's own errors.
    pub fn opaque_shape(&self, budget: &crate::Budget) -> Result<Option<OpaqueShape>, Error> {
        let [Some(color), None, None, None, None, None, None, None] = &self.color_attachments
        else {
            return Ok(None);
        };
        let private = &self.private;
        let plain = !color.blending_enabled
            && color.write_mask == ColorWriteMask::ALL
            && (self.depth_format, self.stencil_format) == (None, None)
            && self.raster_sample_count == 1
            && !(self.alpha_to_coverage || self.alpha_to_one)
            && self.rasterization_enabled
            && self.max_vertex_amplification_count == 1
            && self.tessellation.is_none()
            && private.sample_mask == u64::MAX
            && private.sample_coverage == 1.0
            && !(private.alpha_test_enabled || private.logic_operation_enabled);
        let (StageSource::Function(vertex), Some(StageSource::Function(fragment)), Some(d), true) =
            (&self.vertex, &self.fragment, &self.vertex_descriptor, plain)
        else {
            return Ok(None);
        };
        let mut m = Meter::new(budget);
        let ask = |parts: &_, ep: &_, _: &mut Meter| Ok(returns_color(parts, ep));
        if !compile::of_decoded_entry(fragment, &mut m, ask)? {
            return Ok(None);
        }
        let placed = compile::of_decoded_entry(vertex, &mut m, |parts, ep, m| {
            Ok(placed_vertices(parts, ep, m)?)
        })?;
        Ok(placed.and_then(|p| {
            let a = d.attributes.get(&p.attribute)?;
            let l = d.layouts.get(&a.buffer_index)?;
            let steps = l.step_function == VertexStepFunction::PerVertex && l.step_rate == 1;
            (a.format == VertexFormat::Float4 && steps).then_some(OpaqueShape {
                vertices: a.buffer_index,
                offset: a.offset,
                stride: l.stride?,
                matrix: p.buffer,
                matrix_offset: p.offset,
            })
        }))
    }
}
