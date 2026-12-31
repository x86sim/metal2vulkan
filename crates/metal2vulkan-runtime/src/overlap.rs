//! Whether the primitives of a draw may cover a pixel twice: those proven apart need no barrier
//! between them for a fragment function that reads the colour it draws into
//! (`RenderCommandEncoder::looked`).
//!
//! The proof is about what the device rasterizes, not what the program meant. The device computes
//! each position in its own `float` arithmetic and snaps it to a grid of at least 1/256 of a pixel,
//! so each vertex here is a [`Spot`]: a place, and how far from it the device's may lie. In a pass
//! of one sample a primitive covers a pixel by the pixel's centre alone. Two primitives are apart
//! by either of two proofs:
//!
//! - **Their pixels.** All a primitive covers lies in the box around its vertices, widened by what
//!   each may be off and by the reach of its [`Shape`] about them; where the device clips it, what
//!   is left lies in that box too. No pixel's centre is in both boxes.
//! - **An edge**, of triangles alone. The line through an edge of one has the whole of the other
//!   on its far side, by more than the vertices may be off. A vertex on the line passes only where
//!   it is an end of the edge: the same bits in, so the same place out, as one draw's vertex
//!   function computes one result of equal inputs. The insides of the two are
//!   disjoint then, and the rasterization rules give a centre on a shared edge to one of them. A
//!   triangle the device may clip has corners of the device's own, so this takes none.
//!
//! Every other case is "may overlap": a vertex on the middle of another's edge, two places a hair
//! apart, a fold, a duplicate.

/// The bound of the relative error of a sum of four products in `float`, in any order, fused or
/// not, whose terms' magnitudes add up to one: 8 roundings of 2^-24, doubled.
const ROUNDING: f64 = 1.0 / (1 << 20) as f64;

/// The smallest normal `float`: a device may take or give zero for any number below it.
const TINY: f64 = f32::MIN_POSITIVE as f64;

/// The most a sum's terms may add up to: well below the largest `float`, past which a device has
/// an infinity.
const HUGE: f64 = 1e37;

/// The coarsest grid snapped to by the devices this is asked for
/// (`floor::Capabilities::line_reach`): a whole step, as a device may round either way.
const SNAP: f64 = 1.0 / 256.0;

/// The most primitives of a draw looked at.
pub(crate) const MOST: usize = 1024;

/// The most bytes of a draw's vertices, and of its indices, read for a look.
pub(crate) const BYTES: usize = 1 << 15;

/// The most work a look at a draw's pairs of primitives takes, in pairs whose boxes are compared.
const WORK: usize = 1 << 13;

/// The work of a pair of triangles compared by their edges.
const EDGES: usize = 16;

/// The map from clip space to pixels: where -1 lands and how far from it 1 does, along x and y.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target {
    pub(crate) origin: [f64; 2],
    pub(crate) size: [f64; 2],
}

/// What a draw is a list of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Shape {
    /// Points of this side, in pixels: a square about each.
    Points(f32),
    /// Lines whose fragments' centres lie within this many pixels of the line, along x and y.
    Lines(f64),
    Triangles,
}

impl Shape {
    /// The vertices of one.
    pub(crate) fn corners(self) -> usize {
        match self {
            Shape::Points(_) => 1,
            Shape::Lines(_) => 2,
            Shape::Triangles => 3,
        }
    }

    /// How far past its vertices it covers, along x and y.
    fn reach(self) -> f64 {
        match self {
            Shape::Points(..=1.0) => 0.5,
            // No device draws one smaller than a pixel, some draw every one a pixel wide, and one
            // that draws them larger may round the side to a step of its own, of a pixel at most.
            Shape::Points(side) => (f64::from(side).max(1.0) + 1.0) / 2.0,
            Shape::Lines(reach) => reach,
            Shape::Triangles => 0.0,
        }
    }
}

/// Where a vertex lies on the render target.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spot {
    at: [f64; 2],
    /// How far from `at` the device may put it.
    off: f64,
    /// The bits it is computed from: vertices of equal bits lie at one place.
    bits: [u32; 4],
    /// It lies in the view volume: a triangle of such corners is not clipped.
    inside: bool,
    /// Its `w`, and how many pixels from the target's middle it lies.
    w: f64,
    far: f64,
}

impl Spot {
    /// The spot of the vertex `matrix` (by columns) takes `v` to; `None` where it lies behind the
    /// viewer or too near to say, nowhere, or too far off to say where.
    pub(crate) fn of(matrix: &[[f32; 4]; 4], v: [f32; 4], target: Target) -> Option<Spot> {
        // Each lane of the product, and how far the device's may be off.
        let [x, y, z, w] = std::array::from_fn(|lane| {
            let terms: [f64; 4] =
                std::array::from_fn(|i| f64::from(matrix[i][lane]) * f64::from(v[i]));
            let size: f64 = terms.iter().map(|t| t.abs()).sum();
            // Of each product the device may flush what it takes, which the other number scales,
            // and what it gives.
            let flushed = |i: usize| match terms[i] {
                0.0 => 0.0,
                _ => TINY * (f64::from(matrix[i][lane]).abs() + f64::from(v[i]).abs() + 2.0),
            };
            let off = size * ROUNDING + (0..4).map(flushed).sum::<f64>();
            let known = size < HUGE;
            (
                terms.iter().sum::<f64>(),
                if known { off } else { f64::NAN },
            )
        });
        let least = w.0 - w.1;
        // Each test is of what must hold, which a NaN does not.
        if !(least > 0.0 && w.1 <= w.0 * 1e-3 && z.1.is_finite()) {
            return None;
        }
        let mut inside = z.0 - z.1 >= 0.0 && z.0 + z.1 <= least;
        let mut off = 0.0;
        let mut far = 0.0_f64;
        let mut at = [0.0; 2];
        for (axis, lane) in [x, y].into_iter().enumerate() {
            let ratio = lane.0 / w.0;
            let ratio_off = (lane.1 + ratio.abs() * w.1) / least + ratio.abs() * ROUNDING;
            // On the volume's border, as the corners of a quad over the whole target lie, it is
            // outside by its error at most, which `off` holds.
            inside &= ratio.abs() <= 1.0 + ratio_off;
            let (origin, size) = (target.origin[axis], target.size[axis]);
            at[axis] = origin + (ratio + 1.0) / 2.0 * size;
            far = far.max((ratio * size / 2.0).abs());
            let scale = size.abs() + origin.abs();
            let axis_off: f64 = ratio_off * size.abs() / 2.0 + scale * ROUNDING + SNAP;
            off += axis_off * axis_off;
        }
        let off = off.sqrt();
        (at[0].is_finite() && at[1].is_finite() && off < 1.0).then_some(Spot {
            at,
            off,
            bits: v.map(f32::to_bits),
            inside,
            w: w.0,
            far,
        })
    }
}

/// The side of the line from `a` to `b` that `c` lies on for certain: 1 or -1, or 0 where it may
/// lie on either or on the line.
fn side(a: &Spot, b: &Spot, c: &Spot) -> i8 {
    let from = |p: &Spot| [p.at[0] - a.at[0], p.at[1] - a.at[1]];
    // No less than the length.
    let length = |v: [f64; 2]| v[0].abs() + v[1].abs();
    let (edge, to) = (from(b), from(c));
    let area = edge[0] * to[1] - edge[1] * to[0];
    let (edge_off, to_off) = (a.off + b.off, a.off + c.off);
    let off = length(edge) * to_off + length(to) * edge_off + edge_off * to_off;
    match area {
        area if area > off => 1,
        area if area < -off => -1,
        _ => 0,
    }
}

/// Whether the line through an edge of triangle `t` parts it from triangle `u`.
fn parts(t: [&Spot; 3], u: [&Spot; 3]) -> bool {
    t.iter().chain(&u).all(|p| p.inside)
        && (0..3).any(|i| {
            let (a, b, c) = (t[i], t[(i + 1) % 3], t[(i + 2) % 3]);
            let inner = side(a, b, c);
            let past = |p: &Spot| p.bits == a.bits || p.bits == b.bits || side(a, b, p) == -inner;
            inner != 0 && u.iter().all(|p| past(p))
        })
}

/// The pixels a primitive may cover, first and last along x and y, and its number in the draw.
#[derive(Clone, Copy, Debug)]
struct Boxed {
    low: [f64; 2],
    high: [f64; 2],
    number: u32,
}

impl Boxed {
    /// Whether a pixel is in both.
    fn meets(&self, other: &Boxed) -> bool {
        (0..2).all(|i| self.low[i] <= other.high[i] && other.low[i] <= self.high[i])
    }
}

/// What a look at a draw takes and finds, its memory kept for the next.
#[derive(Default, Debug)]
pub(crate) struct Room {
    /// Bytes of the draw's, as they are read.
    pub(crate) bytes: Vec<u8>,
    pub(crate) spots: Vec<Spot>,
    /// The spots of each primitive, one after another.
    pub(crate) corners: Vec<u32>,
    boxes: Vec<Boxed>,
    /// By primitive: one past the last primitive before it that it may overlap, 0 for none.
    after: Vec<u32>,
    /// The runs [`part`](Self::part) found: each one's first primitive and one past its last.
    pub(crate) runs: Vec<[u32; 2]>,
}

impl Room {
    /// Parts the draw of `shape` its corners are into runs of successive primitives that are
    /// apart. False where that saves less than half of its primitives a draw of their own, and
    /// where it is too much work to tell.
    pub(crate) fn part(&mut self, shape: Shape) -> bool {
        let k = shape.corners();
        let count = self.corners.len() / k;
        if count > MOST {
            return false;
        }
        let (spots, corners) = (&self.spots, &self.corners);
        let of = |number: u32| {
            let first = number as usize * k;
            (corners[first..first + k].iter()).map(|&i| &spots[i as usize])
        };
        let triangle = |number: u32| {
            let mut of = of(number);
            std::array::from_fn(|_| of.next().expect("a triangle has three corners"))
        };
        self.boxes.clear();
        for number in 0..count as u32 {
            // Two corners of equal bits: it covers nothing.
            if shape == Shape::Triangles {
                let [a, b, c]: [&Spot; 3] = triangle(number);
                if a.bits == b.bits || b.bits == c.bits || c.bits == a.bits {
                    continue;
                }
            }
            let most = |of_one: fn(&Spot) -> f64| of(number).map(of_one).fold(0.0, f64::max);
            let mut off = most(|p| p.off) + shape.reach();
            if of(number).any(|p| !p.inside) {
                // A corner the device cuts it to is computed from its own, the nearest and the
                // farthest among them, a plane after another.
                let least = of(number).map(|p| p.w).fold(f64::INFINITY, f64::min);
                off += 4.0 * ROUNDING * most(|p| p.far) * most(|p| p.w) / least;
            }
            let edge = |axis: usize, pick: fn(f64, f64) -> f64| {
                (of(number).map(|p| p.at[axis]))
                    .reduce(pick)
                    .expect("a corner")
            };
            // The first and the last pixel whose centre lies in the box.
            let low = [0, 1].map(|axis| (edge(axis, f64::min) - off - 0.5).ceil());
            let high = [0, 1].map(|axis| (edge(axis, f64::max) + off - 0.5).floor());
            if low[0] <= high[0] && low[1] <= high[1] {
                self.boxes.push(Boxed { low, high, number });
            }
        }
        let overlap = |a: &Boxed, b: &Boxed| {
            a.meets(b)
                && !(shape == Shape::Triangles && {
                    let (t, u) = (triangle(a.number), triangle(b.number));
                    parts(t, u) || parts(u, t)
                })
        };
        // A run ends at least where a primitive overlaps the one before it: a heap is told by that.
        let mut ends = 0;
        for pair in self.boxes.windows(2) {
            ends += usize::from(overlap(&pair[0], &pair[1]));
            if 2 * (ends + 1) > count {
                return false;
            }
        }
        (self.boxes).sort_unstable_by(|a, b| a.low[1].total_cmp(&b.low[1]));
        self.after.clear();
        self.after.resize(count, 0);
        let mut left = WORK;
        for (i, a) in self.boxes.iter().enumerate() {
            for b in (self.boxes[i + 1..].iter()).take_while(|b| b.low[1] <= a.high[1]) {
                let work = if a.meets(b) { EDGES } else { 1 };
                let Some(rest) = left.checked_sub(work) else {
                    return false;
                };
                left = rest;
                if overlap(a, b) {
                    let last = &mut self.after[a.number.max(b.number) as usize];
                    *last = (*last).max(a.number.min(b.number) + 1);
                }
            }
        }
        self.runs.clear();
        let mut start = 0;
        for (at, &last) in (0..).zip(&self.after) {
            if last > start {
                self.runs.push([start, at]);
                start = at;
            }
        }
        self.runs.push([start, count as u32]);
        2 * self.runs.len() <= count
    }
}

#[cfg(test)]
mod tests;
