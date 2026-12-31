use super::*;

const TARGET: Target = Target {
    origin: [0.0, 0.0],
    size: [1000.0, 1000.0],
};

/// Clip space over [`TARGET`]: pixels in, so that a test reads in pixels.
const PIXELS: [[f32; 4]; 4] = [
    [0.002, 0.0, 0.0, 0.0],
    [0.0, 0.002, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [-1.0, -1.0, 0.0, 1.0],
];

/// The runs a draw of `shape` whose corners are `corners` of the places `at` is parted into: each
/// primitive alone where that is said to gain too little.
fn runs(shape: Shape, at: &[[f32; 2]], corners: &[u32]) -> Vec<[u32; 2]> {
    let spot = |&[x, y]: &[f32; 2]| Spot::of(&PIXELS, [x, y, 0.0, 1.0], TARGET).unwrap();
    let mut room = Room {
        spots: at.iter().map(spot).collect(),
        corners: corners.to_vec(),
        ..Room::default()
    };
    if !room.part(shape) {
        return (0..(corners.len() / shape.corners()) as u32)
            .map(|n| [n, n + 1])
            .collect();
    }
    room.runs
}

/// Whether triangles are drawn in one run.
fn apart(at: &[[f32; 2]], triangles: &[[u32; 3]]) -> bool {
    runs(Shape::Triangles, at, &triangles.concat()).len() == 1
}

const QUAD: [[f32; 2]; 4] = [[10.0, 10.0], [90.0, 10.0], [10.0, 90.0], [90.0, 90.0]];

#[test]
fn a_quad_s_triangles_share_an_edge_alone() {
    assert!(apart(&QUAD, &[[0, 1, 2], [2, 1, 3]]));
    // Whichever way each is wound.
    assert!(apart(&QUAD, &[[0, 2, 1], [2, 1, 3]]));
    // The shared corners written twice with equal bits.
    let [a, b, c, d] = QUAD;
    assert!(apart(&[a, b, c, c, b, d], &[[0, 1, 2], [3, 4, 5]]));
}

#[test]
fn a_shared_edge_of_unequal_bits_may_overlap() {
    let [a, b, c, d] = QUAD;
    let near = [b[0].next_up(), b[1]];
    assert!(!apart(&[a, b, c, c, near, d], &[[0, 1, 2], [3, 4, 5]]));
}

#[test]
fn a_folded_quad_and_a_duplicate_overlap() {
    let folded = [QUAD[0], QUAD[1], QUAD[2], [20.0, 20.0]];
    assert!(!apart(&folded, &[[0, 1, 2], [2, 1, 3]]));
    assert!(!apart(&QUAD, &[[0, 1, 2], [0, 1, 2]]));
    assert!(!apart(&QUAD, &[[0, 1, 2], [2, 0, 1]]));
}

#[test]
fn a_vertex_on_another_s_edge_may_overlap() {
    // The lower two meet the upper one's slanted edge in its middle.
    let at = [
        [10.0, 50.0],
        [90.0, 58.0],
        [50.0, 10.0],
        [50.0, 54.0],
        [10.0, 90.0],
        [90.0, 90.0],
    ];
    assert!(!apart(&at, &[[0, 1, 2], [0, 3, 4], [3, 1, 5]]));
}

#[test]
fn neighbours_are_apart_where_no_pixel_s_centre_is_in_both() {
    // Two whose sides lie at `x` and `x + gap`, with no corner in common.
    let beside = |x: f32, gap: f32| {
        let right = x + gap;
        let at = [
            [10.0, 10.0],
            [x, 10.0],
            [x, 90.0],
            [right, 20.0],
            [right, 80.0],
            [170.0, 20.0],
        ];
        apart(&at, &[[0, 1, 2], [3, 4, 5]])
    };
    // Between two pixels their sides may meet, and even cross by a hair.
    assert!(beside(90.0, 0.0));
    assert!(beside(90.0, -0.1));
    // Over a centre they may not, however near they are.
    assert!(!beside(90.5, 0.0));
    assert!(!beside(90.5, 1.0 / 256.0));
    assert!(beside(90.5, 0.1));
}

#[test]
fn a_sliver_too_thin_to_tell_its_side_may_overlap() {
    // Two on one edge, the second's third corner a hair across it.
    let at = [[10.0, 10.0], [90.0, 90.0], [90.0, 10.0], [50.0, 50.002]];
    assert!(!apart(&at, &[[0, 1, 2], [1, 0, 3]]));
    // One of two equal corners covers nothing, wherever it lies.
    assert!(apart(&QUAD, &[[0, 1, 2], [1, 1, 2]]));
}

#[test]
fn triangles_that_meet_in_a_corner_are_apart() {
    let at = [
        [50.0, 50.0],
        [10.0, 40.0],
        [10.0, 60.0],
        [90.0, 45.0],
        [90.0, 55.0],
    ];
    assert!(apart(&at, &[[0, 1, 2], [0, 3, 4]]));
    // But not where one reaches into the other from it.
    let at = [
        [50.0, 50.0],
        [10.0, 40.0],
        [10.0, 60.0],
        [10.0, 50.0],
        [10.0, 90.0],
    ];
    assert!(!apart(&at, &[[0, 1, 2], [0, 3, 4]]));
}

#[test]
fn a_mesh_is_apart_until_it_folds() {
    let n = 7;
    let place = |i: u32| 100.0 + 800.0 * i as f32 / n as f32;
    let mut at: Vec<[f32; 2]> = (0..=n)
        .flat_map(|y| (0..=n).map(move |x| [place(x) + 3.0 * (y as f32).sin(), place(y)]))
        .collect();
    let triangles: Vec<[u32; 3]> = (0..n * n)
        .flat_map(|i| {
            let a = i / n * (n + 1) + i % n;
            [[a, a + 1, a + n + 1], [a + n + 1, a + 1, a + n + 2]]
        })
        .collect();
    assert_eq!(triangles.len(), 98);
    assert!(apart(&at, &triangles));
    // One vertex drawn over its neighbour's far side.
    at[8 * 3 + 3][0] += 200.0;
    assert!(!apart(&at, &triangles));
}

#[test]
fn a_clipped_triangle_is_apart_by_its_pixels_alone() {
    // A quad half out of the target: its corners there are not the device's.
    let out = [[-50.0, 10.0], [90.0, 10.0], [-50.0, 90.0], [90.0, 90.0]];
    assert!(!apart(&out, &[[0, 1, 2], [2, 1, 3]]));
    let far = [
        [-50.0, 10.0],
        [90.0, 10.0],
        [90.0, 90.0],
        [-50.0, 100.0],
        [90.0, 100.0],
        [90.0, 190.0],
    ];
    assert!(apart(&far, &[[0, 1, 2], [3, 4, 5]]));
}

#[test]
fn points_are_apart_in_pixels_of_their_own() {
    let one_run = |at: &[[f32; 2]]| {
        let corners: Vec<u32> = (0..at.len() as u32).collect();
        runs(Shape::Points(1.0), at, &corners).len() == 1
    };
    // Neighbours along x and y, each at its pixel's centre or somewhat off it.
    assert!(one_run(&[
        [10.5, 10.5],
        [11.5, 10.5],
        [10.5, 11.5],
        [12.3, 10.7]
    ]));
    // Two in one pixel; one at the border of two.
    assert!(!one_run(&[[10.3, 10.5], [10.7, 10.5]]));
    assert!(!one_run(&[[10.5, 10.5], [11.0, 10.5]]));
    // Larger ones reach further, and smaller ones are a pixel at most.
    let two = |side: f32, x: f32| {
        runs(Shape::Points(side), &[[20.5, 20.5], [x, 20.5]], &[0, 1]).len() == 1
    };
    assert!(!two(8.0, 28.5));
    assert!(two(8.0, 30.5));
    assert!(two(0.25, 21.5) && !two(0.25, 21.0));
}

#[test]
fn lines_are_apart_in_rows_of_their_own() {
    let two = |reach: f32, lines: [[f32; 2]; 4]| {
        runs(Shape::Lines(f64::from(reach)), &lines, &[0, 1, 2, 3]).len() == 1
    };
    let [a, b] = [[10.0, 20.5], [60.0, 20.5]];
    assert!(two(0.7, [a, b, [10.0, 21.5], [60.0, 21.5]]));
    assert!(two(0.7, [a, b, [62.0, 20.5], [90.0, 20.5]]));
    // End to end, across, and beside each other by a rule that strays a pixel.
    assert!(!two(0.7, [a, b, b, [90.0, 20.5]]));
    assert!(!two(0.7, [a, b, [30.5, 10.0], [30.5, 40.0]]));
    assert!(!two(1.5, [a, b, [10.0, 21.5], [60.0, 21.5]]));
}

#[test]
fn a_draw_too_large_is_not_looked_at() {
    let row = |count: usize| {
        let at: Vec<_> = (0..count).map(|i| [i as f32 + 0.5, 10.5]).collect();
        let corners: Vec<u32> = (0..count as u32).collect();
        runs(Shape::Points(1.0), &at, &corners).len()
    };
    assert_eq!(row(100), 1);
    // Too many pairs in one row; too many primitives.
    assert_eq!(row(MOST), MOST);
    assert_eq!(row(MOST + 1), MOST + 1);
}

/// The run of a primitive that overlaps several before it begins after the last of them, in
/// whatever order they are found.
#[test]
fn a_run_ends_at_the_last_overlap() {
    // The second lies over the first alone, the fourth over the first and the third.
    let mut at = vec![[50.5, 50.5], [42.5, 50.5], [62.5, 42.5], [56.5, 50.5]];
    at.extend((0..4).map(|i| [100.5 + 20.0 * i as f32, 50.5]));
    let ends = |at: &[[f32; 2]]| runs(Shape::Points(8.0), at, &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(ends(&at), [[0, 1], [1, 3], [3, 8]]);
    // The same upside down.
    at.iter_mut().for_each(|p| p[1] = 100.0 - p[1]);
    assert_eq!(ends(&at), [[0, 1], [1, 3], [3, 8]]);
}

#[test]
fn runs_end_where_a_triangle_meets_one_before_it() {
    let square = |x: f32| [[x, 10.0], [x + 50.0, 10.0], [x, 60.0], [x + 50.0, 60.0]];
    let at: Vec<_> = [10.0, 110.0, 30.0].into_iter().flat_map(square).collect();
    // The third quad lies over the first.
    let corners: Vec<u32> = (0..3)
        .flat_map(|q| [0, 1, 2, 2, 1, 3].map(|c| 4 * q + c))
        .collect();
    assert_eq!(runs(Shape::Triangles, &at, &corners), [[0, 4], [4, 6]]);
}

#[test]
fn a_vertex_no_one_can_place_has_no_spot() {
    let of = |v: [f32; 4]| Spot::of(&PIXELS, v, TARGET).map(|spot| spot.inside);
    assert_eq!(of([500.0, 500.0, 0.0, 1.0]), Some(true));
    // On the target's own border, as a quad over all of it lies.
    assert_eq!(of([0.0, 1000.0, 0.0, 1.0]), Some(true));
    for out in [
        [-1.0, 500.0, 0.0, 1.0],
        [500.0, 500.0, -0.1, 1.0],
        [500.0, 500.0, 1.1, 1.0],
    ] {
        assert_eq!(of(out), Some(false), "{out:?}");
    }
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    for none in [
        [500.0, 500.0, 0.0, 0.0],
        [500.0, 500.0, 0.0, -1.0],
        [500.0, 500.0, 0.0, 1e-30],
        [nan, 500.0, 0.0, 1.0],
        [inf, 500.0, 0.0, 1.0],
        [500.0, 500.0, 0.0, nan],
        [500.0, 500.0, 0.0, inf],
        [500.0, 500.0, nan, 1.0],
        [1e30, 500.0, 0.0, 1.0],
    ] {
        assert_eq!(of(none), None, "{none:?}");
    }
}

/// A device may flush a number below the smallest normal one that the matrix then scales, and has
/// an infinity past the largest.
#[test]
fn a_vertex_past_a_float_s_range_has_no_spot() {
    let of = |scale: f32, x: f32, w: f32| {
        let mut m = PIXELS;
        m[0][0] = scale;
        m[3][3] = w;
        Spot::of(&m, [x, 0.0, 0.0, 1.0], TARGET).is_some()
    };
    assert!(of(0.002, 500.0, 1.0));
    assert!(!of(6.9e36, 8.77e-39, 1.0));
    assert!(!of(0.002, 500.0, 3e38));
}

/// Against a rasterizer of its own: random triangles, each vertex on either step of the device's
/// grid beside it, never cover a pixel's centre twice where the check says they are apart.
#[test]
fn what_is_apart_covers_no_centre_twice() {
    let mut seed = 1_u64;
    let mut random = move |n: u64| {
        seed =
            (seed.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    let (mut proven, mut covered) = (0, 0);
    for _ in 0..20_000 {
        // Few places, so that corners and edges are shared, on centres, between pixels and near.
        let at: Vec<[f32; 2]> = (0..5)
            .map(|_| [0, 1].map(|_| 500.0 + random(16) as f32 / 2.0 + random(4) as f32 / 512.0))
            .collect();
        let corners: [u32; 6] = std::array::from_fn(|_| random(5) as u32);
        if runs(Shape::Triangles, &at, &corners).len() != 1 {
            continue;
        }
        proven += 1;
        // Places in 1/256 of a pixel, a centre moved off every edge it may lie on: right by less
        // than any distance here, and down by less still, as the top-left rule has it.
        const FINE: i64 = 1 << 20;
        let snapped: Vec<[i64; 2]> = (at.iter())
            .map(|p| p.map(|c| (f64::from(c) * 256.0).floor() as i64 + random(2) as i64))
            .map(|p| p.map(|c| (c - 500 * 256) * FINE))
            .collect();
        let inside = |t: &[u32], s: [i64; 2]| {
            let cross = |a: u32, b: u32| {
                let ([ax, ay], [bx, by]) = (snapped[a as usize], snapped[b as usize]);
                let of = |a: i64, b: i64| i128::from(a) * i128::from(b);
                of(bx - ax, s[1] - ay) - of(by - ay, s[0] - ax)
            };
            let sides = [cross(t[0], t[1]), cross(t[1], t[2]), cross(t[2], t[0])];
            sides.iter().all(|&s| s > 0) || sides.iter().all(|&s| s < 0)
        };
        for y in 0..9 {
            for x in 0..9 {
                let s = [(x * 256 + 128) * FINE + 1024, (y * 256 + 128) * FINE + 1];
                let both = [&corners[..3], &corners[3..]].map(|t| inside(t, s));
                assert!(both != [true; 2], "{at:?} {corners:?} at {x} {y}");
                covered += usize::from(both != [false; 2]);
            }
        }
    }
    assert!(
        proven > 1000 && covered > 1000,
        "{proven} pairs apart, {covered} pixels"
    );
}
