//! Simplices — how a table whose samples fill no grid is read.
//!
//! The samples are joined into **simplices**: triangles for two variables,
//! tetrahedra for three, their equivalent for four. The simplices fill the
//! convex hull of the samples, the table's **domain**, without overlapping; the
//! value at a point is linear between the corners of the one that holds it.
//!
//! # Which simplices
//!
//! Each variable is divided by its range, so that units do not matter, and each
//! sample `p` lifted to the height `|p|²` along one more axis. The simplices are
//! the faces of the lower side of the lifted cloud, which makes them Delaunay's.
//! Samples on one circle, such as the corners of a grid cell, leave a choice between
//! several; two small terms added to the height settle it.
//!
//! # Independence from the order
//!
//! The variables are taken in the order of their own values, then the samples in
//! the order of their abscissas. Neither the order in which the samples were
//! given nor that of the variables enters the result: two variables of the same
//! values are told apart by their names.

use super::evolution::{Weights, MAX_ABSCISSAS};
use crate::error::{PyrucastError, Result};
use crate::parallel::*;
use crate::splitmix::splitmix_unit;
use nalgebra::{SMatrix, SVector};
use std::collections::HashMap;

/// The most corners a simplex has.
const CORNERS: usize = MAX_ABSCISSAS + 1;
/// No simplex across this face: it bounds the domain.
const OUTSIDE: usize = usize::MAX;
/// The weight under which a point is off a simplex, its corners weighing 1.
const TOLERANCE: f64 = 1e-7;
/// The distance, in ranges of the variables, under which samples are aligned.
const FLAT: f64 = 1e-6;
/// The farthest coordinate read, in ranges of the variables: one beyond it, even
/// at infinity, is brought back to it. Farther, rounding would misplace the
/// nearest point.
const FAR: f64 = 1e6;

/// Each variable over its range; those past the table's are 0.
type Point = SVector<f64, MAX_ABSCISSAS>;
/// One weight per corner; those past the simplex's are 0.
type CornerWeights = SVector<f64, CORNERS>;
/// `matrix · (x, 1)` gives the weights of the corners at `x`.
type WeightMatrix = SMatrix<f64, CORNERS, CORNERS>;

/// The samples of a table, in an order and at a scale of their own.
pub(super) struct Cloud {
    /// The variables of the table, in the order the points take them.
    axes: Vec<usize>,
    low: Point,
    range: Point,
    /// The sample each point is.
    samples: Vec<usize>,
    points: Vec<Point>,
}

impl Cloud {
    /// `abscissas` holds one number per name and per sample.
    pub(super) fn new(abscissas: &[f64], names: &[String]) -> Self {
        let dims = names.len();
        let values = |a: usize| abscissas.iter().skip(a).step_by(dims).copied();
        let bounds: Vec<(f64, f64)> = (0..dims)
            .map(|a| {
                let low = values(a).fold(f64::INFINITY, f64::min);
                let high = values(a).fold(f64::NEG_INFINITY, f64::max);
                // A variable of a single value keeps a range of 1: its points are flat.
                (low, if high > low { high - low } else { 1.0 })
            })
            .collect();
        let mut columns: Vec<(Vec<f64>, &str, usize)> = names
            .iter()
            .enumerate()
            .map(|(a, name)| {
                let (low, range) = bounds[a];
                // Rounded: a change of unit does not change the order.
                let mut column: Vec<f64> = values(a)
                    .map(|v| ((v - low) / range * 2f64.powi(30)).round())
                    .collect();
                column.sort_by(f64::total_cmp);
                (column, name.as_str(), a)
            })
            .collect();
        columns.sort_by(|a, b| a.partial_cmp(b).expect("non-NaN abscissas"));
        let axes: Vec<usize> = columns.iter().map(|c| c.2).collect();
        let mut low = Point::zeros();
        let mut range = Point::repeat(1.0);
        for (k, &a) in axes.iter().enumerate() {
            (low[k], range[k]) = bounds[a];
        }
        let mut samples: Vec<usize> = (0..abscissas.len() / dims).collect();
        let along = |s: usize| axes.iter().map(move |&a| abscissas[s * dims + a]);
        samples.sort_by(|&s, &t| along(s).partial_cmp(along(t)).expect("non-NaN abscissas"));
        let mut cloud = Self {
            axes,
            low,
            range,
            samples,
            points: Vec::new(),
        };
        cloud.points = cloud
            .samples
            .iter()
            .map(|&s| cloud.point(&abscissas[s * dims..(s + 1) * dims]))
            .collect();
        cloud
    }

    fn point(&self, x: &[f64]) -> Point {
        let mut p = Point::zeros();
        for (k, &a) in self.axes.iter().enumerate() {
            p[k] = (x[a] - self.low[k]) / self.range[k];
        }
        p
    }

    /// Points that span the cloud: the first, then each time the one farthest
    /// from the space the previous ones span.
    fn frame(&self) -> Vec<usize> {
        let mut frame = vec![0];
        let mut off: Vec<Point> = self.points.iter().map(|p| p - self.points[0]).collect();
        while frame.len() <= self.axes.len() {
            let far = (0..off.len()).fold(0, |m, i| {
                if off[i].norm_squared() > off[m].norm_squared() {
                    i
                } else {
                    m
                }
            });
            if off[far].norm() < FLAT {
                break;
            }
            let direction = off[far].normalize();
            for o in &mut off {
                *o -= direction * direction.dot(o);
            }
            frame.push(far);
        }
        frame
    }

    /// Whether the samples are aligned — for three variables, in one plane:
    /// they then bound no domain.
    pub(super) fn is_flat(&self) -> bool {
        self.frame().len() <= self.axes.len()
    }

    /// The height each point is lifted to.
    fn heights(&self) -> Vec<f64> {
        self.points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                // Pseudo-random, in [0, 1): samples that the second term
                // leaves on one circle are told apart by the third.
                let scrambled = splitmix_unit(i as u64);
                // The second term cuts every cell of a grid along the same diagonal.
                p.norm_squared() - 1e-5 * p.sum().powi(2) + 1e-9 * scrambled
            })
            .collect()
    }

    /// Not a number when the corners are aligned, which only rounding brings
    /// about: the simplex then has no neighbour, and `Simplices::new` refuses.
    fn weight_matrix(&self, corners: &[usize; CORNERS]) -> WeightMatrix {
        // One column (p, 1) per corner; past the table's variables, the
        // identity, which gives the missing corners a weight of 0.
        WeightMatrix::from_fn(|row, k| {
            if k > self.axes.len() {
                if row + 1 == k {
                    1.0
                } else {
                    0.0
                }
            } else if row == MAX_ABSCISSAS {
                1.0
            } else {
                self.points[corners[k]][row]
            }
        })
        .try_inverse()
        .unwrap_or_else(|| WeightMatrix::repeat(f64::NAN))
    }

    /// The heights of the corners of a simplex.
    fn at_corners(&self, heights: &[f64], corners: &[usize; CORNERS]) -> CornerWeights {
        CornerWeights::from_fn(|k, _| {
            if k > self.axes.len() {
                0.0
            } else {
                heights[corners[k]]
            }
        })
    }

    /// A first simplex of the lower side: from the frame, the plane through the
    /// corners is lowered over one fixed point until no lifted point is under it.
    fn lowest(&self, heights: &[f64]) -> [usize; CORNERS] {
        let mut corners = [OUTSIDE; CORNERS];
        for (corner, i) in corners.iter_mut().zip(self.frame()) {
            *corner = i;
        }
        let dims = self.axes.len();
        // Inside the frame, and on no face of any simplex: irrational weights.
        let mut over = Point::zeros();
        let mut total = 0.0;
        for k in 0..=dims {
            let w = (k as f64 + 2.0).sqrt();
            over += self.points[corners[k]] * w;
            total += w;
        }
        let over = (over / total).push(1.0);
        let mut lowest = corners;
        let mut height = f64::INFINITY;
        loop {
            let matrix = self.weight_matrix(&corners);
            let plane = self.at_corners(heights, &corners);
            let held = matrix * over;
            // Each step lowers the plane over `over`, so that none is taken
            // twice; the first that does not finds no point under the plane.
            if held.dot(&plane) < height {
                (lowest, height) = (corners, held.dot(&plane));
            } else {
                lowest[..=dims].sort_unstable();
                return lowest;
            }
            // How far under the plane, against what rounding makes of the sum.
            let under = |i: usize| {
                let w = matrix * self.points[i].push(1.0);
                (w.dot(&plane) - heights[i]) / w.lp_norm(1)
            };
            let (_, i) = (0..self.points.len())
                .map(|i| (under(i), i))
                .fold((f64::NEG_INFINITY, 0), |m, d| if d.0 > m.0 { d } else { m });
            // The corner to give up is the one that keeps `over` inside.
            let w = matrix * self.points[i].push(1.0);
            let (_, k) = (0..=dims)
                .filter(|&k| w[k] > TOLERANCE)
                .map(|k| (held[k] / w[k], k))
                .fold((f64::INFINITY, 0), |m, r| if r.0 < m.0 { r } else { m });
            corners[k] = i;
        }
    }

    /// Per corner of a simplex, the point that replaces it in the neighbour
    /// across the opposite face: the plane tilts about that face until it
    /// touches one.
    fn across(
        &self,
        heights: &[f64],
        corners: &[usize; CORNERS],
        matrix: &WeightMatrix,
    ) -> [usize; CORNERS] {
        let plane = self.at_corners(heights, corners);
        let mut touched = [(f64::INFINITY, OUTSIDE); CORNERS];
        for (i, p) in self.points.iter().enumerate() {
            let w = matrix * p.push(1.0);
            let above = heights[i] - w.dot(&plane);
            for (k, t) in touched.iter_mut().enumerate() {
                if w[k] < -TOLERANCE && above / -w[k] < t.0 {
                    *t = (above / -w[k], i);
                }
            }
        }
        touched.map(|t| t.1)
    }
}

fn confused_err() -> PyrucastError {
    PyrucastError::Message(
        "evolution: the samples of a table that is not a full grid are too close to each other, \
         or too nearly aligned, to be joined — tabulate the logarithm of a variable given by \
         decades, give one value to abscissas that differ by rounding, or fill the grid"
            .into(),
    )
}

/// The simplices that fill the domain of a table.
pub(super) struct Simplices {
    cloud: Cloud,
    /// The points at the corners of each simplex.
    corners: Vec<[usize; CORNERS]>,
    /// The simplex across the face opposite to each corner.
    neighbours: Vec<[usize; CORNERS]>,
    matrices: Vec<WeightMatrix>,
    /// The faces that bound the domain: a simplex, and the corner opposite.
    boundary: Vec<(usize, usize)>,
}

impl Simplices {
    /// The simplices of a cloud, found from a first one by crossing faces. Errors
    /// when rounding confuses them, samples being too close to each other or too
    /// nearly aligned.
    pub(super) fn new(cloud: Cloud) -> Result<Self> {
        // Checked again here, although the constructor found the samples not flat:
        // when they are nearly so, the order that the names give the variables can
        // change the answer.
        if cloud.is_flat() {
            return Err(confused_err());
        }
        let heights = cloud.heights();
        let first = cloud.lowest(&heights);
        let mut known = HashMap::from([(first, 0)]);
        let mut corners = vec![first];
        let mut neighbours: Vec<[usize; CORNERS]> = Vec::new();
        let mut matrices = Vec::new();
        let mut boundary = Vec::new();
        while neighbours.len() < corners.len() {
            // The simplices found by the previous round, each on its own; what
            // they touch is then numbered in their order.
            let round: Vec<(WeightMatrix, [usize; CORNERS])> = corners[neighbours.len()..]
                .par_iter()
                .with_min_len(MIN_PARALLEL_LEN / CORNERS)
                .map(|here| {
                    let matrix = cloud.weight_matrix(here);
                    (matrix, cloud.across(&heights, here, &matrix))
                })
                .collect();
            for (matrix, mut across) in round {
                let s = neighbours.len();
                for (k, n) in across.iter_mut().enumerate().take(cloud.axes.len() + 1) {
                    if *n == OUTSIDE {
                        boundary.push((s, k));
                        continue;
                    }
                    let mut there = corners[s];
                    there[k] = *n;
                    there.sort_unstable();
                    *n = *known.entry(there).or_insert_with(|| {
                        corners.push(there);
                        corners.len() - 1
                    });
                }
                neighbours.push(across);
                matrices.push(matrix);
            }
            // Two simplices see each other across their face, or the next rounds
            // would pile up simplices that overlap.
            let seen_back = |(s, across): (usize, &[usize; CORNERS])| {
                let mut crossed = across.iter().filter_map(|&n| neighbours.get(n));
                crossed.all(|back| back.contains(&s))
            };
            if !neighbours.iter().enumerate().all(seen_back) {
                return Err(confused_err());
            }
        }
        let simplices = Self {
            cloud,
            corners,
            neighbours,
            matrices,
            boundary,
        };
        if (0..simplices.cloud.points.len()).all(|i| simplices.reads_back(i)) {
            Ok(simplices)
        } else {
            Err(confused_err())
        }
    }

    /// Whether the value read at sample `i` is its own.
    fn reads_back(&self, i: usize) -> bool {
        let (s, w) = self.walk(&self.cloud.points[i]);
        (0..=self.cloud.axes.len()).any(|k| {
            let own = CornerWeights::ith(k, 1.0);
            self.corners[s][k] == i && (w - own).amax() < TOLERANCE
        })
    }

    /// The weights of the samples at the point of the domain nearest to `x`,
    /// and its distance to `x`, each variable over its range: 0 inside, not a
    /// number when `x` is not.
    pub(super) fn nearest(&self, x: &[f64]) -> (Weights, f64) {
        let p = self.cloud.point(x).map(|c| c.clamp(-FAR, FAR));
        let (s, w) = self.walk(&p);
        if w[self.lightest(&w)] >= -TOLERANCE {
            return (self.weigh(s, &w), 0.0);
        }
        let corner = self.cloud.points[self.corners[s][0]];
        let mut best = (corner, s, CornerWeights::ith(0, 1.0));
        self.approach(s, &p, p, &[Point::zeros(); CORNERS], &mut best);
        // The nearest point is on a face `p` is beyond.
        for &(s, k) in &self.boundary {
            if self.matrices[s].row(k).dot(&p.push(1.0).transpose()) < 0.0 {
                self.approach(s, &p, p, &[Point::zeros(); CORNERS], &mut best);
            }
        }
        (self.weigh(best.1, &best.2), (p - best.0).norm())
    }

    /// The simplex that holds `p`, or the one at the edge of the domain where
    /// the way to `p` stops, and the weights of its corners at `p`.
    fn walk(&self, p: &Point) -> (usize, CornerWeights) {
        let at = |s: usize| (s, self.matrices[s] * p.push(1.0));
        let (mut s, mut w) = at(0);
        // The way crosses no simplex twice: past their number, `p` is on a face
        // whose two sides rounding confuses.
        for _ in &self.corners {
            let k = self.lightest(&w);
            if w[k] >= -TOLERANCE || self.neighbours[s][k] == OUTSIDE {
                break;
            }
            (s, w) = at(self.neighbours[s][k]);
        }
        (s, w)
    }

    /// The corner of least weight.
    fn lightest(&self, w: &CornerWeights) -> usize {
        (1..=self.cloud.axes.len()).fold(0, |m, k| if w[k] < w[m] { k } else { m })
    }

    /// Keep in `best` the point of simplex `s` nearest to `p`, if it is nearer.
    /// `q` is the projection of `p` on the face left once some corners are given
    /// up; `normals` holds, for each of these, a direction normal to that face,
    /// all orthonormal, and zero for the others. When `q` is off the face, the
    /// nearest point is on one of the smaller faces `q` is beyond.
    fn approach(
        &self,
        s: usize,
        p: &Point,
        q: Point,
        normals: &[Point; CORNERS],
        best: &mut (Point, usize, CornerWeights),
    ) {
        let mut w = self.matrices[s] * q.push(1.0);
        let mut on_face = true;
        for k in 0..=self.cloud.axes.len() {
            if w[k] >= -TOLERANCE || normals[k] != Point::zeros() {
                continue;
            }
            on_face = false;
            // The weight of corner `k` grows along this direction; without its
            // part along the normals, moving along it stays on the face.
            let mut n: Point = self.matrices[s]
                .fixed_view::<1, MAX_ABSCISSAS>(k, 0)
                .transpose();
            for u in normals {
                n -= u * u.dot(&n);
            }
            let mut normals = *normals;
            normals[k] = n.normalize();
            let q = q - n * (w[k] / n.norm_squared());
            self.approach(s, p, q, &normals, best);
        }
        if !on_face {
            return;
        }
        // Placed again from the corners kept: the rounding of the projections
        // grows with the distance of `p`.
        for (w, normal) in w.iter_mut().zip(normals) {
            if *normal != Point::zeros() {
                *w = 0.0;
            }
        }
        w /= w.sum();
        let q: Point = (0..=self.cloud.axes.len())
            .map(|k| self.cloud.points[self.corners[s][k]] * w[k])
            .sum();
        // The difference of the two squared distances: far away, rounding makes
        // the distances equal.
        if (q - best.0).dot(&(p * 2.0 - q - best.0)) > 0.0 {
            *best = (q, s, w);
        }
    }

    fn weigh(&self, s: usize, w: &CornerWeights) -> Weights {
        let mut out = Weights::new();
        for k in 0..=self.cloud.axes.len() {
            out.push(self.cloud.samples[self.corners[s][k]], w[k]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::containers::evolution::default_abscissa_types;

    /// How many clouds are drawn, per number of variables.
    const DRAWS: [usize; CORNERS] = [0, 0, 40, 10, 3];

    /// In `[0, 1)`, the same at every run.
    fn random(seed: usize) -> f64 {
        splitmix_unit(seed as u64)
    }

    /// Samples in the unit box with all its vertices, so that the domain is the
    /// box: a grid of `values` with missing nodes, whose square holes leave samples
    /// on one circle.
    fn holed(dims: usize, seed: usize, values: &[f64]) -> Vec<Vec<f64>> {
        let mut nodes = vec![Vec::new()];
        for _ in 0..dims {
            nodes = nodes
                .iter()
                .flat_map(|p: &Vec<f64>| values.iter().map(move |v| [&p[..], &[*v]].concat()))
                .collect();
        }
        let mut i = 1000 * seed;
        nodes.retain(|p| {
            i += 1;
            is_vertex_of_the_box(p) || random(i) > 0.3
        });
        nodes
    }

    fn is_vertex_of_the_box(p: &[f64]) -> bool {
        p.iter().all(|&c| c == 0.0 || c == 1.0)
    }

    /// Scattered samples, and all the vertices of the unit box.
    fn scattered(dims: usize, seed: usize) -> Vec<Vec<f64>> {
        let mut samples = holed(dims, seed, &[0.0, 1.0]);
        for i in 0..[0, 0, 45, 56, 65][dims] {
            let at = 1000 * seed + 10 * i;
            samples.push((0..dims).map(|a| random(at + a)).collect());
        }
        samples
    }

    fn simplices(samples: &[Vec<f64>]) -> Simplices {
        let names = default_abscissa_types(samples[0].len());
        Simplices::new(Cloud::new(&samples.concat(), &names)).unwrap()
    }

    /// The simplices fill the box exactly once, also when samples are close to
    /// each other.
    #[test]
    fn simplices_fill_the_domain_once() {
        for dims in 2..=4 {
            let factorial = (1..=dims).product::<usize>() as f64;
            let close = [0.0, 0.0, 1e-3, 2e-3, 2e-2][dims];
            let even: &[f64] = if dims < 4 {
                &[0.0, 0.25, 0.5, 0.75, 1.0]
            } else {
                &[0.0, 0.5, 1.0]
            };
            let clouds = (0..DRAWS[dims]).flat_map(|seed| {
                [
                    scattered(dims, seed),
                    holed(dims, seed, even),
                    holed(dims, seed, &[0.0, close, 1.0 - close, 1.0]),
                ]
            });
            for (i, cloud) in clouds.enumerate() {
                let t = simplices(&cloud);
                let volume: f64 = t
                    .matrices
                    .iter()
                    .map(|m| 1.0 / (factorial * m.determinant().abs()))
                    .sum();
                assert!(
                    (volume - 1.0).abs() < 1e-9,
                    "{dims} variables, cloud {i}: {volume}"
                );
            }
        }
    }

    /// Values of a grid written with differences of 1e-7: the samples are refused,
    /// or joined into simplices that fill the domain once.
    #[test]
    fn samples_that_rounding_confuses_are_never_joined_wrongly() {
        for seed in 0..DRAWS[2] {
            let mut cloud = holed(2, seed, &[0.0, 0.25, 0.5, 0.75, 1.0]);
            for (i, c) in cloud.iter_mut().flatten().enumerate() {
                *c += 1e-7 * random(1000 * seed + i);
            }
            let names = default_abscissa_types(2);
            if let Ok(t) = Simplices::new(Cloud::new(&cloud.concat(), &names)) {
                let area: f64 = t.matrices.iter().map(|m| 0.5 / m.determinant().abs()).sum();
                assert!((area - 1.0).abs() < 1e-5, "seed {seed}: {area}");
            }
        }
    }

    /// The point kept for one outside is the nearest: no sample lies beyond the
    /// plane through it that faces the point asked for. Holds for any convex
    /// domain, here one without the vertices of the box.
    #[test]
    fn a_point_outside_is_brought_to_the_nearest_of_the_domain() {
        for dims in 2..=4 {
            // The last for two variables: rounding puts a corner of its lowest
            // simplex under the plane of that very simplex.
            for seed in (0..DRAWS[dims]).chain([1069]) {
                let cloud: Vec<Vec<f64>> = scattered(dims, seed)
                    .into_iter()
                    .filter(|p| !is_vertex_of_the_box(p))
                    .collect();
                let t = simplices(&cloud);
                for i in 0..40 {
                    let x: Vec<f64> = (0..dims)
                        .map(|a| 4.0 * random(7919 * seed + 10 * i + a) - 1.5)
                        .collect();
                    let (weights, distance) = t.nearest(&x);
                    let p = t.cloud.point(&x);
                    let q: Point = weights
                        .iter()
                        .map(|(s, w)| t.cloud.point(&cloud[s]) * w)
                        .sum();
                    assert!(((p - q).norm() - distance).abs() < 1e-7);
                    for s in &t.cloud.points {
                        assert!(
                            (p - q).dot(&(s - q)) < 1e-6,
                            "{dims} variables, seed {seed}"
                        );
                    }
                }
            }
        }
    }

    /// Far away too, where all the points of a side are nearly as distant: on a
    /// box, the nearest point has the coordinates that were in range.
    #[test]
    fn a_far_point_is_brought_to_the_nearest_of_the_domain() {
        for dims in 2..=4 {
            for seed in 0..DRAWS[dims] {
                let mut cloud = scattered(dims, seed);
                for i in 0..20 {
                    let at = 1_000_000 + 1000 * seed + 10 * i;
                    let mut on_side: Vec<f64> = (0..dims).map(|a| random(at + a)).collect();
                    on_side[0] = 1.0;
                    cloud.push(on_side);
                }
                let t = simplices(&cloud);
                for i in 0..40 {
                    let mut x: Vec<f64> = (0..dims)
                        .map(|a| random(2_000_000 + 1000 * seed + 10 * i + a))
                        .collect();
                    x[0] = 1e5;
                    let (weights, _) = t.nearest(&x);
                    x[0] = 1.0;
                    for (a, exact) in x.iter().enumerate() {
                        let near: f64 = weights.iter().map(|(s, w)| cloud[s][a] * w).sum();
                        assert!((near - exact).abs() < 1e-5, "{dims} variables, seed {seed}");
                    }
                }
            }
        }
    }

    #[test]
    fn aligned_samples_are_flat() {
        let flat = |samples: &[[f64; 2]]| {
            Cloud::new(&samples.concat(), &default_abscissa_types(2)).is_flat()
        };
        // On a slant, in units a thousand times apart.
        assert!(flat(&[[0.0, 0.0], [1.0, 1000.0], [3.0, 3000.0]]));
        assert!(!flat(&[[0.0, 0.0], [1.0, 1000.0], [3.0, 3100.0]]));
    }
}
