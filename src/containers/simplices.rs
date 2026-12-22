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
//! Samples on one circle, as the corners of a grid cell, leave a choice between
//! several; two small terms added to the height settle it.
//!
//! # Independence from the order
//!
//! The variables are taken in the order of their own values, then the samples in
//! the order of their abscissas. Neither the order in which the samples were
//! given nor that of the variables enters the result.

use super::evolution::{Weights, MAX_ABSCISSAS};
use crate::parallel::*;
use crate::splitmix::splitmix;
use nalgebra::{SMatrix, SVector};
use std::collections::HashMap;

/// The most corners a simplex has.
const CORNERS: usize = MAX_ABSCISSAS + 1;
/// No simplex across this face: it bounds the domain.
const OUTSIDE: usize = usize::MAX;
/// The weight under which a point is off a simplex, its corners weighing 1.
const TOLERANCE: f64 = 1e-9;
/// The distance, in ranges of the variables, under which samples are aligned.
const FLAT: f64 = 1e-6;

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
        let mut columns: Vec<(Vec<f64>, &str, usize)> = names
            .iter()
            .enumerate()
            .map(|(a, name)| {
                let mut column: Vec<f64> =
                    abscissas.iter().skip(a).step_by(dims).copied().collect();
                column.sort_by(f64::total_cmp);
                (column, name.as_str(), a)
            })
            .collect();
        columns.sort_by(|a, b| a.partial_cmp(b).expect("non-NaN abscissas"));
        let axes: Vec<usize> = columns.iter().map(|c| c.2).collect();
        let mut low = Point::zeros();
        let mut range = Point::repeat(1.0);
        for (k, (column, ..)) in columns.iter().enumerate() {
            low[k] = column[0];
            // A variable of a single value keeps a range of 1: its points are flat.
            if column[column.len() - 1] > column[0] {
                range[k] = column[column.len() - 1] - column[0];
            }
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
                // In [0, 1), without pattern: samples that the second term
                // leaves on one circle are told apart by the third.
                let scrambled = (splitmix(i as u64) >> 11) as f64 / (1u64 << 53) as f64;
                // The second term cuts every cell of a grid along the same diagonal.
                p.norm_squared() - 1e-5 * p.sum().powi(2) + 1e-9 * scrambled
            })
            .collect()
    }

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
        .expect("the corners of a simplex are not aligned")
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
        loop {
            let matrix = self.weight_matrix(&corners);
            let plane = self.at_corners(heights, &corners);
            // How far under the plane, against what rounding makes of the sum.
            let under = |i: usize| {
                let w = matrix * self.points[i].push(1.0);
                (w.dot(&plane) - heights[i]) / w.lp_norm(1)
            };
            let (depth, i) = (0..self.points.len())
                .map(|i| (under(i), i))
                .fold((0.0, 0), |m, d| if d.0 > m.0 { d } else { m });
            if depth < 1e-14 {
                corners[..=dims].sort_unstable();
                return corners;
            }
            // The corner to give up is the one that keeps `over` inside.
            let (held, w) = (matrix * over, matrix * self.points[i].push(1.0));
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
    /// The simplices of a cloud that is not [flat](Cloud::is_flat), found from a
    /// first one by crossing faces.
    pub(super) fn new(cloud: Cloud) -> Self {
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
        }
        Self {
            cloud,
            corners,
            neighbours,
            matrices,
            boundary,
        }
    }

    /// The weights of the samples at the point of the domain nearest to `x`,
    /// and its distance to `x`, each variable over its range: 0 inside.
    pub(super) fn nearest(&self, x: &[f64]) -> (Weights, f64) {
        let p = self.cloud.point(x);
        let (s, w) = self.walk(&p);
        if w[self.lightest(&w)] >= -TOLERANCE {
            return (self.weigh(s, &w), 0.0);
        }
        let mut best = (f64::INFINITY, s, w);
        // The way to `p` stopped near the point sought: what is found there
        // rules out most of the other faces.
        self.approach(s, &p, p, &[Point::zeros(); CORNERS], &mut best);
        for &(s, k) in &self.boundary {
            // A face `p` is beyond is no nearer than its plane.
            let row = self.matrices[s].row(k);
            let beyond = -row.dot(&p.push(1.0).transpose());
            let slope = row.fixed_columns::<MAX_ABSCISSAS>(0).norm();
            if beyond > 0.0 && beyond < best.0 * slope {
                self.approach(s, &p, p, &[Point::zeros(); CORNERS], &mut best);
            }
        }
        (self.weigh(best.1, &best.2), best.0)
    }

    /// The simplex that holds `p`, or the one at the edge of the domain where
    /// the way to `p` stops, and the weights of its corners at `p`.
    fn walk(&self, p: &Point) -> (usize, CornerWeights) {
        let mut s = 0;
        loop {
            let w = self.matrices[s] * p.push(1.0);
            let k = self.lightest(&w);
            if w[k] < -TOLERANCE && self.neighbours[s][k] != OUTSIDE {
                s = self.neighbours[s][k];
            } else {
                return (s, w);
            }
        }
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
        best: &mut (f64, usize, CornerWeights),
    ) {
        let w = self.matrices[s] * q.push(1.0);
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
        let distance = (p - q).norm();
        if on_face && distance < best.0 {
            *best = (distance, s, w);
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
        (splitmix(seed as u64) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The nodes of the grid of `n` even values per variable.
    fn grid(dims: usize, n: usize) -> Vec<Vec<f64>> {
        let mut nodes = vec![Vec::new()];
        for _ in 0..dims {
            nodes = nodes
                .iter()
                .flat_map(|p: &Vec<f64>| {
                    (0..n).map(move |i| [&p[..], &[i as f64 / (n - 1) as f64]].concat())
                })
                .collect();
        }
        nodes
    }

    fn is_vertex_of_the_box(p: &[f64]) -> bool {
        p.iter().all(|&c| c == 0.0 || c == 1.0)
    }

    /// Samples in the unit box with all its vertices, so that the domain is the
    /// box: a grid missing nodes, whose square holes leave samples on one
    /// circle, or scattered ones.
    fn samples(dims: usize, seed: usize, holes: bool) -> Vec<Vec<f64>> {
        let n = [0, 0, 7, 4, 3][dims];
        grid(dims, n)
            .into_iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let at = 1000 * seed + 10 * i;
                if is_vertex_of_the_box(&p) {
                    Some(p)
                } else if holes {
                    (random(at) > 0.3).then_some(p)
                } else {
                    Some((0..dims).map(|a| random(at + a)).collect())
                }
            })
            .collect()
    }

    fn simplices(samples: &[Vec<f64>]) -> Simplices {
        let names = default_abscissa_types(samples[0].len());
        Simplices::new(Cloud::new(&samples.concat(), &names))
    }

    /// The simplices fill the box exactly once, and each is the neighbour of its
    /// neighbours, whatever the samples.
    #[test]
    fn simplices_fill_the_domain_once() {
        for dims in 2..=4 {
            let factorial = (1..=dims).product::<usize>() as f64;
            for (seed, holes) in (0..DRAWS[dims]).flat_map(|s| [(s, true), (s, false)]) {
                let t = simplices(&samples(dims, seed, holes));
                let volume: f64 = t
                    .matrices
                    .iter()
                    .map(|m| 1.0 / (factorial * m.determinant().abs()))
                    .sum();
                assert!(
                    (volume - 1.0).abs() < 1e-9,
                    "{dims} variables, seed {seed}, holes {holes}: {volume}"
                );
                for (s, neighbours) in t.neighbours.iter().enumerate() {
                    for &n in neighbours.iter().filter(|&&n| n != OUTSIDE) {
                        assert!(t.neighbours[n].contains(&s));
                    }
                }
            }
        }
    }

    /// The point kept for one outside is the nearest: no sample lies beyond the
    /// plane through it that faces the point asked for. Holds for any convex
    /// domain, here one without the vertices of the box.
    #[test]
    fn a_point_outside_is_brought_to_the_nearest_of_the_domain() {
        for dims in 2..=4 {
            for seed in 0..DRAWS[dims] {
                let cloud: Vec<Vec<f64>> = samples(dims, seed, false)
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
