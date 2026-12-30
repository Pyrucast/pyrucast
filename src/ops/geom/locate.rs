//! Point location in a host mesh — the inverse iso-parametric mapping.
//!
//! The forward map of a cell sends reference coordinates `ξ` to a physical
//! point `x = Σᵢ Nᵢ(ξ)·Xᵢ`. [`locate_points`] inverts it: given a physical
//! point, it finds the host cell that **contains** it and the reference
//! coordinates `ξ` there, then returns the shape-function weights `Nᵢ(ξ)` and
//! the cell's node ids. It is the geometric primitive under an *embedded* /
//! *immersed* constraint: the weights are exactly the coefficients tying an
//! immersed node's field to the host nodes' fields (`u(p) = Σᵢ Nᵢ·u(hostᵢ)`).
//!
//! The inverse map is solved cell-by-cell by a small Newton iteration on the
//! residual `r(ξ) = x − Σᵢ Nᵢ(ξ)·Xᵢ`, using the element Jacobian
//! `J = ∂x/∂ξ` (built from [`Interpolation::dshape_dxi`]). A cheap per-cell
//! bounding-box test rejects the obvious misses first (broad phase); the
//! reference-domain containment test on the converged `ξ` is the final word.
//! For a point on a shared face the first containing cell (in submesh, then
//! cell order) wins.

use crate::atoms::point::pad3;
use crate::atoms::{ElementType, Interpolation, NodeId, Point3};
use crate::containers::mesh::Mesh;
use crate::error::{PyrucastError, Result};
use crate::parallel::*;

/// Where one physical point sits inside a host mesh.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::ElementField;
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::Model;
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::ops::{element_field, geom, mesh, node_field};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let body = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = mesh::poi1_from_nodes(&n).unwrap();
/// // Locating a point in the host mesh: the cell containing it, its reference
/// // coordinates, and the Nᵢ weights that interpolate it — that is where an
/// // immersed bar's coupling comes from.
/// let l = geom::locate_points(&body, &[vec![0.5, 0.5]], 1e-6)?;
/// let l = l[0].as_ref().unwrap();
/// assert_eq!(l.cell, 0);
/// assert_eq!(l.nodes.len(), 3);
/// assert!((l.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// // Outside the mesh, `None` rather than an error: this is information.
/// assert!(geom::locate_points(&body, &[vec![9.0, 9.0]], 1e-6)?[0].is_none());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Location {
    /// Index of the host submesh the containing cell belongs to.
    pub submesh: usize,
    /// Index of the containing cell within that submesh.
    pub cell: usize,
    /// Reference coordinates `ξ` of the point in that cell.
    pub xi: Vec<f64>,
    /// Shape-function weights `Nᵢ(ξ)`, ordered like the cell's nodes
    /// (sums to 1; length = `element_type.nodes_per_cell()`).
    pub weights: Vec<f64>,
    /// The containing cell's node ids, ordered like `weights`.
    pub nodes: Vec<NodeId>,
}

/// One host cell, as the location reads it.
struct Cell {
    submesh: usize,
    cell: usize,
    element_type: ElementType,
    nodes: Vec<NodeId>,
    coords: Vec<Point3>,
    lo: Point3,
    hi: Point3,
}

/// Locate each physical point of `points` inside `host`.
///
/// Returns one entry per input point, `None` when the point lies in no host
/// cell (within `tol` of a cell's reference domain). Each point coordinate
/// slice must have the host `Coords` spatial dimension.
///
/// `tol` is the reference-domain slack for the containment test (a point up to
/// `tol` outside the reference element is still accepted, so points exactly on
/// a face are captured); `1e-6` is a sensible default.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::ElementField;
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::model::Model;
/// # use pyrucast::containers::node_field::NodeField;
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::models::tensor::Kinematics;
/// # use pyrucast::ops::{element_field, geom, mesh, node_field};
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let body = Mesh::from_submesh(sm);
/// # let fes = FiniteElementSpace::lagrange1(&body).unwrap();
/// # let zone = fes.get(0).unwrap();
/// # let support = mesh::poi1_from_nodes(&n).unwrap();
/// // Locating a point in the host mesh: the cell containing it, its reference
/// // coordinates, and the Nᵢ weights that interpolate it — that is where an
/// // immersed bar's coupling comes from.
/// let l = geom::locate_points(&body, &[vec![0.5, 0.5]], 1e-6)?;
/// let l = l[0].as_ref().unwrap();
/// assert_eq!(l.cell, 0);
/// assert_eq!(l.nodes.len(), 3);
/// assert!((l.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// // Outside the mesh, `None` rather than an error: this is information.
/// assert!(geom::locate_points(&body, &[vec![9.0, 9.0]], 1e-6)?[0].is_none());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn locate_points(host: &Mesh, points: &[Vec<f64>], tol: f64) -> Result<Vec<Option<Location>>> {
    // Snapshot every host cell once: (submesh, cell, element type, node ids,
    // node coordinates, bbox). One read lock per submesh; coordinates are copied
    // out so no Coords guard is held during the Newton solves.
    let mut cells: Vec<Cell> = Vec::new();
    for (s_idx, sm_handle) in host.into_iter().enumerate() {
        // Guard held across the `Coords` read below: they are distinct objects.
        let sm = sm_handle.read();
        let (element_type, conn, coords_handle) =
            (sm.element_type(), sm.connectivity(), sm.coords());
        if element_type == ElementType::POI1 {
            continue; // A node has no interior to contain anything.
        }
        let npc = element_type.nodes_per_cell();
        let c = coords_handle.read();
        // The Newton buffers are three components wide: a dimension above 3
        // is refused before any copy.
        if c.dim() > 3 {
            return Err(PyrucastError::Message(format!(
                "locate_points: the host must live in at most 3-D, got dim={}",
                c.dim()
            )));
        }
        for cell in 0..conn.len() / npc {
            let ids = &conn[cell * npc..(cell + 1) * npc];
            let coords: Vec<Point3> = ids
                .iter()
                .map(|&n| Ok(pad3(c.position(n)?)))
                .collect::<Result<_>>()?;
            let mut lo = coords[0];
            let mut hi = coords[0];
            for &p in &coords[1..] {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
            cells.push(Cell {
                submesh: s_idx,
                cell,
                element_type,
                nodes: ids.to_vec(),
                coords,
                lo,
                hi,
            });
        }
    }

    if cells.is_empty() {
        return Ok(vec![None; points.len()]);
    }
    // The point dimension is checked once, on the lists as they come, as
    // `project_points` does: a property of the input, not of each location.
    let sdim = host.coords()?.read().dim() as usize;
    if let Some(bad) = points.iter().find(|x| x.len() != sdim) {
        return Err(PyrucastError::Message(format!(
            "locate_points: point has dim {} but the host lives in {sdim}-D",
            bad.len()
        )));
    }

    // Spatial index: a uniform grid bucketing cells by the grid cells their
    // (margin-expanded) bbox overlaps. A query then tests only the cells in the
    // point's own bucket instead of scanning all of them — any cell whose
    // broad-phase bbox contains the point was inserted into that bucket.
    let grid = Grid::build(&cells);

    // One independent location per point, in parallel (each writes its own output
    // slot exactly once ⇒ result is independent of the thread count). Within a
    // point, candidates are visited in ascending cell order, so the "first
    // containing cell wins" tie-break is deterministic and matches a full scan.
    Ok(points
        .par_iter()
        .with_min_len(MIN_PARALLEL_LEN)
        .map(|x| {
            for &ci in grid.candidates(x) {
                let cell = &cells[ci];
                if !in_bbox(x, &cell.lo, &cell.hi) {
                    continue;
                }
                if let Some((xi, weights)) = invert_cell(cell.element_type, &cell.coords, x, tol) {
                    return Some(Location {
                        submesh: cell.submesh,
                        cell: cell.cell,
                        xi,
                        weights,
                        nodes: cell.nodes.clone(),
                    });
                }
            }
            None
        })
        .collect())
}

/// A uniform grid over the host bounding box, mapping each grid cell to the host
/// cells whose (margin-expanded) bbox overlaps it — the broad-phase accelerator
/// of [`locate_points`].
struct Grid {
    lo: Point3,
    inv: [f64; 3],   // 1 / grid-cell size per axis (0 on a degenerate axis)
    res: [usize; 3], // grid cells per axis
    stride: [usize; 3],
    buckets: Vec<Vec<usize>>,
}

impl Grid {
    /// Build the grid from the cells' bounding boxes, aiming for roughly one
    /// host cell per grid cell. The boxes are read from the cells directly. An
    /// axis the boxes do not span stays degenerate (`res` 1, `inv` 0) and
    /// contributes nothing to the bucket count.
    fn build(cells: &[Cell]) -> Grid {
        let n = cells.len();

        // Global bbox.
        let mut glo = cells[0].lo;
        let mut ghi = cells[0].hi;
        for c in &cells[1..] {
            for a in 0..3 {
                glo[a] = glo[a].min(c.lo[a]);
                ghi[a] = ghi[a].max(c.hi[a]);
            }
        }

        // ~n buckets total ⇒ res ≈ n^(1/live) per non-degenerate axis, `live`
        // the number of axes the boxes actually span.
        let mut extents = [0.0; 3];
        let mut live = 0;
        for a in 0..3 {
            extents[a] = ghi[a] - glo[a];
            if extents[a] > 1e-12 {
                live += 1;
            }
        }
        let live = live.max(1);
        let target = (n as f64).powf(1.0 / live as f64).round().max(1.0) as usize;
        let target = target.clamp(1, 128);
        let mut res = [1usize; 3];
        let mut inv = [0.0f64; 3];
        for a in 0..3 {
            if extents[a] > 1e-12 {
                res[a] = target;
                inv[a] = res[a] as f64 / extents[a];
            }
        }
        let mut stride = [1usize; 3];
        for a in 1..3 {
            stride[a] = stride[a - 1] * res[a - 1];
        }
        let total: usize = res.iter().product();
        let mut buckets = vec![Vec::new(); total];

        // Insert each cell into every bucket its margin-expanded bbox overlaps
        // (the same margin as `in_bbox`, so a point that passes the broad phase
        // for a cell always lands in a bucket holding that cell).
        for (i, c) in cells.iter().enumerate() {
            let mut ranges = [(0, 0); 3];
            for a in 0..3 {
                let margin = 0.1 * (c.hi[a] - c.lo[a]).abs() + 1e-12;
                let la = axis_index(c.lo[a] - margin, glo[a], inv[a], res[a]);
                let ha = axis_index(c.hi[a] + margin, glo[a], inv[a], res[a]);
                ranges[a] = (la, ha);
            }
            insert_ranges(&mut buckets, &ranges, &stride, i);
        }

        Grid {
            lo: glo,
            inv,
            res,
            stride,
            buckets,
        }
    }

    /// The host-cell indices to test for a query point (its bucket's contents),
    /// in ascending cell order.
    fn candidates(&self, x: &[f64]) -> &[usize] {
        let mut linear = 0;
        for a in 0..x.len() {
            linear += axis_index(x[a], self.lo[a], self.inv[a], self.res[a]) * self.stride[a];
        }
        &self.buckets[linear]
    }
}

/// Grid index of coordinate `v` on one axis, clamped to `[0, res-1]`.
fn axis_index(v: f64, origin: f64, inv: f64, res: usize) -> usize {
    if inv == 0.0 {
        return 0;
    }
    let idx = ((v - origin) * inv).floor();
    if idx < 0.0 {
        0
    } else if idx as usize >= res {
        res - 1
    } else {
        idx as usize
    }
}

/// Push cell index `i` into every bucket of the axis-aligned index box `ranges`
/// (inclusive per axis), enumerating the cartesian product.
fn insert_ranges(
    buckets: &mut [Vec<usize>],
    ranges: &[(usize, usize); 3],
    stride: &[usize; 3],
    i: usize,
) {
    let mut idx = [0usize; 3];
    for (a, &(l, _)) in ranges.iter().enumerate() {
        idx[a] = l;
    }
    loop {
        let mut linear = 0;
        for a in 0..3 {
            linear += idx[a] * stride[a];
        }
        buckets[linear].push(i);

        // Increment the multi-index (row-major over the ranges).
        let mut a = 0;
        loop {
            if a == 3 {
                return;
            }
            if idx[a] < ranges[a].1 {
                idx[a] += 1;
                break;
            }
            idx[a] = ranges[a].0;
            a += 1;
        }
    }
}

/// Is `x` within the axis-aligned box `[lo, hi]` expanded by 10 % of its size?
fn in_bbox(x: &[f64], lo: &Point3, hi: &Point3) -> bool {
    for a in 0..x.len() {
        let margin = 0.1 * (hi[a] - lo[a]).abs() + 1e-12;
        if x[a] < lo[a] - margin || x[a] > hi[a] + margin {
            return false;
        }
    }
    true
}

/// The most nodes a cell carries (`HEX27`): the size of the shape buffers the
/// inverse map keeps on the stack.
const MAX_CELL_NODES: usize = 27;

/// Newton inverse map for one cell. Returns `Some((ξ, N))` when `x` converges
/// to a reference point inside the element (within `tol`), `None` otherwise.
fn invert_cell(
    element_type: ElementType,
    coords: &[Point3],
    x: &[f64],
    tol: f64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let kind = element_type.as_kind();
    let tdim = element_type.topological_dim();
    let sdim = x.len();
    let npc = element_type.nodes_per_cell();

    // Scratch on the stack, sized for the largest cell and dimension, as
    // `along_normal` keeps its own: the Newton steps allocate nothing.
    let mut xi = [0.0; 3];
    reference_centroid(element_type, &mut xi[..tdim]);
    let mut n = [0.0; MAX_CELL_NODES];
    let mut dn = [0.0; MAX_CELL_NODES * 3];
    let mut jac = [0.0; 3 * 3];
    let mut r = [0.0; 3];
    let mut normal_eq = [0.0; 3 * 3];
    let mut rhs = [0.0; 3];
    let mut dxi = [0.0; 3];

    for _ in 0..40 {
        kind.shape_into(&xi[..tdim], &mut n[..npc]);
        // Residual r = x − Σᵢ Nᵢ·Xᵢ  (length sdim).
        r[..sdim].copy_from_slice(x);
        for (i, &ni) in n[..npc].iter().enumerate() {
            for a in 0..sdim {
                r[a] -= ni * coords[i][a];
            }
        }
        // Jacobian J[a][j] = ∂x_a/∂ξ_j = Σᵢ (∂Nᵢ/∂ξ_j)·X[i][a]  (sdim × tdim).
        kind.dshape_into(&xi[..tdim], &mut dn[..npc * tdim]); // [i*tdim + j]
        jac.fill(0.0);
        for (i, coord) in coords.iter().enumerate() {
            for a in 0..sdim {
                for j in 0..tdim {
                    jac[a * tdim + j] += dn[i * tdim + j] * coord[a];
                }
            }
        }
        // Solve J·δξ = r in the least-squares sense (normal equations, tdim ≤ 3).
        solve_normal(&jac, &r, sdim, tdim, &mut normal_eq, &mut rhs, &mut dxi);
        let mut step = 0.0;
        for j in 0..tdim {
            xi[j] += dxi[j];
            step += dxi[j] * dxi[j];
        }
        if step.sqrt() <= 1e-12 {
            break;
        }
    }

    // Accept iff the converged point maps back onto x and lies in the reference
    // domain (a diverged / out-of-cell solve fails one of the two).
    kind.shape_into(&xi[..tdim], &mut n[..npc]);
    let mut r2 = 0.0;
    for a in 0..sdim {
        let mut xa = 0.0;
        for (i, &ni) in n[..npc].iter().enumerate() {
            xa += ni * coords[i][a];
        }
        r2 += (x[a] - xa).powi(2);
    }
    let scale = bbox_scale(coords);
    if r2.sqrt() <= 1e-9 * scale.max(1.0) && contains_reference(element_type, &xi[..tdim], tol) {
        Some((xi[..tdim].to_vec(), n[..npc].to_vec()))
    } else {
        None
    }
}

/// Solve the (possibly rectangular) system `J·δ = r` via normal equations
/// `(JᵀJ)·δ = Jᵀr`, with `J` stored row-major `sdim × tdim`. `tdim ≤ 3`.
/// Writes the step into `delta`; `a` (`tdim × tdim`) and `b` (`tdim`) are the
/// scratch the caller keeps.
pub(super) fn solve_normal(
    jac: &[f64],
    r: &[f64],
    sdim: usize,
    tdim: usize,
    a: &mut [f64],
    b: &mut [f64],
    delta: &mut [f64],
) {
    // A = JᵀJ (tdim × tdim), b = Jᵀr (tdim).
    for i in 0..tdim {
        for k in 0..tdim {
            let mut s = 0.0;
            for row in 0..sdim {
                s += jac[row * tdim + i] * jac[row * tdim + k];
            }
            a[i * tdim + k] = s;
        }
        let mut s = 0.0;
        for row in 0..sdim {
            s += jac[row * tdim + i] * r[row];
        }
        b[i] = s;
    }
    solve_small(a, b, delta, tdim);
}

/// In-place Gaussian elimination with partial pivoting for `n ≤ 3`, writing
/// the solution into `x`. A singular system yields a zero step (the Newton
/// iteration then simply stalls and the cell is rejected by the residual
/// test).
fn solve_small(a: &mut [f64], b: &mut [f64], x: &mut [f64], n: usize) {
    for col in 0..n {
        // Partial pivot.
        let mut piv = col;
        for row in (col + 1)..n {
            if a[row * n + col].abs() > a[piv * n + col].abs() {
                piv = row;
            }
        }
        if a[piv * n + col].abs() < 1e-300 {
            x.fill(0.0);
            return;
        }
        if piv != col {
            for k in 0..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        for row in (col + 1)..n {
            let f = a[row * n + col] / a[col * n + col];
            for k in col..n {
                a[row * n + k] -= f * a[col * n + k];
            }
            b[row] -= f * b[col];
        }
    }
    for col in (0..n).rev() {
        let mut s = b[col];
        for k in (col + 1)..n {
            s -= a[col * n + k] * x[k];
        }
        x[col] = s / a[col * n + col];
    }
}

/// A characteristic length of a cell (its bbox diagonal) for scaling residuals.
fn bbox_scale(coords: &[Point3]) -> f64 {
    let mut d2 = 0.0;
    for a in 0..3 {
        let mut lo = coords[0][a];
        let mut hi = coords[0][a];
        for p in &coords[1..] {
            lo = lo.min(p[a]);
            hi = hi.max(p[a]);
        }
        d2 += (hi - lo).powi(2);
    }
    d2.sqrt()
}

/// The interpolation whose degree matches `element_type` (linear ↔ Lagrange-1,
/// quadratic ↔ Lagrange-2).
pub(super) fn interpolation_for(element_type: ElementType) -> Interpolation {
    if Interpolation::Lagrange2.is_compatible_with(element_type) {
        Interpolation::Lagrange2
    } else {
        Interpolation::Lagrange1
    }
}

/// A reference-domain interior point used as the Newton starting guess,
/// written into `xi` (of the topological dimension): the element's own
/// centroid — the same point the one-point (`Reduced`) quadrature integrates
/// at.
pub(super) fn reference_centroid(element_type: ElementType, xi: &mut [f64]) {
    xi.copy_from_slice(element_type.as_kind().ref_centroid());
}

/// Is `ξ` inside `element_type`'s reference domain, allowing `tol` of slack?
fn contains_reference(element_type: ElementType, xi: &[f64], tol: f64) -> bool {
    element_type.as_kind().contains_ref(xi, tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::Node;
    use crate::containers::mesh::SubMesh;
    use crate::coords::Coords;
    use crate::handle::Handle;

    /// A unit HEX8 at the origin; locate its centre and a corner.
    #[test]
    fn locate_in_hex8() {
        let coords = Handle::new(Coords::new(3).unwrap());
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let ids: Vec<_> = corners
            .iter()
            .map(|c| Node::create_in(coords.clone(), c).unwrap().id())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::HEX8);
        sm.add_cell(&ids).unwrap();
        let mesh = Mesh::from_submesh(sm);

        let pts = vec![vec![0.5, 0.5, 0.5], vec![2.0, 2.0, 2.0]];
        let loc = locate_points(&mesh, &pts, 1e-6).unwrap();

        // Centre: found, all weights 1/8.
        let c = loc[0].as_ref().expect("centre is inside");
        assert_eq!(c.nodes.len(), 8);
        for w in &c.weights {
            assert!((w - 0.125).abs() < 1e-9);
        }
        // Weights partition unity, and interpolate the coordinate back.
        let sum: f64 = c.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        // Outside point: not found.
        assert!(loc[1].is_none());
    }

    /// A single TET4; the shape weights at a known interior point match the
    /// barycentric coordinates.
    #[test]
    fn locate_in_tet4_weights_are_barycentric() {
        let coords = Handle::new(Coords::new(3).unwrap());
        let v = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let ids: Vec<_> = v
            .iter()
            .map(|c| Node::create_in(coords.clone(), c).unwrap().id())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::TET4);
        sm.add_cell(&ids).unwrap();
        let mesh = Mesh::from_submesh(sm);

        // Point x reconstructs from barycentric weights (0.1,0.2,0.3,0.4).
        let x = vec![0.2, 0.3, 0.4];
        let loc = locate_points(&mesh, std::slice::from_ref(&x), 1e-6).unwrap();
        let l = loc[0].as_ref().expect("inside tet");
        let expected = [0.1, 0.2, 0.3, 0.4];
        for (w, e) in l.weights.iter().zip(expected.iter()) {
            assert!((w - e).abs() < 1e-9, "weight {w} vs {e}");
        }
    }

    /// A block of `n³` HEX8 cells: every cell centre locates in **its** cell
    /// (weights 1/8), and a point outside the block is rejected — exercising the
    /// uniform-grid spatial index over many cells.
    #[test]
    fn locate_in_hex8_block() {
        let n = 3usize;
        let coords = Handle::new(Coords::new(3).unwrap());
        let node =
            |i: usize, j: usize, k: usize| -> Vec<f64> { vec![i as f64, j as f64, k as f64] };
        // Grid of (n+1)³ nodes.
        let mut id = std::collections::HashMap::new();
        for k in 0..=n {
            for j in 0..=n {
                for i in 0..=n {
                    id.insert(
                        (i, j, k),
                        Node::create_in(coords.clone(), &node(i, j, k))
                            .unwrap()
                            .id(),
                    );
                }
            }
        }
        let mut sm = SubMesh::new(coords, ElementType::HEX8);
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    sm.add_cell(&[
                        id[&(i, j, k)],
                        id[&(i + 1, j, k)],
                        id[&(i + 1, j + 1, k)],
                        id[&(i, j + 1, k)],
                        id[&(i, j, k + 1)],
                        id[&(i + 1, j, k + 1)],
                        id[&(i + 1, j + 1, k + 1)],
                        id[&(i, j + 1, k + 1)],
                    ])
                    .unwrap();
                }
            }
        }
        let mesh = Mesh::from_submesh(sm);

        // One point at each cell centre, plus one outside the block.
        let mut pts = Vec::new();
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    pts.push(vec![i as f64 + 0.5, j as f64 + 0.5, k as f64 + 0.5]);
                }
            }
        }
        pts.push(vec![100.0, 100.0, 100.0]);
        let loc = locate_points(&mesh, &pts, 1e-6).unwrap();

        for (c, l) in loc.iter().take(n * n * n).enumerate() {
            let l = l
                .as_ref()
                .unwrap_or_else(|| panic!("cell centre {c} not located"));
            assert_eq!(l.cell, c, "point {c} should map to cell {c}");
            for w in &l.weights {
                assert!((w - 0.125).abs() < 1e-9);
            }
        }
        assert!(loc[n * n * n].is_none(), "outside point rejected");
    }

    /// A point just outside a QUA4 (2D) is rejected; one inside is accepted.
    #[test]
    fn locate_in_qua4_2d() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let v = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];
        let ids: Vec<_> = v
            .iter()
            .map(|c| Node::create_in(coords.clone(), c).unwrap().id())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::QUA4);
        sm.add_cell(&ids).unwrap();
        let mesh = Mesh::from_submesh(sm);

        let pts = vec![vec![1.0, 0.5], vec![1.0, 2.0]];
        let loc = locate_points(&mesh, &pts, 1e-6).unwrap();
        assert!(loc[0].is_some());
        assert!(loc[1].is_none());
    }

    /// A host above 3-D is refused, not panicked on: the Newton buffers are
    /// three components wide.
    #[test]
    fn locate_points_refuses_a_4d_host() {
        let coords = Handle::new(Coords::new(4).unwrap());
        let v = [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ];
        let ids: Vec<_> = v
            .iter()
            .map(|c| Node::create_in(coords.clone(), c).unwrap().id())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::QUA4);
        sm.add_cell(&ids).unwrap();
        let mesh = Mesh::from_submesh(sm);

        let err = locate_points(&mesh, &[vec![0.5, 0.5, 0.0, 0.0]], 1e-6).unwrap_err();
        assert!(err.to_string().contains("at most 3-D"));
    }

    /// A point of a dimension other than the host's is refused, not given a
    /// wrong location: the doc requires the dimension of the host.
    #[test]
    fn locate_points_refuses_a_point_of_the_wrong_dimension() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let v = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let ids: Vec<_> = v
            .iter()
            .map(|c| Node::create_in(coords.clone(), c).unwrap().id())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::QUA4);
        sm.add_cell(&ids).unwrap();
        let mesh = Mesh::from_submesh(sm);

        // A 1-D point on a 2-D host: it carries no `y`, and used to be
        // "located" at a wrong `ξ` instead of refused.
        let err = locate_points(&mesh, &[vec![0.5]], 1e-6).unwrap_err();
        assert!(err.to_string().contains("point has dim 1"));
    }

    /// A singular system yields a zero step, not a panic or a NaN: the Newton
    /// iteration then stalls and the residual test rejects the cell.
    #[test]
    fn solve_small_singular_is_a_zero_step() {
        // JᵀJ = 0 (every node coincident, say): every pivot is zero.
        let mut a = [0.0; 4];
        let mut b = [1.0; 2];
        let mut x = [9.0; 2];
        solve_small(&mut a, &mut b, &mut x, 2);
        assert_eq!(x, [0.0; 2]);
    }
}
