//! Closest-point projection onto a surface mesh — the geometric primitive of
//! node-to-surface **contact**.
//!
//! Where [`locate_points`](super::locate_points) inverts the iso-parametric map
//! for a point *inside* a host cell, [`project_points`] handles the nominal
//! contact situation: the point lies **off** the surface, and we want the
//! closest point *on* it. For each query point `x` and each candidate facet, a
//! projected Gauss–Newton iteration minimises `‖x − F(ξ)‖²` with `ξ` clamped to
//! the reference domain (so edges and corners are handled by the clamping, not
//! by special cases); the facet with the smallest distance wins.
//!
//! The result carries the shape weights `Nᵢ(ξ)` at the projection — exactly the
//! master coefficients of a contact relation — plus the facet **normal** and the
//! **signed gap** `g = (x − p)·n`:
//!
//! - in 2D (`SEG2`/`SEG3` facets), `n` is the unit tangent rotated by −90°
//!   (`t = ∂x/∂ξ` ⇒ `n = (t_y, −t_x)/‖t‖`) — outward for a counter-clockwise
//!   contour;
//! - in 3D (`TRI*`/`QUA*` facets), `n = (∂x/∂ξ₁ × ∂x/∂ξ₂)` normalised — the
//!   right-hand rule on the facet's node ordering.
//!
//! The surface must therefore be **consistently oriented** by the user (normal
//! pointing toward the approaching body): the gap is then positive for a
//! separated point and negative for a penetrated one, which is the sign
//! convention the contact constraint consumes.
//!
//! # Smoothed normals
//!
//! Flat facets cutting a curved surface tilt their normal by half the angle
//! between two facets, and a point facing a vertex is paired with one facet or
//! the other by the order of the cells. The contact can ask instead for the
//! normal **smoothed at the nodes**: at each node, the normalised sum of the
//! unit normals there of the facets around it; at a point of a facet, the
//! normalised interpolation `n(ξ) = Σ Nᵢ(ξ) n̄ᵢ` of the normals at its nodes.
//! The projection then follows that normal: the `ξ` where `F(ξ) + g·n(ξ) = x`,
//! sought on the closest facet and on every facet sharing a node with it — the
//! facet the ray falls in is kept. The gap `n·(x − p)` is measured along that
//! normal. A 2-D segment takes `e_z` as its second tangent, so that `t × e_z`
//! is its normal `(t_y, −t_x)` and one 3×3 system serves both dimensions.

use crate::atoms::point::pad3;
use crate::atoms::{ElementType, NodeId, Point3, Vector2, Vector3};
use crate::containers::mesh::Mesh;
use crate::error::{PyrucastError, Result};
use crate::parallel::*;
use nalgebra::Matrix3;
use std::collections::HashMap;

use super::locate::{interpolation_for, reference_centroid, solve_normal};

/// The closest point of a surface mesh to one query point.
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
/// // The "surface" has topological dimension **dim − 1**: in 2-D, segments.
/// // The mesh's border is what plays that part.
/// let border = mesh::border(&body, None)?;
/// // A point off the facet **falls back onto it**, the reference coordinates
/// // being bounded to the domain.
/// let p = geom::project_points(&border, &[vec![1.0, -5.0]])?;
/// assert!((p[0].point[1] - 0.0).abs() < 1e-12); // the point lands on the edge y = 0
/// assert!((p[0].weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// // The `gap` is **signed**: positive on the normal's side, negative behind
/// // — it is what tells the penetration, in contact.
/// assert!(p[0].gap.abs() > 0.0);
/// assert!((p[0].normal.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-12);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Projection {
    /// Index of the surface submesh the closest facet belongs to.
    pub submesh: usize,
    /// Index of the closest facet within that submesh.
    pub cell: usize,
    /// Reference coordinates `ξ` of the projection in that facet (clamped to
    /// the reference domain — an off-edge point projects onto the edge).
    pub xi: Vec<f64>,
    /// Shape-function weights `Nᵢ(ξ)` at the projection, ordered like the
    /// facet's nodes (sums to 1).
    pub weights: Vec<f64>,
    /// The closest facet's node ids, ordered like `weights`.
    pub nodes: Vec<NodeId>,
    /// The projected point `p = Σᵢ Nᵢ(ξ)·Xᵢ` on the surface.
    pub point: Vec<f64>,
    /// Unit normal at the projection: the facet's own, its orientation from
    /// the facet's node ordering — or, for the contact that asks for it, the
    /// normal smoothed at the nodes (see the module documentation).
    pub normal: Vec<f64>,
    /// Signed distance `(x − p)·normal`: positive on the normal's side of the
    /// surface, negative behind it (penetration).
    pub gap: f64,
}

/// Project each point of `points` onto its closest facet of `surface`.
///
/// `surface` must be a **surface mesh** of the ambient space: facets of
/// topological dimension `sdim − 1` (`SEG2`/`SEG3` in 2D, `TRI*`/`QUA*` in 3D).
/// Every point receives a projection (the closest point always exists); an
/// empty surface is an error. Ties between facets (a point facing a shared
/// edge) resolve to the first facet in (submesh, cell) order — deterministic.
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
/// // The "surface" has topological dimension **dim − 1**: in 2-D, segments.
/// // The mesh's border is what plays that part.
/// let border = mesh::border(&body, None)?;
/// // A point off the facet **falls back onto it**, the reference coordinates
/// // being bounded to the domain.
/// let p = geom::project_points(&border, &[vec![1.0, -5.0]])?;
/// assert!((p[0].point[1] - 0.0).abs() < 1e-12); // the point lands on the edge y = 0
/// assert!((p[0].weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// // The `gap` is **signed**: positive on the normal's side, negative behind
/// // — it is what tells the penetration, in contact.
/// assert!(p[0].gap.abs() > 0.0);
/// assert!((p[0].normal.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-12);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
pub fn project_points(surface: &Mesh, points: &[Vec<f64>]) -> Result<Vec<Projection>> {
    // The point dimension is checked **once**, on the lists as they come: a
    // property of the input, not of each projection.
    let sdim = surface.coords()?.read().dim() as usize;
    // The facet buffers are three components wide: a dimension above 3 is
    // refused before any copy.
    if sdim > 3 {
        return Err(PyrucastError::Message(format!(
            "project_points: the surface must live in at most 3-D, got dim={sdim}"
        )));
    }
    if let Some(bad) = points.iter().find(|x| x.len() != sdim) {
        return Err(PyrucastError::Message(format!(
            "project_points: point has dim {} but the surface lives in {sdim}-D",
            bad.len()
        )));
    }
    // The points as stack buffers of three components, in 2-D as in 3-D; a
    // missing component is 0.
    let pts: Vec<[f64; 3]> = points
        .iter()
        .map(|x| {
            let mut p = [0.0; 3];
            p[..sdim].copy_from_slice(x);
            p
        })
        .collect();
    let projections = project_points_at(surface, &pts, false, |c, n| {
        let mut x = [0.0; 3];
        let p = c.position(n)?;
        x[..p.len()].copy_from_slice(p);
        Ok(x)
    })?;
    // A facet collapsed to a point has no normal: on a surface the caller hands
    // over, that is an error to report.
    if projections
        .iter()
        .any(|p| p.normal.iter().any(|v| !v.is_finite()))
    {
        return Err(PyrucastError::Message(
            "project_points: degenerate facet (zero normal)".into(),
        ));
    }
    Ok(projections)
}

/// [`project_points`] on positions given node by node: each facet is laid where
/// `position` puts its nodes (from the `Coords` of its submesh), and
/// `smooth_normals` projects along the normal smoothed at the nodes (see the
/// module documentation) instead of the facet's own. A facet collapsed to a
/// point yields a non-finite normal instead of an error — on a displaced
/// surface, a collapsed mesh is not the projection's to detect —, and so does a
/// node whose facets face opposite ways, when the normals are smoothed.
///
/// The points and the positions are stack buffers, `[f64; 3]`: 2-D and 3-D
/// geometry runs through the same code, the missing component being 0 (as
/// [`pad3`], which the facet nodes take).
pub(crate) fn project_points_at(
    surface: &Mesh,
    points: &[[f64; 3]],
    smooth_normals: bool,
    position: impl Fn(&crate::coords::Coords, NodeId) -> Result<[f64; 3]>,
) -> Result<Vec<Projection>> {
    // Snapshot every facet once (same pattern as `locate_points`): no Coords
    // guard is held during the Gauss–Newton solves.
    let sdim = surface.coords()?.read().dim() as usize;
    let mut facets: Vec<Facet> = Vec::new();
    // The rank of each node of the surface, for its smoothed normal: a node
    // shared by two zones has one rank, its normal summing the facets of both.
    let mut rank: HashMap<NodeId, usize> = HashMap::new();
    for (s_idx, sm_handle) in surface.into_iter().enumerate() {
        // Guard held across the `Coords` read below: they are distinct objects.
        let sm = sm_handle.read();
        let (element_type, conn, coords_handle) =
            (sm.element_type(), sm.connectivity(), sm.coords());
        if element_type.topological_dim() + 1 != sdim {
            return Err(PyrucastError::Message(format!(
                "project_points: submesh {s_idx} is {element_type} (topological dim {}) \
                 but the surface of a {sdim}-D space must have dim {}",
                element_type.topological_dim(),
                sdim - 1
            )));
        }
        let npc = element_type.nodes_per_cell();
        let c = coords_handle.read();
        for cell in 0..conn.len() / npc {
            let ids = &conn[cell * npc..(cell + 1) * npc];
            let coords: Vec<Point3> = ids
                .iter()
                .map(|&n| position(&c, n).map(|p| pad3(&p)))
                .collect::<Result<_>>()?;
            let (lo, hi) = coords[1..]
                .iter()
                .fold((coords[0], coords[0]), |(lo, hi), p| (lo.inf(p), hi.sup(p)));
            let ranks = if smooth_normals {
                ids.iter()
                    .map(|&n| {
                        let next = rank.len();
                        *rank.entry(n).or_insert(next)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            facets.push(Facet {
                submesh: s_idx,
                cell,
                element_type,
                nodes: ids.to_vec(),
                coords,
                lo,
                hi,
                ranks,
            });
        }
    }
    if facets.is_empty() {
        return Err(PyrucastError::Message(
            "project_points: the surface mesh carries no facet".into(),
        ));
    }
    // The normals at the nodes, once, before the points.
    let nodal = smooth_normals.then(|| NodalNormals::new(&facets, rank.len()));

    // One independent projection per point, in parallel. Facets are scanned in
    // (submesh, cell) order with a cheap bbox-distance lower bound pruning the
    // ones that cannot beat the best candidate — result identical to a full
    // scan, so the tie-break is deterministic. The point dimension is checked
    // by the caller that owns the points as given (`project_points`).
    points
        .par_iter()
        .with_min_len(MIN_PARALLEL_LEN)
        .map(|x| -> Result<Projection> {
            let mut best: Option<(f64, &Facet, [f64; 3])> = None;
            // The shape functions of each candidate facet, on the stack.
            let mut shape_buf = [0.0; MAX_FACET_NODES];
            for facet in &facets {
                if let Some((d2_min, _, _)) = &best
                    && bbox_dist2(&x[..sdim], &facet.lo, &facet.hi) >= *d2_min
                {
                    continue; // cannot beat the current best
                }
                let xi = closest_on_facet(facet.element_type, &facet.coords, &x[..sdim]);
                let shape = &mut shape_buf[..facet.element_type.nodes_per_cell()];
                facet.element_type.as_kind().shape_into(&xi, shape);
                let mut d2 = 0.0;
                for a in 0..sdim {
                    let mut pa = 0.0;
                    for (i, &ni) in shape.iter().enumerate() {
                        pa += ni * facet.coords[i][a];
                    }
                    d2 += (x[a] - pa).powi(2);
                }
                if best.as_ref().is_none_or(|(bd2, _, _)| d2 < *bd2) {
                    best = Some((d2, facet, xi));
                }
            }
            let (_, closest, closest_xi) = best.expect("facets is non-empty");
            // With smoothed normals, the facet the ray along the normal falls
            // in, among those sharing a node with the closest one.
            let (facet, xi) = match &nodal {
                None => (closest, closest_xi),
                Some(nodal) => along_smoothed_normal(&facets, nodal, closest, x),
            };

            // Rebuild the projection data at the winning ξ.
            let tdim = facet.element_type.topological_dim();
            let interp = interpolation_for(facet.element_type);
            let weights = interp.shape(facet.element_type, &xi[..tdim])?;
            let mut point = vec![0.0; sdim];
            for (i, &ni) in weights.iter().enumerate() {
                for a in 0..sdim {
                    point[a] += ni * facet.coords[i][a];
                }
            }
            let normal = match &nodal {
                // The facet's own normal from its tangents, as `NodalNormals`
                // sums them: the cross product, which in 2-D is the −90°-rotated
                // tangent (the second one is the z axis). A collapsed facet
                // divides by zero: its normal is non-finite, and the caller
                // decides what that means.
                None => {
                    let mut dn = [0.0; 2 * MAX_FACET_NODES];
                    let (t1, t2) = tangents(facet, &xi[..tdim], &mut dn);
                    t1.cross(&t2).normalize().as_slice()[..sdim].to_vec()
                }
                Some(nodal) => nodal.at(facet, &weights).as_slice()[..sdim].to_vec(),
            };
            let gap: f64 = (0..sdim).map(|a| (x[a] - point[a]) * normal[a]).sum();

            Ok(Projection {
                submesh: facet.submesh,
                cell: facet.cell,
                xi: xi[..tdim].to_vec(),
                weights,
                nodes: facet.nodes.clone(),
                point,
                normal,
                gap,
            })
        })
        .collect()
}

/// The most nodes a surface facet carries (`QUA9`): the size of the shape
/// buffers the projection keeps on the stack.
const MAX_FACET_NODES: usize = 9;

/// One facet of the surface, as the projection reads it.
struct Facet {
    submesh: usize,
    cell: usize,
    element_type: ElementType,
    nodes: Vec<NodeId>,
    /// Positions in 3-D (`pad3`): a 2-D facet lies in the plane z = 0, and the
    /// closest-point search reads only its first `sdim` components.
    coords: Vec<Point3>,
    lo: Point3,
    hi: Point3,
    /// The rank of each node in [`NodalNormals`], filled only when the normals
    /// are smoothed (an empty `Vec` allocates nothing).
    ranks: Vec<usize>,
}

/// The normals of a surface smoothed at its nodes, and the facets around each
/// node.
struct NodalNormals {
    /// `normals[r]`: at the node of rank `r`, the normalised sum of the unit
    /// normals there of the facets around it — non-finite when they cancel.
    normals: Vec<Vector3>,
    /// The facets around the node of rank `r`: `around[start[r]..start[r + 1]]`.
    start: Vec<usize>,
    /// Facet indices, increasing for each node.
    around: Vec<usize>,
}

impl NodalNormals {
    /// The normals at the `node_count` ranked nodes of `facets`.
    fn new(facets: &[Facet], node_count: usize) -> Self {
        // How many facets around each node, then where each node's list starts.
        let mut start = vec![0; node_count + 1];
        for facet in facets {
            for &r in &facet.ranks {
                start[r + 1] += 1;
            }
        }
        for r in 0..node_count {
            start[r + 1] += start[r];
        }
        let mut next = start[..node_count].to_vec();
        let mut around = vec![0; start[node_count]];
        let mut normals = vec![Vector3::zeros(); node_count];
        let mut dn = [0.0; 2 * MAX_FACET_NODES];
        for (i, facet) in facets.iter().enumerate() {
            let at_nodes = facet.element_type.as_kind().ref_nodes();
            for (&r, xi) in facet.ranks.iter().zip(at_nodes) {
                around[next[r]] = i;
                next[r] += 1;
                let (t1, t2) = tangents(facet, xi, &mut dn);
                normals[r] += t1.cross(&t2).normalize();
            }
        }
        for normal in &mut normals {
            normal.normalize_mut();
        }
        Self {
            normals,
            start,
            around,
        }
    }

    /// The facets around the node of rank `rank`.
    fn around(&self, rank: usize) -> &[usize] {
        &self.around[self.start[rank]..self.start[rank + 1]]
    }

    /// The smoothed normal at the point of `facet` of shape weights `weights`:
    /// the normalised interpolation of the normals at its nodes.
    fn at(&self, facet: &Facet, weights: &[f64]) -> Vector3 {
        facet
            .ranks
            .iter()
            .zip(weights)
            .fold(Vector3::zeros(), |sum, (&r, &w)| sum + w * self.normals[r])
            .normalize()
    }
}

/// The tangents `∂x/∂ξ₁`, `∂x/∂ξ₂` of `facet` at `ξ`, `dn` a buffer for the
/// shape derivatives. A 2-D segment has one: its second tangent is `e_z`, so
/// that `t₁ × t₂` is its normal `(t_y, −t_x)`, as for a 3-D facet.
fn tangents(facet: &Facet, xi: &[f64], dn: &mut [f64]) -> (Vector3, Vector3) {
    let tdim = facet.element_type.topological_dim();
    let dn = &mut dn[..facet.coords.len() * tdim];
    facet.element_type.as_kind().dshape_into(xi, dn);
    let mut t = [Vector3::zeros(); 2];
    for (i, p) in facet.coords.iter().enumerate() {
        for (j, tj) in t.iter_mut().enumerate().take(tdim) {
            *tj += dn[i * tdim + j] * p.coords;
        }
    }
    if tdim == 1 {
        t[1] = Vector3::z();
    }
    (t[0], t[1])
}

/// The facet the ray from `x` along the smoothed normal falls in, and the `ξ`
/// where it meets it — sought on `closest` and on every facet sharing a node
/// with it. The facet the least outside wins (0 when the ray falls in it), the
/// first tried on a tie: on a shared edge, both give the same point.
fn along_smoothed_normal<'a>(
    facets: &'a [Facet],
    nodal: &NodalNormals,
    closest: &'a Facet,
    x: &[f64],
) -> (&'a Facet, [f64; 3]) {
    let x = pad3(x).coords;
    let mut chosen: Option<(f64, &Facet, Vector2)> = None;
    for (k, &r) in closest.ranks.iter().enumerate() {
        for &g in nodal.around(r) {
            let candidate = &facets[g];
            // Already tried, through an earlier node of `closest`.
            if candidate
                .ranks
                .iter()
                .any(|q| closest.ranks[..k].contains(q))
            {
                continue;
            }
            let (xi, outside) = along_normal(candidate, nodal, &x);
            if chosen.as_ref().is_none_or(|(least, _, _)| outside < *least) {
                chosen = Some((outside, candidate, xi));
            }
        }
    }
    let (_, facet, xi) = chosen.expect("a facet is around each of its own nodes");
    (facet, pad3(xi.as_slice()).coords.into())
}

/// Where the ray from `x` along the smoothed normal meets `facet`: the `ξ`
/// solving `F(ξ) + g·n(ξ) = x`, clamped to the reference domain, and how far
/// outside the facet the unclamped solution falls — its distance, in reference
/// coordinates, to the domain, 0 when the ray falls in the facet.
///
/// Each step solves `[t₁ | t₂ | n]·(Δξ, g) = x − F` at the current `ξ`: on a
/// flat facet one step meets the ray exactly, and the iteration settles the
/// normal, which moves with `ξ`. Unsettled after 64 steps, the last `ξ` stands:
/// the relation along its normal still keeps the point out.
fn along_normal(facet: &Facet, nodal: &NodalNormals, x: &Vector3) -> (Vector2, f64) {
    let kind = facet.element_type.as_kind();
    let tdim = facet.element_type.topological_dim();
    let mut shape = [0.0; MAX_FACET_NODES];
    let shape = &mut shape[..facet.coords.len()];
    let mut dn = [0.0; 2 * MAX_FACET_NODES];
    let mut xi = Vector2::zeros();
    xi.as_mut_slice()[..tdim].copy_from_slice(kind.ref_centroid());
    let mut outside = 0.0;
    for _ in 0..64 {
        let at = &xi.as_slice()[..tdim];
        kind.shape_into(at, shape);
        let f = facet
            .coords
            .iter()
            .zip(shape.iter())
            .fold(Vector3::zeros(), |sum, (p, &w)| sum + w * p.coords);
        let (t1, t2) = tangents(facet, at, &mut dn);
        let normal = nodal.at(facet, shape);
        // A singular frame (a collapsed facet) takes no step.
        let step = Matrix3::from_columns(&[t1, t2, normal])
            .lu()
            .solve(&(x - f))
            .unwrap_or_else(Vector3::zeros);
        let mut free = xi;
        for j in 0..tdim {
            free[j] += step[j];
        }
        let mut clamped = free;
        kind.clamp_ref(&mut clamped.as_mut_slice()[..tdim]);
        outside = (free - clamped).norm();
        let moved = (clamped - xi).norm();
        xi = clamped;
        if moved <= 1e-12 {
            break;
        }
    }
    (xi, outside)
}

/// Squared distance from `x` to the axis-aligned box `[lo, hi]` (0 inside) — the
/// lower bound of the distance to anything inside the box. Only the first
/// `x.len()` axes count: a 2-D box lies in the plane z = 0.
fn bbox_dist2(x: &[f64], lo: &Point3, hi: &Point3) -> f64 {
    let mut d2 = 0.0;
    for a in 0..x.len() {
        let d = if x[a] < lo[a] {
            lo[a] - x[a]
        } else if x[a] > hi[a] {
            x[a] - hi[a]
        } else {
            0.0
        };
        d2 += d * d;
    }
    d2
}

/// Projected Gauss–Newton: the `ξ` (clamped to the reference domain) minimising
/// `‖x − F(ξ)‖²` over one facet. Clamping handles edge/corner projections. `ξ`
/// is returned in a three-component buffer; only the winning one becomes a
/// `Vec`, at the `Projection`.
fn closest_on_facet(element_type: ElementType, coords: &[Point3], x: &[f64]) -> [f64; 3] {
    let kind = element_type.as_kind();
    let tdim = element_type.topological_dim();
    let sdim = x.len();
    let npc = element_type.nodes_per_cell();
    let mut xi = [0.0; 3];
    reference_centroid(element_type, &mut xi[..tdim]);

    // Scratch on the stack, sized for the largest facet and dimension, as
    // `along_normal` keeps its own: the Gauss–Newton steps allocate nothing.
    let mut n = [0.0; MAX_FACET_NODES];
    let mut dn = [0.0; 2 * MAX_FACET_NODES];
    let mut jac = [0.0; 3 * 2];
    let mut r = [0.0; 3];
    let mut normal_eq = [0.0; 2 * 2];
    let mut rhs = [0.0; 2];
    let mut dxi = [0.0; 2];

    for _ in 0..40 {
        kind.shape_into(&xi[..tdim], &mut n[..npc]);
        // Residual r = x − F(ξ)  (length sdim).
        r[..sdim].copy_from_slice(x);
        for (i, &ni) in n[..npc].iter().enumerate() {
            for a in 0..sdim {
                r[a] -= ni * coords[i][a];
            }
        }
        // Jacobian J[a][j] = ∂x_a/∂ξ_j  (sdim × tdim).
        kind.dshape_into(&xi[..tdim], &mut dn[..npc * tdim]);
        jac.fill(0.0);
        for (i, coord) in coords.iter().enumerate() {
            for a in 0..sdim {
                for j in 0..tdim {
                    jac[a * tdim + j] += dn[i * tdim + j] * coord[a];
                }
            }
        }
        // Gauss–Newton step (least squares on the tangent), then clamp.
        solve_normal(&jac, &r, sdim, tdim, &mut normal_eq, &mut rhs, &mut dxi);
        let mut step = 0.0;
        for j in 0..tdim {
            xi[j] += dxi[j];
        }
        clamp_reference(element_type, &mut xi[..tdim]);
        for j in 0..tdim {
            step += dxi[j] * dxi[j];
        }
        if step.sqrt() <= 1e-12 {
            break;
        }
    }
    xi
}

/// Clamp `ξ` into `element_type`'s reference domain (in place).
fn clamp_reference(element_type: ElementType, xi: &mut [f64]) {
    element_type.as_kind().clamp_ref(xi);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::Node;
    use crate::containers::mesh::SubMesh;
    use crate::coords::Coords;
    use crate::handle::Handle;

    fn mesh_2d_segment() -> Mesh {
        // One SEG2 from (0,0) to (2,0): tangent +x, so the normal
        // n = (t_y, −t_x)/‖t‖ = (0, −1). Points above have negative gap.
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[2.0, 0.0]).unwrap();
        let mut sm = SubMesh::new(coords, ElementType::SEG2);
        sm.add_cell(&[a.id(), b.id()]).unwrap();
        Mesh::from_submesh(sm)
    }

    /// Projection onto a 2-D segment: foot, weights, normal and signed gap.
    #[test]
    fn project_onto_seg2() {
        let mesh = mesh_2d_segment();
        // Above the middle, off the right end, and on the segment.
        let pts = vec![vec![0.5, 1.0], vec![3.0, 1.0], vec![1.0, 0.0]];
        let proj = project_points(&mesh, &pts).unwrap();

        // Interior projection: p = (0.5, 0), weights (0.75, 0.25).
        let p = &proj[0];
        assert!((p.point[0] - 0.5).abs() < 1e-9 && p.point[1].abs() < 1e-9);
        assert!((p.weights[0] - 0.75).abs() < 1e-9);
        assert!((p.weights[1] - 0.25).abs() < 1e-9);
        // Normal (0, −1) from the +x tangent; the point is behind it: gap −1.
        assert!((p.normal[0]).abs() < 1e-9 && (p.normal[1] + 1.0).abs() < 1e-9);
        assert!((p.gap + 1.0).abs() < 1e-9);

        // Off the end: clamped to the corner (2, 0).
        let p = &proj[1];
        assert!((p.point[0] - 2.0).abs() < 1e-9 && p.point[1].abs() < 1e-9);
        assert!((p.weights[1] - 1.0).abs() < 1e-9);

        // On the segment: zero gap.
        assert!(proj[2].gap.abs() < 1e-9);
    }

    /// Projection onto a TRI3 in 3D: interior foot, oriented normal, edge clamp.
    #[test]
    fn project_onto_tri3_3d() {
        let coords = Handle::new(Coords::new(3).unwrap());
        let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let ids: Vec<_> = v
            .iter()
            .map(|c| Node::create_in(coords.clone(), c).unwrap().id())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::TRI3);
        sm.add_cell(&ids).unwrap();
        let mesh = Mesh::from_submesh(sm);

        // Above the interior: normal +z (right-hand rule), gap = height.
        let pts = vec![
            vec![0.25, 0.25, 0.7],
            vec![0.25, 0.25, -0.3],
            vec![2.0, 2.0, 0.0],
        ];
        let proj = project_points(&mesh, &pts).unwrap();

        let p = &proj[0];
        assert!((p.normal[2] - 1.0).abs() < 1e-9);
        assert!((p.gap - 0.7).abs() < 1e-9);
        assert!((p.point[0] - 0.25).abs() < 1e-9 && (p.point[1] - 0.25).abs() < 1e-9);
        // Weights are the barycentric coordinates (0.5, 0.25, 0.25).
        assert!((p.weights[0] - 0.5).abs() < 1e-9);

        // Below: same foot, negative gap (penetration side).
        assert!((proj[1].gap + 0.3).abs() < 1e-9);

        // Far off the hypotenuse (in-plane): clamped onto its midpoint
        // (0.5, 0.5, 0); the offset is tangential, so the normal gap is 0.
        let p = &proj[2];
        assert!((p.point[0] - 0.5).abs() < 1e-9 && (p.point[1] - 0.5).abs() < 1e-9);
        assert!(p.gap.abs() < 1e-9);
    }

    /// Several facets: each point picks its closest one (bbox pruning exact).
    #[test]
    fn picks_the_closest_facet() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
        // A polyline y = 0 for x ∈ [0, 4], four segments.
        let ids: Vec<_> = (0..=4)
            .map(|i| {
                Node::create_in(coords.clone(), &[i as f64, 0.0])
                    .unwrap()
                    .id()
            })
            .collect();
        for i in 0..4 {
            sm.add_cell(&[ids[i], ids[i + 1]]).unwrap();
        }
        let mesh = Mesh::from_submesh(sm);

        let pts = vec![vec![0.5, 0.2], vec![3.5, -0.2]];
        let proj = project_points(&mesh, &pts).unwrap();
        assert_eq!(proj[0].cell, 0);
        assert_eq!(proj[1].cell, 3);
        assert!((proj[0].gap + 0.2).abs() < 1e-9); // above ⇒ behind (0,−1)
        assert!((proj[1].gap - 0.2).abs() < 1e-9);
    }

    /// A volume element is not a surface: clear error.
    #[test]
    fn rejects_non_surface_mesh() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let v = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let ids: Vec<_> = v
            .iter()
            .map(|c| Node::create_in(coords.clone(), c).unwrap().id())
            .collect();
        let mut sm = SubMesh::new(coords, ElementType::TRI3);
        sm.add_cell(&ids).unwrap();
        let mesh = Mesh::from_submesh(sm);
        // TRI3 in 2-D is a *domain*, not a surface of the 2-D space.
        assert!(project_points(&mesh, &[vec![0.0, 0.0]]).is_err());
    }

    /// Smoothed normals on an arc of a regular 16-gon of radius 10, whose
    /// inner nodes have radial normals. A point facing a vertex gets the
    /// radial normal and the radial gap. A point beside it gets the facet its
    /// ray falls in, the normal interpolated there from the radial ones, and a
    /// foot `p` with `x − p` along that normal. Whatever the order of the
    /// cells, the relation reads the same nodes, weights and gap.
    #[test]
    fn smoothed_projection_follows_the_nodal_normals() {
        let (r, step) = (10.0_f64, std::f64::consts::PI / 8.0);
        let beside = 5.0_f64.to_radians();
        let points: Vec<[f64; 3]> = vec![
            [10.2, 0.0, 0.0],
            [r + 0.2 * beside.cos(), 0.2 * beside.sin(), 0.0],
        ];
        let mut read = Vec::new();
        for reversed in [false, true] {
            let coords = Handle::new(Coords::new(2).unwrap());
            let ids: Vec<_> = (-2..=2)
                .map(|k| {
                    let a = f64::from(k) * step;
                    Node::create_in(coords.clone(), &[r * a.cos(), r * a.sin()])
                        .unwrap()
                        .id()
                })
                .collect();
            // Counter-clockwise, so that the normal (t_y, −t_x) points out.
            let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
            let mut cells: Vec<usize> = (0..4).collect();
            if reversed {
                cells.reverse();
            }
            for i in cells {
                sm.add_cell(&[ids[i], ids[i + 1]]).unwrap();
            }
            let mesh = Mesh::from_submesh(sm);
            let p = project_points_at(&mesh, &points, true, |c, n| {
                let mut x = [0.0; 3];
                let q = c.position(n)?;
                x[..q.len()].copy_from_slice(q);
                Ok(x)
            })
            .unwrap();

            // Facing the vertex at θ = 0.
            assert!((p[0].normal[0] - 1.0).abs() < 1e-12 && p[0].normal[1].abs() < 1e-12);
            assert!((p[0].gap - 0.2).abs() < 1e-12);

            // Beside it.
            let q = &p[1];
            assert!(q.xi[0] > -1.0 && q.xi[0] < 1.0);
            let mut n = [0.0; 2];
            {
                let c = coords.read();
                for (&node, &w) in q.nodes.iter().zip(&q.weights) {
                    let at = c.position(node).unwrap();
                    n[0] += w * at[0] / r;
                    n[1] += w * at[1] / r;
                }
            }
            let norm = n[0].hypot(n[1]);
            assert!((q.normal[0] - n[0] / norm).abs() < 1e-12);
            assert!((q.normal[1] - n[1] / norm).abs() < 1e-12);
            let d = [points[1][0] - q.point[0], points[1][1] - q.point[1]];
            assert!((d[0] * q.normal[1] - d[1] * q.normal[0]).abs() < 1e-12);

            // What a relation reads: the nodes it weighs, their weights, the gap.
            read.push(
                p.iter()
                    .map(|p| {
                        let mut terms: Vec<(NodeId, f64)> = p
                            .nodes
                            .iter()
                            .copied()
                            .zip(p.weights.iter().copied())
                            .filter(|(_, w)| w.abs() > 1e-12)
                            .collect();
                        terms.sort_by_key(|t| t.0);
                        (terms, p.gap)
                    })
                    .collect::<Vec<_>>(),
            );
        }
        for (a, b) in read[0].iter().zip(&read[1]) {
            assert_eq!(a.0.len(), b.0.len());
            for (ta, tb) in a.0.iter().zip(&b.0) {
                assert_eq!(ta.0, tb.0);
                assert!((ta.1 - tb.1).abs() < 1e-12);
            }
            assert!((a.1 - b.1).abs() < 1e-12);
        }
    }

    /// A surface above 3-D is refused, not panicked on: the facet buffers are
    /// three components wide.
    #[test]
    fn project_points_refuses_a_4d_surface() {
        let coords = Handle::new(Coords::new(4).unwrap());
        let ids: Vec<_> = [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p).unwrap().id())
        .collect();
        let mut sm = SubMesh::new(coords, ElementType::TRI3);
        sm.add_cell(&ids).unwrap();
        let surface = Mesh::from_submesh(sm);

        let err = project_points(&surface, &[vec![0.2, 0.2, 0.0, 0.0]]).unwrap_err();
        assert!(err.to_string().contains("at most 3-D"));
    }
}
