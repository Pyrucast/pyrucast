//! Finite-element space — interpolation + quadrature layer on top of a mesh.
//!
//! Hierarchy mirroring [`crate::containers::mesh`]:
//!
//! - [`SubFiniteElementSpace`] — one [`crate::atoms::Interpolation`] and one
//!   [`crate::atoms::QuadratureRule`] applied to a single
//!   [`crate::containers::mesh::SubMesh`]. It stores the **reference-space tables**
//!   that do not depend on the physical coordinates of the nodes
//!   (Gauss points and weights, shape functions and reference
//!   derivatives at those Gauss points) and computes the physical
//!   quantities — Jacobian, `|J|`, `dN/dx` — **on the fly** from the
//!   current node coordinates in the
//!   [`crate::coords::Coords`].
//! - [`FiniteElementSpace`] — collection of `SubFiniteElementSpace` matching the
//!   submeshes of a [`crate::containers::mesh::Mesh`] one-for-one. The mesh handle
//!   is captured at construction.
//!
//! The mesh **topology** (connectivity, element types) is frozen at the
//! `FiniteElementSpace` construction. The mesh **geometry** (node
//! coordinates) may evolve later (e.g. mesh displacement); the
//! on-the-fly Jacobian computation always reflects the current
//! coordinates.
//!
//! POI1 submeshes are rejected: a point element has no reference frame.
//!
//! # Example
//!
//! ```
//! use pyrucast::aggregate::Aggregate;
//! use pyrucast::coords::Coords;
//! use pyrucast::atoms::ElementType;
//! use pyrucast::containers::finite_element_space::FiniteElementSpace;
//! use pyrucast::containers::mesh::{Mesh, SubMesh};
//! use pyrucast::atoms::Node;
//! use pyrucast::handle::Handle;
//!
//! let coords = Handle::new(Coords::new(2).unwrap());
//! let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
//! let b = Node::create_in(coords.clone(), &[2.0, 0.0]).unwrap();
//! let c = Node::create_in(coords.clone(), &[0.0, 2.0]).unwrap();
//!
//! let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::TRI3));
//! mesh.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
//!
//! let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
//! let sub = fes.get(0).unwrap();
//! let s = sub.read();
//! assert_eq!(s.gauss_count(), 3);
//! // |J| of a triangle with vertices (0,0), (2,0), (0,2): the mapping
//! // is linear, |J| = 4 (twice the area, since ref triangle has area 1/2).
//! for g in 0..s.gauss_count() {
//!     let dj = s.det_jacobian(0, g).unwrap();
//!     assert!((dj - 4.0).abs() < 1e-12);
//! }
//! ```

use crate::atoms::{Element, ElementIter};

// `Interpolation` and `QuadratureRule` are properties **of the element type**,
// so they live with the elements in [`crate::atoms::element_kind`].
// Re-exported here because an FE space is where one picks them.
pub use crate::atoms::element_kind::{Interpolation, QuadratureRule};

use crate::aggregate::Aggregate;
use crate::atoms::ElementType;
use crate::atoms::NodeId;
use crate::containers::mesh::{Mesh, SubMesh};
use crate::coords::Coords;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::OnceLock;

// ─── SubFiniteElementSpace ────────────────────────────────────────────────────────────

/// Finite-element space attached to a single [`SubMesh`].
///
/// Stores only the **reference-space** tables (independent of the node
/// coordinates); physical quantities are computed on the fly.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
/// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let mesh = Mesh::from_submesh(sm);
/// // A zone of the mesh, augmented with an interpolation and a quadrature:
/// // that is where shapes, weights and Jacobian live.
/// let z = SubFiniteElementSpace::new(
///     mesh.get(0)?, Interpolation::Lagrange1, QuadratureRule::Gauss)?;
/// assert_eq!(z.element_type(), ElementType::TRI3);
/// assert_eq!(z.gauss_count(), 3);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize)]
pub struct SubFiniteElementSpace {
    submesh: Handle<SubMesh>,
    interpolation: Interpolation,
    quadrature: QuadratureRule,
    /// Geometric dimension of the owning `Coords` at construction
    /// time (used only to size the on-the-fly Jacobians). The
    /// `Coords` may not change dimension, so this is stable for
    /// the lifetime of the subspace.
    space_dim: usize,
    /// Whether the owning `Coords` describes a body of revolution, read at
    /// construction like `space_dim` (the frame is fixed for the lifetime of a
    /// `Coords`). Carried here so the parallel drivers snapshot it once instead
    /// of re-reading the handle per cell.
    axisymmetric: bool,

    // Reference-space tables (invariant under mesh deformation). The drivers of
    // `models::kernel` borrow them whole for the length of a loop; every other
    // reader goes through the per-point accessors.
    /// Flat `n_g × ref_dim` reference coordinates of the Gauss points.
    pub(crate) gauss_xi: Vec<f64>,
    /// `n_g` Gauss weights.
    pub(crate) gauss_w: Vec<f64>,
    /// Flat `n_g × n_nodes` values of the **geometric** `N_i(ξ_g)` — the
    /// element's own Lagrange basis, which maps reference to physical space.
    /// Set by the element type alone: no interpolation changes it.
    pub(crate) n_at_g: Vec<f64>,
    /// Flat `n_g × n_nodes × ref_dim` values of the geometric `∂N_i/∂ξ_j(ξ_g)`.
    pub(crate) dn_at_g: Vec<f64>,
    /// Flat `n_g × shape_count` values of the **field** basis, the one that
    /// interpolates the unknown: equal to `n_at_g` on a Lagrange space, the four
    /// cubics under `HERMITE3`, and empty under `MODEL_EMBEDDED`, which has none.
    pub(crate) field_n_at_g: Vec<f64>,
    /// Flat `n_g × shape_count × ref_dim` field `∂N_i/∂ξ_j(ξ_g)`, filled likewise.
    pub(crate) field_dn_at_g: Vec<f64>,
    /// Flat `n_g × shape_count × ref_dim` field `∂²N_i/∂ξ_j²(ξ_g)`. Only the C¹
    /// families fill it; empty otherwise.
    field_d2n_at_g: Vec<f64>,

    /// Cell colouring for conflict-free parallel scatters, computed once and
    /// memoised. Topological (depends only on the frozen connectivity), so it is
    /// invariant for the subspace's lifetime. Not serialised — recomputed at its
    /// first use after a load.
    #[serde(skip)]
    coloring: OnceLock<Vec<Vec<usize>>>,
}

impl SubFiniteElementSpace {
    /// The nodes of a subspace, one `POI1` cell each: the support of the nodal
    /// fields and matrix blocks it gives. No guard on the subspace is left
    /// open while [`SubMesh::to_poi1`] writes the `Coords`, nor afterwards.
    pub(crate) fn nodal_support(fespace: &Handle<SubFiniteElementSpace>) -> Handle<SubMesh> {
        let submesh = fespace.read().submesh();
        SubMesh::to_poi1(&submesh)
    }

    /// Build a subspace over `submesh` with the given interpolation and
    /// quadrature.
    ///
    /// Validates structural compatibility only (POI1 rejected,
    /// `(ElementType, Interpolation)` pair supported,
    /// `space_dim ≥ ref_dim`). The Jacobian is **not** evaluated at
    /// construction.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// let z = SubFiniteElementSpace::new(
    ///     mesh.get(0)?, Interpolation::Lagrange1, QuadratureRule::Gauss)?;
    /// assert_eq!(z.nodes_per_cell(), 3);
    /// // A POI1 has no reference element to integrate on: refused.
    /// # let mut p = SubMesh::new(coords.clone(), ElementType::POI1);
    /// # p.add_cell(&[n[0].id()])?;
    /// assert!(SubFiniteElementSpace::new(
    ///     Handle::new(p), Interpolation::Lagrange1, QuadratureRule::Gauss).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(
        submesh: Handle<SubMesh>,
        interpolation: Interpolation,
        quadrature: QuadratureRule,
    ) -> Result<Self> {
        let (et, coords) = {
            let s = submesh.read();
            (s.element_type(), s.coords())
        };
        if et == ElementType::POI1 {
            return Err(PyrucastError::Message(
                "SubFiniteElementSpace: POI1 submesh is not supported (no reference frame)".into(),
            ));
        }
        if !interpolation.is_compatible_with(et) {
            return Err(PyrucastError::Message(format!(
                "SubFiniteElementSpace: interpolation {} not compatible with element type {}",
                interpolation, et
            )));
        }
        if !quadrature.is_compatible_with(et) {
            return Err(PyrucastError::Message(format!(
                "SubFiniteElementSpace: quadrature {} not compatible with element type {}",
                quadrature, et
            )));
        }
        let (space_dim, axisymmetric) = {
            let c = coords.read();
            (c.dim() as usize, c.is_axisymmetric())
        };
        let ref_dim = et.topological_dim();
        if space_dim < ref_dim {
            return Err(PyrucastError::Message(format!(
                "SubFiniteElementSpace: space dim {} < reference dim {} of {} (cannot define a Jacobian)",
                space_dim, ref_dim, et
            )));
        }

        let n_nodes = et.nodes_per_cell();
        let (gauss_xi, gauss_w) = quadrature.points(et)?;
        let n_g = gauss_w.len();

        // The **geometry** is always the element's own Lagrange degree: it is
        // what maps ξ to x, and a `SEG2` is a straight segment whatever field
        // it carries. A Hermite space is therefore *subparametric*, and the two
        // bases part company — which is exactly why they are tabulated apart.
        let geometry = et.as_kind().degree().ok_or_else(|| {
            PyrucastError::Message(format!(
                "SubFiniteElementSpace: {et} has no Lagrange degree to carry its geometry"
            ))
        })?;
        let mut n_at_g = Vec::with_capacity(n_g * n_nodes);
        let mut dn_at_g = Vec::with_capacity(n_g * n_nodes * ref_dim);
        for g in 0..n_g {
            let xi = &gauss_xi[g * ref_dim..(g + 1) * ref_dim];
            n_at_g.extend_from_slice(&geometry.shape(et, xi)?);
            dn_at_g.extend_from_slice(&geometry.dshape_dxi(et, xi)?);
        }

        // The field basis, tabulated whatever the interpolation: equal to the
        // geometric one on a Lagrange space, it is there all the same, so no
        // reader has to ask. Only `MODEL_EMBEDDED` leaves it empty — it has no
        // basis, and a copy of the geometric one would be a false answer.
        let (mut field_n_at_g, mut field_dn_at_g, mut field_d2n_at_g) =
            (Vec::new(), Vec::new(), Vec::new());
        if !interpolation.is_model_embedded() {
            let count = interpolation.shape_count(et);
            field_n_at_g.reserve(n_g * count);
            field_dn_at_g.reserve(n_g * count * ref_dim);
            for g in 0..n_g {
                let xi = &gauss_xi[g * ref_dim..(g + 1) * ref_dim];
                field_n_at_g.extend_from_slice(&interpolation.shape(et, xi)?);
                field_dn_at_g.extend_from_slice(&interpolation.dshape_dxi(et, xi)?);
                if interpolation.is_hermite() {
                    field_d2n_at_g.extend_from_slice(&interpolation.d2shape_dxi2(et, xi)?);
                }
            }
        }

        // Capturing the submesh in a finite-element space freezes its
        // connectivity: the reference-space tables and any assembled matrix
        // are cell-indexed and must not be invalidated by later `add_cell`s.
        let submesh = SubMesh::seal(&submesh);

        Ok(Self {
            submesh,
            interpolation,
            quadrature,
            space_dim,
            axisymmetric,
            gauss_xi,
            gauss_w,
            n_at_g,
            dn_at_g,
            field_n_at_g,
            field_dn_at_g,
            field_d2n_at_g,
            coloring: OnceLock::new(),
        })
    }

    /// Cell colouring for conflict-free parallel scatters, computed **once** and
    /// cached. Two cells of the same colour share no key, so they scatter in
    /// parallel without conflict: element matrices into a global matrix, element
    /// vectors into a nodal field.
    ///
    /// The `compute` closure is supplied by the caller (the drivers of
    /// [`crate::models::kernel`]), so this container layer stays free of any
    /// assembly dependency; those drivers take the cell nodes as keys. It runs at
    /// most once per subspace.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// // The colouring is supplied by the caller — the container layer stays
    /// // free of any dependency on assembly — and computed **at most once**
    /// // per subspace.
    /// let fes = FiniteElementSpace::lagrange1(&mesh)?;
    /// let z = fes.get(0)?;
    /// let z = z.read();
    /// assert_eq!(z.coloring(|| vec![vec![0]]), &[vec![0]]);
    /// // The second call returns the first result: the closure does not run.
    /// assert_eq!(z.coloring(|| unreachable!()), &[vec![0]]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn coloring(&self, compute: impl FnOnce() -> Vec<Vec<usize>>) -> &[Vec<usize>] {
        self.coloring.get_or_init(compute)
    }

    // ── Accessors (structural) ──────────────────────────────────────────────

    /// Handle to the underlying submesh (internal clone).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// # use pyrucast::handle::Handle as H;
    /// // The FE space does not copy the mesh: it holds it by its handle.
    /// assert!(H::same_object(&s.submesh(), &mesh.get(0).unwrap()));
    /// ```
    pub fn submesh(&self) -> Handle<SubMesh> {
        self.submesh.clone()
    }

    /// Handle to the owning `Coords` (internal clone).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// # use pyrucast::handle::Handle as H;
    /// assert!(H::same_object(&s.coords(), &coords));
    /// ```
    pub fn coords(&self) -> Handle<Coords> {
        self.submesh.read().coords()
    }

    /// Interpolation in use.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// assert_eq!(s.interpolation(), Interpolation::Lagrange1);
    /// ```
    pub fn interpolation(&self) -> Interpolation {
        self.interpolation
    }

    /// Quadrature rule in use.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// assert_eq!(s.quadrature(), QuadratureRule::Gauss);
    /// ```
    pub fn quadrature(&self) -> QuadratureRule {
        self.quadrature
    }

    /// Element type of the submesh.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// assert_eq!(s.element_type(), ElementType::TRI3);
    /// ```
    pub fn element_type(&self) -> ElementType {
        self.submesh.read().element_type()
    }

    /// Reference dimension (= topological dim of the element type).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // Dimension of the **reference** element: 2 for a triangle…
    /// assert_eq!(s.ref_dim(), 2);
    /// ```
    pub fn ref_dim(&self) -> usize {
        self.element_type().topological_dim()
    }

    /// Geometric (physical) dimension of the underlying `Coords`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // …and dimension of the space it is embedded in. The two differ for a
    /// // shell or a beam.
    /// assert_eq!(s.space_dim(), 2);
    /// ```
    pub fn space_dim(&self) -> usize {
        self.space_dim
    }

    /// Whether the underlying `Coords` describes a body of revolution
    /// ([`Coords::axisymmetric`](crate::coords::Coords::axisymmetric)):
    /// `x = r`, `y = z`, and every integral over this subspace runs over the
    /// full ring (`dΩ = 2πr |J| dξ`). Read from the geometry at construction —
    /// never a per-space choice, so a body and its boundary can never disagree.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// assert!(!s.is_axisymmetric()); // the frame comes from the `Coords`
    /// ```
    pub fn is_axisymmetric(&self) -> bool {
        self.axisymmetric
    }

    /// Number of nodes per cell (= `element_type().nodes_per_cell()`).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// assert_eq!(s.nodes_per_cell(), 3);
    /// ```
    pub fn nodes_per_cell(&self) -> usize {
        self.element_type().nodes_per_cell()
    }

    /// Number of cells in the underlying submesh.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// assert_eq!(s.cell_count(), 1);
    /// ```
    pub fn cell_count(&self) -> usize {
        self.submesh.read().cell_count()
    }

    /// Number of Gauss points per cell.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// assert_eq!(s.gauss_count(), 3); // Gauss on a TRI3
    /// ```
    pub fn gauss_count(&self) -> usize {
        self.gauss_w.len()
    }

    // ── Reference-space accessors ───────────────────────────────────────────

    /// Reference coordinates of the `g`-th Gauss point (length `ref_dim`).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // Coordinates of the Gauss point in the reference element.
    /// assert_eq!(s.gauss_xi(0).unwrap().len(), s.ref_dim());
    /// ```
    pub fn gauss_xi(&self, g: usize) -> Result<&[f64]> {
        self.check_g(g)?;
        let ref_dim = self.ref_dim();
        Ok(&self.gauss_xi[g * ref_dim..(g + 1) * ref_dim])
    }

    /// Weight of the `g`-th Gauss point.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // The weights sum to the reference area — 1/2 for a triangle.
    /// let total: f64 = (0..s.gauss_count()).map(|g| s.gauss_weight(g).unwrap()).sum();
    /// assert!((total - 0.5).abs() < 1e-12);
    /// ```
    pub fn gauss_weight(&self, g: usize) -> Result<f64> {
        self.check_g(g)?;
        Ok(self.gauss_w[g])
    }

    /// **Geometric** `N_i(ξ_g)` for all nodes `i` at the `g`-th Gauss point
    /// (length `nodes_per_cell`) — the basis that maps ξ to x.
    ///
    /// It places the points; to interpolate the unknown, read
    /// [`field_n_at_g`](Self::field_n_at_g). The two are equal on a Lagrange
    /// space and differ under `HERMITE3`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // Partition of unity: the N_i sum to 1 at every point.
    /// let n_i = s.n_at_g(0).unwrap();
    /// assert!((n_i.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    /// ```
    pub fn n_at_g(&self, g: usize) -> Result<&[f64]> {
        self.check_g(g)?;
        let n_nodes = self.nodes_per_cell();
        Ok(&self.n_at_g[g * n_nodes..(g + 1) * n_nodes])
    }

    /// `∂N_i/∂ξ_j(ξ_g)` for all nodes at the `g`-th Gauss point.
    ///
    /// Flat row-major buffer of length `nodes_per_cell × ref_dim`, with
    /// `[i * ref_dim + j]` = `∂N_i/∂ξ_j`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // ∂N_i/∂ξ_k flat: nodes_per_cell × ref_dim.
    /// assert_eq!(s.dn_at_g(0).unwrap().len(), 3 * 2);
    /// ```
    pub fn dn_at_g(&self, g: usize) -> Result<&[f64]> {
        self.check_g(g)?;
        let n_nodes = self.nodes_per_cell();
        let ref_dim = self.ref_dim();
        let stride = n_nodes * ref_dim;
        Ok(&self.dn_at_g[g * stride..(g + 1) * stride])
    }

    // ── The field basis ─────────────────────────────────────────────────────
    //
    // Equal to the geometric one for every Lagrange space, and tabulated all the
    // same. They part company under a C¹ interpolation, where the field carries
    // two functions per node and the geometry still one, and entirely under
    // `MODEL_EMBEDDED`, where there is no field basis to give.

    /// The guard the three field accessors share: a `MODEL_EMBEDDED` space has
    /// no field basis, and says so instead of handing back the geometric one.
    ///
    /// The distinction matters *because* the geometric basis is available and
    /// would look plausible — the silent fallback is exactly what this variant
    /// exists to prevent.
    fn reject_if_model_embedded(&self, what: &str) -> Result<()> {
        if self.interpolation.is_model_embedded() {
            return Err(PyrucastError::Message(format!(
                "SubFiniteElementSpace: this space is MODEL_EMBEDDED — it declares no field \
                 basis, so it has no {what}. Its formulation owns the interpolation (a \
                 closed-form structural element), so evaluating a field inside one of its \
                 elements is that formulation's business."
            )));
        }
        Ok(())
    }

    /// Number of **field** shape functions per cell: the cell's nodes for a
    /// Lagrange space, twice that for a C¹ one, and **zero** when the
    /// formulation owns the basis.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // The number of shape functions **of the field** — it differs from the
    /// // node count for a Hermite interpolation, where each node carries a
    /// // value and a slope.
    /// assert_eq!(s.shape_count(), 3);
    /// ```
    pub fn shape_count(&self) -> usize {
        self.interpolation.shape_count(self.element_type())
    }

    /// Field shape values `N_i(ξ_g)`, length [`shape_count`](Self::shape_count).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // The **field**'s shapes, distinct from the geometry's as soon as the
    /// // element is sub- or super-parametric.
    /// assert_eq!(s.field_n_at_g(0).unwrap().len(), s.shape_count());
    /// ```
    pub fn field_n_at_g(&self, g: usize) -> Result<&[f64]> {
        self.reject_if_model_embedded("shape values")?;
        self.check_g(g)?;
        let count = self.shape_count();
        Ok(&self.field_n_at_g[g * count..(g + 1) * count])
    }

    /// Field reference derivatives `∂N_i/∂ξ_j(ξ_g)`, flat row-major of length
    /// `shape_count × ref_dim`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// // The derivatives of the **field**'s shapes — the geometry's as soon as
    /// // the element is isoparametric, distinct otherwise.
    /// let fes = FiniteElementSpace::lagrange1(&mesh)?;
    /// let z = fes.get(0)?;
    /// let z = z.read();
    /// assert_eq!(z.field_dn_at_g(0)?, z.dn_at_g(0)?);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn field_dn_at_g(&self, g: usize) -> Result<&[f64]> {
        self.reject_if_model_embedded("reference derivatives")?;
        self.check_g(g)?;
        let stride = self.shape_count() * self.ref_dim();
        Ok(&self.field_dn_at_g[g * stride..(g + 1) * stride])
    }

    /// Field reference **second** derivatives `∂²N_i/∂ξ_j²(ξ_g)`.
    ///
    /// # Errors
    ///
    /// The space is not C¹ — a Lagrange basis has none tabulated. See
    /// [`Interpolation::d2shape_dxi2`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// # sm.add_cell(&[n[0].id(), n[1].id()])?;
    /// # let mesh = Mesh::from_submesh(sm);
    /// // Only the C¹ families tabulate second derivatives: that is what a
    /// // fourth-order equation, the beam's, demands.
    /// let hermite = FiniteElementSpace::new(&mesh, Interpolation::Hermite3)?;
    /// assert!(hermite.get(0)?.read().field_d2n_at_g(0).is_ok());
    /// // A Lagrange basis has none — and says so.
    /// let lagrange = FiniteElementSpace::lagrange1(&mesh)?;
    /// assert!(lagrange.get(0)?.read().field_d2n_at_g(0).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn field_d2n_at_g(&self, g: usize) -> Result<&[f64]> {
        self.reject_if_model_embedded("second derivatives")?;
        self.check_g(g)?;
        if self.field_d2n_at_g.is_empty() {
            return Err(PyrucastError::Message(format!(
                "SubFiniteElementSpace: interpolation {} tabulates no second derivatives \
                 (only the C¹ families do)",
                self.interpolation
            )));
        }
        let stride = self.shape_count() * self.ref_dim();
        Ok(&self.field_d2n_at_g[g * stride..(g + 1) * stride])
    }

    // ── Physical quantities (on-the-fly) ────────────────────────────────────

    /// Jacobian `J = ∂x/∂ξ` of cell `cell_idx` at the `g`-th Gauss point.
    ///
    /// Flat row-major buffer of length `space_dim × ref_dim`, with
    /// `[a * ref_dim + k]` = `∂x_a/∂ξ_k`. Each entry is built from the
    /// **current** node coordinates in the `Coords`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // The triangle (0,0), (2,0), (0,2): J = 2·I, flat in row-major.
    /// assert_eq!(s.jacobian(0, 0).unwrap(), vec![2.0, 0.0, 0.0, 2.0]);
    /// ```
    pub fn jacobian(&self, cell_idx: usize, g: usize) -> Result<Vec<f64>> {
        self.check_g(g)?;
        let coords = self.cell_node_coords(cell_idx)?;
        let dn = self.dn_at_g(g)?;
        let (space_dim, ref_dim) = (self.space_dim, self.ref_dim());
        let mut jac = [0.0_f64; MAX_JACOBIAN];
        build_jacobian(
            &coords,
            dn,
            space_dim,
            ref_dim,
            self.nodes_per_cell(),
            &mut jac,
        );
        Ok(jac[..space_dim * ref_dim].to_vec())
    }

    /// Determinant `|J|` of the Jacobian — `det(J)` if `space_dim ==
    /// ref_dim`, `sqrt(det(JᵀJ))` for manifold elements
    /// (`space_dim > ref_dim`). The returned value is always
    /// non-negative; it is the **measure scaling factor** to use in
    /// numerical integration.
    ///
    /// Purely geometric: on an [axisymmetric](Self::is_axisymmetric) subspace it
    /// stays the meridian-plane `|J|` — the circumferential `2πr` belongs to the
    /// integration weight, and is applied by
    /// [`CellGeom::det_j_w`](crate::models::kernel::CellGeom::det_j_w).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // |J| = 4 everywhere: an affine mapping, twice the physical area.
    /// assert!((s.det_jacobian(0, 0).unwrap() - 4.0).abs() < 1e-12);
    /// ```
    pub fn det_jacobian(&self, cell_idx: usize, g: usize) -> Result<f64> {
        let jac = self.jacobian(cell_idx, g)?;
        Ok(jacobian_measure(&jac, self.space_dim, self.ref_dim()))
    }

    /// Physical derivatives `∂N_i/∂x_a` at cell `cell_idx`, Gauss point
    /// `g`.
    ///
    /// Flat row-major buffer of length `nodes_per_cell × space_dim`,
    /// with `[i * space_dim + a]` = `∂N_i/∂x_a`. For manifold elements
    /// (`space_dim > ref_dim`), the returned gradient is the **tangent**
    /// gradient on the embedded surface / curve.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
    /// # let sub = fes.get(0).unwrap();
    /// # let s = sub.read();
    /// // ∂N_i/∂x_a — the assembly's B matrix, computed on the fly.
    /// let b = s.dn_dx(0, 0).unwrap();
    /// assert_eq!(b.len(), 3 * 2);
    /// // The gradients sum to the null vector: the derived partition of unity.
    /// assert!((b[0] + b[2] + b[4]).abs() < 1e-12);
    /// ```
    pub fn dn_dx(&self, cell_idx: usize, g: usize) -> Result<Vec<f64>> {
        let jac = self.jacobian(cell_idx, g)?;
        let dn_dxi = self.dn_at_g(g)?;
        let n_nodes = self.nodes_per_cell();
        let ref_dim = self.ref_dim();
        let space_dim = self.space_dim;
        let mut out = vec![0.0_f64; n_nodes * space_dim];
        build_dn_dx(&jac, dn_dxi, space_dim, ref_dim, n_nodes, &mut out)?;
        Ok(out)
    }

    // ── Internals ───────────────────────────────────────────────────────────

    /// Read all node coordinates of a cell into a flat buffer
    /// `[n_nodes × space_dim]`, row-major (`[i * space_dim + a]`).
    fn cell_node_coords(&self, cell_idx: usize) -> Result<Vec<f64>> {
        let n_nodes = self.nodes_per_cell();
        let (coords, ids): (Handle<Coords>, Vec<NodeId>) = {
            let s = self.submesh.read();
            let total = s.cell_count();
            if cell_idx >= total {
                return Err(PyrucastError::Message(format!(
                    "SubFiniteElementSpace: cell index {} ≥ cell_count {}",
                    cell_idx, total
                )));
            }
            let conn = s.connectivity();
            let ids = conn[cell_idx * n_nodes..(cell_idx + 1) * n_nodes].to_vec();
            (s.coords(), ids)
        };
        let mut out = Vec::with_capacity(n_nodes * self.space_dim);
        let c = coords.read();
        for id in ids {
            out.extend_from_slice(c.position(id)?);
        }
        Ok(out)
    }

    fn check_g(&self, g: usize) -> Result<()> {
        if g >= self.gauss_count() {
            return Err(PyrucastError::Message(format!(
                "SubFiniteElementSpace: gauss index {} ≥ n_g {}",
                g,
                self.gauss_count()
            )));
        }
        Ok(())
    }
}

impl fmt::Debug for SubFiniteElementSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubFiniteElementSpace")
            .field("submesh", &self.submesh)
            .field("interpolation", &self.interpolation)
            .field("quadrature", &self.quadrature)
            .field("space_dim", &self.space_dim)
            .field("n_g", &self.gauss_count())
            .finish()
    }
}

impl fmt::Display for SubFiniteElementSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let et = self.element_type().name();
        write!(
            f,
            "SubFiniteElementSpace<{}, {}, {}>: {} Gauss point(s)",
            et,
            self.interpolation,
            self.quadrature,
            self.gauss_count()
        )
    }
}

impl crate::dump::Dump for SubFiniteElementSpace {
    fn render(&self, opts: &crate::dump::DumpOptions) -> String {
        use crate::dump::{fmt_float, table};
        let ng = self.gauss_count();
        let ref_dim = self.gauss_xi.len().checked_div(ng).unwrap_or(0);
        let mut headers = vec!["g".to_string()];
        headers.extend((0..ref_dim).map(|i| format!("ξ{i}")));
        headers.push("weight".to_string());
        let rows: Vec<Vec<String>> = (0..ng)
            .map(|g| {
                let mut row = vec![g.to_string()];
                for j in 0..ref_dim {
                    row.push(fmt_float(self.gauss_xi[g * ref_dim + j], opts.precision));
                }
                row.push(fmt_float(self.gauss_w[g], opts.precision));
                row
            })
            .collect();
        // The carrying mesh and the space dimension, which `Display` keeps
        // silent: without them the "content" level would say less than the
        // structure.
        format!(
            "{self}\n  submesh: {}, space_dim: {}\n{}",
            self.submesh,
            self.space_dim,
            table(&headers, &rows, opts)
        )
    }
}

// ─── FiniteElementSpace ────────────────────────────────────────────────────

/// Finite-element space attached to a [`Mesh`] — one [`SubFiniteElementSpace`] per
/// submesh, in the same order.
///
/// Topology (connectivity, element types) is frozen at construction:
/// each `SubFiniteElementSpace` captures its `SubMesh` handle. The node coordinates
/// in the underlying `Coords` may evolve later; the on-the-fly
/// Jacobian computation always reflects the current coordinates.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
/// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let mesh = Mesh::from_submesh(sm);
/// // The aggregate: one subspace per mesh zone, each with its interpolation
/// // and its quadrature.
/// let fes = FiniteElementSpace::lagrange1(&mesh)?;
/// assert_eq!(fes.len(), mesh.len());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Default)]
pub struct FiniteElementSpace {
    subs: Vec<Handle<SubFiniteElementSpace>>,
}

crate::impl_aggregate!(
    FiniteElementSpace,
    SubFiniteElementSpace,
    subspace,
    "subspace(s)",
    {
        /// Refuse a subspace on another `Coords` than the first one's.
        fn check_push(&self, h: &Handle<SubFiniteElementSpace>) -> Result<()> {
            let Some(first) = self.subs.first() else {
                return Ok(());
            };
            let a = first.read().coords();
            crate::coords::ensure_same_coords(&a, &h.read().coords())
        }
    }
);
crate::impl_aggregate_dump!(FiniteElementSpace);

impl FiniteElementSpace {
    /// Build a `FiniteElementSpace` by attaching the supplied
    /// `(interpolation, quadrature)` pair to each submesh of `mesh`, in
    /// order.
    ///
    /// `choices.len()` must equal `mesh.len()`. The mesh must
    /// have at least one submesh and none of them may be POI1.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// // One (interpolation, quadrature) pair **per zone**: that is what lets
    /// // one mesh carry different formulations.
    /// let fes = FiniteElementSpace::with_choices(
    ///     &mesh, &[(Interpolation::Lagrange1, QuadratureRule::Gauss)])?;
    /// assert_eq!(fes.get(0)?.read().interpolation(), Interpolation::Lagrange1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn with_choices(mesh: &Mesh, choices: &[(Interpolation, QuadratureRule)]) -> Result<Self> {
        let n_sub = mesh.len();
        if n_sub == 0 {
            return Err(PyrucastError::Message(
                "FiniteElementSpace: mesh has no submesh".into(),
            ));
        }
        if choices.len() != n_sub {
            return Err(PyrucastError::Message(format!(
                "FiniteElementSpace: {} (interpolation, quadrature) pair(s) supplied for {} submesh(es)",
                choices.len(),
                n_sub
            )));
        }
        let mut subs = Vec::with_capacity(n_sub);
        for (i, &(interp, quad)) in choices.iter().enumerate() {
            let sm = mesh.get(i)?;
            let sub = SubFiniteElementSpace::new(sm, interp, quad)?;
            subs.push(Handle::new(sub));
        }
        Ok(Self { subs })
    }

    /// Build a `FiniteElementSpace` using the same `interpolation` for
    /// every submesh, with the default Gauss quadrature.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// // The same interpolation everywhere, Gauss quadrature by default.
    /// let fes = FiniteElementSpace::new(&mesh, Interpolation::Lagrange1)?;
    /// assert_eq!(fes.get(0)?.read().quadrature(), QuadratureRule::Gauss);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(mesh: &Mesh, interpolation: Interpolation) -> Result<Self> {
        let n_sub = mesh.len();
        let choices: Vec<_> = (0..n_sub)
            .map(|_| (interpolation, QuadratureRule::Gauss))
            .collect();
        Self::with_choices(mesh, &choices)
    }

    /// Build the default Lagrange-1 FE space over `mesh`. Equivalent to
    /// `FiniteElementSpace::new(mesh, Interpolation::Lagrange1)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// // Le cas courant, en un mot.
    /// let fes = FiniteElementSpace::lagrange1(&mesh)?;
    /// assert_eq!(fes.get(0)?.read().interpolation(), Interpolation::Lagrange1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn lagrange1(mesh: &Mesh) -> Result<Self> {
        Self::new(mesh, Interpolation::Lagrange1)
    }

    /// Build the FE space of **each submesh's own degree** over `mesh`:
    /// `Lagrange1` on a linear submesh (HEX8, QUA4…), `Lagrange2` on a
    /// quadratic one (HEX20, QUA8…), with the default Gauss quadrature. What
    /// Python's `FiniteElementSpace(mesh)` builds.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let p = |x: &[f64]| Node::create_in(coords.clone(), x).unwrap();
    /// // A linear line and a quadratic one: each gets its own degree.
    /// let straight = mesh::line(&p(&[0.0, 0.0]), &p(&[1.0, 0.0]), 2, ElementType::SEG2)?;
    /// let curved = mesh::line(&p(&[0.0, 1.0]), &p(&[1.0, 1.0]), 2, ElementType::SEG3)?;
    /// let fes = FiniteElementSpace::lagrange(&straight.union(&curved)?)?;
    /// assert_eq!(fes.get(0)?.read().interpolation(), Interpolation::Lagrange1);
    /// assert_eq!(fes.get(1)?.read().interpolation(), Interpolation::Lagrange2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn lagrange(mesh: &Mesh) -> Result<Self> {
        // A submesh with no degree (POI1) keeps `Lagrange1`, for the
        // subspace to report what is wrong with it.
        let choices: Vec<(Interpolation, QuadratureRule)> = mesh
            .into_iter()
            .map(|sm| {
                let own = sm.read().element_type().as_kind().degree();
                (
                    own.unwrap_or(Interpolation::Lagrange1),
                    QuadratureRule::Gauss,
                )
            })
            .collect();
        Self::with_choices(mesh, &choices)
    }

    /// Element view on cell `cell_idx` of subspace `subspace_idx`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// let fes = FiniteElementSpace::lagrange1(&mesh)?;
    /// // A view on one precise cell, located by (zone, rank).
    /// assert!((fes.element(0, 0)?.det_jacobian(0)? - 4.0).abs() < 1e-12);
    /// assert!(fes.element(0, 7).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn element(&self, subspace_idx: usize, cell_idx: usize) -> Result<Element> {
        let sub = self.get(subspace_idx)?;
        Element::new(sub, cell_idx)
    }

    /// Iterator over every element of subspace `subspace_idx`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// let fes = FiniteElementSpace::lagrange1(&mesh)?;
    /// // The sweep of one zone, without a per-element allocation.
    /// assert_eq!(fes.elements(0)?.count(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn elements(&self, subspace_idx: usize) -> Result<ElementIter> {
        let sub = self.get(subspace_idx)?;
        let n = sub.read().cell_count();
        Ok(ElementIter::new(sub, n))
    }

    /// Rebuild the [`Mesh`] this space spans: exactly one submesh per subspace,
    /// in order, so zone `i` of the mesh is the support of subspace `i` — two
    /// subspaces on one submesh list it twice. Submesh handles are **shared** (no
    /// copy); they are sealed (frozen) as long as this space captures them.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Interpolation, Node, QuadratureRule};
    /// # use pyrucast::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let mesh = Mesh::from_submesh(sm);
    /// # use pyrucast::handle::Handle as H;
    /// let fes = FiniteElementSpace::lagrange1(&mesh)?;
    /// // The mesh is **rebuilt**, but its zones are shared: nothing is copied,
    /// // and the identity of the supports is preserved.
    /// assert!(H::same_object(&fes.mesh()?.get(0)?, &mesh.get(0)?));
    /// // Two subspaces on one zone: the zone comes back twice, so zone `i`
    /// // stays the support of subspace `i`.
    /// let centres = FiniteElementSpace::with_choices(
    ///     &mesh, &[(Interpolation::Lagrange1, QuadratureRule::Reduced)])?;
    /// assert_eq!(fes.union(&centres)?.mesh()?.len(), 2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn mesh(&self) -> Result<Mesh> {
        let mut mesh = Mesh::empty();
        for sub in self.iter() {
            mesh.add_sub(sub.read().submesh())?;
        }
        Ok(mesh)
    }
}

// ─── Numerical helpers ─────────────────────────────────────────────────────

/// Build the Jacobian `J[a*ref_dim + k] = Σ_i x_i[a] · dN_i/dξ_k`.
///
/// `coords` has layout `[i * space_dim + a]`, `dn_dxi` has layout
/// `[i * ref_dim + k]`.
pub(crate) fn build_jacobian(
    coords: &[f64],
    dn_dxi: &[f64],
    space_dim: usize,
    ref_dim: usize,
    n_nodes: usize,
    jac: &mut [f64; MAX_JACOBIAN],
) {
    for a in 0..space_dim {
        for k in 0..ref_dim {
            let mut sum = 0.0;
            for i in 0..n_nodes {
                sum += coords[i * space_dim + a] * dn_dxi[i * ref_dim + k];
            }
            jac[a * ref_dim + k] = sum;
        }
    }
}

/// The most entries a Jacobian, its Gram matrix or their inverse can hold:
/// `space_dim × ref_dim`, both at most three.
///
/// It sizes **stack** buffers in the geometry, which is the whole point: these
/// matrices are nine numbers at most, and a constitutive loop that allocates
/// them per Gauss point spends more time in the allocator than in the algebra.
pub(crate) const MAX_JACOBIAN: usize = 9;

/// Compute `sqrt(det(JᵀJ))` — the measure scaling factor used in
/// numerical integration. For square `J` this equals `|det(J)|`.
pub(crate) fn jacobian_measure(jac: &[f64], space_dim: usize, ref_dim: usize) -> f64 {
    let mut g = [0.0_f64; MAX_JACOBIAN];
    gram_matrix(jac, space_dim, ref_dim, &mut g);
    det_small(&g, ref_dim).max(0.0).sqrt()
}

/// Build `G = JᵀJ` of size `ref_dim × ref_dim`, row-major.
fn gram_matrix(jac: &[f64], space_dim: usize, ref_dim: usize, g: &mut [f64; MAX_JACOBIAN]) {
    for i in 0..ref_dim {
        for j in 0..ref_dim {
            let mut s = 0.0;
            for a in 0..space_dim {
                s += jac[a * ref_dim + i] * jac[a * ref_dim + j];
            }
            g[i * ref_dim + j] = s;
        }
    }
}

/// Determinant of a small (1×1, 2×2, 3×3) row-major square matrix.
fn det_small(m: &[f64], n: usize) -> f64 {
    match n {
        1 => m[0],
        2 => m[0] * m[3] - m[1] * m[2],
        3 => {
            m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
                + m[2] * (m[3] * m[7] - m[4] * m[6])
        }
        _ => unreachable!("det_small: only n ∈ {{1,2,3}} supported"),
    }
}

/// How far below its own scale a determinant may fall before the matrix is
/// called singular.
///
/// Three orders of magnitude above the roundoff floor of [`det_small`], which
/// is a few `f64::EPSILON` relative to that scale, and low enough to accept a
/// sliver down to an aspect ratio of about `1e-6`.
const SINGULAR_RATIO: f64 = 1e-12;

/// Invert a small (1×1, 2×2, 3×3) row-major square matrix, and return its
/// determinant.
///
/// Returns an error if the matrix is (numerically) singular. Singularity is
/// judged **relative to the matrix's own magnitude**: a determinant is
/// homogeneous to the `n`-th power of an entry, so an absolute threshold would
/// reject sound Gram matrices for the sole crime of being written in a small
/// unit — a half-millimetre hexahedron whose coordinates are in metres has
/// `det(JᵀJ) ≈ 1e-21` and is not degenerate for it.
fn inverse_small(m: &[f64], n: usize, inv: &mut [f64; MAX_JACOBIAN]) -> Result<f64> {
    let d = det_small(m, n);
    // The largest entry is the scale of the matrix; the determinant of a sound
    // one cannot fall far below its `n`-th power. Written as a negated `>` so
    // that a NaN determinant — and a matrix of zeros, whose scale is nil — is
    // rejected too.
    let scale = m[..n * n].iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let sound = d.abs() > SINGULAR_RATIO * scale.powi(n as i32);
    if !sound {
        return Err(PyrucastError::Message(
            "inverse_small: singular matrix".into(),
        ));
    }
    match n {
        1 => inv[0] = 1.0 / m[0],
        2 => {
            inv[0] = m[3] / d;
            inv[1] = -m[1] / d;
            inv[2] = -m[2] / d;
            inv[3] = m[0] / d;
        }
        3 => {
            inv[0] = (m[4] * m[8] - m[5] * m[7]) / d;
            inv[1] = (m[2] * m[7] - m[1] * m[8]) / d;
            inv[2] = (m[1] * m[5] - m[2] * m[4]) / d;
            inv[3] = (m[5] * m[6] - m[3] * m[8]) / d;
            inv[4] = (m[0] * m[8] - m[2] * m[6]) / d;
            inv[5] = (m[2] * m[3] - m[0] * m[5]) / d;
            inv[6] = (m[3] * m[7] - m[4] * m[6]) / d;
            inv[7] = (m[1] * m[6] - m[0] * m[7]) / d;
            inv[8] = (m[0] * m[4] - m[1] * m[3]) / d;
        }
        _ => unreachable!(),
    }
    Ok(d)
}

/// Compute `dN_i/dx_a` from the Jacobian and reference derivatives, and return
/// the [`jacobian_measure`]: the inversion has already computed `det(JᵀJ)`.
///
/// Uses the unified formula `M = J · (JᵀJ)⁻¹`, which collapses to
/// `J⁻ᵀ` when `J` is square. Output layout: `[i * space_dim + a]`.
pub(crate) fn build_dn_dx(
    jac: &[f64],
    dn_dxi: &[f64],
    space_dim: usize,
    ref_dim: usize,
    n_nodes: usize,
    out: &mut [f64],
) -> Result<f64> {
    let mut g = [0.0_f64; MAX_JACOBIAN];
    gram_matrix(jac, space_dim, ref_dim, &mut g);
    let mut g_inv = [0.0_f64; MAX_JACOBIAN];
    let det = inverse_small(&g, ref_dim, &mut g_inv)?;

    // M[a*ref_dim + l] = Σ_k J[a*ref_dim + k] · G_inv[k*ref_dim + l]
    let mut m = [0.0_f64; MAX_JACOBIAN];
    for a in 0..space_dim {
        for l in 0..ref_dim {
            let mut s = 0.0;
            for k in 0..ref_dim {
                s += jac[a * ref_dim + k] * g_inv[k * ref_dim + l];
            }
            m[a * ref_dim + l] = s;
        }
    }

    // dN/dx[i*space_dim + a] = Σ_l M[a*ref_dim + l] · dN/dξ[i*ref_dim + l]
    for i in 0..n_nodes {
        for a in 0..space_dim {
            let mut s = 0.0;
            for l in 0..ref_dim {
                s += m[a * ref_dim + l] * dn_dxi[i * ref_dim + l];
            }
            out[i * space_dim + a] = s;
        }
    }
    Ok(det.sqrt())
}

// ─── Archive ────────────────────────────────────────────────────────────────

impl crate::archive::Archivable for SubFiniteElementSpace {
    const TAG: &'static str = "SubFiniteElementSpace";
}

impl crate::archive::Archivable for FiniteElementSpace {
    const TAG: &'static str = "FiniteElementSpace";
}

// ─── Unit tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::atoms::Node;
    use crate::handle::Handle;

    fn cfg2d() -> Handle<Coords> {
        Handle::new(Coords::new(2).unwrap())
    }

    fn cfg3d() -> Handle<Coords> {
        Handle::new(Coords::new(3).unwrap())
    }

    #[test]
    fn coloring_is_memoised() {
        let coords = cfg2d();
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::TRI3);
            sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        let first = sub.coloring(|| vec![vec![0usize]]).to_vec();
        // The second closure is never run: the memoised value is returned.
        let second = sub
            .coloring(|| panic!("compute must not run twice"))
            .to_vec();
        assert_eq!(first, vec![vec![0usize]]);
        assert_eq!(first, second);
    }

    #[test]
    fn new_seals_the_submesh() {
        let coords = cfg2d();
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::TRI3);
            sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
            Handle::new(sm)
        };
        assert!(!sm.read().is_sealed());
        let _sub =
            SubFiniteElementSpace::new(sm.clone(), Interpolation::Lagrange1, QuadratureRule::Gauss)
                .unwrap();
        // Building the space froze the submesh: no more cells can be added.
        assert!(sm.read().is_sealed());
        assert!(matches!(
            sm.write().add_cell(&[a.id(), b.id(), c.id()]).unwrap_err(),
            PyrucastError::MeshSealed
        ));
    }

    // ── SubFiniteElementSpace structural checks ────────────────────────────────────────

    #[test]
    fn rejects_poi1_submesh() {
        let coords = cfg2d();
        let n = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[n.id()]).unwrap();
            Handle::new(sm)
        };
        let err = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
    }

    #[test]
    fn rejects_mesh_with_lower_space_dim_than_ref_dim() {
        // 1-D Coords but TRI3 (ref_dim = 2) → must be rejected.
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[2.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::TRI3);
            sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
            Handle::new(sm)
        };
        assert!(
            SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
                .is_err()
        );
    }

    // ── Jacobian: closed-form checks ────────────────────────────────────────

    /// SEG2 of length L in 1-D: J is constant, |J| = L/2.
    #[test]
    fn seg2_jacobian_1d() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[5.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::SEG2);
            sm.add_cell(&[a.id(), b.id()]).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        for g in 0..sub.gauss_count() {
            let jac = sub.jacobian(0, g).unwrap();
            assert_eq!(jac.len(), 1);
            assert!((jac[0] - 2.5).abs() < 1e-12);
            assert!((sub.det_jacobian(0, g).unwrap() - 2.5).abs() < 1e-12);
        }
    }

    /// SEG2 of length 3 in 2-D (line in the x-direction): the Jacobian is
    /// a 2×1 column [3/2, 0]; |J|_curve = 3/2.
    #[test]
    fn seg2_jacobian_in_plane() {
        let coords = cfg2d();
        let a = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[3.0, 1.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::SEG2);
            sm.add_cell(&[a.id(), b.id()]).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        for g in 0..sub.gauss_count() {
            let jac = sub.jacobian(0, g).unwrap();
            assert_eq!(jac.len(), 2);
            assert!((jac[0] - 1.5).abs() < 1e-12); // dx/dξ
            assert!(jac[1].abs() < 1e-12); // dy/dξ
            assert!((sub.det_jacobian(0, g).unwrap() - 1.5).abs() < 1e-12);
        }
    }

    /// TRI3 of vertices (0,0), (a,0), (0,b): |J| = a·b (twice the area,
    /// since ref triangle has area 1/2).
    #[test]
    fn tri3_jacobian_planar() {
        let coords = cfg2d();
        let n0 = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[3.0, 0.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[0.0, 4.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::TRI3);
            sm.add_cell(&[n0.id(), n1.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        for g in 0..sub.gauss_count() {
            let dj = sub.det_jacobian(0, g).unwrap();
            assert!((dj - 12.0).abs() < 1e-12);
        }
    }

    /// TRI3 living in 3-D (xy-plane): same |J| as the planar case
    /// (manifold area element).
    #[test]
    fn tri3_jacobian_manifold_in_3d() {
        let coords = cfg3d();
        let n0 = Node::create_in(coords.clone(), &[0.0, 0.0, 7.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[3.0, 0.0, 7.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[0.0, 4.0, 7.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::TRI3);
            sm.add_cell(&[n0.id(), n1.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        for g in 0..sub.gauss_count() {
            let dj = sub.det_jacobian(0, g).unwrap();
            assert!((dj - 12.0).abs() < 1e-12);
        }
    }

    /// QUA4 unit square aligned with axes: |J| = 1/4 at every Gauss point
    /// (∂x/∂ξ = ∂y/∂η = 1/2, cross-terms 0). Twice the centroid area? No:
    /// for [0,1]² with reference [-1,1]², |J| = 1/4 because each ref-unit
    /// maps to half a physical unit.
    #[test]
    fn qua4_jacobian_unit_square() {
        let coords = cfg2d();
        let n0 = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();
        let n3 = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::QUA4);
            sm.add_cell(&[n0.id(), n1.id(), n2.id(), n3.id()]).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        // Integral of |J| over reference square should equal physical area = 1.
        let mut area = 0.0;
        for g in 0..sub.gauss_count() {
            area += sub.gauss_weight(g).unwrap() * sub.det_jacobian(0, g).unwrap();
        }
        assert!((area - 1.0).abs() < 1e-12);
    }

    /// QUA9 biquadratic on a straight unit square (mid-edge and center nodes
    /// at their natural positions): area = 1. Exercises the full Lagrange-2
    /// path for the 9-node quad.
    #[test]
    fn qua9_jacobian_unit_square() {
        let coords = cfg2d();
        // Corners, mid-edges, then center — all at their geometric positions.
        let pts: [[f64; 2]; 9] = [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [1.0, 0.0],
            [2.0, 1.0],
            [1.0, 2.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ];
        let ids: Vec<_> = pts
            .iter()
            .map(|p| Node::create_in(coords.clone(), p).unwrap().id())
            .collect();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::QUA9);
            sm.add_cell(&ids).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange2, QuadratureRule::Gauss)
            .unwrap();
        let mut area = 0.0;
        for g in 0..sub.gauss_count() {
            area += sub.gauss_weight(g).unwrap() * sub.det_jacobian(0, g).unwrap();
        }
        assert!((area - 4.0).abs() < 1e-12, "QUA9 area = {area}");
    }

    /// PENTA6 prism over the unit right triangle, height 2: its volume is
    /// `area(1/2) × height(2) = 1`. Exercises the full physical Jacobian /
    /// quadrature path for the prism, not just the reference rule.
    #[test]
    fn penta6_jacobian_unit_volume() {
        let coords = cfg3d();
        let n: Vec<_> = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [0.0, 1.0, 2.0],
        ]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p).unwrap())
        .collect();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::PENTA6);
            sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())
                .unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        let mut vol = 0.0;
        for g in 0..sub.gauss_count() {
            vol += sub.gauss_weight(g).unwrap() * sub.det_jacobian(0, g).unwrap();
        }
        assert!((vol - 1.0).abs() < 1e-12, "prism volume = {vol}");
    }

    /// Build a straight-edged quadratic element (mid-edge nodes placed at the
    /// exact edge midpoints, so the geometry map is affine) from its corner
    /// coordinates and integrate the constant 1 over it — this exercises the
    /// full Lagrange-2 shape/derivative/Jacobian/quadrature path.
    fn quad_element_volume(et: ElementType, corners: &[[f64; 3]], edges: &[(usize, usize)]) -> f64 {
        let coords = cfg3d();
        let mut pts: Vec<[f64; 3]> = corners.to_vec();
        for &(a, b) in edges {
            pts.push([
                0.5 * (corners[a][0] + corners[b][0]),
                0.5 * (corners[a][1] + corners[b][1]),
                0.5 * (corners[a][2] + corners[b][2]),
            ]);
        }
        let ids: Vec<_> = pts
            .iter()
            .map(|p| Node::create_in(coords.clone(), p).unwrap().id())
            .collect();
        let sm = {
            let mut sm = SubMesh::new(coords, et);
            sm.add_cell(&ids).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange2, QuadratureRule::Gauss)
            .unwrap();
        (0..sub.gauss_count())
            .map(|g| sub.gauss_weight(g).unwrap() * sub.det_jacobian(0, g).unwrap())
            .sum()
    }

    #[test]
    fn tet10_jacobian_volume() {
        // Straight tetra (0,0,0),(2,0,0),(0,3,0),(0,0,4): volume 24/6 = 4.
        let vol = quad_element_volume(
            ElementType::TET10,
            &[
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 0.0, 4.0],
            ],
            &[(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)],
        );
        assert!((vol - 4.0).abs() < 1e-12, "TET10 volume = {vol}");
    }

    #[test]
    fn hex20_jacobian_unit_cube() {
        let vol = quad_element_volume(
            ElementType::HEX20,
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            &[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ],
        );
        assert!((vol - 1.0).abs() < 1e-12, "HEX20 volume = {vol}");
    }

    #[test]
    fn hex27_jacobian_cube() {
        // Straight [0,2]³ cube: all 27 nodes at their natural tensor
        // positions (corners, edges, faces, center), volume 8.
        let coords = cfg3d();
        // Reference layout in {-1,0,1}³ (pyrucast HEX27 order), mapped to
        // physical [0,2]³ via x = ξ + 1.
        let refc: [(f64, f64, f64); 27] = [
            (-1.0, -1.0, -1.0),
            (1.0, -1.0, -1.0),
            (1.0, 1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
            (0.0, -1.0, -1.0),
            (1.0, 0.0, -1.0),
            (0.0, 1.0, -1.0),
            (-1.0, 0.0, -1.0),
            (0.0, -1.0, 1.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
            (-1.0, 0.0, 1.0),
            (-1.0, -1.0, 0.0),
            (1.0, -1.0, 0.0),
            (1.0, 1.0, 0.0),
            (-1.0, 1.0, 0.0),
            (-1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, -1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0),
        ];
        let ids: Vec<_> = refc
            .iter()
            .map(|&(x, y, z)| {
                Node::create_in(coords.clone(), &[x + 1.0, y + 1.0, z + 1.0])
                    .unwrap()
                    .id()
            })
            .collect();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::HEX27);
            sm.add_cell(&ids).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange2, QuadratureRule::Gauss)
            .unwrap();
        let mut vol = 0.0;
        for g in 0..sub.gauss_count() {
            vol += sub.gauss_weight(g).unwrap() * sub.det_jacobian(0, g).unwrap();
        }
        assert!((vol - 8.0).abs() < 1e-12, "HEX27 volume = {vol}");
    }

    #[test]
    fn penta15_jacobian_volume() {
        // Prism over the unit right triangle, height 2: volume 1/2 × 2 = 1.
        let vol = quad_element_volume(
            ElementType::PENTA15,
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 2.0],
                [1.0, 0.0, 2.0],
                [0.0, 1.0, 2.0],
            ],
            &[
                (0, 1),
                (1, 2),
                (2, 0),
                (3, 4),
                (4, 5),
                (5, 3),
                (0, 3),
                (1, 4),
                (2, 5),
            ],
        );
        assert!((vol - 1.0).abs() < 1e-12, "PENTA15 volume = {vol}");
    }

    /// HEX8 unit cube: similar to QUA4 test in 3-D.
    #[test]
    fn hex8_jacobian_unit_cube() {
        let coords = cfg3d();
        let n: Vec<_> = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p).unwrap())
        .collect();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::HEX8);
            sm.add_cell(&n.iter().map(|x| x.id()).collect::<Vec<_>>())
                .unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        let mut vol = 0.0;
        for g in 0..sub.gauss_count() {
            vol += sub.gauss_weight(g).unwrap() * sub.det_jacobian(0, g).unwrap();
        }
        assert!((vol - 1.0).abs() < 1e-12);
    }

    // ── dN/dx ───────────────────────────────────────────────────────────────

    /// On a TRI3 with vertices (0,0), (3,0), (0,4), the gradient of N_1 is
    /// `(-1/3, -1/4)` (constant across the cell, since Lagrange-1).
    #[test]
    fn tri3_dn_dx_constant() {
        let coords = cfg2d();
        let n0 = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[3.0, 0.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[0.0, 4.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::TRI3);
            sm.add_cell(&[n0.id(), n1.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        for g in 0..sub.gauss_count() {
            let dn = sub.dn_dx(0, g).unwrap();
            // ∂N_1/∂x = -1/3, ∂N_1/∂y = -1/4
            assert!((dn[0] - (-1.0 / 3.0)).abs() < 1e-12);
            assert!((dn[1] - (-1.0 / 4.0)).abs() < 1e-12);
            // ∂N_2/∂x = 1/3, ∂N_2/∂y = 0
            assert!((dn[2] - (1.0 / 3.0)).abs() < 1e-12);
            assert!(dn[3].abs() < 1e-12);
            // ∂N_3/∂x = 0, ∂N_3/∂y = 1/4
            assert!(dn[4].abs() < 1e-12);
            assert!((dn[5] - (1.0 / 4.0)).abs() < 1e-12);
        }
    }

    // ── On-the-fly under deformation ────────────────────────────────────────

    /// After moving a node, the on-the-fly Jacobian must reflect the new
    /// coordinates — the FE space caches nothing physical.
    #[test]
    fn jacobian_reflects_mesh_displacement() {
        let coords = cfg2d();
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
            sm.add_cell(&[a.id(), b.id()]).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();

        let dj_before = sub.det_jacobian(0, 0).unwrap();
        assert!((dj_before - 0.5).abs() < 1e-12);

        // Stretch the SEG2 to length 4 (move node b from x=1 to x=4).
        coords.write().set_position(b.id(), &[4.0, 0.0]).unwrap();

        let dj_after = sub.det_jacobian(0, 0).unwrap();
        assert!((dj_after - 2.0).abs() < 1e-12);
    }

    // ── FiniteElementSpace ──────────────────────────────────────────────────

    #[test]
    fn lagrange1_constructor_matches_submeshes_one_to_one() {
        let coords = cfg2d();
        let n0 = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let n3 = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();

        let mut mesh = Mesh::empty();
        let sm_tri = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
            sm.add_cell(&[n0.id(), n1.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        let sm_qua = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::QUA4);
            sm.add_cell(&[n0.id(), n1.id(), n3.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        mesh.add_sub(sm_tri).unwrap();
        mesh.add_sub(sm_qua).unwrap();

        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        assert_eq!(fes.len(), 2);
        {
            let s = fes.get(0).unwrap().read();
            assert_eq!(s.element_type(), ElementType::TRI3);
            assert_eq!(s.gauss_count(), 3);
        }
        {
            let s = fes.get(1).unwrap().read();
            assert_eq!(s.element_type(), ElementType::QUA4);
            assert_eq!(s.gauss_count(), 4);
        }
    }

    #[test]
    fn rejects_mesh_with_poi1_submesh() {
        let coords = cfg2d();
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let mesh = crate::ops::mesh::from_live_nodes(coords).unwrap();
        // from_live_nodes builds a POI1 mesh.
        assert!(mesh.len() >= 1);
        let _ = a; // keep alive
        assert!(FiniteElementSpace::lagrange1(&mesh).is_err());
    }

    #[test]
    fn rejects_empty_mesh() {
        let mesh = Mesh::empty();
        assert!(FiniteElementSpace::lagrange1(&mesh).is_err());
    }

    #[test]
    fn with_constructor_validates_length() {
        let coords = cfg2d();
        let n0 = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::TRI3));
        mesh.add_cell(&[n0.id(), n1.id(), n2.id()]).unwrap();
        let too_few: Vec<(Interpolation, QuadratureRule)> = vec![];
        assert!(FiniteElementSpace::with_choices(&mesh, &too_few).is_err());
        let too_many = vec![
            (Interpolation::Lagrange1, QuadratureRule::Gauss),
            (Interpolation::Lagrange1, QuadratureRule::Gauss),
        ];
        assert!(FiniteElementSpace::with_choices(&mesh, &too_many).is_err());
    }

    // ── Display ─────────────────────────────────────────────────────────────

    #[test]
    fn display_and_debug() {
        let coords = cfg2d();
        let n0 = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::TRI3));
        mesh.add_cell(&[n0.id(), n1.id(), n2.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let s = format!("{}", fes);
        assert!(s.contains("FiniteElementSpace"));
        assert!(s.contains("1 subspace"));
        let d = format!("{:?}", fes);
        assert!(d.contains("FiniteElementSpace"));

        {
            let sub = fes.get(0).unwrap().read();
            let s = format!("{}", *sub);
            assert!(s.contains("SubFiniteElementSpace"));
            assert!(s.contains("TRI3"));
            assert!(s.contains("LAGRANGE1"));
            assert!(s.contains("GAUSS"));
        }
    }

    #[test]
    fn pyra5_jacobian_volume() {
        // A pyramid on a 2 × 3 rectangular base of height 4, apex deliberately
        // off-centre: the volume is base × height / 3 whatever the apex does,
        // which is a check the quadrature rule has to pass and a wrong Jacobi
        // weight would fail.
        let coords = Handle::new(Coords::new(3).unwrap());
        let ids: Vec<NodeId> = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 3.0, 0.0],
            [0.0, 3.0, 0.0],
            [1.7, 0.4, 4.0],
        ]
        .iter()
        .map(|p| Node::create_in(coords.clone(), p).unwrap().id())
        .collect();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::PYRA5);
            sm.add_cell(&ids).unwrap();
            Handle::new(sm)
        };
        let sub = SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
            .unwrap();
        let mut vol = 0.0;
        for g in 0..sub.gauss_count() {
            vol += sub.gauss_weight(g).unwrap() * sub.det_jacobian(0, g).unwrap();
        }
        assert!(
            (vol - 8.0).abs() < 1e-12,
            "PYRA5 volume = {vol}, expected 8"
        );
    }

    #[test]
    fn dn_dx_survives_small_units() {
        // Half a millimetre written in metres: the Jacobian of a sound cube,
        // whose Gram matrix has `det(JᵀJ) ≈ 4e-40`. An absolute threshold on
        // that determinant called the cell degenerate; a relative one does not.
        let h = 0.25e-3;
        let jac = [h, 0.0, 0.0, 0.0, h, 0.0, 0.0, 0.0, h];
        let dn_dxi = [1.0, 0.0, 0.0];
        let mut out = [0.0; 3];
        let measure = build_dn_dx(&jac, &dn_dxi, 3, 3, 1, &mut out).unwrap();
        assert_eq!(measure, jacobian_measure(&jac, 3, 3));
        assert!((out[0] - 1.0 / h).abs() < 1e-9 / h, "dN/dx = {out:?}");
        assert!(out[1].abs() < 1e-9 / h);
        assert!(out[2].abs() < 1e-9 / h);
    }

    #[test]
    fn dn_dx_rejects_a_flattened_cell() {
        // Third column nil: the cell has collapsed onto a plane, and no unit
        // it is written in makes that reversible.
        let h = 0.25e-3;
        let jac = [h, 0.0, 0.0, 0.0, h, 0.0, 0.0, 0.0, 0.0];
        let dn_dxi = [1.0, 0.0, 0.0];
        let mut out = [0.0; 3];
        assert!(build_dn_dx(&jac, &dn_dxi, 3, 3, 1, &mut out).is_err());
    }
}
