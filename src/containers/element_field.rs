//! ElementField — multi-component values per `(cell, Gauss point)` on a
//! [`crate::containers::finite_element_space::FiniteElementSpace`].
//!
//! Hierarchy mirroring [`crate::containers::finite_element_space`]:
//!
//! - [`SubElementField`] — multi-component values per `(cell, Gauss point)`
//!   on a single [`crate::containers::finite_element_space::SubFiniteElementSpace`]. Where
//!   [`crate::containers::node_field::SubNodeField`] stores values **at nodes**, a
//!   `SubElementField` stores them **at the Gauss points of every cell**
//!   of a finite-element subspace.
//! - [`ElementField`] — aggregate of `SubElementField`, one per subspace
//!   of a [`crate::containers::finite_element_space::FiniteElementSpace`], in the same order.
//!
//! Typical uses:
//!
//! - **material properties** (Young's modulus, density, conductivity, …)
//!   evaluated at the Gauss points where the integrals are computed;
//! - **state / internal variables** (plastic strain, damage, hardening, …)
//!   that need to be remembered cell-by-cell, point-by-point;
//! - **derived quantities** (stresses, strains, fluxes, …) extracted from
//!   a solution for post-treatment.
//!
//! # Snapshot of the FE space layout
//!
//! On construction every `SubElementField` captures three dimensions of
//! its host `SubFiniteElementSpace`:
//!
//! - `cell_count`  — number of cells (`SubMesh::cell_count` at that moment);
//! - `gauss_count` — number of Gauss points per cell;
//! - `component_count` — chosen by the caller.
//!
//! The internal buffer is sized accordingly and **never reallocated**. The
//! FE subspace has sealed its `SubMesh` (see
//! [`SubMesh::seal`](crate::containers::mesh::SubMesh::seal)): no cell can be added to it, so the
//! captured `cell_count` stays the submesh's. The nodes may still move; the
//! values are unaffected. The Gauss-point coordinates and weights are kept as
//! reference data on the `SubFiniteElementSpace` itself; only the user data
//! lives here.
//!
//! # Layout
//!
//! Values are stored flat, row-major, in the order **cell → gauss →
//! component** so that contiguous reads of a single cell or a single
//! Gauss point are cache-friendly:
//!
//! ```text
//! values[cell_idx * gauss_count * component_count
//!        + g * component_count
//!        + c]
//! ```
//!
//! # Example
//!
//! ```
//! use pyrucast::aggregate::Aggregate;
//! use pyrucast::containers::field::SubField;
//! use pyrucast::coords::Coords;
//! use pyrucast::containers::element_field::ElementField;
//! use pyrucast::atoms::ElementType;
//! use pyrucast::containers::finite_element_space::FiniteElementSpace;
//! use pyrucast::containers::mesh::{Mesh, SubMesh};
//! use pyrucast::atoms::Node;
//! use pyrucast::handle::Handle;
//!
//! let coords = Handle::new(Coords::new(2).unwrap());
//! let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
//! let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
//! let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
//! let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::TRI3));
//! mesh.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
//!
//! let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
//!
//! // Linear elasticity 2D — two material properties (E, nu) on every subspace.
//! let mat = ElementField::new(&fes, vec!["E".into(), "nu".into()]).unwrap();
//! assert_eq!(mat.len(), 1);
//!
//! let sub0 = mat.get(0).unwrap();
//! {
//!     let mut s = sub0.write();
//!     s.set_uniform("E", 210e9).unwrap();
//!     s.set_uniform("nu", 0.3).unwrap();
//! }
//!
//! let s = sub0.read();
//! assert_eq!(s.cell_count(), 1);
//! assert_eq!(s.gauss_count(), 3);   // TRI3 Hammer
//! assert_eq!(s.component_count(), 2);
//! assert_eq!(s.value(0, 0, "E").unwrap(), 210e9);
//! ```

use crate::aggregate::Aggregate;
use crate::atoms::NodeId;
use crate::containers::field::{Overlaps, SubField, ABSENT_COMPONENT, ABSENT_ROW};
use crate::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
use crate::containers::mesh::SubMesh;
use crate::error::{PyrucastError, Result};
use crate::handle::{Handle, ReadGuards};
use crate::parallel::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;

// ─── SubElementField ───────────────────────────────────────────────────────

/// Multi-component values per `(cell, Gauss point)` on a single
/// [`SubFiniteElementSpace`].
///
/// Layout: flat row-major in the order *cell → gauss → component*
/// (see the module-level documentation).
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::{ElementField, SubElementField};
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// // A material zone: the values live at the **Gauss points**, not at the
/// // nodes — that is what lets a field be discontinuous from one cell to the
/// // next without averaging anything.
/// let acier = SubElementField::from_uniform_per_component(
///     zone.clone(), vec!["E".into(), "nu".into()], &[210_000.0, 0.3])?;
/// assert_eq!(acier.cell_count(), 1);
/// assert_eq!(acier.value(0, 0, "E")?, 210_000.0);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize)]
pub struct SubElementField {
    support: Handle<SubFiniteElementSpace>,
    components: Vec<String>,
    /// Dimensions captured at construction; the buffer is never resized.
    n_cells: usize,
    n_gauss: usize,
    /// Flat row-major buffer of length `n_cells * n_gauss * components.len()`.
    values: Vec<f64>,
}

impl SubElementField {
    /// Build a sub-field on the given FE subspace with the supplied
    /// component names. Every value is initialized to `0.0`.
    ///
    /// # Errors
    ///
    /// - `components` is empty;
    /// - `components` contains a duplicate name.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// // A material zone: one field per Gauss point, all zero.
    /// let f = SubElementField::new(zone.clone(), vec!["E".into(), "nu".into()])?;
    /// assert_eq!(f.component_count(), 2);
    /// assert_eq!(f.get(0, 0, 0)?, 0.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(fespace: Handle<SubFiniteElementSpace>, components: Vec<String>) -> Result<Self> {
        Self::on_subspace(fespace, components, |len| Ok(vec![0.0; len]))
    }

    /// The zone on `fespace`, holding the `values` that `fill` gives for a
    /// row-major buffer of `len` entries.
    fn on_subspace(
        fespace: Handle<SubFiniteElementSpace>,
        components: Vec<String>,
        fill: impl FnOnce(usize) -> Result<Vec<f64>>,
    ) -> Result<Self> {
        crate::containers::field::check_components("SubElementField", &components)?;
        let (n_cells, n_gauss) = {
            let s = fespace.read();
            (s.cell_count(), s.gauss_count())
        };
        let values = fill(n_cells * n_gauss * components.len())?;
        Ok(Self {
            support: fespace,
            components,
            n_cells,
            n_gauss,
            values,
        })
    }

    /// A zone on `fespace` holding `values`, row-major (cell, Gauss point,
    /// component): `values[(cell * gauss_count + g) * components.len() + c]`.
    /// The cells are those of the subspace in their order, the Gauss points
    /// those of its rule. The buffer is moved in, not copied.
    ///
    /// # Errors
    ///
    /// Those of [`new`](Self::new), and a `values` whose length is not
    /// `cell_count × gauss_count × components.len()`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::SubElementField;
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// let zone = fes.get(0)?;
    /// let points = zone.read().gauss_count(); // one cell, its Gauss points
    /// // E rising from one point to the next, NU constant.
    /// let values: Vec<f64> = (0..points).flat_map(|g| [100.0 * g as f64, 0.3]).collect();
    /// let f = SubElementField::from_values(zone.clone(), vec!["E".into(), "NU".into()], values)?;
    /// assert_eq!(f.value(0, 1, "E")?, 100.0);
    /// // One value too many for one component at each point.
    /// assert!(SubElementField::from_values(zone, vec!["E".into()], vec![0.0; points + 1]).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_values(
        fespace: Handle<SubFiniteElementSpace>,
        components: Vec<String>,
        values: Vec<f64>,
    ) -> Result<Self> {
        Self::on_subspace(fespace, components, |len| {
            if values.len() == len {
                Ok(values)
            } else {
                Err(PyrucastError::Message(format!(
                    "SubElementField::from_values: {} values where the zone holds {len} \
                     (cells × Gauss points × components)",
                    values.len()
                )))
            }
        })
    }

    /// Convenience: build a sub-field with a uniform value per component.
    ///
    /// `values_per_component` must have the same length as `components`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// // The common form of a homogeneous material: one value per component.
    /// let acier = SubElementField::from_uniform_per_component(
    ///     zone.clone(), vec!["E".into(), "nu".into()], &[210_000.0, 0.3])?;
    /// assert_eq!(acier.value(0, 0, "E")?, 210_000.0);
    /// assert_eq!(acier.value(0, 2, "nu")?, 0.3); // tous les points de Gauss
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_uniform_per_component(
        fespace: Handle<SubFiniteElementSpace>,
        components: Vec<String>,
        values_per_component: &[f64],
    ) -> Result<Self> {
        if values_per_component.len() != components.len() {
            return Err(PyrucastError::Message(format!(
                "from_uniform_per_component: {} values supplied for {} components",
                values_per_component.len(),
                components.len()
            )));
        }
        let mut field = Self::new(fespace, components)?;
        // One pass tiling the per-component values across every point, rather
        // than one strided pass per component over the whole buffer.
        let ncomp = values_per_component.len();
        if ncomp > 0 {
            use crate::parallel::*;
            field
                .values
                .par_chunks_mut(ncomp)
                .with_min_len((MIN_PARALLEL_LEN / ncomp).max(1))
                .for_each(|row| row.copy_from_slice(values_per_component));
        }
        Ok(field)
    }

    // ── Structural accessors ────────────────────────────────────────────────

    /// Number of cells captured at construction.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// let f = SubElementField::new(zone.clone(), vec!["k".into()])?;
    /// assert_eq!(f.cell_count(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn cell_count(&self) -> usize {
        self.n_cells
    }

    /// Number of Gauss points per cell.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// let f = SubElementField::new(zone.clone(), vec!["k".into()])?;
    /// // Le champ tient autant de valeurs que l'espace EF a de points de Gauss.
    /// assert_eq!(f.gauss_count(), zone.read().gauss_count());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn gauss_count(&self) -> usize {
        self.n_gauss
    }

    // `components`, `component_count`, `component_index`, … come from
    // the [`crate::containers::field::SubField`] trait.

    // ── Value access by indices ─────────────────────────────────────────────

    /// Read the value at `(cell, gauss, component_index)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// let mut f = SubElementField::new(zone.clone(), vec!["k".into()])?;
    /// f.set(0, 0, 0, 1.5)?;
    /// assert_eq!(f.get(0, 0, 0)?, 1.5);
    /// // All three indices are checked: cell, Gauss point, component.
    /// assert!(f.get(0, 0, 1).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn get(&self, cell: usize, gauss: usize, comp: usize) -> Result<f64> {
        let idx = self.linear_index(cell, gauss, comp)?;
        Ok(self.values[idx])
    }

    /// Write the value at `(cell, gauss, component_index)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// let mut f = SubElementField::new(zone.clone(), vec!["k".into()])?;
    /// f.set(0, 1, 0, 2.0)?; // le second point de Gauss seulement
    /// assert_eq!(f.get(0, 0, 0)?, 0.0);
    /// assert_eq!(f.get(0, 1, 0)?, 2.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set(&mut self, cell: usize, gauss: usize, comp: usize, value: f64) -> Result<()> {
        let idx = self.linear_index(cell, gauss, comp)?;
        self.values[idx] = value;
        Ok(())
    }

    /// All component values at `(cell, gauss)`, in component order
    /// (length = `component_count`).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// let f = SubElementField::from_uniform_per_component(
    ///     zone.clone(), vec!["s_xx".into(), "s_yy".into(), "s_xy".into()],
    ///     &[10.0, 20.0, 5.0])?;
    /// // The whole tensor at one point, in the components' order.
    /// assert_eq!(f.point_values(0, 0)?, &[10.0, 20.0, 5.0]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn point_values(&self, cell: usize, gauss: usize) -> Result<&[f64]> {
        self.check_cell(cell)?;
        self.check_gauss(gauss)?;
        let n_comp = self.components.len();
        let start = (cell * self.n_gauss + gauss) * n_comp;
        Ok(&self.values[start..start + n_comp])
    }

    /// [`point_values`](Self::point_values) **without the checks** — the form a
    /// kernel calls.
    ///
    /// A per-cell or per-Gauss-point kernel is driven over `0..cell_count` ×
    /// `0..gauss_count` of *this very field*, which the driver matched against
    /// the FE subspace before the parallel region. Both indices are therefore
    /// facts of the zone, and re-proving them at every point costs three
    /// comparisons and an error path for a question already settled — the same
    /// reason [`Coords::position_alive`](crate::coords::Coords) exists next to
    /// the checked read.
    ///
    /// Read it by the indices a layout resolved once
    /// ([`ZoneLayout`](crate::models::ZoneLayout) /
    /// [`ElementLayout`](crate::models::ElementLayout)), never by name.
    pub(crate) fn row(&self, cell: usize, gauss: usize) -> &[f64] {
        let n_comp = self.components.len();
        let start = (cell * self.n_gauss + gauss) * n_comp;
        &self.values[start..start + n_comp]
    }

    // ── Value access by component name ──────────────────────────────────────

    /// Read by `(cell, gauss, component name)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// let f = SubElementField::from_uniform_per_component(
    ///     zone.clone(), vec!["E".into(), "nu".into()], &[210_000.0, 0.3])?;
    /// assert_eq!(f.value(0, 0, "nu")?, 0.3);
    /// assert!(f.value(0, 0, "rho").is_err()); // composante inconnue
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn value(&self, cell: usize, gauss: usize, component: &str) -> Result<f64> {
        let c = self.component_index_or_err(component)?;
        self.get(cell, gauss, c)
    }

    /// Write by `(cell, gauss, component name)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// let mut f = SubElementField::new(zone.clone(), vec!["E".into()])?;
    /// f.set_value(0, 0, "E", 210_000.0)?;
    /// assert_eq!(f.value(0, 0, "E")?, 210_000.0);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_value(
        &mut self,
        cell: usize,
        gauss: usize,
        component: &str,
        value: f64,
    ) -> Result<()> {
        let c = self.component_index_or_err(component)?;
        self.set(cell, gauss, c, value)
    }

    // ── Bulk fillers ────────────────────────────────────────────────────────

    // `set_uniform` (constant-per-domain material properties) comes from
    // the [`crate::containers::field::SubField`] trait.

    /// Set every Gauss point of a given cell to the same value for one
    /// component (cell-piecewise-constant material).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// let mut f = SubElementField::new(zone.clone(), vec!["k".into()])?;
    /// // Material constant per cell: every Gauss point at once.
    /// f.set_cell_uniform(0, "k", 4.0)?;
    /// assert!((0..f.gauss_count()).all(|g| f.value(0, g, "k").unwrap() == 4.0));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_cell_uniform(&mut self, cell: usize, component: &str, value: f64) -> Result<()> {
        self.check_cell(cell)?;
        let c = self.component_index_or_err(component)?;
        let n_comp = self.components.len();
        for g in 0..self.n_gauss {
            self.values[(cell * self.n_gauss + g) * n_comp + c] = value;
        }
        Ok(())
    }

    // Scalar per-component operations (`add_to_component`, …) come from
    // the [`crate::containers::field::SubField`] trait.

    // ── Internals ───────────────────────────────────────────────────────────

    fn linear_index(&self, cell: usize, gauss: usize, comp: usize) -> Result<usize> {
        self.check_cell(cell)?;
        self.check_gauss(gauss)?;
        self.check_comp(comp)?;
        let n_comp = self.components.len();
        Ok((cell * self.n_gauss + gauss) * n_comp + comp)
    }

    fn check_cell(&self, cell: usize) -> Result<()> {
        if cell >= self.n_cells {
            return Err(PyrucastError::Message(format!(
                "SubElementField: cell index {} ≥ cell_count {}",
                cell, self.n_cells
            )));
        }
        Ok(())
    }

    fn check_gauss(&self, gauss: usize) -> Result<()> {
        if gauss >= self.n_gauss {
            return Err(PyrucastError::Message(format!(
                "SubElementField: gauss index {} ≥ gauss_count {}",
                gauss, self.n_gauss
            )));
        }
        Ok(())
    }

    fn check_comp(&self, comp: usize) -> Result<()> {
        if comp >= self.components.len() {
            return Err(PyrucastError::Message(format!(
                "SubElementField: component index {} ≥ component_count {}",
                comp,
                self.components.len()
            )));
        }
        Ok(())
    }
}

impl crate::containers::field::SubField for SubElementField {
    type Support = SubFiniteElementSpace;
    fn support(&self) -> Handle<SubFiniteElementSpace> {
        self.support.clone()
    }
    fn components(&self) -> &[String] {
        &self.components
    }
    fn values(&self) -> &[f64] {
        &self.values
    }
    fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }
    fn same_support_with(&self, components: Vec<String>) -> Result<Self> {
        Self::new(self.support.clone(), components)
    }
}

// ─── Clone ─────────────────────────────────────────────────────────────────

impl Clone for SubElementField {
    fn clone(&self) -> Self {
        Self {
            support: self.support.clone(),
            components: self.components.clone(),
            n_cells: self.n_cells,
            n_gauss: self.n_gauss,
            values: self.values.clone(),
        }
    }
}

// ─── Debug / Display ───────────────────────────────────────────────────────

impl fmt::Debug for SubElementField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Bounded structure only — the per-(cell, gauss) values live in `dump()`.
        f.debug_struct("SubElementField")
            .field("support", &self.support)
            .field("cell_count", &self.n_cells)
            .field("gauss_count", &self.n_gauss)
            .field("components", &self.components)
            .finish()
    }
}

impl fmt::Display for SubElementField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SubElementField: {} cell(s) × {} gauss × {} component(s) [{}]",
            self.n_cells,
            self.n_gauss,
            self.components.len(),
            self.components.join(", ")
        )
    }
}

impl crate::dump::Dump for SubElementField {
    fn render(&self, opts: &crate::dump::DumpOptions) -> String {
        use crate::dump::{fmt_float, table};
        let ncomp = self.components.len();
        let mut headers = vec!["cell".to_string(), "gauss".to_string()];
        headers.extend(self.components.iter().cloned());
        let mut rows = Vec::with_capacity(self.n_cells * self.n_gauss);
        for cell in 0..self.n_cells {
            for g in 0..self.n_gauss {
                let base = (cell * self.n_gauss + g) * ncomp;
                let mut row = vec![cell.to_string(), g.to_string()];
                for c in 0..ncomp {
                    row.push(fmt_float(self.values[base + c], opts.precision));
                }
                rows.push(row);
            }
        }
        // The support, which `Display` does not name: without it the "content" level
        // would say less than the "structure" level.
        format!(
            "{self}\n  support: {}\n{}",
            self.support,
            table(&headers, &rows, opts)
        )
    }
}

// ─── Operators field OP f64 ────────────────────────────────────────────────
//
// Consuming versions (mutate self in place); reference versions clone first.
// Generated by the shared macro, exactly like `SubNodeField`.

crate::impl_subfield_scalar_ops!(SubElementField);

// ─── Operators field OP field (same support) ───────────────────────────────
//
// `&a + &b` (and `a + b`) delegate to `SubField::merge_components` (union of
// components with passthrough); fallible (same support required) ⇒ output
// `Result<SubElementField>`.

crate::impl_subfield_field_ops!(SubElementField);

// ─── ElementField (aggregate) ──────────────────────────────────────────────

/// Aggregate of [`SubElementField`] — one per subspace of a
/// [`FiniteElementSpace`], in the same order.
///
/// Mirrors the [`FiniteElementSpace`] / [`SubFiniteElementSpace`] hierarchy: an
/// `ElementField` is to `FiniteElementSpace` what a `SubElementField` is
/// to `SubFiniteElementSpace`. The component lists captured by the underlying
/// sub-fields may differ from one subspace to the next.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::element_field::{ElementField, SubElementField};
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
/// # let zone = fes.get(0).unwrap();
/// // The aggregate: one zone per FE subspace, each with its components.
/// let mut f = ElementField::new(&fes, vec!["k".into()])?;
/// f.get(0)?.write().set_uniform("k", 1.5)?;
/// assert_eq!(f.get(0)?.read().value(0, 0, "k")?, 1.5);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Default)]
pub struct ElementField {
    subs: Vec<Handle<SubElementField>>,
}

crate::impl_aggregate!(ElementField, SubElementField, subfield, "subfield(s)", {
    /// Refuse a zone whose FE subspace stands on another `Coords` than the
    /// first zone's: node ids, hence the whole field, only mean something
    /// inside one `Coords`.
    fn check_push(&self, h: &Handle<SubElementField>) -> Result<()> {
        let Some(first) = self.subs.first() else {
            return Ok(());
        };
        let a = first.read().support().read().coords();
        let b = h.read().support().read().coords();
        crate::coords::ensure_same_coords(&a, &b)
    }

    /// Refuse a zone carrying, on its support, a component a zone of the field
    /// already carries there: on one support, each component lives in one
    /// zone.
    fn check_add(&self, h: &Handle<SubElementField>) -> Result<()> {
        crate::containers::field::check_component_free(self, h)
    }

    /// Validate the zone decomposition after a union (`a | b`): **no component
    /// may be carried by two zones on the same support**. Zones on the same
    /// support with disjoint components are kept side by side (no fusion, no new
    /// `SubElementField`); a duplicated component is an error. To fuse zones that
    /// legitimately share a support, call
    /// [`crate::ops::element_field::consolidate`](fn@crate::ops::element_field::consolidate)
    /// explicitly.
    fn finalize(&mut self) -> Result<()> {
        crate::ops::element_field::check_unique_component_per_support(self)
    }
});
crate::impl_aggregate_dump!(ElementField);

// ─── Operators ElementField OP {ElementField, f64} ─────────────────────────
//
// `&a + &b` (per support and component, union with passthrough) via
// `Field::merge_field`; `&a + 2.0` (scalar broadcast) via
// `Field::combine_scalar`, and `2.0 * &a` its mirror. Fallible (zone pairing)
// ⇒ output `Result<ElementField>`.

crate::impl_field_ops!(ElementField);

impl ElementField {
    /// Build an `ElementField` on `fespace` with the **same** `components`
    /// on every subspace.
    ///
    /// `fespace` must have at least one subspace.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// // The same components on every zone of the FE space.
    /// let f = ElementField::new(&fes, vec!["E".into(), "nu".into()])?;
    /// assert_eq!(f.len(), fes.len());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(fespace: &FiniteElementSpace, components: Vec<String>) -> Result<Self> {
        let n_sub = fespace.len();
        if n_sub == 0 {
            return Err(PyrucastError::Message(
                "ElementField: FE space has no subspace".into(),
            ));
        }
        crate::containers::field::check_components("SubElementField", &components)?;
        if let Some((first, i)) = crate::aggregate::repeated_sub(fespace) {
            return Err(PyrucastError::Message(format!(
                "ElementField: subspaces {first} and {i} of the FE space are the same \
                 subspace, and a field carries each component once on a subspace — take \
                 each subspace once with a union (`fes | fes`)"
            )));
        }
        let mut subs = Vec::with_capacity(n_sub);
        for i in 0..n_sub {
            let sub = fespace.get(i)?;
            let sf = SubElementField::new(sub, components.clone())?;
            subs.push(Handle::new(sf));
        }
        Ok(Self { subs })
    }

    /// Wrap a single [`SubElementField`] into a unitary aggregate — the twin
    /// of [`NodeField::from_sub`](crate::containers::node_field::NodeField::from_sub).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// // Lifting a zone into an aggregate — what the operators expect.
    /// let zone = SubElementField::new(fes.get(0)?, vec!["E".into()])?;
    /// assert_eq!(ElementField::from_sub(zone).len(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_sub(sub: SubElementField) -> Self {
        Self {
            subs: vec![Handle::new(sub)],
        }
    }

    /// Every [`SubElementField`] living on `subfespace`, in aggregate order.
    ///
    /// The honest multi-zone accessor: a union (`a | b`) may leave several
    /// **component-disjoint** zones on one support (see
    /// [`crate::ops::element_field::check_unique_component_per_support`]); this returns
    /// all of them. Empty when none match. Prefer this whenever a support may
    /// legitimately carry more than one zone.
    pub(crate) fn subs_for_fespace(
        &self,
        subfespace: &Handle<SubFiniteElementSpace>,
    ) -> Vec<Handle<SubElementField>> {
        let mut out = Vec::new();
        for h in self {
            let matches = {
                let f = h.read().support();
                f.same_object(subfespace)
            };
            if matches {
                out.push(h.clone());
            }
        }
        out
    }

    /// The **unique** [`SubElementField`] on `subfespace`.
    ///
    /// The per-zone field-matching primitive shared by the assembly and
    /// behaviour operators, for the common case of one zone per support. Errors
    /// if no sub-field of the aggregate lives on `subfespace` (a missing per-zone
    /// material / deformation is always a caller error, never a silent skip),
    /// **and also if more than one zone lives on the support** — it never
    /// silently returns the first of many, which would let `strain | state`
    /// drop the state. When a support may carry several zones, use
    /// [`subs_for_fespace`](Self::subs_for_fespace) or fuse them with
    /// [`crate::ops::element_field::consolidate`].
    pub(crate) fn sub_for_fespace(
        &self,
        subfespace: &Handle<SubFiniteElementSpace>,
    ) -> Result<Handle<SubElementField>> {
        let mut zones = self.subs_for_fespace(subfespace);
        match zones.len() {
            1 => Ok(zones.pop().expect("length checked to be 1")),
            0 => Err(PyrucastError::Message(format!(
                "no SubElementField in this ElementField matches the FE space \
                 {subfespace}"
            ))),
            n => Err(PyrucastError::Message(format!(
                "{n} SubElementFields live on the FE space {subfespace}; \
                 sub_for_fespace needs a unique zone. Use subs_for_fespace, or \
                 element_field::consolidate to fuse the zones."
            ))),
        }
    }

    /// The **unique** [`SubElementField`] on `subfespace` that carries **every**
    /// component in `required` — and, with it, whatever of `optional` the
    /// support carries.
    ///
    /// Like [`sub_for_fespace`](Self::sub_for_fespace) but discriminates zones by
    /// their component set, not by support alone. A support may then legitimately
    /// hold several **component-disjoint** zones — e.g. the per-physics material
    /// zones a union leaves side by side (`k` for conduction, `E`/`nu` for
    /// elasticity on one shared mesh) — and each caller resolves *its own* zone by
    /// naming the components it needs, without an explicit
    /// [`consolidate`](crate::ops::element_field::consolidate).
    ///
    /// `optional` names what the caller reads when it is there (a density, a
    /// radiation constant): such a component in **another** zone of the support
    /// would never be read, so it is refused rather than ignored. Checking the
    /// optional components alone suffices — a field never carries one component
    /// in two zones of a support.
    ///
    /// It never silently returns the first of several. Errors:
    /// - no zone carries the full set — with a hint to fuse the zones when the
    ///   required components are spread over several of them;
    /// - more than one zone does (a genuine ambiguity the caller must resolve);
    /// - an optional component lies in a zone apart.
    ///
    /// `required` must be non-empty (an empty set matches every zone and is a
    /// caller error).
    pub(crate) fn sub_for_fespace_with(
        &self,
        subfespace: &Handle<SubFiniteElementSpace>,
        required: &[String],
        optional: &[&str],
    ) -> Result<Handle<SubElementField>> {
        let zones = self.subs_for_fespace(subfespace);
        let carries = |h: &Handle<SubElementField>, name: &str| {
            h.read().components().iter().any(|c| c == name)
        };
        let mut matching: Vec<&Handle<SubElementField>> = zones
            .iter()
            .filter(|h| required.iter().all(|r| carries(h, r)))
            .collect();
        let found = match matching.len() {
            1 => matching.pop().expect("length checked to be 1").clone(),
            0 if required.iter().all(|r| zones.iter().any(|h| carries(h, r))) => {
                return Err(PyrucastError::Message(format!(
                    "the components {required:?} are spread over several zones on the FE \
                     space {subfespace} — fuse them with element_field::consolidate"
                )))
            }
            0 => {
                return Err(PyrucastError::Message(format!(
                    "no SubElementField on the FE space {subfespace} carries \
                     all of {required:?} — supply it via material_field"
                )))
            }
            n => {
                return Err(PyrucastError::Message(format!(
                    "{n} SubElementFields on the FE space {subfespace} each \
                     carry all of {required:?}; the zone is ambiguous — fuse them with \
                     element_field::consolidate or narrow the components"
                )))
            }
        };
        for h in zones.iter().filter(|h| !h.same_object(&found)) {
            if let Some(name) = optional.iter().find(|o| carries(h, o)) {
                return Err(PyrucastError::Message(format!(
                    "'{name}' is on the FE space {subfespace} in a zone apart from \
                     {required:?} — fuse them with element_field::consolidate"
                )));
            }
        }
        Ok(found)
    }

    /// The zone on `subfespace` handed to a consumer that reads `names`.
    ///
    /// The only zone of the support, whatever it carries: the consumer's own
    /// layout then names a missing component. When **several** zones share the
    /// support — the strains or states of two laws on one mesh, a temperature
    /// gradient beside a strain — the one carrying every name in `names`, the
    /// way [`sub_for_fespace_with`](Self::sub_for_fespace_with) tells material
    /// zones apart. Errors when no zone lives on the support, or when the
    /// names single out none or several.
    pub(crate) fn sub_for_fespace_reading(
        &self,
        subfespace: &Handle<SubFiniteElementSpace>,
        names: &[String],
    ) -> Result<Handle<SubElementField>> {
        let guards = ReadGuards::read(self);
        let zones: Vec<&SubElementField> = guards.iter().collect();
        self.get(rank_reading(&zones, subfespace, names)?)
    }

    /// Build an `ElementField` with an explicit `components` list per
    /// subspace. `components_per_subspace.len()` must equal
    /// `fespace.len()`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::{ElementField, SubElementField};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// # let zone = fes.get(0).unwrap();
    /// // A list of components **per zone**: that is what lets a
    /// // modèle multi-physique de porter `k` ici et `E`, `nu` là.
    /// let f = ElementField::with(&fes, &[vec!["k".into()]])?;
    /// assert_eq!(f.get(0)?.read().components(), &["k".to_string()]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn with(
        fespace: &FiniteElementSpace,
        components_per_subspace: &[Vec<String>],
    ) -> Result<Self> {
        let n_sub = fespace.len();
        if n_sub == 0 {
            return Err(PyrucastError::Message(
                "ElementField: FE space has no subspace".into(),
            ));
        }
        if components_per_subspace.len() != n_sub {
            return Err(PyrucastError::Message(format!(
                "ElementField: {} component list(s) supplied for {} subspace(s)",
                components_per_subspace.len(),
                n_sub
            )));
        }
        // Through `add_sub`: a subspace listed twice may carry two component
        // lists, never the same component twice.
        let mut field = Self::default();
        for (i, comps) in components_per_subspace.iter().enumerate() {
            let sub = fespace.get(i)?;
            field.add_sub(Handle::new(SubElementField::new(sub, comps.clone())?))?;
        }
        Ok(field)
    }

    /// The finite-element space this field lives on: each zone's subspace,
    /// **one per zone, in order** — `f.support()[i]` is `f[i].support()`,
    /// shared, not copied. A field built by [`ElementField::new`] on `fes`
    /// gives back `fes`'s subspaces, so a field created on the result combines
    /// point by point with this one. Two zones on one subspace list it twice;
    /// a union of the result with itself keeps each subspace once.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::element_field::ElementField;
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let fes = FiniteElementSpace::lagrange1(&Mesh::from_submesh(sm)).unwrap();
    /// let k = ElementField::new(&fes, vec!["k".into()])?;
    /// // Back from the field to its space: the same subspace, not a copy.
    /// assert!(k.support().get(0)?.same_object(&fes.get(0)?));
    /// // One subspace per zone: a second zone on it lists it a second time.
    /// let both = k.union(&ElementField::new(&fes, vec!["E".into()])?)?;
    /// assert_eq!(both.support().len(), 2);
    /// assert_eq!(both.support().union(&both.support())?.len(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn support(&self) -> FiniteElementSpace {
        let mut fes = FiniteElementSpace::empty();
        for h in self {
            // Same `Coords` for every zone (`check_push`), hence for the space.
            fes.push(h.read().support());
        }
        fes
    }

    /// Visualize this field on its own support: each zone knows its
    /// submesh through its FE subspace, so the mesh is reconstructed
    /// (shared, not copied) and coloured by `component` — per-element
    /// nodal fit of the Gauss values, discontinuities preserved.
    /// `smooth` is the subdivision level (`0` = flat per cell).
    #[cfg(feature = "viz")]
    pub fn plot(
        &self,
        view: crate::viz::View,
        save: Option<&std::path::Path>,
        component: Option<&str>,
        scale: crate::viz::ColorScale,
        smooth: usize,
        title: Option<&str>,
    ) -> Result<()> {
        let mut mesh = crate::containers::mesh::Mesh::empty();
        for h in self {
            let fespace = h.read().support();
            let sm = fespace.read().submesh();
            mesh.add_sub(sm)?;
        }
        crate::viz::render_mesh_with_field(
            &mesh,
            crate::viz::FieldArg::Element(self),
            component,
            scale,
            smooth,
            view,
            save,
            title,
        )
    }
}

/// The rank, among `zones`, of the one an operator reads on `subfespace`: the
/// rule of [`ElementField::sub_for_fespace_reading`], for an operator that
/// already holds every zone.
pub(crate) fn rank_reading(
    zones: &[&SubElementField],
    subfespace: &Handle<SubFiniteElementSpace>,
    names: &[String],
) -> Result<usize> {
    let mut ranks: Vec<usize> = (0..zones.len())
        .filter(|&z| zones[z].support().same_object(subfespace))
        .collect();
    let n_zones = ranks.len();
    if n_zones == 0 {
        return Err(PyrucastError::Message(format!(
            "no SubElementField in this ElementField matches the FE space {subfespace}"
        )));
    }
    if n_zones > 1 {
        ranks.retain(|&z| names.iter().all(|n| zones[z].components().contains(n)));
    }
    match ranks[..] {
        [z] => Ok(z),
        [] => Err(PyrucastError::Message(format!(
            "{n_zones} zones live on the FE space {subfespace} and none carries all of \
             {names:?}"
        ))),
        _ => Err(PyrucastError::Message(format!(
            "{} zones on the FE space {subfespace} each carry all of {names:?}; the zone \
             is ambiguous — fuse them with element_field::consolidate",
            ranks.len()
        ))),
    }
}

/// Zero-copy view of an [`ElementField`]'s zones — the
/// [`crate::containers::field::FieldView`] aggregate view specialised
/// to Gauss-point fields (built by `Field::view`). A zone is resolved
/// from its support submesh by handle identity
/// ([`Handle::same_object`]), the reciprocal of
/// [`ElementField::sub_for_fespace`].
pub(crate) type ElementFieldView = crate::containers::field::FieldView<SubElementField>;

impl ElementFieldView {
    /// The zone supported on `submesh` (matched through the zone's FE
    /// subspace), or `None` if no zone lives on it.
    pub(crate) fn zone_for_submesh(
        &self,
        submesh: &Handle<crate::containers::mesh::SubMesh>,
    ) -> Option<&SubElementField> {
        for z in self.zones.iter() {
            let sm = z.support().read().submesh();
            if sm.same_object(submesh) {
                return Some(z);
            }
        }
        None
    }

    /// The zones of this view that hold at least one cell of `target`, among
    /// those carrying a component of `reads`, each with the rank of every cell
    /// of `target` in it: see [`Overlaps`].
    ///
    /// A zone takes part only under the **same finite-element definition** as
    /// `target` — same element type, interpolation and quadrature — checked
    /// once per zone before any cell is looked at. Such a zone holds a cell of
    /// `target` when it holds the same cell: the same nodes in the same order.
    /// A zone on the same `SubMesh` as `target` holds cell `t` as its own cell
    /// `t`. Any other is searched cell by cell of `target`, in parallel,
    /// through a table of its cells built once per `SubMesh`. `target` stands
    /// on the `Coords` of the view: on another one, a node id names another
    /// node.
    ///
    /// The pendant of `NodeFieldView::overlaps`; the copy that follows is
    /// [`gather_rows`](crate::containers::field::FieldView::gather_rows).
    pub(crate) fn overlaps(
        &self,
        target: &Handle<SubFiniteElementSpace>,
        reads: &[Vec<usize>],
    ) -> Overlaps {
        let (definition, target_mesh) = {
            let t = target.read();
            (
                (t.element_type(), t.interpolation(), t.quadrature()),
                t.submesh(),
            )
        };
        let sources: Vec<(usize, Handle<SubMesh>)> = self
            .zones
            .iter()
            .zip(reads)
            .enumerate()
            .filter(|(_, (_, idx))| idx.iter().any(|&ci| ci != ABSENT_COMPONENT))
            .filter_map(|(z, (zone, _))| {
                let support = zone.support();
                let s = support.read();
                let same = (s.element_type(), s.interpolation(), s.quadrature()) == definition;
                same.then(|| (z, s.submesh()))
            })
            .collect();
        let npc = definition.0.nodes_per_cell();
        let guard = target_mesh.read();
        let cells = guard.connectivity();
        Overlaps::new(&target_mesh, sources, |_, source| {
            let source = source.read();
            // From the last cell to the first: a cell listed twice finds its
            // first.
            let table: HashMap<&[NodeId], usize> = source
                .connectivity()
                .chunks_exact(npc)
                .enumerate()
                .rev()
                .map(|(i, cell)| (cell, i))
                .collect();
            cells
                .par_chunks_exact(npc)
                .with_min_len((MIN_PARALLEL_LEN / npc).max(1))
                .map(|cell| table.get(cell).copied().unwrap_or(ABSENT_ROW))
                .collect()
        })
    }
}

// ─── Unit tests ────────────────────────────────────────────────────────────

// ─── Archive ────────────────────────────────────────────────────────────────

impl crate::archive::Archivable for SubElementField {
    const TAG: &'static str = "SubElementField";
}

impl crate::archive::Archivable for ElementField {
    const TAG: &'static str = "ElementField";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregate::Aggregate;
    use crate::atoms::ElementType;
    use crate::atoms::Interpolation;
    use crate::atoms::Node;
    use crate::atoms::QuadratureRule;
    use crate::containers::finite_element_space::{FiniteElementSpace, SubFiniteElementSpace};
    use crate::containers::mesh::{Mesh, SubMesh};
    use crate::coords::Coords;
    use crate::handle::Handle;

    fn make_tri3_subfespace() -> Handle<SubFiniteElementSpace> {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::TRI3);
            sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
            Handle::new(sm)
        };
        Handle::new(
            SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
                .unwrap(),
        )
    }

    fn make_multi_cell_tri3_subfespace(n_cells: usize) -> Handle<SubFiniteElementSpace> {
        // n_cells triangles sharing a common apex, like a fan from origin.
        let coords = Handle::new(Coords::new(2).unwrap());
        let apex = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let mut perimeter = Vec::with_capacity(n_cells + 1);
        for i in 0..=n_cells {
            let t = i as f64 / n_cells as f64;
            perimeter.push(Node::create_in(coords.clone(), &[1.0, t]).unwrap());
        }
        let sm = {
            let mut sm = SubMesh::new(coords, ElementType::TRI3);
            for i in 0..n_cells {
                sm.add_cell(&[apex.id(), perimeter[i].id(), perimeter[i + 1].id()])
                    .unwrap();
            }
            Handle::new(sm)
        };
        Handle::new(
            SubFiniteElementSpace::new(sm, Interpolation::Lagrange1, QuadratureRule::Gauss)
                .unwrap(),
        )
    }

    fn make_mesh_with_tri_and_qua() -> Mesh {
        let coords = Handle::new(Coords::new(2).unwrap());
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
        mesh
    }

    // ── SubElementField ─────────────────────────────────────────────────────

    /// A strain and a temperature gradient side by side on one space: each
    /// reader gets its own zone, a lone zone is handed over whatever it
    /// carries, and names that single out nothing are an error.
    #[test]
    fn a_reader_takes_the_zone_carrying_what_it_reads() {
        let fes = make_tri3_subfespace();
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let strain = SubElementField::new(fes.clone(), names(&["eps_xx", "eps_yy"])).unwrap();
        let gradient = SubElementField::new(fes.clone(), names(&["grad_T_x"])).unwrap();
        let mut both = ElementField::empty();
        both.add_sub(Handle::new(strain)).unwrap();
        both.add_sub(Handle::new(gradient)).unwrap();

        let got = both
            .sub_for_fespace_reading(&fes, &names(&["grad_T_x"]))
            .unwrap();
        assert_eq!(got.read().components(), names(&["grad_T_x"]).as_slice());
        let got = both
            .sub_for_fespace_reading(&fes, &names(&["eps_xx"]))
            .unwrap();
        assert_eq!(
            got.read().components(),
            names(&["eps_xx", "eps_yy"]).as_slice()
        );
        let err = both
            .sub_for_fespace_reading(&fes, &names(&["sigma_xx"]))
            .unwrap_err();
        assert!(format!("{err}").contains("none carries"), "{err}");

        let mut alone = ElementField::empty();
        let lone = SubElementField::new(fes.clone(), names(&["eps_xx"])).unwrap();
        alone.add_sub(Handle::new(lone)).unwrap();
        assert!(alone
            .sub_for_fespace_reading(&fes, &names(&["sigma_xx"]))
            .is_ok());
    }

    #[test]
    fn sub_new_zero_initialized() {
        let sub = make_tri3_subfespace();
        let f = SubElementField::new(sub, vec!["E".into(), "nu".into()]).unwrap();
        assert_eq!(f.cell_count(), 1);
        assert_eq!(f.gauss_count(), 3);
        assert_eq!(f.component_count(), 2);
        for g in 0..3 {
            assert_eq!(f.get(0, g, 0).unwrap(), 0.0);
            assert_eq!(f.get(0, g, 1).unwrap(), 0.0);
        }
    }

    #[test]
    fn sub_new_rejects_empty_components() {
        let sub = make_tri3_subfespace();
        assert!(SubElementField::new(sub, vec![]).is_err());
    }

    #[test]
    fn sub_new_rejects_duplicate_components() {
        let sub = make_tri3_subfespace();
        assert!(SubElementField::new(sub, vec!["E".into(), "E".into()]).is_err());
    }

    #[test]
    fn sub_get_set_roundtrip() {
        let sub = make_multi_cell_tri3_subfespace(3);
        let mut f = SubElementField::new(sub, vec!["sigma_xx".into(), "sigma_yy".into()]).unwrap();
        assert_eq!(f.cell_count(), 3);
        f.set(0, 0, 0, 1.0).unwrap();
        f.set(1, 2, 1, -3.5).unwrap();
        assert_eq!(f.get(0, 0, 0).unwrap(), 1.0);
        assert_eq!(f.get(1, 2, 1).unwrap(), -3.5);
        assert_eq!(f.get(0, 0, 1).unwrap(), 0.0);
    }

    #[test]
    fn sub_value_and_set_value_by_name() {
        let sub = make_tri3_subfespace();
        let mut f = SubElementField::new(sub, vec!["T".into(), "P".into()]).unwrap();
        f.set_value(0, 1, "P", 42.0).unwrap();
        assert_eq!(f.value(0, 1, "P").unwrap(), 42.0);
        assert!(f.value(0, 0, "unknown").is_err());
        assert!(f.set_value(0, 0, "unknown", 1.0).is_err());
    }

    #[test]
    fn sub_point_values_returns_all_components() {
        let sub = make_tri3_subfespace();
        let mut f = SubElementField::new(sub, vec!["a".into(), "b".into(), "c".into()]).unwrap();
        f.set(0, 1, 0, 1.0).unwrap();
        f.set(0, 1, 1, 2.0).unwrap();
        f.set(0, 1, 2, 3.0).unwrap();
        assert_eq!(f.point_values(0, 1).unwrap(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn sub_out_of_bounds_errors() {
        let sub = make_tri3_subfespace();
        let mut f = SubElementField::new(sub, vec!["x".into()]).unwrap();
        assert!(f.get(99, 0, 0).is_err());
        assert!(f.get(0, 99, 0).is_err());
        assert!(f.get(0, 0, 99).is_err());
        assert!(f.set(99, 0, 0, 0.0).is_err());
        assert!(f.point_values(99, 0).is_err());
    }

    #[test]
    fn sub_set_uniform_fills_every_point_of_one_component() {
        let sub = make_multi_cell_tri3_subfespace(2);
        let mut f = SubElementField::new(sub, vec!["E".into(), "nu".into()]).unwrap();
        f.set_uniform("E", 210e9).unwrap();
        for cell in 0..2 {
            for g in 0..3 {
                assert_eq!(f.get(cell, g, 0).unwrap(), 210e9);
                assert_eq!(f.get(cell, g, 1).unwrap(), 0.0);
            }
        }
    }

    #[test]
    fn sub_set_cell_uniform_touches_only_one_cell() {
        let sub = make_multi_cell_tri3_subfespace(2);
        let mut f = SubElementField::new(sub, vec!["rho".into()]).unwrap();
        f.set_cell_uniform(1, "rho", 7800.0).unwrap();
        for g in 0..3 {
            assert_eq!(f.get(0, g, 0).unwrap(), 0.0);
            assert_eq!(f.get(1, g, 0).unwrap(), 7800.0);
        }
    }

    #[test]
    fn sub_from_uniform_per_component_constructor() {
        let sub = make_tri3_subfespace();
        let f = SubElementField::from_uniform_per_component(
            sub,
            vec!["E".into(), "nu".into(), "rho".into()],
            &[210e9, 0.3, 7800.0],
        )
        .unwrap();
        for g in 0..3 {
            assert_eq!(f.get(0, g, 0).unwrap(), 210e9);
            assert_eq!(f.get(0, g, 1).unwrap(), 0.3);
            assert_eq!(f.get(0, g, 2).unwrap(), 7800.0);
        }
    }

    #[test]
    fn sub_from_uniform_per_component_length_mismatch_errors() {
        let sub = make_tri3_subfespace();
        assert!(SubElementField::from_uniform_per_component(
            sub,
            vec!["a".into(), "b".into()],
            &[1.0]
        )
        .is_err());
    }

    #[test]
    fn sub_component_scalar_ops_isolate_components() {
        let sub = make_tri3_subfespace();
        let mut f = SubElementField::new(sub, vec!["a".into(), "b".into()]).unwrap();
        f.set_uniform("a", 10.0).unwrap();
        f.set_uniform("b", 1.0).unwrap();
        f.add_to_component("a", 5.0).unwrap();
        f.sub_to_component("a", 2.0).unwrap();
        f.mul_to_component("a", 3.0).unwrap();
        f.div_to_component("a", 13.0).unwrap();
        // a went 10 → 15 → 13 → 39 → 3.0
        for g in 0..3 {
            assert!((f.get(0, g, 0).unwrap() - 3.0).abs() < 1e-12);
            assert_eq!(f.get(0, g, 1).unwrap(), 1.0); // unchanged
        }
    }

    #[test]
    fn sub_component_scalar_div_by_zero_errors() {
        let sub = make_tri3_subfespace();
        let mut f = SubElementField::new(sub, vec!["x".into()]).unwrap();
        assert!(f.div_to_component("x", 0.0).is_err());
    }

    #[test]
    fn sub_component_scalar_unknown_name_errors() {
        let sub = make_tri3_subfespace();
        let mut f = SubElementField::new(sub, vec!["x".into()]).unwrap();
        assert!(f.add_to_component("missing", 1.0).is_err());
        assert!(f.sub_to_component("missing", 1.0).is_err());
        assert!(f.mul_to_component("missing", 1.0).is_err());
        assert!(f.div_to_component("missing", 1.0).is_err());
    }

    #[test]
    fn sub_clone_is_independent() {
        let sub = make_tri3_subfespace();
        let mut f = SubElementField::new(sub, vec!["x".into()]).unwrap();
        f.set(0, 0, 0, 1.0).unwrap();
        let g = f.clone();
        f.set(0, 0, 0, 99.0).unwrap();
        assert_eq!(g.get(0, 0, 0).unwrap(), 1.0);
    }

    #[test]
    fn sub_operator_add_f64_reference_keeps_self_intact() {
        let sub = make_tri3_subfespace();
        let mut f = SubElementField::new(sub, vec!["x".into()]).unwrap();
        f.set(0, 1, 0, 4.0).unwrap();
        let g = &f + 10.0;
        assert_eq!(g.get(0, 1, 0).unwrap(), 14.0);
        assert_eq!(f.get(0, 1, 0).unwrap(), 4.0); // f unchanged
    }

    #[test]
    fn sub_operator_chained_sub_mul_div() {
        let sub = make_tri3_subfespace();
        let mut f = SubElementField::new(sub, vec!["x".into()]).unwrap();
        f.set_uniform("x", 12.0).unwrap();
        let g = (f.clone() - 2.0) * 3.0 / 2.0;
        for gp in 0..3 {
            assert!((g.get(0, gp, 0).unwrap() - 15.0).abs() < 1e-12);
        }
    }

    #[test]
    fn sub_debug_and_display() {
        let sub = make_multi_cell_tri3_subfespace(2);
        let f = SubElementField::new(sub, vec!["E".into(), "nu".into()]).unwrap();
        let d = format!("{:?}", f);
        assert!(d.contains("SubElementField"));
        assert!(d.contains("cell_count"));
        assert!(d.contains("E"));
        let s = format!("{}", f);
        assert!(s.contains("SubElementField"));
        assert!(s.contains("2 cell(s)"));
        assert!(s.contains("3 gauss"));
        assert!(s.contains("2 component(s)"));
        assert!(s.contains("E, nu"));
    }

    // ── ElementField (aggregate) ────────────────────────────────────────────

    #[test]
    fn ef_new_creates_one_subfield_per_subspace() {
        let mesh = make_mesh_with_tri_and_qua();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let ef = ElementField::new(&fes, vec!["E".into(), "nu".into()]).unwrap();
        assert_eq!(ef.len(), 2);

        // TRI3: 1 cell × 3 gauss × 2 components
        {
            let s = ef.get(0).unwrap().read();
            assert_eq!(s.cell_count(), 1);
            assert_eq!(s.gauss_count(), 3);
            assert_eq!(s.component_count(), 2);
            assert_eq!(s.components(), &["E", "nu"]);
        }

        // QUA4: 1 cell × 4 gauss × 2 components
        {
            let s = ef.get(1).unwrap().read();
            assert_eq!(s.cell_count(), 1);
            assert_eq!(s.gauss_count(), 4);
            assert_eq!(s.component_count(), 2);
        }
    }

    #[test]
    fn ef_with_supports_per_subspace_components() {
        let mesh = make_mesh_with_tri_and_qua();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let comps = vec![vec!["k".into()], vec!["E".into(), "nu".into()]];
        let ef = ElementField::with(&fes, &comps).unwrap();
        assert_eq!(ef.len(), 2);
        assert_eq!(ef.get(0).unwrap().read().components(), &["k"]);
        assert_eq!(ef.get(1).unwrap().read().components(), &["E", "nu"]);
    }

    #[test]
    fn ef_with_rejects_mismatched_length() {
        let mesh = make_mesh_with_tri_and_qua();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let comps_one = vec![vec!["k".into()]];
        assert!(ElementField::with(&fes, &comps_one).is_err());
        let comps_three = vec![vec!["k".into()], vec!["k".into()], vec!["k".into()]];
        assert!(ElementField::with(&fes, &comps_three).is_err());
    }

    #[test]
    fn ef_subfield_out_of_bounds_errors() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::TRI3));
        mesh.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let ef = ElementField::new(&fes, vec!["k".into()]).unwrap();
        assert!(ef.get(5).is_err());
    }

    #[test]
    fn ef_aggregate_iter_and_index() {
        let mesh = make_mesh_with_tri_and_qua();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let ef = ElementField::new(&fes, vec!["k".into()]).unwrap();
        // Iteration walks all subfields in order.
        let counts: Vec<usize> = ef.into_iter().map(|h| h.read().gauss_count()).collect();
        assert_eq!(counts, vec![3, 4]);
        // Indexing matches subfield().
        let _h = &ef[0];
    }

    #[test]
    fn ef_subfields_are_mutated_independently() {
        let mesh = make_mesh_with_tri_and_qua();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let ef = ElementField::new(&fes, vec!["k".into()]).unwrap();
        ef.get(0).unwrap().write().set_uniform("k", 1.5).unwrap();
        ef.get(1).unwrap().write().set_uniform("k", 2.5).unwrap();
        assert_eq!(ef.get(0).unwrap().read().value(0, 0, "k").unwrap(), 1.5);
        assert_eq!(ef.get(1).unwrap().read().value(0, 0, "k").unwrap(), 2.5);
    }

    #[test]
    fn ef_debug_and_display() {
        let mesh = make_mesh_with_tri_and_qua();
        let fes = FiniteElementSpace::lagrange1(&mesh).unwrap();
        let ef = ElementField::new(&fes, vec!["k".into()]).unwrap();
        let d = format!("{:?}", ef);
        assert!(d.contains("ElementField"));
        let s = format!("{}", ef);
        assert!(s.contains("ElementField"));
        assert!(s.contains("2 subfield"));
    }

    #[test]
    fn ef_refuses_a_zone_on_another_coords() {
        // Each helper call builds its own Coords: the same cell ids would name
        // two different triangles.
        let ici = SubElementField::new(make_tri3_subfespace(), vec!["k".into()]).unwrap();
        let ailleurs = SubElementField::new(make_tri3_subfespace(), vec!["E".into()]).unwrap();
        let mut f = ElementField::empty();
        f.add_sub(Handle::new(ici)).unwrap();
        let err = f.add_sub(Handle::new(ailleurs)).unwrap_err();
        assert!(err.to_string().contains("mismatched Coords"), "{err}");
        assert_eq!(f.len(), 1);
    }

    #[test]
    fn a_scalar_on_the_left_mirrors_the_right() {
        let zone = SubElementField::from_uniform_per_component(
            make_tri3_subfespace(),
            vec!["k".into()],
            &[1.5],
        )
        .unwrap();
        assert_eq!((2.0 * &zone).values(), (&zone * 2.0).values());
        assert_eq!((2.0 + &zone).values(), (&zone + 2.0).values());
        // Not commutative: the scalar on the left is the left operand.
        assert_eq!((1.0 - &zone).value(0, 0, "k").unwrap(), -0.5);
        assert_eq!((3.0 / &zone).value(0, 0, "k").unwrap(), 2.0);
        let mut f = ElementField::empty();
        f.add_sub(Handle::new(zone)).unwrap();
        let read = |g: ElementField| g.get(0).unwrap().read().value(0, 0, "k").unwrap();
        assert_eq!(read((2.0 * &f).unwrap()), 3.0);
        assert_eq!(read((2.0 + &f).unwrap()), 3.5);
        assert_eq!(read((1.0 - &f).unwrap()), -0.5);
        assert_eq!(read((3.0 / &f).unwrap()), 2.0);
    }

    #[test]
    fn support_gives_back_each_zones_subspace_in_order() {
        let fes = FiniteElementSpace::lagrange1(&make_mesh_with_tri_and_qua()).unwrap();
        let mat = ElementField::with(&fes, &[vec!["k".into()], vec!["E".into()]]).unwrap();
        // A second zone on the first subspace: the space lists it a second time.
        let extra = SubElementField::new(fes.get(0).unwrap(), vec!["nu".into()]).unwrap();
        let f = mat.union_sub(&Handle::new(extra)).unwrap();
        let back = f.support();
        assert_eq!(back.len(), 3);
        for (i, zone) in f.iter().enumerate() {
            assert!(back.get(i).unwrap().same_object(&zone.read().support()));
        }
        assert!(back.get(2).unwrap().same_object(&fes.get(0).unwrap()));
    }

    /// Two zones on one support, `E`/`nu` and `rho` apart.
    fn required_beside_optional() -> (Handle<SubFiniteElementSpace>, ElementField) {
        let fes = make_tri3_subfespace();
        let mut field = ElementField::from_sub(
            SubElementField::from_uniform_per_component(
                fes.clone(),
                vec!["E".into(), "nu".into()],
                &[1.0, 0.3],
            )
            .unwrap(),
        );
        field
            .add_sub(Handle::new(
                SubElementField::from_uniform_per_component(
                    fes.clone(),
                    vec!["rho".into()],
                    &[2.0],
                )
                .unwrap(),
            ))
            .unwrap();
        (fes, field)
    }

    /// An optional component in a zone apart would never be read: refused,
    /// with the way out; fused, it is read with the required ones.
    #[test]
    fn an_optional_component_in_a_zone_apart_is_refused() {
        let (fes, field) = required_beside_optional();
        let err = field
            .sub_for_fespace_with(&fes, &["E".into(), "nu".into()], &["rho"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("'rho' is on the FE space"), "{err}");
        assert!(err.contains("element_field::consolidate"), "{err}");
        // A caller that reads no optional component is handed its zone.
        assert!(field
            .sub_for_fespace_with(&fes, &["E".into(), "nu".into()], &[])
            .is_ok());
        let fused = crate::ops::element_field::consolidate(&field).unwrap();
        let zone = fused
            .sub_for_fespace_with(&fes, &["E".into(), "nu".into()], &["rho"])
            .unwrap();
        assert_eq!(zone.read().value(0, 0, "rho").unwrap(), 2.0);
    }

    /// Required components spread over several zones: the message says to fuse
    /// them, not to supply what is there.
    #[test]
    fn required_components_spread_over_zones_say_consolidate() {
        let (fes, field) = required_beside_optional();
        let err = field
            .sub_for_fespace_with(&fes, &["E".into(), "rho".into()], &[])
            .unwrap_err()
            .to_string();
        assert!(err.contains("spread over several zones"), "{err}");
        assert!(err.contains("element_field::consolidate"), "{err}");
        let missing = field
            .sub_for_fespace_with(&fes, &["E".into(), "k".into()], &[])
            .unwrap_err()
            .to_string();
        assert!(
            missing.contains("supply it via material_field"),
            "{missing}"
        );
    }
}
