//! Coords — node coordinates with a stable identity.
//!
//! A [`Coords`] holds **one or more configurations** (sets of coordinates)
//! for the same set of nodes, in a fixed dimension.
//!
//! # Node identity
//!
//! Every created node receives a **stable** internal identifier
//! ([`NodeId`]), unique for the lifetime of the `Coords`: ids are handed out
//! in order and **never reused**. Other objects (meshes, fields) can therefore
//! reference a node by id without worrying about stability.
//!
//! # Deletion policy: none
//!
//! There is **no** way to remove a node: once created, it stays as long as
//! its `Coords`, even when nothing references it any more.
//!
//! # Two-level refcount model
//!
//! - The **Coords object** is kept alive by the usual
//!   [`crate::handle::Handle`] refcount.
//! - **Each node** inside the Coords has its own refcount,
//!   manipulated via [`Coords::incref`] / [`Coords::decref`]
//!   (used by [`crate::atoms::Node`], meshes and fields).
//!
//! # Identity vs solver ordering
//!
//! An optional permutation (`Vec<NodeId>`) separates the **solver order**
//! from the **identity**: `permutation[node_id]` is the place of `node_id` for
//! the solver, places being numbered as the nodes are, from 0 to
//! `node_count − 1`. It is set by the caller, and assembled matrices order
//! their DOFs by it. The identity of a node is never modified.
//!
//! # Multiple configurations
//!
//! Useful for switching between reference / deformed / predicted
//! configurations. An active configuration is designated by index;
//! [`Coords::position`] reads from the active one.
//!
//! # Coordinate frame
//!
//! A `Coords` also declares **how its coordinates are to be read**: plain
//! Cartesian (the default, [`Coords::new`]) or **axisymmetric**
//! ([`Coords::axisymmetric`]) — a 2-D meridian plane `(r, z)` describing a body
//! of revolution. The frame is a property of the geometry, so every mesh, FE
//! space and integral built on top of it inherits it; see [`CoordinateFrame`].
//!
//! # Example
//!
//! ```
//! use pyrucast::atoms::NodeId;
//! use pyrucast::coords::Coords;
//! use pyrucast::handle::Handle;
//!
//! let h = Handle::new(Coords::new(2).unwrap());
//! let a: NodeId = h.write().add_node(&[0.0, 0.0]).unwrap();
//! // add_node initializes refcount = 1, the caller's unit.
//! assert_eq!(h.read().refcount(a), 1);
//! // Given back, the count drops to 0; the node stays.
//! let mut c = h.write();
//! c.decref(a).unwrap();
//! assert_eq!((c.refcount(a), c.node_count()), (0, 1));
//! ```

use crate::atoms::NodeId;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use serde::{Deserialize, Serialize};
use std::fmt;

/// How the coordinates of a [`Coords`] are to be read — the geometric
/// hypothesis every integral built on top of it obeys.
///
/// It belongs to the **geometry**, not to any one physics, because it changes
/// the integration measure `dΩ` itself — stiffness, mass, distributed flux,
/// volumes and internal forces alike.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let maillage = Mesh::from_submesh(sm);
/// # use pyrucast::coords::CoordinateFrame;
/// // The frame belongs to the **geometry**, not to a physics: it is what
/// // changes the integration measure dΩ, hence stiffness, mass, distributed
/// // flux, volumes and internal forces all at once.
/// assert_eq!(Coords::new(2)?.frame(), CoordinateFrame::Cartesian);
/// let axi = Coords::axisymmetric();
/// assert_eq!(axi.frame(), CoordinateFrame::Axisymmetric);
/// assert!(axi.is_axisymmetric());
/// assert_eq!(axi.dim(), 2); // `x = r`, `y = z`
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoordinateFrame {
    /// Plain Cartesian coordinates in `dim` dimensions, `dΩ = |J| dξ`.
    #[default]
    Cartesian,
    /// 2-D meridian plane of a body of revolution: `x = r` (radius, `≥ 0`),
    /// `y = z` (axis of revolution). Integrals run over the **full ring**,
    /// `dΩ = 2πr |J| dξ`, so masses, volumes and nodal resultants are those of
    /// the whole revolved part.
    Axisymmetric,
}

impl CoordinateFrame {
    /// Whether this frame is [`Axisymmetric`](Self::Axisymmetric).
    ///
    /// ```
    /// # use pyrucast::coords::CoordinateFrame;
    /// assert!(CoordinateFrame::Axisymmetric.is_axisymmetric());
    /// assert!(!CoordinateFrame::Cartesian.is_axisymmetric());
    /// ```
    pub fn is_axisymmetric(self) -> bool {
        self == Self::Axisymmetric
    }
}

impl fmt::Display for CoordinateFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cartesian => "cartesian",
            Self::Axisymmetric => "axisymmetric",
        })
    }
}

/// Node coordinates with stable identity, multiple configurations and an
/// optional solver permutation.
///
/// ```
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// // Positions with a **stable identity**: a node keeps its `NodeId` whatever
/// // happens to the arrays. Several configurations are added to that, and a
/// // permutation for the solver.
/// let c = Handle::new(Coords::new(2)?);
/// let id = c.write().add_node(&[1.0, 2.0])?;
/// assert_eq!(c.read().position(id)?, vec![1.0, 2.0]);
/// assert_eq!(c.read().node_count(), 1);
/// // Each holder of the node counts one unit.
/// assert_eq!(c.read().refcount(id), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize)]
pub struct Coords {
    dim: u8,
    /// Geometric hypothesis the coordinates obey.
    frame: CoordinateFrame,
    /// `configs[c][id * dim + k]` — each configuration holds `node_count * dim`
    /// values, which is where the node count is read.
    configs: Vec<Vec<f64>>,
    config_names: Vec<String>,
    active: usize,
    /// Per-node refcount, one unit per **occurrence** in a connectivity.
    ///
    /// **Never archived.** A file holds some of the objects that reference these
    /// nodes, not all of them, so a saved count would be a count of a world that
    /// no longer exists. It is recounted from zero at reload: `on_load` zeroes
    /// it, then each reloaded `SubMesh` re-increments what it uses.
    #[serde(skip)]
    refcount: Vec<u32>,
    /// Solver permutation (length == node count): the place of each node,
    /// numbered as the nodes are. `None` for identity.
    permutation: Option<Vec<NodeId>>,
}

/// Refuse two `Coords` that are not the same object (« mismatched Coords »).
///
/// A node id only names a node inside its own `Coords`, so every zone of an
/// aggregate — mesh, FE space, field, matrix, model — must share one: this is
/// the check their `Aggregate::check_push` runs on each new zone.
pub(crate) fn ensure_same_coords(a: &Handle<Coords>, b: &Handle<Coords>) -> Result<()> {
    if a.same_object(b) {
        Ok(())
    } else {
        Err(PyrucastError::Message("mismatched Coords".into()))
    }
}

/// An operator reading a nodal field at the nodes of a space compares the
/// field's `Coords` with the space's and refuses the other: a node number
/// only means something inside one `Coords`, and the numbers of another
/// `Coords` name other nodes. An empty operand carries no numbering: nothing
/// can be mixed, so it is not checked.
pub(crate) fn ensure_field_on_fespace(
    field: &crate::containers::node_field::NodeField,
    fespace: &crate::containers::finite_element_space::FiniteElementSpace,
) -> Result<()> {
    use crate::aggregate::Aggregate;
    if !field.is_empty() && !fespace.is_empty() {
        ensure_same_coords(&field.coords()?, &fespace.get(0)?.read().coords())?;
    }
    Ok(())
}

/// An operator reading a nodal field at the matrix's node numbers — rows and
/// columns are node numbers — compares the field's `Coords` with the matrix's
/// and refuses the other: a node number only means something inside one
/// `Coords`, and the numbers of another `Coords` name other nodes. An empty
/// operand carries no numbering: nothing can be mixed, so it is not checked.
pub(crate) fn ensure_field_on_matrix(
    field: &crate::containers::node_field::NodeField,
    matrix: &crate::containers::matrix::Matrix,
) -> Result<()> {
    use crate::aggregate::Aggregate;
    if !field.is_empty()
        && !matrix.is_empty()
        && let Some(coords) = matrix.iter().next().map(|h| h.read().coords())
    {
        ensure_same_coords(&coords, &field.coords()?)?;
    }
    Ok(())
}

/// The same refusal for a model: its sub-models all stand on one `Coords`
/// (their `Aggregate::check_push`), and an operator reading a nodal solution
/// at their nodes compares the solution's `Coords` with the model's and
/// refuses the other. An empty solution carries no numbering: nothing can be
/// mixed, so it is not checked.
pub(crate) fn ensure_solution_on_model(
    solution: &crate::containers::node_field::NodeField,
    model: &crate::containers::model::Model,
) -> Result<()> {
    use crate::aggregate::Aggregate;
    if !solution.is_empty()
        && let Some(coords) = model.iter().next().map(|h| h.read().coords())
    {
        ensure_same_coords(&solution.coords()?, &coords)?;
    }
    Ok(())
}

impl Coords {
    /// Create an empty **Cartesian** `Coords` in dimension `dim` (≥ 1). A first
    /// configuration named `"default"` is created automatically. For a body of
    /// revolution, see [`Coords::axisymmetric`].
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let plan = Coords::new(2).unwrap();
    /// assert_eq!(plan.dim(), 2);
    /// assert!(Coords::new(0).is_err()); // the dimension must be ≥ 1
    /// ```
    pub fn new(dim: u8) -> Result<Self> {
        if dim == 0 {
            return Err(PyrucastError::Message("dim must be ≥ 1".into()));
        }
        Ok(Self {
            dim,
            frame: CoordinateFrame::Cartesian,
            configs: vec![Vec::new()],
            config_names: vec!["default".into()],
            active: 0,
            refcount: Vec::new(),
            permutation: None,
        })
    }

    /// Create an empty **axisymmetric** `Coords` — the 2-D meridian plane of a
    /// body of revolution, `x = r` (radius, `≥ 0`) and `y = z` (axis). The
    /// dimension is necessarily 2, so it is not an argument.
    ///
    /// Every FE space built over this geometry integrates over the full ring
    /// (`dΩ = 2πr |J| dξ`); mechanics additionally gains the hoop strain
    /// `ε_θθ = u_r / r` through
    /// [`Kinematics::Axisymmetric`](crate::models::tensor::Kinematics::Axisymmetric).
    ///
    /// ```
    /// use pyrucast::coords::Coords;
    ///
    /// let c = Coords::axisymmetric();
    /// assert_eq!(c.dim(), 2);
    /// assert!(c.is_axisymmetric());
    /// ```
    pub fn axisymmetric() -> Self {
        Self {
            dim: 2,
            frame: CoordinateFrame::Axisymmetric,
            configs: vec![Vec::new()],
            config_names: vec!["default".into()],
            active: 0,
            refcount: Vec::new(),
            permutation: None,
        }
    }

    /// Geometric dimension.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// assert_eq!(Coords::new(3).unwrap().dim(), 3);
    /// ```
    pub fn dim(&self) -> u8 {
        self.dim
    }

    /// Geometric hypothesis these coordinates obey.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::coords::CoordinateFrame;
    /// assert_eq!(Coords::new(2).unwrap().frame(), CoordinateFrame::Cartesian);
    /// assert_eq!(Coords::axisymmetric().frame(), CoordinateFrame::Axisymmetric);
    /// ```
    pub fn frame(&self) -> CoordinateFrame {
        self.frame
    }

    /// Whether these coordinates describe a body of revolution — the shorthand
    /// for `frame().is_axisymmetric()`.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// assert!(!Coords::new(2).unwrap().is_axisymmetric());
    /// assert!(Coords::axisymmetric().is_axisymmetric());
    /// ```
    pub fn is_axisymmetric(&self) -> bool {
        self.frame.is_axisymmetric()
    }

    /// Reject a negative radius in an axisymmetric frame (`x = r ≥ 0`), where
    /// `what` names the calling operation.
    fn check_radius(&self, what: &str, coords: &[f64]) -> Result<()> {
        if self.frame.is_axisymmetric() && coords[0] < 0.0 {
            return Err(Self::negative_radius(what, coords[0]));
        }
        Ok(())
    }

    /// The same test over the points of a flat buffer, `dim` values each: the
    /// frame tested once, the points only on a body of revolution.
    fn check_radii(&self, what: &str, flat: &[f64]) -> Result<()> {
        if !self.frame.is_axisymmetric() {
            return Ok(());
        }
        match flat.chunks_exact(self.dim as usize).find(|p| p[0] < 0.0) {
            Some(p) => Err(Self::negative_radius(what, p[0])),
            None => Ok(()),
        }
    }

    fn negative_radius(what: &str, x: f64) -> PyrucastError {
        PyrucastError::Message(format!(
            "{what}: negative radius x = {x} in an axisymmetric Coords \
             (x = r ≥ 0, y = z along the axis of revolution)"
        ))
    }

    /// The bulk writers' common checks, made once before anything is written:
    /// `values` holds `dim` values per id, and every id names a node.
    fn check_bulk(&self, what: &str, ids: &[NodeId], values: &[f64]) -> Result<()> {
        let d = self.dim as usize;
        if values.len() != ids.len() * d {
            return Err(PyrucastError::Message(format!(
                "{what}: {} value(s) for {} node(s) in dimension {d}",
                values.len(),
                ids.len()
            )));
        }
        self.ensure_all_alive(ids)
    }

    /// Number of nodes ever created: no node is removed, so it is also one
    /// past the largest id.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[0.0, 0.0]).unwrap();
    /// c.decref(id).unwrap();
    /// // No longer referenced, the node is still counted.
    /// assert_eq!(c.node_count(), 1);
    /// ```
    pub fn node_count(&self) -> usize {
        self.configs[0].len() / self.dim as usize
    }

    /// Whether `id` names a node of this `Coords`.
    pub(crate) fn contains(&self, id: NodeId) -> bool {
        (id.0 as usize) < self.node_count()
    }

    /// Add a node with these coordinates in **all** configurations. Initializes its
    /// refcount to 1 — the caller is responsible for at least one decrement
    /// (typically through the end-of-life of a [`crate::atoms::Node`]).
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[1.0, 2.0]).unwrap();
    /// assert_eq!(c.position(id).unwrap(), &[1.0, 2.0]);
    /// assert_eq!(c.refcount(id), 1); // created with one unit
    /// // The length must equal the dimension.
    /// assert!(c.add_node(&[0.0]).is_err());
    /// ```
    pub fn add_node(&mut self, coords: &[f64]) -> Result<NodeId> {
        if coords.len() != self.dim as usize {
            return Err(PyrucastError::Message(format!(
                "add_node: expected {} coordinates, got {}",
                self.dim,
                coords.len()
            )));
        }
        self.check_radius("add_node", coords)?;
        let id = self.node_count() as u32;
        for set in &mut self.configs {
            set.extend_from_slice(coords);
        }
        self.refcount.push(1);
        if let Some(perm) = &mut self.permutation {
            perm.push(NodeId(id));
        }
        Ok(NodeId(id))
    }

    /// Add **many** nodes at once, from the flat coordinate buffer
    /// `flat` (`n * dim` values, point after point). Same contract as
    /// [`add_node`](Self::add_node), paid once instead of `n` times: each node
    /// starts at refcount 1, and the caller owes each of them one decrement.
    ///
    /// Ids are handed out sequentially, so the result is the **contiguous
    /// range** of the new ids. Nothing is added unless every point is
    /// acceptable — the whole buffer is checked first.
    ///
    /// This is the bulk seam a mesh builder wants: creating a million nodes one
    /// call at a time means a million `Coords` write locks, which is what it
    /// costs, not the coordinates themselves.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// // Three points at once: the identifiers come out contiguous.
    /// let ids = c.add_nodes(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]).unwrap();
    /// assert_eq!((ids.start, ids.end), (0, 3));
    /// assert_eq!(c.position(pyrucast::atoms::NodeId(2)).unwrap(), &[0.0, 1.0]);
    /// // A buffer that does not land squarely on the dimension is refused.
    /// assert!(c.add_nodes(&[1.0, 2.0, 3.0]).is_err());
    /// ```
    pub fn add_nodes(&mut self, flat: &[f64]) -> Result<std::ops::Range<u32>> {
        let d = self.dim as usize;
        if !flat.len().is_multiple_of(d) {
            return Err(PyrucastError::Message(format!(
                "add_nodes: buffer of {} values is not a multiple of dim = {d}",
                flat.len()
            )));
        }
        // Checked over the whole buffer before anything is written, so a
        // rejected call adds no node at all.
        self.check_radii("add_nodes", flat)?;

        let start = self.node_count() as u32;
        let n = flat.len() / d;
        for set in &mut self.configs {
            set.extend_from_slice(flat);
        }
        self.refcount.resize(self.refcount.len() + n, 1);
        if let Some(perm) = &mut self.permutation {
            perm.extend((start..start + n as u32).map(NodeId));
        }
        Ok(start..start + n as u32)
    }

    /// Append `refcounts.len()` nodes that are **already referenced**: node
    /// `k` starts with `refcounts[k]` units instead of one, and `fill` writes
    /// the positions straight into the zeroed `n × dim` slice of the first
    /// configuration — no intermediate buffer, no `incref_all` pass afterwards.
    ///
    /// The bulk importers count every occurrence while they translate the
    /// connectivity, so the count is known before the nodes exist; the
    /// submeshes then take their units with
    /// [`SubMesh::from_counted_connectivity`](crate::containers::mesh::SubMesh::from_counted_connectivity).
    /// A negative radius in an axisymmetric `Coords` refuses the whole batch.
    pub(crate) fn add_counted_nodes(
        &mut self,
        refcounts: &[u32],
        fill: impl FnOnce(&mut [f64]),
    ) -> Result<std::ops::Range<u32>> {
        let d = self.dim as usize;
        let n = refcounts.len();
        let start = self.node_count();
        let base = start * d;
        let (first, rest) = self.configs.split_at_mut(1);
        let first = &mut first[0];
        first.resize(base + n * d, 0.0);
        fill(&mut first[base..]);
        if self.frame.is_axisymmetric()
            && let Some(p) = first[base..].chunks_exact(d).find(|p| p[0] < 0.0)
        {
            let msg = format!(
                "add_nodes: negative radius x = {} in an axisymmetric Coords \
                 (x = r ≥ 0, y = z along the axis of revolution)",
                p[0]
            );
            first.truncate(base);
            return Err(PyrucastError::Message(msg));
        }
        for set in rest {
            set.extend_from_slice(&first[base..]);
        }
        self.refcount.extend_from_slice(refcounts);
        let (start, end) = (start as u32, (start + n) as u32);
        if let Some(perm) = &mut self.permutation {
            perm.extend((start..end).map(NodeId));
        }
        Ok(start..end)
    }

    /// Positions of `ids`, `dim` values each, written into `out` in the order
    /// of `ids` — one locked pass for a whole cloud. The ids come from
    /// connectivities, so they name nodes of this `Coords`: nothing to report.
    pub(crate) fn positions_of(&self, ids: &[NodeId], out: &mut [f64]) {
        let d = self.dim as usize;
        let set = &self.configs[self.active];
        for (dst, id) in out.chunks_exact_mut(d).zip(ids) {
            let at = id.0 as usize * d;
            dst.copy_from_slice(&set[at..at + d]);
        }
    }

    /// Increment the refcount of a node.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[0.0, 0.0]).unwrap();
    /// c.incref(id).unwrap();
    /// assert_eq!(c.refcount(id), 2);
    /// ```
    pub fn incref(&mut self, id: NodeId) -> Result<()> {
        self.ensure_alive(id)?;
        let r = &mut self.refcount[id.0 as usize];
        *r = r.saturating_add(1);
        Ok(())
    }

    /// Decrement the refcount of a node. A node whose count reaches 0 stays:
    /// nothing removes a node.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[0.0, 0.0]).unwrap();
    /// c.decref(id).unwrap();
    /// assert_eq!(c.refcount(id), 0); // nothing holds it any more; it stays
    /// ```
    pub fn decref(&mut self, id: NodeId) -> Result<()> {
        self.ensure_alive(id)?;
        let r = &mut self.refcount[id.0 as usize];
        if *r == 0 {
            return Err(PyrucastError::Message(format!(
                "decref: refcount already zero for node {}",
                id.0
            )));
        }
        *r -= 1;
        Ok(())
    }

    /// Increment the refcount of **every** id of `ids`, once per occurrence —
    /// the bulk form of [`incref`](Self::incref), for a whole connectivity.
    ///
    /// All-or-nothing: the list is validated with
    /// [`ensure_all_alive`](Self::ensure_all_alive) **before** the first
    /// increment, and validation is the only way this can fail, so a refused
    /// call leaves every count where it was.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2)?;
    /// let a = c.add_node(&[0.0, 0.0])?;
    /// let b = c.add_node(&[1.0, 0.0])?;
    /// // One unit per occurrence: `a` counts twice in this list.
    /// c.incref_all(&[a, b, a])?;
    /// assert_eq!((c.refcount(a), c.refcount(b)), (3, 2));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn incref_all(&mut self, ids: &[NodeId]) -> Result<()> {
        self.ensure_all_alive(ids)?;
        for &id in ids {
            let r = &mut self.refcount[id.0 as usize];
            *r = r.saturating_add(1);
        }
        Ok(())
    }

    /// Decrement the refcount of **every** id of `ids`, once per occurrence —
    /// the bulk form of [`decref`](Self::decref).
    ///
    /// All-or-nothing here too, but the count is what can refuse: a node whose
    /// units are exhausted stops the run, and the decrements already applied
    /// are given back before the error returns.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2)?;
    /// let a = c.add_node(&[0.0, 0.0])?;
    /// let b = c.add_node(&[1.0, 0.0])?;
    /// // `a` has a single unit: the list is refused, and `b` keeps its own.
    /// assert!(c.decref_all(&[a, a, b]).is_err());
    /// assert_eq!((c.refcount(a), c.refcount(b)), (1, 1));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn decref_all(&mut self, ids: &[NodeId]) -> Result<()> {
        self.ensure_all_alive(ids)?;
        for (done, &id) in ids.iter().enumerate() {
            let r = &mut self.refcount[id.0 as usize];
            if *r == 0 {
                // Hand back what this call already took, so it changed nothing.
                for &m in &ids[..done] {
                    self.refcount[m.0 as usize] += 1;
                }
                return Err(PyrucastError::Message(format!(
                    "decref_all: refcount already zero for node {}",
                    id.0
                )));
            }
            *r -= 1;
        }
        Ok(())
    }

    /// Current refcount of a node (0 for an unknown id).
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[0.0, 0.0]).unwrap();
    /// assert_eq!(c.refcount(id), 1);
    /// ```
    pub fn refcount(&self, id: NodeId) -> u32 {
        self.refcount.get(id.0 as usize).copied().unwrap_or(0)
    }

    /// Coordinates of a node in the active configuration. Error if no node of
    /// this `Coords` has that id.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[1.5, -2.0]).unwrap();
    /// assert_eq!(c.position(id).unwrap(), &[1.5, -2.0]);
    /// ```
    pub fn position(&self, id: NodeId) -> Result<&[f64]> {
        self.ensure_alive(id)?;
        let d = self.dim as usize;
        let s = id.0 as usize * d;
        Ok(&self.configs[self.active][s..s + d])
    }

    /// Check that **every** id of `ids` names a node of this `Coords` — the
    /// whole-list form of the test [`position`](Self::position) does one node at
    /// a time.
    ///
    /// A driver calls this once for a cell connectivity, before its parallel
    /// region, and then reads positions with
    /// `position_alive`: the same guarantee, paid once
    /// per zone instead of once per node of every cell of every call.
    ///
    /// ```
    /// # use pyrucast::atoms::{Node, NodeId};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// let coords = Handle::new(Coords::new(2)?);
    /// let a = Node::create_in(coords.clone(), &[0.0, 1.0])?;
    /// let b = Node::create_in(coords.clone(), &[2.0, 3.0])?;
    /// coords.read().ensure_all_alive(&[a.id(), b.id()])?;
    /// // An id no node carries is refused — and it is, **before** the loop.
    /// assert!(coords.read().ensure_all_alive(&[b.id(), NodeId(7)]).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn ensure_all_alive(&self, ids: &[NodeId]) -> Result<()> {
        // An assembly checks a whole connectivity here — eighty million ids on a
        // solid mesh, once per block per assembly. The search fans out; only the
        // culprit, if there is one, builds a message.
        use crate::parallel::*;
        match ids
            .par_iter()
            .with_min_len(MIN_PARALLEL_LEN)
            .find_any(|&&id| !self.contains(id))
        {
            Some(&id) => self.ensure_alive(id),
            None => Ok(()),
        }
    }

    /// The position of a node **already known to exist**.
    ///
    /// The unchecked twin of [`position`](Self::position), for a caller that
    /// validated its whole node list with
    /// [`ensure_all_alive`](Self::ensure_all_alive). Reading an unknown id here
    /// panics on the slice bounds rather than returning an error: the
    /// contract is the caller's, and it is a cheap one to honour — one pass over
    /// a connectivity, once per zone.
    pub(crate) fn position_alive(&self, id: NodeId) -> &[f64] {
        let d = self.dim as usize;
        let s = id.0 as usize * d;
        &self.configs[self.active][s..s + d]
    }

    /// Set the coordinates of a node in the active configuration.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[0.0, 0.0]).unwrap();
    /// c.set_position(id, &[3.0, 4.0]).unwrap();
    /// assert_eq!(c.position(id).unwrap(), &[3.0, 4.0]);
    /// ```
    pub fn set_position(&mut self, id: NodeId, coords: &[f64]) -> Result<()> {
        self.ensure_alive(id)?;
        if coords.len() != self.dim as usize {
            return Err(PyrucastError::Message(format!(
                "set_position: expected {} coordinates, got {}",
                self.dim,
                coords.len()
            )));
        }
        self.check_radius("set_position", coords)?;
        let d = self.dim as usize;
        let s = id.0 as usize * d;
        self.configs[self.active][s..s + d].copy_from_slice(coords);
        Ok(())
    }

    /// Set the positions of `ids` in the active configuration, `dim` values
    /// per node in `positions` — the bulk form of
    /// [`set_position`](Self::set_position). All or nothing: the ids, the
    /// length and the radii are checked before the first write.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2)?;
    /// let a = c.add_node(&[0.0, 0.0])?;
    /// let b = c.add_node(&[1.0, 0.0])?;
    /// c.set_positions(&[a, b], &[3.0, 4.0, 5.0, 6.0])?;
    /// assert_eq!(c.position(b)?, &[5.0, 6.0]);
    /// // One value short: refused, and nothing moved.
    /// assert!(c.set_positions(&[a, b], &[0.0, 0.0, 0.0]).is_err());
    /// assert_eq!(c.position(a)?, &[3.0, 4.0]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_positions(&mut self, ids: &[NodeId], positions: &[f64]) -> Result<()> {
        self.check_bulk("set_positions", ids, positions)?;
        self.check_radii("set_positions", positions)?;
        let d = self.dim as usize;
        let set = &mut self.configs[self.active];
        for (&id, x) in ids.iter().zip(positions.chunks_exact(d)) {
            let s = id.0 as usize * d;
            set[s..s + d].copy_from_slice(x);
        }
        Ok(())
    }

    fn ensure_alive(&self, id: NodeId) -> Result<()> {
        if !self.contains(id) {
            return Err(PyrucastError::Message(format!("unknown node {}", id.0)));
        }
        Ok(())
    }

    /// Iterate over every NodeId, in ascending id order — referenced or not.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let a = c.add_node(&[0.0, 0.0]).unwrap();
    /// let b = c.add_node(&[1.0, 0.0]).unwrap();
    /// c.decref(a).unwrap();
    /// // No longer referenced, `a` is still a node of the Coords.
    /// assert_eq!(c.iter_live().collect::<Vec<_>>(), vec![a, b]);
    /// ```
    pub fn iter_live(&self) -> impl Iterator<Item = NodeId> + '_ {
        (0..self.node_count() as u32).map(NodeId)
    }

    // ─── Configurations ───

    /// Add a new configuration by cloning the active one. Returns its index.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let deformee = c.add_config("deformed"); // clone de la configuration active
    /// assert_eq!(c.names(), &["default".to_string(), "deformed".to_string()]);
    /// assert_eq!(deformee, 1);
    /// ```
    pub fn add_config(&mut self, name: impl Into<String>) -> usize {
        let copy = self.configs[self.active].clone();
        self.configs.push(copy);
        self.config_names.push(name.into());
        self.configs.len() - 1
    }

    /// Select the active configuration by index.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[0.0, 0.0]).unwrap();
    /// let deformee = c.add_config("deformed");
    /// c.select(deformee).unwrap();
    /// c.set_position(id, &[0.1, 0.0]).unwrap(); // writes in "deformed" only
    /// c.select(0).unwrap();
    /// assert_eq!(c.position(id).unwrap(), &[0.0, 0.0]);
    /// ```
    pub fn select(&mut self, config: usize) -> Result<()> {
        if config >= self.configs.len() {
            return Err(PyrucastError::Message(format!(
                "select: index {} ≥ configuration count ({})",
                config,
                self.configs.len()
            )));
        }
        self.active = config;
        Ok(())
    }

    /// Lay configuration `target` at configuration `reference` displaced by
    /// `increments` — `x = X + u`, in **absolute**: every node takes its
    /// `reference` position, plus its increment when it has one (a node
    /// absent from `ids` does not move). `increments` holds `dim` values per
    /// id. Repeated, it lands in the same place, whatever was in `target`
    /// before: no increment accumulates. Neither configuration needs to be the
    /// active one.
    ///
    /// All or nothing: the configurations, the ids, the length and the radii
    /// are checked before the first write.
    ///
    /// Errors: an index out of range, `target == reference` (the reference
    /// would be lost), an unknown node, a length that is not `dim` per id, a
    /// negative radius on a body of revolution.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[1.0, 2.0]).unwrap();
    /// let current = c.add_config("current");
    /// c.displace_from(0, current, &[id], &[0.5, 0.0]).unwrap();
    /// c.displace_from(0, current, &[id], &[0.5, 0.0]).unwrap();
    /// // Laid from the reference both times: the increment counts once.
    /// c.select(current).unwrap();
    /// assert_eq!(c.position(id).unwrap(), &[1.5, 2.0]);
    /// c.select(0).unwrap();
    /// assert_eq!(c.position(id).unwrap(), &[1.0, 2.0]);
    /// ```
    pub fn displace_from(
        &mut self,
        reference: usize,
        target: usize,
        ids: &[NodeId],
        increments: &[f64],
    ) -> Result<()> {
        let n_configs = self.configs.len();
        if reference >= n_configs || target >= n_configs {
            return Err(PyrucastError::Message(format!(
                "displace_from: configurations {reference} and {target}, of {n_configs}"
            )));
        }
        if reference == target {
            return Err(PyrucastError::Message(format!(
                "displace_from: target {target} is the reference itself — it would be lost; \
                 add a configuration (add_config) to lay the displaced one in"
            )));
        }
        self.check_bulk("displace_from", ids, increments)?;
        self.check_moved_radii("displace_from", reference, ids, increments)?;
        let d = self.dim as usize;
        // Copied in place: the two sets are distinct, borrowed apart.
        let (src, dst) = if reference < target {
            let (low, high) = self.configs.split_at_mut(target);
            (&low[reference], &mut high[0])
        } else {
            let (low, high) = self.configs.split_at_mut(reference);
            (&high[0], &mut low[target])
        };
        dst.copy_from_slice(src);
        for (&id, inc) in ids.iter().zip(increments.chunks_exact(d)) {
            let s = id.0 as usize * d;
            for (x, du) in dst[s..s + d].iter_mut().zip(inc) {
                *x += du;
            }
        }
        Ok(())
    }

    /// Displace the active configuration by `increments`, **in place**: each
    /// node of `ids` moves by its `dim` values, the others stay put. The
    /// incremental twin of [`displace_from`](Self::displace_from).
    ///
    /// All or nothing: the ids, the length and the radii are checked before
    /// the first node moves.
    ///
    /// Errors: an unknown node, a length that is not `dim` per id, a
    /// negative radius on a body of revolution.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// let id = c.add_node(&[1.0, 2.0]).unwrap();
    /// c.displace(&[id], &[0.5, 0.0]).unwrap();
    /// c.displace(&[id], &[0.5, 0.0]).unwrap();
    /// // In place: the increments add up.
    /// assert_eq!(c.position(id).unwrap(), &[2.0, 2.0]);
    /// ```
    pub fn displace(&mut self, ids: &[NodeId], increments: &[f64]) -> Result<()> {
        self.check_bulk("displace", ids, increments)?;
        self.check_moved_radii("displace", self.active, ids, increments)?;
        let d = self.dim as usize;
        let set = &mut self.configs[self.active];
        for (&id, inc) in ids.iter().zip(increments.chunks_exact(d)) {
            let s = id.0 as usize * d;
            for (x, du) in set[s..s + d].iter_mut().zip(inc) {
                *x += du;
            }
        }
        Ok(())
    }

    /// On a body of revolution, refuse an increment that would carry a node
    /// of `ids`, from configuration `from`, to a negative radius — tested
    /// before anything moves, and not at all in a Cartesian frame.
    fn check_moved_radii(
        &self,
        what: &str,
        from: usize,
        ids: &[NodeId],
        increments: &[f64],
    ) -> Result<()> {
        if !self.frame.is_axisymmetric() {
            return Ok(());
        }
        let d = self.dim as usize;
        let set = &self.configs[from];
        let negative = ids
            .iter()
            .zip(increments.chunks_exact(d))
            .map(|(&id, inc)| set[id.0 as usize * d] + inc[0])
            .find(|&r| r < 0.0);
        match negative {
            Some(r) => Err(Self::negative_radius(what, r)),
            None => Ok(()),
        }
    }

    /// Index of the active configuration.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// assert_eq!(c.active(), 0);
    /// let i = c.add_config("deformed");
    /// c.select(i).unwrap();
    /// assert_eq!(c.active(), i);
    /// ```
    pub fn active(&self) -> usize {
        self.active
    }

    /// Names of the configurations, in order.
    ///
    /// ```
    /// # use pyrucast::coords::Coords;
    /// let c = Coords::new(2).unwrap();
    /// assert_eq!(c.names(), &["default".to_string()]);
    /// ```
    pub fn names(&self) -> &[String] {
        &self.config_names
    }

    // ─── Solver permutation ───

    /// Current permutation (length = node count), or `None` for identity.
    ///
    /// ```
    /// # use pyrucast::atoms::NodeId;
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// assert!(c.permutation().is_none()); // None = identity
    /// for _ in 0..3 { c.add_node(&[0.0, 0.0]).unwrap(); }
    /// let places = vec![NodeId(2), NodeId(0), NodeId(1)];
    /// c.set_permutation(places.clone()).unwrap();
    /// assert_eq!(c.permutation(), Some(&places[..]));
    /// ```
    pub fn permutation(&self) -> Option<&[NodeId]> {
        self.permutation.as_deref()
    }

    /// Set the solver permutation: the place of each node, numbered as the
    /// nodes are. Its length must equal the node count; each place must be
    /// unique and within `[0, node_count)`.
    ///
    /// ```
    /// # use pyrucast::atoms::NodeId;
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// for _ in 0..3 { c.add_node(&[0.0, 0.0]).unwrap(); }
    /// // permutation[0] = 2: the node with id 0 is at solver place 2.
    /// c.set_permutation(vec![NodeId(2), NodeId(0), NodeId(1)]).unwrap();
    /// // It must be a true permutation of the places.
    /// assert!(c.set_permutation(vec![NodeId(0), NodeId(0), NodeId(1)]).is_err());
    /// ```
    pub fn set_permutation(&mut self, perm: Vec<NodeId>) -> Result<()> {
        let n = self.node_count();
        if perm.len() != n {
            return Err(PyrucastError::Message(format!(
                "set_permutation: length {} ≠ node count {}",
                perm.len(),
                n
            )));
        }
        let mut seen = vec![false; n];
        for place in &perm {
            let i = place.0 as usize;
            if i >= n {
                return Err(PyrucastError::Message(format!(
                    "set_permutation: value {place} ≥ node count {n}"
                )));
            }
            if seen[i] {
                return Err(PyrucastError::Message(format!(
                    "set_permutation: duplicate value {place}"
                )));
            }
            seen[i] = true;
        }
        self.permutation = Some(perm);
        Ok(())
    }

    /// Clear the permutation (back to identity).
    ///
    /// ```
    /// # use pyrucast::atoms::NodeId;
    /// # use pyrucast::coords::Coords;
    /// let mut c = Coords::new(2).unwrap();
    /// for _ in 0..3 { c.add_node(&[0.0, 0.0]).unwrap(); }
    /// c.set_permutation(vec![NodeId(2), NodeId(0), NodeId(1)]).unwrap();
    /// c.clear_permutation();
    /// assert!(c.permutation().is_none());
    /// ```
    pub fn clear_permutation(&mut self) {
        self.permutation = None;
    }
}

impl fmt::Debug for Coords {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Coords")
            .field("dim", &self.dim)
            .field("frame", &self.frame)
            .field("configs", &self.config_names)
            .field("active", &self.active)
            .field("node_count", &self.node_count())
            .field("permutation", &self.permutation.is_some())
            .finish()
    }
}

impl fmt::Display for Coords {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let active_name = &self.config_names[self.active];
        let perm_label = if self.permutation.is_some() {
            "custom"
        } else {
            "identity"
        };
        // The frame is shown only when it departs from the Cartesian default, so
        // the overwhelmingly common rendering stays unchanged.
        let frame_label = match self.frame {
            CoordinateFrame::Cartesian => String::new(),
            f => format!(" ({f})"),
        };
        write!(
            f,
            "Coords: dim={}{}, configs={} (active=\"{}\"), nodes={}, permutation: {}",
            self.dim,
            frame_label,
            self.configs.len(),
            active_name,
            self.node_count(),
            perm_label
        )
    }
}

impl crate::dump::Dump for Coords {
    fn render(&self, opts: &crate::dump::DumpOptions) -> String {
        use crate::dump::{fmt_float, table};
        let dim = self.dim as usize;
        const AXES: [&str; 3] = ["x", "y", "z"];
        // In a meridian plane the columns are the radius and the axis, so name
        // them as such rather than x/y.
        const AXES_AXI: [&str; 2] = ["r", "z"];
        let axes: &[&str] = if self.frame.is_axisymmetric() {
            &AXES_AXI
        } else {
            &AXES
        };
        let mut headers = vec!["node".to_string()];
        headers.extend((0..dim).map(|i| axes.get(i).copied().unwrap_or("?").to_string()));
        headers.push("refs".to_string());
        let rows: Vec<Vec<String>> = self
            .iter_live()
            .map(|id| {
                let mut row = vec![id.to_string()];
                match self.position(id) {
                    Ok(c) => row.extend(c.iter().map(|v| fmt_float(*v, opts.precision))),
                    Err(_) => row.extend((0..dim).map(|_| "?".to_string())),
                }
                row.push(self.refcount(id).to_string());
                row
            })
            .collect();
        format!("{self}\n{}", table(&headers, &rows, opts))
    }
}

// ─── Unit tests ─────────────────────────────────────────────────────────────

// ─── Archive ────────────────────────────────────────────────────────────────

impl crate::archive::Archivable for Coords {
    const TAG: &'static str = "Coords";

    /// The per-node refcount is not in the file (see the field's own note).
    /// Size it to the node count, at zero: each reloaded `SubMesh` will
    /// re-increment what it references, and the post-order guarantees they come
    /// after this.
    fn on_load(&mut self) {
        self.refcount = vec![0; self.node_count()];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_and_dim() {
        let c = Coords::new(3).unwrap();
        assert_eq!(c.dim(), 3);
        assert_eq!(c.node_count(), 0);
    }

    #[test]
    fn cartesian_by_default_axisymmetric_on_demand() {
        assert!(!Coords::new(2).unwrap().is_axisymmetric());
        let c = Coords::axisymmetric();
        assert_eq!(c.dim(), 2);
        assert_eq!(c.frame(), CoordinateFrame::Axisymmetric);
        assert!(c.is_axisymmetric());
        // The frame surfaces in Display only when it is not the default.
        assert!(Coords::new(2).unwrap().to_string().contains("dim=2,"));
        assert!(c.to_string().contains("dim=2 (axisymmetric)"));
    }

    /// `x = r` is a radius: negative values are a modelling error, caught at the
    /// door rather than as a negative `|J|` deep in an integral.
    #[test]
    fn axisymmetric_rejects_a_negative_radius() {
        let mut c = Coords::axisymmetric();
        let err = c.add_node(&[-1.0, 0.0]).unwrap_err();
        assert!(format!("{err}").contains("negative radius"));
        // On the axis (r = 0) is legitimate.
        let id = c.add_node(&[0.0, 2.0]).unwrap();
        assert!(c.set_position(id, &[-0.5, 2.0]).is_err());
        c.set_position(id, &[0.5, 2.0]).unwrap();
        // A Cartesian Coords keeps accepting negative x.
        assert!(Coords::new(2).unwrap().add_node(&[-1.0, 0.0]).is_ok());
    }

    #[test]
    fn displace_refuses_a_negative_radius_before_any_node_moves() {
        let mut c = Coords::axisymmetric();
        let a = c.add_node(&[1.0, 0.0]).unwrap();
        let b = c.add_node(&[0.5, 0.0]).unwrap();
        // `b` would cross the axis: refused, and neither node moves.
        let err = c.displace(&[a, b], &[1.0, 1.0, -1.0, 0.0]).unwrap_err();
        assert!(format!("{err}").contains("negative radius"));
        assert_eq!(c.position(a).unwrap(), &[1.0, 0.0]);
        assert_eq!(c.position(b).unwrap(), &[0.5, 0.0]);
        // One increment per axis.
        assert!(c.displace(&[a], &[1.0]).is_err());
        assert_eq!(c.position(a).unwrap(), &[1.0, 0.0]);
        // The same refusal laying another configuration.
        let current = c.add_config("current");
        assert!(c.displace_from(0, current, &[b], &[-1.0, 0.0]).is_err());
    }

    #[test]
    fn dim_zero_rejected() {
        let err = Coords::new(0).unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
    }

    #[test]
    fn add_node_initializes_refcount_to_one() {
        let mut c = Coords::new(2).unwrap();
        let a = c.add_node(&[0.0, 0.0]).unwrap();
        assert_eq!(c.refcount(a), 1);
        assert!(c.contains(a));
    }

    #[test]
    fn add_node_invalid_dim() {
        let mut c = Coords::new(3).unwrap();
        let err = c.add_node(&[1.0, 2.0]).unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
    }

    #[test]
    fn an_unreferenced_node_stays() {
        let mut c = Coords::new(1).unwrap();
        let a = c.add_node(&[3.0]).unwrap();
        c.incref(a).unwrap(); // refcount = 2
        c.decref(a).unwrap(); // refcount = 1
        c.decref(a).unwrap(); // refcount = 0
        assert_eq!(c.refcount(a), 0);
        // Still a node: readable, and counted again on demand.
        assert_eq!(c.position(a).unwrap(), &[3.0]);
        c.incref(a).unwrap();
        assert_eq!(c.refcount(a), 1);
        // Ids are handed out in order, whatever the counts.
        let b = c.add_node(&[1.0]).unwrap();
        assert_eq!((b.0, c.node_count()), (1, 2));
    }

    #[test]
    fn an_unknown_id_is_an_error() {
        let mut c = Coords::new(1).unwrap();
        c.add_node(&[42.0]).unwrap();
        let ghost = NodeId(1);
        let err = c.position(ghost).unwrap_err();
        assert!(format!("{err}").contains("unknown node 1"));
        assert!(c.set_position(ghost, &[0.0]).is_err());
        assert!(c.incref(ghost).is_err());
        assert!(c.decref(ghost).is_err());
        assert_eq!(c.refcount(ghost), 0);
    }

    #[test]
    fn decref_at_zero_is_error() {
        let mut c = Coords::new(1).unwrap();
        let a = c.add_node(&[0.0]).unwrap();
        c.decref(a).unwrap();
        let err = c.decref(a).unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
    }

    #[test]
    fn set_position_modifies_active_config() {
        let mut c = Coords::new(2).unwrap();
        let a = c.add_node(&[0.0, 0.0]).unwrap();
        c.set_position(a, &[3.0, 4.0]).unwrap();
        assert_eq!(c.position(a).unwrap(), &[3.0, 4.0]);
    }

    #[test]
    fn multiple_configs_and_select() {
        let mut c = Coords::new(2).unwrap();
        let a = c.add_node(&[0.0, 0.0]).unwrap();
        let s2 = c.add_config("deformed");
        assert_eq!(s2, 1);
        c.select(s2).unwrap();
        c.set_position(a, &[10.0, 20.0]).unwrap();
        c.select(0).unwrap();
        assert_eq!(c.position(a).unwrap(), &[0.0, 0.0]);
        c.select(1).unwrap();
        assert_eq!(c.position(a).unwrap(), &[10.0, 20.0]);
        assert_eq!(c.names(), &["default".to_string(), "deformed".to_string()]);
    }

    #[test]
    fn select_invalid() {
        let mut c = Coords::new(2).unwrap();
        assert!(c.select(5).is_err());
    }

    #[test]
    fn iter_live_walks_every_node() {
        let mut c = Coords::new(1).unwrap();
        c.add_node(&[0.0]).unwrap();
        let b = c.add_node(&[1.0]).unwrap();
        c.add_node(&[2.0]).unwrap();
        c.decref(b).unwrap();
        let ids: Vec<u32> = c.iter_live().map(|n| n.0).collect();
        assert_eq!(ids, vec![0, 1, 2]);
    }

    #[test]
    fn permutation_validation_and_invariant() {
        let mut c = Coords::new(1).unwrap();
        for k in 0..4 {
            c.add_node(&[k as f64]).unwrap();
        }
        c.set_permutation([3, 2, 1, 0].map(NodeId).to_vec())
            .unwrap();
        assert_eq!(c.permutation(), Some(&[3, 2, 1, 0].map(NodeId)[..]));
        assert!(c
            .set_permutation([0, 0, 1, 2].map(NodeId).to_vec())
            .is_err());
        assert!(c
            .set_permutation([0, 1, 2, 99].map(NodeId).to_vec())
            .is_err());
        assert!(c.set_permutation([0, 1, 2].map(NodeId).to_vec()).is_err());
        c.clear_permutation();
        assert!(c.permutation().is_none());
    }

    #[test]
    fn permutation_extended_by_add_node() {
        let mut c = Coords::new(1).unwrap();
        for k in 0..3 {
            c.add_node(&[k as f64]).unwrap();
        }
        c.set_permutation([2, 1, 0].map(NodeId).to_vec()).unwrap();
        c.add_node(&[42.0]).unwrap();
        let perm = c.permutation().unwrap();
        assert_eq!(perm.len(), 4);
        let mut sorted = perm.to_vec();
        sorted.sort();
        assert_eq!(sorted, [0, 1, 2, 3].map(NodeId));
    }

    #[test]
    fn debug_display() {
        let mut c = Coords::new(2).unwrap();
        c.add_node(&[0.0, 0.0]).unwrap();
        c.add_node(&[1.0, 1.0]).unwrap();
        let d = format!("{:?}", c);
        assert!(d.contains("Coords"));
        assert!(d.contains("dim"));
        let s = format!("{}", c);
        assert!(s.contains("dim=2"));
        assert!(s.contains("nodes=2"));
        assert!(s.contains("identity"));
    }

    #[test]
    fn nodeid_display_and_debug() {
        let n = NodeId(7);
        assert_eq!(format!("{}", n), "7");
        assert_eq!(format!("{:?}", n), "NodeId(7)");
    }
}
