//! Node fields — multi-component values carried by mesh nodes.
//!
//! Hierarchy mirroring [`crate::containers::element_field`]:
//!
//! - [`SubNodeField`] — multi-component values on the nodes of **one**
//!   zone, supported by a POI1 [`SubMesh`];
//! - [`NodeField`] — aggregate of `SubNodeField`, one per zone. A node
//!   shared by several zones (an interface node) may be stored by several
//!   subs; aggregate reads take the **first** sub defining
//!   `(node, component)`. The union and the operations between fields keep
//!   the copies equal; a write into one zone does not, and
//!   [`NodeField::check`] verifies them on demand.
//!
//! A [`SubNodeField`] stores one or more named components per node of a
//! support defined by a POI1 [`SubMesh`] (a list of nodes). The field
//! holds a `Handle<SubMesh>` on its support: the SubMesh is the
//! single owner of per-node refcounts in the [`Coords`] (its
//! `add_cell` increfs, its `Drop` decrefs). The field itself does no
//! per-node refcount bookkeeping — keeping a clone of the support
//! handle is enough to keep the SubMesh (and therefore its nodes)
//! alive.
//!
//! **The field stores no node id of its own.** A POI1 SubMesh *is* the
//! node list (one node per cell), so the support answers every question
//! about who the rows belong to: the ids are read in place under a read
//! guard on the support, and the `NodeId → row` lookup goes through the
//! support's own cached map. That is the whole point of having
//! a support — a second copy per field would be the same list stored as
//! many times as there are fields (and time steps) on that support.
//!
//! The default value of every component is `0.0`.
//!
//! # Example
//!
//! ```
//! use pyrucast::coords::Coords;
//! use pyrucast::atoms::ElementType;
//! use pyrucast::containers::mesh::SubMesh;
//! use pyrucast::atoms::Node;
//! use pyrucast::containers::node_field::SubNodeField;
//! use pyrucast::handle::Handle;
//!
//! let coords = Handle::new(Coords::new(2).unwrap());
//! let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
//! let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
//!
//! // Build a POI1 SubMesh holding [a, b], then a 2-component field on it.
//! let sm_handle = {
//!     let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
//!     sm.add_cell(&[a.id()]).unwrap();
//!     sm.add_cell(&[b.id()]).unwrap();
//!     Handle::new(sm)
//! };
//!
//! let mut field = SubNodeField::from_poi1(
//!     &sm_handle,
//!     vec!["UX".into(), "UY".into()],
//! ).unwrap();
//! field.set(0, 0, 1.5).unwrap();
//! field.set(0, 1, -0.25).unwrap();
//! assert_eq!(field.get(0, 0).unwrap(), 1.5);
//! assert_eq!(field.get(0, 1).unwrap(), -0.25);
//! assert_eq!(field.get(1, 0).unwrap(), 0.0);  // default
//! ```

use crate::aggregate::Aggregate;
use crate::atoms::ElementType;
use crate::atoms::NodeId;
use crate::containers::field::{Overlaps, RowPoints, SubField, ABSENT_COMPONENT, ABSENT_ROW};
use crate::containers::mesh::{Mesh, SubMesh};
use crate::coords::Coords;
use crate::error::{PyrucastError, Result};
use crate::handle::{Handle, ReadGuards};
use crate::parallel::*;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Index, IndexMut};

// ─── SubNodeField ──────────────────────────────────────────────────────────────

/// Multi-component values on the nodes of a POI1 SubMesh, one row per node.
///
/// Values are stored row-major: component `c` of node `i` is at index
/// `i * component_count + c` in the internal flat buffer.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::node_field::{NodeField, SubNodeField};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let maillage = Mesh::from_submesh(sm);
/// // The values at the **nodes** of a POI1 support: one field zone.
/// let support = mesh::poi1_from_nodes(&n)?;
/// let mut f = SubNodeField::from_poi1(&support.get(0)?, vec!["T".into()])?;
/// f.set_value(n[0].id(), "T", 20.0)?;
/// assert_eq!(f.node_count(), 3);
/// assert_eq!(f.value(n[0].id(), "T")?, 20.0);
/// // A node outside the support is an error, not a zero.
/// # let dehors = Node::create_in(coords.clone(), &[9.0, 9.0])?;
/// assert!(f.value(dehors.id(), "T").is_err());
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize)]
pub struct SubNodeField {
    /// POI1 SubMesh owning the per-node refcounts, and **sole holder of the
    /// node list**: its connectivity is that list, in the order this field
    /// indexes `values` by. The field keeps a clone of this handle for its
    /// whole lifetime; that is the only thing keeping the support (and its
    /// nodes) alive, and the support is sealed on capture so the row order
    /// can never move under the values.
    support: Handle<SubMesh>,
    components: Vec<String>,
    /// Node count of the support, captured at construction; the buffer is
    /// never resized.
    n_nodes: usize,
    /// Row-major: `values[i * components.len() + c]`.
    values: Vec<f64>,
}

impl SubNodeField {
    /// Build a SubNodeField on the nodes of a POI1 [`SubMesh`]: row `i` is the
    /// submesh's `i`-th node. The field shares the submesh's handle and seals
    /// it, so that order can no longer move.
    ///
    /// Errors:
    /// - the SubMesh is not POI1,
    /// - the SubMesh lists a node twice — a field holds one row per node,
    /// - `components` is empty,
    /// - `components` contains duplicate names.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// // The support must be a POI1: one node per cell, the order is authoritative.
    /// assert_eq!(u.node_count(), 2);
    /// ```
    pub fn from_poi1(submesh: &Handle<SubMesh>, components: Vec<String>) -> Result<Self> {
        Self::on_poi1(submesh, components, |len| Ok(vec![0.0; len]))
    }

    /// The zone on POI1 `submesh`, holding the `values` that `fill` gives for
    /// a row-major buffer of `len` entries. The support is sealed only once
    /// every check — components, support, `fill` — has passed.
    fn on_poi1(
        submesh: &Handle<SubMesh>,
        components: Vec<String>,
        fill: impl FnOnce(usize) -> Result<Vec<f64>>,
    ) -> Result<Self> {
        crate::containers::field::check_components("SubNodeField", &components)?;

        let n_nodes = {
            let sm = submesh.read();
            // POI1: one node per cell, so the cell count *is* the node count
            // and the connectivity *is* the node list. Nothing to copy.
            sm.check_node_support("SubNodeField")?;
            sm.cell_count()
        };
        let values = fill(n_nodes * components.len())?;

        // The field indexes its rows by position in this support; freeze it so
        // the row order can never move under the values.
        let support = SubMesh::seal(submesh);

        Ok(SubNodeField {
            support,
            components,
            n_nodes,
            values,
        })
    }

    /// A zone on the distinct nodes of `submesh` — its POI1 companion, as
    /// [`from_support`](Self::from_support) — holding `values`, row-major:
    /// `values[i * components.len() + c]` is component `c` at row `i`, the
    /// `i`-th node of the support. The buffer is moved in, not copied.
    ///
    /// # Errors
    ///
    /// Those of [`from_poi1`](Self::from_poi1), and a `values` whose length is
    /// not `node_count × components.len()`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let points = mesh::poi1_from_nodes(&[a.clone(), b.clone()])?.get(0)?;
    /// // Two nodes, two components: row 0 is node a, row 1 node b.
    /// let u = SubNodeField::from_values(&points, vec!["UX".into(), "UY".into()],
    ///                                   vec![1.0, 2.0, 3.0, 4.0])?;
    /// assert_eq!(u.value(b.id(), "UX")?, 3.0);
    /// // Three values do not fill two rows of two.
    /// let short = SubNodeField::from_values(&points, vec!["UX".into(), "UY".into()], vec![0.0; 3]);
    /// assert!(short.is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_values(
        submesh: &Handle<SubMesh>,
        components: Vec<String>,
        values: Vec<f64>,
    ) -> Result<Self> {
        Self::on_poi1(&SubMesh::to_poi1(submesh), components, |len| {
            if values.len() == len {
                Ok(values)
            } else {
                Err(PyrucastError::Message(format!(
                    "SubNodeField::from_values: {} values where the zone holds {len} \
                     (nodes × components)",
                    values.len()
                )))
            }
        })
    }

    /// Build a SubNodeField on the distinct nodes of **any** [`SubMesh`]: it
    /// lands on the zone's **POI1 companion** ([`SubMesh::to_poi1`]) — the zone
    /// itself for a POI1 listing each node once, else a companion materialised
    /// once and cached — so every field restricted to this submesh (and the
    /// stiffness block / `divergence` / `flux` output over it) shares one
    /// support slot and pairs under `same_support`.
    ///
    /// **A `submesh` other than its own companion is left unsealed.** The field
    /// never reads it again — it holds the companion, and it is the *companion*
    /// that is frozen (a POI1 listing each node once is its own companion, so
    /// that one is sealed). The argument may therefore keep growing; doing so
    /// drops its companion
    /// ([`SubMesh::to_poi1`] memoizes per connectivity state), so a field built
    /// afterwards lands on a **new** support and no longer pairs with this one.
    /// Nothing is invalidated — the older fields are simply defined on the
    /// earlier companion, and [`restrict`](fn@crate::ops::node_field::restrict)
    /// onto the new mesh brings them across.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::node_field::{NodeField, SubNodeField};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let maillage = Mesh::from_submesh(sm);
    /// # use pyrucast::handle::Handle as H;
    /// // On a TRI3, the field settles on the sub-mesh's **canonical POI1
    /// // companion**, materialised once and shared: two fields built that way
    /// // match under `same_support`.
    /// let zone = maillage.get(0)?;
    /// let a = SubNodeField::from_support(&zone, vec!["T".into()])?;
    /// let b = SubNodeField::from_support(&zone, vec!["q".into()])?;
    /// assert!(H::same_object(&a.support(), &b.support()));
    /// assert_eq!(a.node_count(), 3);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_support(submesh: &Handle<SubMesh>, components: Vec<String>) -> Result<Self> {
        // `from_poi1` seals the companion and validates `components`; a source
        // other than its own companion stays as it is.
        Self::from_poi1(&SubMesh::to_poi1(submesh), components)
    }

    /// Number of nodes in the support.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// assert_eq!(u.node_count(), 2);
    /// ```
    pub fn node_count(&self) -> usize {
        self.n_nodes
    }

    // `components`, `component_count`, `component_index`, … come from
    // the [`crate::containers::field::SubField`] trait.

    /// Node ids this field is defined on, in support order, read **in place**
    /// from a caller-held read guard on the support — no copy. Counterpart of
    /// [`index_of_with`](SubNodeField::index_of_with) for whole-list iteration;
    /// a caller that has no guard yet and wants an owned list takes
    /// [`node_ids`](SubNodeField::node_ids).
    pub(crate) fn nodes_with<'a>(&self, support: &'a SubMesh) -> &'a [NodeId] {
        // POI1 ⇒ one node per cell: the connectivity *is* the node list.
        support.connectivity()
    }

    /// Owned copy of the support's node list, in support order — for callers
    /// that must let the support guard go before using it (typically because
    /// they write back into the field, whose own writes re-lock the support).
    pub(crate) fn node_ids(&self) -> Vec<NodeId> {
        self.support.read().connectivity().to_vec()
    }

    /// Handle to the owning `Coords` (derived from the support).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// # use pyrucast::handle::Handle as H;
    /// assert!(H::same_object(&u.coords(), &coords));
    /// ```
    pub fn coords(&self) -> Handle<Coords> {
        self.support.read().coords()
    }

    /// Handle to the POI1 SubMesh backing this field's support.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::node_field::{NodeField, SubNodeField};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let maillage = Mesh::from_submesh(sm);
    /// let f = SubNodeField::from_support(&maillage.get(0)?, vec!["T".into()])?;
    /// // Always a POI1: the support is the zone's POI1 companion.
    /// assert_eq!(f.support().read().element_type(), ElementType::POI1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn support(&self) -> Handle<SubMesh> {
        self.support.clone()
    }

    /// Read a value by `(node_index, component_index)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// // Access by **indices**: position in the support, position in the
    /// // components. The fast form, the one of the assembly loops.
    /// u.set(0, 1, 2.5).unwrap();
    /// assert_eq!(u.get(0, 1).unwrap(), 2.5);
    /// ```
    pub fn get(&self, node_idx: usize, comp_idx: usize) -> Result<f64> {
        self.check_indices(node_idx, comp_idx)?;
        Ok(self.values[node_idx * self.components.len() + comp_idx])
    }

    /// Write a value by `(node_index, component_index)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// u.set(1, 0, -1.0).unwrap();
    /// assert_eq!(u.get(1, 0).unwrap(), -1.0);
    /// ```
    pub fn set(&mut self, node_idx: usize, comp_idx: usize, value: f64) -> Result<()> {
        self.check_indices(node_idx, comp_idx)?;
        let ncomp = self.components.len();
        self.values[node_idx * ncomp + comp_idx] = value;
        Ok(())
    }

    /// Read a value by `(NodeId, component_index)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// // Same thing, but the node is designated by its id — one lookup more,
    /// // to be avoided in a tight loop.
    /// u.set_by_node(a.id(), 0, 1.0).unwrap();
    /// assert_eq!(u.get_by_node(a.id(), 0).unwrap(), 1.0);
    /// ```
    pub fn get_by_node(&self, nid: NodeId, comp_idx: usize) -> Result<f64> {
        let i = self
            .index_of(nid)
            .ok_or_else(|| PyrucastError::Message(format!("node {} not in field support", nid)))?;
        self.get(i, comp_idx)
    }

    /// Write a value by `(NodeId, component_index)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// u.set_by_node(b.id(), 1, 3.0).unwrap();
    /// assert_eq!(u.get_by_node(b.id(), 1).unwrap(), 3.0);
    /// ```
    pub fn set_by_node(&mut self, nid: NodeId, comp_idx: usize, value: f64) -> Result<()> {
        let i = self
            .index_of(nid)
            .ok_or_else(|| PyrucastError::Message(format!("node {} not in field support", nid)))?;
        self.set(i, comp_idx, value)
    }

    /// Position of a NodeId in the support, or `None` if absent.
    ///
    /// The support is a sealed POI1 SubMesh, so its `NodeId → index` map is
    /// cached and indexes exactly the rows of this field (same order).
    /// The lookup is O(1) through that map, on the hot write paths (`set_value`,
    /// arithmetic, …) where a scan of the rows would dominate. A
    /// short read guard on the support is opened and released here; callers
    /// looping over many nodes should hoist it with [`index_of_with`].
    ///
    /// [`index_of_with`]: SubNodeField::index_of_with
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// // A node's position in the support, in the POI1 order.
    /// assert_eq!(u.index_of(a.id()), Some(0));
    /// assert_eq!(u.index_of(b.id()), Some(1));
    /// // A node foreign to the support: None, not an error.
    /// let ailleurs = Node::create_in(coords.clone(), &[9.0, 9.0]).unwrap();
    /// assert_eq!(u.index_of(ailleurs.id()), None);
    /// ```
    pub fn index_of(&self, nid: NodeId) -> Option<usize> {
        let support = self.support.read();
        self.index_of_with(&support, nid)
    }

    /// Position of a NodeId in the support using a caller-held read guard on
    /// the support SubMesh — the O(1) map lookup without re-locking. Meant for
    /// tight loops (per-node writes) that resolve many ids under one guard.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::node_field::{NodeField, SubNodeField};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let maillage = Mesh::from_submesh(sm);
    /// // The O(1) lookup **without retaking the lock**: for a tight loop
    /// // resolving many identifiers under a single guard.
    /// let f = SubNodeField::from_support(&maillage.get(0)?, vec!["T".into()])?;
    /// let support = f.support();
    /// let guard = support.read();
    /// assert_eq!(f.index_of_with(&guard, n[1].id()), Some(1));
    /// # let etranger = Node::create_in(coords.clone(), &[9.0, 9.0])?;
    /// assert_eq!(f.index_of_with(&guard, etranger.id()), None);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn index_of_with(&self, support: &SubMesh, nid: NodeId) -> Option<usize> {
        support.node_index().get(&nid).copied()
    }

    /// All values of node `node_idx`, in component order.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// // All of a node's components, contiguous in memory.
    /// u.set(0, 0, 1.0).unwrap();
    /// u.set(0, 1, 2.0).unwrap();
    /// assert_eq!(u.node_values(0).unwrap(), &[1.0, 2.0]);
    /// ```
    pub fn node_values(&self, node_idx: usize) -> Result<&[f64]> {
        if node_idx >= self.n_nodes {
            return Err(PyrucastError::Message(format!(
                "node index {} ≥ node_count {}",
                node_idx, self.n_nodes
            )));
        }
        let ncomp = self.components.len();
        Ok(&self.values[node_idx * ncomp..(node_idx + 1) * ncomp])
    }

    // ── Private helpers ──────────────────────────────────────────────────────

    pub(crate) fn component_value_opt(&self, nid: NodeId, comp: &str) -> Option<f64> {
        let ni = self.index_of(nid)?;
        self.component_value_at(ni, comp)
    }

    /// Value at an **already-resolved** node index and a named component, or
    /// `None` if the component is absent. Used by [`NodeFieldView`], which
    /// resolves the node index through the support's cached map.
    pub(crate) fn component_value_at(&self, node_idx: usize, comp: &str) -> Option<f64> {
        let ci = self.component_index(comp)?;
        Some(self.values[node_idx * self.components.len() + ci])
    }

    /// [`component_value_at`](Self::component_value_at) with the component
    /// already resolved to its index — the form a gather uses, having resolved
    /// the names once for the whole zone.
    pub(crate) fn component_value_at_index(&self, node_idx: usize, ci: usize) -> f64 {
        self.values[node_idx * self.components.len() + ci]
    }

    // ── Idiomatic access ───────────────────────────────────────────────────

    /// Read a value by `(NodeId, component name)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// // The named form: node id and component name.
    /// u.set_value(a.id(), "UY", 4.0).unwrap();
    /// assert_eq!(u.value(a.id(), "UY").unwrap(), 4.0);
    /// ```
    pub fn value(&self, nid: NodeId, component: &str) -> Result<f64> {
        let ni = self
            .index_of(nid)
            .ok_or_else(|| PyrucastError::Message(format!("node {} not in field support", nid)))?;
        let ci = self.component_index_or_err(component)?;
        Ok(self.values[ni * self.components.len() + ci])
    }

    /// Write a value by `(NodeId, component name)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let poi1 = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap().get(0).unwrap();
    /// # let mut u = SubNodeField::from_poi1(&poi1, vec!["UX".into(), "UY".into()]).unwrap();
    /// u.set_value(b.id(), "UX", -0.5).unwrap();
    /// assert_eq!(u.value(b.id(), "UX").unwrap(), -0.5);
    /// // An unknown component is an error, not a silence.
    /// assert!(u.set_value(b.id(), "UZ", 0.0).is_err());
    /// ```
    pub fn set_value(&mut self, nid: NodeId, component: &str, value: f64) -> Result<()> {
        let ni = self
            .index_of(nid)
            .ok_or_else(|| PyrucastError::Message(format!("node {} not in field support", nid)))?;
        let ci = self.component_index_or_err(component)?;
        let ncomp = self.components.len();
        self.values[ni * ncomp + ci] = value;
        Ok(())
    }

    // Scalar per-component operations (`add_to_component`, …) come from
    // the [`crate::containers::field::SubField`] trait.

    fn check_indices(&self, ni: usize, ci: usize) -> Result<()> {
        if ni >= self.n_nodes {
            return Err(PyrucastError::Message(format!(
                "node index {} ≥ node_count {}",
                ni, self.n_nodes
            )));
        }
        if ci >= self.components.len() {
            return Err(PyrucastError::Message(format!(
                "component index {} ≥ component_count {}",
                ci,
                self.components.len()
            )));
        }
        Ok(())
    }
}

impl crate::containers::field::SubField for SubNodeField {
    type Support = SubMesh;
    fn support(&self) -> Handle<SubMesh> {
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
        Self::from_support(&self.support, components)
    }
    fn row_points(&self) -> Option<RowPoints> {
        Some(RowPoints::of_poi1(self.support.read()))
    }
}

impl fmt::Debug for SubNodeField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Bounded structure only — the per-node values live in `dump()`.
        f.debug_struct("SubNodeField")
            .field("support", &self.support)
            .field("node_count", &self.node_count())
            .field("components", &self.components)
            .finish()
    }
}

impl fmt::Display for SubNodeField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SubNodeField: {} node(s), {} component(s) [{}]",
            self.node_count(),
            self.components.len(),
            self.components.join(", ")
        )
    }
}

impl crate::dump::Dump for SubNodeField {
    fn render(&self, opts: &crate::dump::DumpOptions) -> String {
        use crate::dump::{fmt_float, table};
        let ncomp = self.components.len();
        let mut headers = Vec::with_capacity(ncomp + 1);
        headers.push("node".to_string());
        headers.extend(self.components.iter().cloned());
        let support = self.support.read();
        let rows: Vec<Vec<String>> = self
            .nodes_with(&support)
            .iter()
            .enumerate()
            .map(|(i, nid)| {
                let mut row = Vec::with_capacity(ncomp + 1);
                row.push(nid.to_string());
                for c in 0..ncomp {
                    row.push(fmt_float(self.values[i * ncomp + c], opts.precision));
                }
                row
            })
            .collect();
        // The support, which `Display` does not name: without it the "content"
        // level would say less than the "structure" level.
        format!(
            "{self}\n  support: {}\n{}",
            self.support,
            table(&headers, &rows, opts)
        )
    }
}

// ─── Index ──────────────────────────────────────────────────────────────────

/// `field[(nid, "UX")]` — panics if the node or component is absent.
impl Index<(NodeId, &str)> for SubNodeField {
    type Output = f64;
    fn index(&self, (nid, comp): (NodeId, &str)) -> &f64 {
        let ni = self
            .index_of(nid)
            .unwrap_or_else(|| panic!("node {} not in field support", nid));
        let ci = self
            .component_index(comp)
            .unwrap_or_else(|| panic!("unknown component: {}", comp));
        &self.values[ni * self.components.len() + ci]
    }
}

/// `field[(nid, "UX")] = v` — panics if the node or component is absent.
impl IndexMut<(NodeId, &str)> for SubNodeField {
    fn index_mut(&mut self, (nid, comp): (NodeId, &str)) -> &mut f64 {
        let ni = self
            .index_of(nid)
            .unwrap_or_else(|| panic!("node {} not in field support", nid));
        let ci = self
            .component_index(comp)
            .unwrap_or_else(|| panic!("unknown component: {}", comp));
        let ncomp = self.components.len();
        &mut self.values[ni * ncomp + ci]
    }
}

// ─── Clone ──────────────────────────────────────────────────────────────────

impl Clone for SubNodeField {
    fn clone(&self) -> Self {
        // Cloning the support Handle shares the SubMesh (an `Arc` clone);
        // per-node refcounts in the Coords are already covered by
        // the shared SubMesh.
        SubNodeField {
            support: self.support.clone(),
            components: self.components.clone(),
            n_nodes: self.n_nodes,
            values: self.values.clone(),
        }
    }
}

// ─── Operators field OP f64 ────────────────────────────────────────────────
//
// Consuming versions (modify in place, return self) are zero-copy.
// Reference versions clone first.

crate::impl_subfield_scalar_ops!(SubNodeField);

// ─── field OP field operators (same support) ────────────────────────────────
//
// `&a + &b` (and `a + b`) delegate to `SubField::merge_components` (union of
// the components with passthrough); fallible (same support required) ⇒ output
// `Result<SubNodeField>`.

crate::impl_subfield_field_ops!(SubNodeField);

// ─── NodeField (aggregate) ──────────────────────────────────────────────────

/// Aggregate of [`SubNodeField`] — one per zone.
///
/// Mirrors the Mesh/SubMesh and ElementField/SubElementField hierarchies:
/// a `NodeField` is a list of sub-field handles with the uniform
/// [`Aggregate`] grammar (`len`, indexing, iteration, `|` as structural
/// union). Components may differ from one zone to the next — nothing is
/// densified.
///
/// A node shared by several zones (an interface node) may be stored by
/// several subs. Aggregate reads ([`NodeField::value`]) take the **first**
/// sub defining `(node, component)`. Writes go through a sub
/// (`field.get(i)?.write()`), or through the per-component operations of
/// [`Field`](crate::containers::field::Field), which write every sub
/// carrying the component. The union and the operations between fields keep
/// the duplicates equal; a write into one sub does not, and
/// [`NodeField::check`] verifies them on demand.
///
/// ```
/// # use pyrucast::aggregate::Aggregate;
/// # use pyrucast::atoms::{ElementType, Node};
/// # use pyrucast::containers::field::SubField;
/// # use pyrucast::containers::mesh::{Mesh, SubMesh};
/// # use pyrucast::containers::node_field::{NodeField, SubNodeField};
/// # use pyrucast::coords::Coords;
/// # use pyrucast::handle::Handle;
/// # use pyrucast::ops::mesh;
/// # let coords = Handle::new(Coords::new(2).unwrap());
/// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
/// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
/// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
/// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
/// # let maillage = Mesh::from_submesh(sm);
/// // The aggregate: one zone per support. Two physics laid on different
/// // regions therefore cohabit in a single field.
/// let support = mesh::poi1_from_nodes(&n)?;
/// let f = NodeField::from_submesh(&support.get(0)?, vec!["T".into()])?;
/// assert_eq!(f.len(), 1);
/// assert_eq!(f.node_count(), 3);
/// # use pyrucast::containers::field::Field;
/// assert_eq!(f.components(), vec!["T".to_string()]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Default)]
pub struct NodeField {
    subs: Vec<Handle<SubNodeField>>,
}

crate::impl_aggregate!(NodeField, SubNodeField, subfield, "subfield(s)", {
    fn check_push(&self, h: &Handle<SubNodeField>) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        crate::coords::ensure_same_coords(&self.coords()?, &h.read().coords())
    }

    /// Refuse a zone carrying, on its support, a component a zone of the field
    /// already carries there: on one support, each component lives in one
    /// zone.
    fn check_add(&self, h: &Handle<SubNodeField>) -> Result<()> {
        crate::containers::field::check_component_free(self, h)
    }

    /// Fuse zones sharing the same support `SubMesh` (union of components,
    /// shared values verified). Runs at the end of every union (`a | b`).
    /// See [`crate::ops::node_field::consolidate`](fn@crate::ops::node_field::consolidate).
    fn finalize(&mut self) -> Result<()> {
        *self = crate::ops::node_field::consolidate(self)?;
        Ok(())
    }
});
crate::impl_aggregate_dump!(NodeField);

// ─── NodeField OP {NodeField, f64} operators ────────────────────────────────
//
// `&a + &b` (per support and component, union with passthrough) via
// `Field::merge_field`; `&a + 2.0` (scalar broadcast) via
// `Field::combine_scalar`, and `2.0 * &a` its mirror. Fallible (zone pairing)
// ⇒ output `Result<NodeField>`.

crate::impl_field_ops!(NodeField);

impl NodeField {
    /// The mesh this field lives on: each zone's POI1 support, **one per zone,
    /// in order** — `f.support()[i]` is `f[i].support()`, shared, not copied.
    /// Two zones on one support list it twice; a union of the result with
    /// itself keeps each support once. A field built on the supports, each
    /// once, combines node by node with this one.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::Node;
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(1).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
    /// let poi1 = mesh::poi1_from_nodes(&[a, b])?;
    /// let t = NodeField::new(&poi1, vec!["T".into()])?;
    /// // Back from the field to its support: the same zone, not a copy.
    /// assert!(t.support().get(0)?.same_object(&poi1.get(0)?));
    /// // One support per zone: a second zone on it lists it a second time.
    /// let mut both = NodeField::empty();
    /// both.add_sub(t.get(0)?)?;
    /// both.add_sub(NodeField::new(&poi1, vec!["q".into()])?.get(0)?)?;
    /// assert_eq!(both.support().len(), 2);
    /// assert_eq!(both.support().union(&both.support())?.len(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn support(&self) -> Mesh {
        let mut mesh = Mesh::empty();
        for h in self {
            // Same `Coords` for every zone (`check_push`), hence for the mesh.
            mesh.push(h.read().support());
        }
        mesh
    }

    /// Zero-copy view of this field's zones for read-heavy operators
    /// (`deformation`, `restrict`, viz, …). One read guard per zone **and**
    /// per zone support is held for the view's lifetime, so every
    /// `(node, component)` lookup resolves through the support's cached
    /// `NodeId → index` map in O(1). Shadows the generic
    /// [`crate::containers::field::Field::view`] to return the node-specific
    /// [`NodeFieldView`].
    ///
    /// The view finds a node by its id and compares no `Coords`: an operator
    /// reading at the nodes of another object takes [`view_at`](Self::view_at).
    pub(crate) fn view(&self) -> NodeFieldView {
        NodeFieldView::new(self)
    }

    /// The [`view`](Self::view) of an operator that reads this field at the
    /// nodes of `other`, once [`ensure_coords_of`](Self::ensure_coords_of)
    /// has checked that their ids name the same nodes.
    pub(crate) fn view_at<A: Aggregate>(
        &self,
        other: &A,
        coords: fn(&A::Sub) -> Handle<Coords>,
    ) -> Result<NodeFieldView> {
        self.ensure_coords_of(other, coords)?;
        Ok(self.view())
    }

    /// Refuse ("mismatched Coords") to match the nodes of this field with those
    /// of `other` when the two stand on different `Coords`: a node id only
    /// names a node inside its own.
    ///
    /// The zones of an aggregate share one `Coords` ([`Aggregate::check_push`]),
    /// so the first of each answers for all; `coords` reads it on a zone of
    /// `other`. An aggregate without zones names no node and is never refused.
    pub(crate) fn ensure_coords_of<A: Aggregate>(
        &self,
        other: &A,
        coords: fn(&A::Sub) -> Handle<Coords>,
    ) -> Result<()> {
        let (Some(own), Some(theirs)) = (self.items().first(), other.items().first()) else {
            return Ok(());
        };
        // One guard after the other: the two zones may be one object.
        let own = own.read().coords();
        let theirs = coords(&theirs.read());
        crate::coords::ensure_same_coords(&own, &theirs)
    }

    /// One zero-initialized [`SubNodeField`] per submesh of `mesh`, all
    /// sharing the same `components`. Each sub is supported on the
    /// distinct nodes of its submesh — interface nodes shared by several
    /// submeshes are therefore stored once **per zone**.
    ///
    /// `mesh` must have at least one submesh.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// // One zone per sub-mesh of the support; all values at zero.
    /// let u = NodeField::new(&support, vec!["UX".into(), "UY".into()]).unwrap();
    /// assert_eq!(u.len(), support.len());
    /// assert_eq!(u.value(a.id(), "UX").unwrap(), 0.0);
    /// ```
    pub fn new(mesh: &Mesh, components: Vec<String>) -> Result<Self> {
        if mesh.is_empty() {
            return Err(PyrucastError::Message(
                "NodeField: mesh has no submesh".into(),
            ));
        }
        crate::containers::field::check_components("SubNodeField", &components)?;
        if let Some((first, i)) = crate::aggregate::repeated_sub(mesh) {
            return Err(PyrucastError::Message(format!(
                "NodeField: zones {first} and {i} of the mesh are the same zone, and a \
                 field carries each component once on a zone — take each zone once \
                 with `mesh.deduplicate()`"
            )));
        }
        let mut field = Self::default();
        for h in mesh {
            let sub = SubNodeField::from_support(h, components.clone())?;
            field.add_sub(Handle::new(sub))?;
        }
        Ok(field)
    }

    /// Build a `NodeField` with an explicit `components` list per submesh,
    /// every value being zero. `components_per_submesh.len()` must equal
    /// `mesh.len()`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// // Components **per zone**: the multiphysics case, one list per sub-mesh
    /// // of the support.
    /// let deux = mesh::poi1_from_nodes(&[a.clone()]).unwrap()
    ///     .union(&mesh::poi1_from_nodes(&[b.clone()]).unwrap()).unwrap();
    /// # use pyrucast::containers::field::Field;
    /// let f = NodeField::with_components_per_submesh(
    ///     &deux,
    ///     &[vec!["T".into()], vec!["UX".into()]],
    /// ).unwrap();
    /// assert_eq!(f.components(), vec!["T".to_string(), "UX".to_string()]);
    /// ```
    pub fn with_components_per_submesh(
        mesh: &Mesh,
        components_per_submesh: &[Vec<String>],
    ) -> Result<Self> {
        if mesh.is_empty() {
            return Err(PyrucastError::Message(
                "NodeField: mesh has no submesh".into(),
            ));
        }
        if components_per_submesh.len() != mesh.len() {
            return Err(PyrucastError::Message(format!(
                "NodeField: {} component list(s) supplied for {} submesh(es)",
                components_per_submesh.len(),
                mesh.len()
            )));
        }
        let mut field = Self::default();
        for (h, comps) in mesh.iter().zip(components_per_submesh) {
            let sub = SubNodeField::from_support(h, comps.clone())?;
            field.add_sub(Handle::new(sub))?;
        }
        Ok(field)
    }

    /// Single-zone `NodeField` over the distinct nodes of one [`SubMesh`].
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// // From a **zone** rather than an aggregate: the field will have just one.
    /// let u = NodeField::from_submesh(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// assert_eq!(u.len(), 1);
    /// ```
    pub fn from_submesh(submesh: &Handle<SubMesh>, components: Vec<String>) -> Result<Self> {
        let mut field = Self::default();
        field.add_sub(Handle::new(SubNodeField::from_support(
            submesh, components,
        )?))?;
        Ok(field)
    }

    /// Wrap a single [`SubNodeField`] into a unitary aggregate.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// # use pyrucast::containers::node_field::SubNodeField;
    /// // Lifting a zone into an aggregate — what the operators expect.
    /// let zone = SubNodeField::from_poi1(&support.get(0).unwrap(), vec!["T".into()]).unwrap();
    /// assert_eq!(NodeField::from_sub(zone).len(), 1);
    /// ```
    pub fn from_sub(sub: SubNodeField) -> Self {
        let mut field = Self::default();
        field.subs.push(Handle::new(sub));
        field
    }

    /// Handle to the owning `Coords` (from the first sub).
    /// Errors if the aggregate is empty.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// # use pyrucast::handle::Handle as H;
    /// let u = NodeField::new(&support, vec!["T".into()]).unwrap();
    /// assert!(H::same_object(&u.coords().unwrap(), &coords));
    /// ```
    pub fn coords(&self) -> Result<Handle<Coords>> {
        let h = self.get(0)?;
        Ok(h.read().coords())
    }

    /// Value at `(node, component)` — the **first** sub defining both
    /// wins. Errors if no sub does.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// let u = NodeField::new(&support, vec!["T".into()]).unwrap();
    /// u.get(0).unwrap().write().set_value(a.id(), "T", 20.0).unwrap();
    /// assert_eq!(u.value(a.id(), "T").unwrap(), 20.0);
    /// // A support node that was never written is zero.
    /// assert_eq!(u.value(b.id(), "T").unwrap(), 0.0);
    /// ```
    pub fn value(&self, nid: NodeId, component: &str) -> Result<f64> {
        self.value_opt(nid, component).ok_or_else(|| {
            PyrucastError::Message(format!(
                "no subfield defines (node {}, component {})",
                nid, component
            ))
        })
    }

    /// Like [`NodeField::value`], but `None` when no sub defines
    /// `(node, component)`.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// let u = NodeField::new(&support, vec!["T".into()]).unwrap();
    /// // The variant that tells "absent from the support" from "is zero".
    /// assert_eq!(u.value_opt(a.id(), "T"), Some(0.0));
    /// let ailleurs = Node::create_in(coords.clone(), &[9.0, 9.0]).unwrap();
    /// assert_eq!(u.value_opt(ailleurs.id(), "T"), None);
    /// ```
    pub fn value_opt(&self, nid: NodeId, component: &str) -> Option<f64> {
        for h in self {
            if let Some(v) = h.read().component_value_opt(nid, component) {
                return Some(v);
            }
        }
        None
    }

    /// Values at `nodes` for the named `component`, returned in the **same
    /// order** as `nodes` — the batch form of [`value`](Self::value). The
    /// first sub defining each `(node, component)` pair wins; errors on the
    /// first node no sub defines. The view is built once, so this is a
    /// single pass over the zones per node.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// let u = NodeField::new(&support, vec!["T".into()]).unwrap();
    /// u.get(0).unwrap().write().set_value(b.id(), "T", 1.5).unwrap();
    /// // Batch read, in the requested order.
    /// assert_eq!(u.values_at(&[a.id(), b.id()], "T").unwrap(), vec![0.0, 1.5]);
    /// ```
    pub fn values_at(&self, nodes: &[NodeId], component: &str) -> Result<Vec<f64>> {
        let view = self.view();
        nodes
            .iter()
            .map(|&nid| view.value(nid, component))
            .collect()
    }

    /// Distinct node ids across the subs, first-seen order.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// let u = NodeField::new(&support, vec!["T".into()]).unwrap();
    /// assert_eq!(u.node_ids(), vec![a.id(), b.id()]);
    /// ```
    pub fn node_ids(&self) -> Vec<NodeId> {
        let guards = ReadGuards::read(self.iter());
        let zones: Vec<&SubNodeField> = guards.iter().collect();
        let mut out = Vec::new();
        first_rows(&zones, |z, rows| {
            // At most the zone's rows are new: one growth per zone.
            out.reserve(zones[z].node_count());
            rows.for_each(|_, p| out.push(p));
        });
        out
    }

    /// Number of distinct nodes across the subs.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// let u = NodeField::new(&support, vec!["T".into()]).unwrap();
    /// assert_eq!(u.node_count(), 2); // nœuds **distincts**, zones confondues
    /// ```
    pub fn node_count(&self) -> usize {
        let guards = ReadGuards::read(self.iter());
        let zones: Vec<&SubNodeField> = guards.iter().collect();
        let mut count = 0;
        first_rows(&zones, |_, rows| rows.for_each(|_, _| count += 1));
        count
    }

    /// The field with its zones **added**: one zone over every node some zone
    /// stores, holding per component the sum of what each zone stores there.
    ///
    /// What an assembly of nodal terms needs. Two zones on distinct supports
    /// meeting at a node — the seam between two materials — each hold a
    /// *partial* sum there; `+` combines zones support by support, so it would
    /// leave them side by side, and a reader would see one of the two. A field
    /// of one zone is returned as it is (the handle shared).
    pub(crate) fn summed(&self) -> Result<NodeField> {
        if self.len() <= 1 {
            let mut same = NodeField::empty();
            for h in self {
                same.add_sub(h.clone())?;
            }
            return Ok(same);
        }
        // Every node and component, each once, in first-seen order.
        let mut coords: Option<Handle<Coords>> = None;
        let mut slot_of: std::collections::HashMap<NodeId, usize> =
            std::collections::HashMap::new();
        let mut nodes: Vec<NodeId> = Vec::new();
        let mut components: Vec<String> = Vec::new();
        for h in self {
            let z = h.read();
            let support = z.support();
            let sm = support.read();
            let c = sm.coords();
            match &coords {
                Some(first) if !first.same_object(&c) => {
                    return Err(PyrucastError::Message(
                        "NodeField: zones in different Coords cannot be added node by node".into(),
                    ))
                }
                Some(_) => {}
                None => coords = Some(c),
            }
            for &id in sm.connectivity() {
                slot_of.entry(id).or_insert_with(|| {
                    nodes.push(id);
                    nodes.len() - 1
                });
            }
            for name in z.components() {
                if !components.contains(name) {
                    components.push(name.clone());
                }
            }
        }
        let n_comp = components.len();
        let mut values = vec![0.0_f64; nodes.len() * n_comp];
        for h in self {
            let z = h.read();
            let support = z.support();
            let sm = support.read();
            // Where each of this zone's components lands, resolved once.
            let to: Vec<usize> = z
                .components()
                .iter()
                .map(|name| {
                    components
                        .iter()
                        .position(|c| c == name)
                        .expect("collected above")
                })
                .collect();
            let stride = to.len();
            for (row, id) in sm.connectivity().iter().enumerate() {
                let base = slot_of[id] * n_comp;
                for (k, &dst) in to.iter().enumerate() {
                    values[base + dst] += z.values()[row * stride + k];
                }
            }
        }
        let coords = coords.expect("at least two zones");
        let mut support = SubMesh::new(coords, ElementType::POI1);
        for id in &nodes {
            support.add_cell(&[*id])?;
        }
        let zone = SubNodeField::from_values(&Handle::new(support), components, values)?;
        let mut out = NodeField::empty();
        out.add_sub(Handle::new(zone))?;
        Ok(out)
    }

    /// Visualize this field alone, as a **coloured point cloud** over
    /// its support nodes — the POI1 support carries no connectivity, so
    /// no surface can be drawn; use `Mesh::plot_with_field` with the
    /// original mesh for surfaces. `component = None` selects the first
    /// component.
    #[cfg(feature = "viz")]
    pub fn plot(
        &self,
        view: crate::viz::View,
        save: Option<&std::path::Path>,
        component: Option<&str>,
        scale: crate::viz::ColorScale,
        title: Option<&str>,
    ) -> Result<()> {
        crate::viz::render_node_field_points(self, component, scale, view, save, title)
    }

    /// Verify zone coherence: every `(node, component)` stored by several
    /// subs must hold the **same** value (exact comparison) everywhere.
    ///
    /// Reads do not check it (first sub wins). A union
    /// (`ops::node_field::consolidate`) and an operation whose zones were not
    /// all obtained the same way ([`Field::merge_field`](crate::containers::field::Field::merge_field))
    /// run it; writing into one zone can still break it — call it before
    /// trusting a field whose zones were written one by one.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::node_field::NodeField;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
    /// # let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
    /// # let support = mesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
    /// let u = NodeField::new(&support, vec!["T".into()]).unwrap();
    /// // Consistency at the interfaces: a node shared by two zones must carry
    /// // the same value in both for every common component.
    /// u.check().unwrap();
    /// ```
    pub fn check(&self) -> Result<()> {
        let components = crate::containers::field::Field::components(self);
        crate::containers::field::check_points_agree(self, &components)
    }

    /// Read the values at `dofs` (`(node, component)` pairs) into a dense
    /// vector, in `dofs` order. Aggregate resolution: the first zone defining a
    /// pair wins. A DOF no zone defines reads as `0.0` — the natural neutral for
    /// a right-hand side or a multiplied vector (see [`crate::ops::solver::solve`]
    /// and [`Matrix::mul_field`](crate::containers::matrix::Matrix::mul_field)).
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::node_field::{NodeField, SubNodeField};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let maillage = Mesh::from_submesh(sm);
    /// let support = mesh::poi1_from_nodes(&n)?;
    /// let f = NodeField::from_submesh(&support.get(0)?, vec!["T".into()])?;
    /// f.get(0)?.write().set_value(n[1].id(), "T", 50.0)?;
    /// // In the requested order. A DOF no zone defines reads **zero** — the
    /// // natural neutral of a right-hand side.
    /// let v = f.gather(&[(n[1].id(), "T".into()), (n[0].id(), "q".into())]);
    /// assert_eq!(v, vec![50.0, 0.0]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn gather(&self, dofs: &[(NodeId, String)]) -> Vec<f64> {
        let view = self.view();
        dofs.iter()
            .map(|(nid, name)| view.value_opt(*nid, name).unwrap_or(0.0))
            .collect()
    }

    /// [`gather`](Self::gather) over packed
    /// [`DofKey`](crate::containers::matrix::DofKey)s, `vars` naming the
    /// variable each key's slot refers to.
    ///
    /// The same values, read without a `String` per DOF: the components are
    /// resolved against every zone once, up front, and each DOF is then a pair
    /// of index lookups. This is the form the solver uses — a right-hand side is
    /// gathered at every row of the matrix, so the names would otherwise be
    /// compared thirty million times over for a property of the zone.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::matrix::dof_key;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::node_field::{NodeField, SubNodeField};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let support = mesh::poi1_from_nodes(&n)?;
    /// # let mut z = SubNodeField::from_poi1(&support.get(0)?, vec!["T".into()])?;
    /// # z.set_value(n[0].id(), "T", 10.0)?;
    /// # z.set_value(n[1].id(), "T", 50.0)?;
    /// # let f = NodeField::from_sub(z);
    /// // The same values as `gather`, without a `String` per DOF.
    /// let noms = vec!["T".to_string()];
    /// let cles = vec![dof_key(n[0].id(), 0), dof_key(n[1].id(), 0)];
    /// assert_eq!(f.gather_keys(&cles, &noms), vec![10.0, 50.0]);
    /// // A DOF no zone defines is zero, as everywhere else.
    /// assert_eq!(f.gather_keys(&[dof_key(n[0].id(), 1)], &["absente".into()]), vec![0.0]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn gather_keys(
        &self,
        keys: &[crate::containers::matrix::DofKey],
        vars: &[String],
    ) -> Vec<f64> {
        use crate::containers::matrix::{dof_node, dof_var};
        let view = self.view();
        let reads = view.resolve_reads(vars);
        keys.iter()
            .map(|&k| {
                view.value_at_slot(dof_node(k), dof_var(k), &reads)
                    .unwrap_or(0.0)
            })
            .collect()
    }

    /// Build a fresh single-zone `NodeField` on `coords` holding `values` at
    /// `dofs` (`(node, component)` pairs, in `values` order). The support is a
    /// POI1 submesh over the distinct nodes (first-seen order); the components
    /// are the distinct field names (first-seen order). `dofs` and `values` must
    /// have equal length; a repeated DOF keeps the last value written.
    ///
    /// The inverse of [`gather`](Self::gather): together they bridge the
    /// abstract `NodeField` and the flat DOF vectors the linear algebra speaks.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::field::SubField;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::containers::node_field::{NodeField, SubNodeField};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::ops::mesh;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
    /// # sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let maillage = Mesh::from_submesh(sm);
    /// // The inverse of `gather`: together they bridge the abstract field and
    /// // the flat vectors of linear algebra.
    /// let dofs = vec![(n[0].id(), "T".to_string()), (n[1].id(), "T".to_string())];
    /// let f = NodeField::from_dof_values(coords.clone(), &dofs, &[10.0, 50.0])?;
    /// assert_eq!(f.gather(&dofs), vec![10.0, 50.0]);
    /// // Unequal lengths: refused.
    /// assert!(NodeField::from_dof_values(coords.clone(), &dofs, &[10.0]).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_dof_values(
        coords: Handle<Coords>,
        dofs: &[(NodeId, String)],
        values: &[f64],
    ) -> Result<Self> {
        if dofs.len() != values.len() {
            return Err(PyrucastError::Message(format!(
                "from_dof_values: {} dof(s) but {} value(s)",
                dofs.len(),
                values.len()
            )));
        }
        // Distinct nodes and components, first-seen order. O(n) dedup via
        // seen-sets (the previous `Vec::contains` was O(n²), a profiler hotspot
        // on the `solve` output reprojected every Newton iteration).
        let mut seen_nodes: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
        let mut seen_components: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut unique_nodes: Vec<NodeId> = Vec::new();
        let mut unique_components: Vec<String> = Vec::new();
        for (nid, name) in dofs {
            if seen_nodes.insert(*nid) {
                unique_nodes.push(*nid);
            }
            if seen_components.insert(name.as_str()) {
                unique_components.push(name.clone());
            }
        }
        // POI1 support over the distinct nodes.
        let sm_h = Handle::new(SubMesh::poi1_from_node_ids(coords, &unique_nodes)?);
        let mut sub = SubNodeField::from_poi1(&sm_h, unique_components)?;
        // Resolve component indices once and hoist one read guard on the
        // support over the whole write loop (O(1) node lookups, no re-locking).
        let comp_idx: std::collections::HashMap<&str, usize> = sub
            .components
            .iter()
            .enumerate()
            .map(|(i, c)| (c.as_str(), i))
            .collect();
        {
            let support = sub.support.read();
            let ncomp = sub.components.len();
            for ((nid, name), &v) in dofs.iter().zip(values) {
                let ni = *support
                    .node_index()
                    .get(nid)
                    .expect("node just inserted into support");
                let ci = comp_idx[name.as_str()];
                sub.values[ni * ncomp + ci] = v;
            }
        }
        Ok(Self::from_sub(sub))
    }
}

/// Every node of `zones` once, at the first zone holding it: `visit(z, rows)`
/// for each zone in order, `rows` being the rows of `zones[z]` whose node no
/// earlier zone holds, read in place in the support. One bit per node across
/// the zones; a lone zone needs none.
pub(crate) fn first_rows(zones: &[&SubNodeField], mut visit: impl FnMut(usize, Rows<'_>)) {
    if let [zone] = zones {
        let support = zone.support.read();
        visit(0, Rows::All(zone.nodes_with(&support)));
        return;
    }
    let key: Vec<usize> = (0..zones.len()).collect();
    let bound =
        crate::containers::field::point_bound(zones, &key).expect("a nodal zone stands at nodes");
    let mut seen = vec![0u64; bound.div_ceil(64)];
    // One support guard at a time: two zones may share a support.
    for (z, zone) in zones.iter().enumerate() {
        let support = zone.support.read();
        visit(z, Rows::New(zone.nodes_with(&support), &mut seen));
    }
}

/// The rows of one zone that [`first_rows`] hands over: `(row, node)`.
pub(crate) enum Rows<'a> {
    /// Every row: the lone zone.
    All(&'a [NodeId]),
    /// The rows whose node is not posted in the point set yet; each is posted
    /// as it goes — a zone lists each node once.
    New(&'a [NodeId], &'a mut [u64]),
}

impl Rows<'_> {
    /// `f(row, node)` for each row handed over, in row order. The variant is
    /// matched once, not per row.
    pub(crate) fn for_each(self, mut f: impl FnMut(usize, NodeId)) {
        match self {
            Rows::All(ids) => {
                for (row, &p) in ids.iter().enumerate() {
                    f(row, p);
                }
            }
            Rows::New(ids, seen) => {
                for (row, &p) in ids.iter().enumerate() {
                    let (word, bit) = (p.0 as usize / 64, 1u64 << (p.0 % 64));
                    if seen[word] & bit == 0 {
                        seen[word] |= bit;
                        f(row, p);
                    }
                }
            }
        }
    }
}

/// Zero-copy view of a [`NodeField`]'s zones, specialised to node fields
/// (built by [`NodeField::view`]). Reads mirror the aggregate: first zone
/// defining `(node, component)` wins.
///
/// On top of the generic [`FieldView`] zone guards, this holds **one read
/// guard on each zone's support [`SubMesh`]** for the whole lifetime of the
/// view. The guard keeps the support's `NodeId → index` map alive and lets
/// every `(node, component)` lookup hit it in O(1) — no per-access lock, no
/// snapshot copy. A view is short-lived (one operator call), so holding a
/// long shared read lock on the supports is cheaper than repeatedly locking
/// or duplicating the map.
pub(crate) struct NodeFieldView {
    inner: crate::containers::field::FieldView<SubNodeField>,
    /// One shared read guard per zone, aligned with `inner.zones`, over the
    /// zone's support `SubMesh`. Held for the view's lifetime.
    supports: Vec<crate::handle::ReadGuard<SubMesh>>,
}

/// A node view is a [`FieldView`](crate::containers::field::FieldView) plus
/// its support guards: the generic reads (`components`, `resolve_reads`) apply
/// as they are.
impl std::ops::Deref for NodeFieldView {
    type Target = crate::containers::field::FieldView<SubNodeField>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl NodeFieldView {
    /// Build the view: read every zone in place, and open a read guard on
    /// each zone's support so its node-index map can be queried lock-free.
    pub(crate) fn new(field: &NodeField) -> Self {
        let inner = crate::containers::field::Field::view(field);
        let supports = inner.zones.iter().map(|z| z.support.read()).collect();
        Self { inner, supports }
    }

    /// Value at `(node, component)` — first zone wins; errors if absent.
    pub(crate) fn value(&self, nid: NodeId, component: &str) -> Result<f64> {
        self.value_opt(nid, component).ok_or_else(|| {
            PyrucastError::Message(format!(
                "no subfield defines (node {}, component {})",
                nid, component
            ))
        })
    }

    /// Like [`NodeFieldView::value`], `None` when absent. Each zone's node
    /// lookup goes through its support's cached `NodeId → index` map (held
    /// open by `supports`): O(1), where a scan of the rows would dominate
    /// `deformation`.
    pub(crate) fn value_opt(&self, nid: NodeId, component: &str) -> Option<f64> {
        self.inner
            .zones
            .iter()
            .zip(&self.supports)
            .find_map(|(zone, support)| {
                let ni = *support.node_index().get(&nid)?;
                zone.component_value_at(ni, component)
            })
    }

    /// Value at `(node, variable slot)`, the components having been resolved
    /// once by [`resolve_reads`](crate::containers::field::FieldView::resolve_reads).
    ///
    /// Same first-zone-wins rule as [`value_opt`](Self::value_opt), and the same
    /// answer — only the component is found by index instead of by comparing
    /// its name at every DOF.
    pub(crate) fn value_at_slot(
        &self,
        nid: NodeId,
        slot: usize,
        reads: &[Vec<usize>],
    ) -> Option<f64> {
        self.inner
            .zones
            .iter()
            .zip(&self.supports)
            .zip(reads)
            .find_map(|((zone, support), idx)| {
                let ci = *idx.get(slot)?;
                if ci == crate::containers::field::ABSENT_COMPONENT {
                    return None;
                }
                let ni = *support.node_index().get(&nid)?;
                Some(zone.component_value_at_index(ni, ci))
            })
    }

    /// Gather the requested components for `nodes` into `out`, node-major — the
    /// form a per-cell kernel wants.
    ///
    /// One pass per **cell** instead of one lookup per (Gauss point, component,
    /// node): the values of a cell's nodes do not change between its Gauss
    /// points. `reads` comes from
    /// [`resolve_reads`](crate::containers::field::FieldView::resolve_reads), so
    /// no component name is compared here — only the `NodeId` of each node is
    /// looked up, which is the one thing that genuinely varies per cell.
    ///
    /// Each `(node, component)` reads the first zone that holds both, as
    /// [`value_opt`](Self::value_opt) does. The zones are walked from last to
    /// first, each writing over what the later ones wrote. Stopping at the first
    /// zone holding the node would lose a component that only a later zone
    /// carries there: the multiplier of a solve, beside the displacement.
    ///
    /// A `(node, component)` no zone defines reads as **zero**, the house
    /// convention for nodal fields, shared with
    /// [`NodeField::gather`](NodeField::gather) and
    /// [`crate::ops::node_field::restrict`]: a field defined on part of a mesh
    /// is a normal thing, not an error.
    pub(crate) fn gather_cell(&self, nodes: &[NodeId], reads: &[Vec<usize>], out: &mut [f64]) {
        let n = reads.first().map_or(0, |r| r.len());
        out.fill(0.0);
        for (k, &nid) in nodes.iter().enumerate() {
            let zones = self.inner.zones.iter().zip(&self.supports).zip(reads);
            for ((zone, support), idx) in zones.rev() {
                let Some(&ni) = support.node_index().get(&nid) else {
                    continue;
                };
                let stride = zone.components.len();
                for (c, &ci) in idx.iter().enumerate() {
                    if ci != crate::containers::field::ABSENT_COMPONENT {
                        out[k * n + c] = zone.values[ni * stride + ci];
                    }
                }
            }
        }
    }

    /// The zones of this view that hold at least one node of `target`, a POI1
    /// support, among those carrying a component of `reads`, each with the row
    /// of every node of `target` in it: see [`Overlaps`].
    ///
    /// A zone on `target` itself holds its node `t` at its row `t`. Any other
    /// is searched node by node of `target` in its support's `NodeId → row`
    /// map, in parallel, once per support. `target` stands on the `Coords` of
    /// the view: on another one, a node id names another node.
    pub(crate) fn overlaps(&self, target: &Handle<SubMesh>, reads: &[Vec<usize>]) -> Overlaps {
        let guard = target.read();
        // POI1: one node per cell, so the connectivity is the list of rows.
        let nodes = guard.connectivity();
        let sources = self
            .inner
            .zones
            .iter()
            .zip(reads)
            .enumerate()
            .filter(|(_, (_, idx))| idx.iter().any(|&ci| ci != ABSENT_COMPONENT))
            .map(|(z, (zone, _))| (z, zone.support.clone()));
        Overlaps::new(target, sources, |z, _| {
            // The support's guard is the view's: no second lock on it.
            let index = self.supports[z].node_index();
            nodes
                .par_iter()
                .with_min_len(MIN_PARALLEL_LEN)
                .map(|nid| index.get(nid).copied().unwrap_or(ABSENT_ROW))
                .collect()
        })
    }
}

// ─── Unit tests ─────────────────────────────────────────────────────────────

// ─── Archive ────────────────────────────────────────────────────────────────

/// Nothing to rebuild on load: the node list was never in the file to begin
/// with. The support is a sealed POI1 mesh archived alongside, and its
/// connectivity *is* the list, in the order this field indexes its values by.
impl crate::archive::Archivable for SubNodeField {
    const TAG: &'static str = "SubNodeField";
}

impl crate::archive::Archivable for NodeField {
    const TAG: &'static str = "NodeField";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::Node;
    use crate::handle::Handle;

    fn make_poi1_with(n_nodes: usize) -> (Handle<Coords>, Vec<Node>, Handle<SubMesh>) {
        let coords = Handle::new(Coords::new(2).unwrap());
        let nodes: Vec<Node> = (0..n_nodes)
            .map(|i| Node::create_in(coords.clone(), &[i as f64, 0.0]).unwrap())
            .collect();
        let sm_handle = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            for n in &nodes {
                sm.add_cell(&[n.id()]).unwrap();
            }
            Handle::new(sm)
        };
        (coords, nodes, sm_handle)
    }

    #[test]
    fn from_poi1_zero_initialized() {
        let (_cfg, _nodes, sm) = make_poi1_with(3);
        let f = SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap();
        assert_eq!(f.node_count(), 3);
        assert_eq!(f.component_count(), 1);
        for i in 0..3 {
            assert_eq!(f.get(i, 0).unwrap(), 0.0);
        }
    }

    #[test]
    fn from_poi1_rejects_non_poi1() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let sm = Handle::new(SubMesh::new(coords, ElementType::SEG2));
        let err = SubNodeField::from_poi1(&sm, vec!["X".into()]).unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
    }

    #[test]
    fn from_poi1_rejects_empty_components() {
        let (_cfg, _nodes, sm) = make_poi1_with(1);
        let err = SubNodeField::from_poi1(&sm, vec![]).unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
    }

    #[test]
    fn from_poi1_rejects_duplicate_components() {
        let (_cfg, _nodes, sm) = make_poi1_with(1);
        let err = SubNodeField::from_poi1(&sm, vec!["UX".into(), "UX".into()]).unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
    }

    #[test]
    fn shares_support_refcounts() {
        let (coords, nodes, sm) = make_poi1_with(2);
        // Each node has refcount = 2 (Node + SubMesh).
        {
            let c = coords.read();
            assert_eq!(c.refcount(nodes[0].id()), 2);
            assert_eq!(c.refcount(nodes[1].id()), 2);
        }
        let f = SubNodeField::from_poi1(&sm, vec!["P".into()]).unwrap();
        // The field shares the SubMesh handle, so per-node refcounts
        // are unchanged.
        {
            let c = coords.read();
            assert_eq!(c.refcount(nodes[0].id()), 2);
            assert_eq!(c.refcount(nodes[1].id()), 2);
        }
        drop(f);
        {
            let c = coords.read();
            assert_eq!(c.refcount(nodes[0].id()), 2);
            assert_eq!(c.refcount(nodes[1].id()), 2);
        }
    }

    #[test]
    fn get_set_multi_component() {
        let (_cfg, _nodes, sm) = make_poi1_with(2);
        let mut f =
            SubNodeField::from_poi1(&sm, vec!["UX".into(), "UY".into(), "UZ".into()]).unwrap();
        f.set(0, 0, 1.0).unwrap();
        f.set(0, 1, 2.0).unwrap();
        f.set(0, 2, 3.0).unwrap();
        f.set(1, 1, -7.0).unwrap();
        assert_eq!(f.node_values(0).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(f.node_values(1).unwrap(), &[0.0, -7.0, 0.0]);
    }

    #[test]
    fn get_set_by_node_and_component_name() {
        let (_cfg, nodes, sm) = make_poi1_with(2);
        let mut f = SubNodeField::from_poi1(&sm, vec!["T".into(), "P".into()]).unwrap();
        let ci_p = f.component_index("P").unwrap();
        f.set_by_node(nodes[1].id(), ci_p, 42.0).unwrap();
        assert_eq!(f.get_by_node(nodes[1].id(), ci_p).unwrap(), 42.0);
    }

    #[test]
    fn out_of_bounds_errors() {
        let (_cfg, _nodes, sm) = make_poi1_with(2);
        let mut f = SubNodeField::from_poi1(&sm, vec!["X".into()]).unwrap();
        assert!(f.get(5, 0).is_err());
        assert!(f.get(0, 5).is_err());
        assert!(f.set(5, 0, 1.0).is_err());
        assert!(f.node_values(5).is_err());
    }

    #[test]
    fn unknown_node_or_component_errors() {
        let (_cfg, _nodes, sm) = make_poi1_with(1);
        let f = SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap();
        assert!(f.get_by_node(NodeId(999), 0).is_err());
        assert_eq!(f.component_index("missing"), None);
    }

    #[test]
    fn holds_its_nodes_after_node_and_submesh_drop() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let n = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let nid = n.id();
        let sm_handle = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[nid]).unwrap();
            Handle::new(sm)
        };
        let field = SubNodeField::from_poi1(&sm_handle, vec!["T".into()]).unwrap();
        // Drop the Node and the user's SubMesh handle; the field still
        // holds a clone of the SubMesh handle, which keeps the SubMesh
        // alive, which keeps counting the node.
        drop(n);
        drop(sm_handle);
        assert_eq!(coords.read().refcount(nid), 1);
        drop(field);
        assert_eq!(coords.read().refcount(nid), 0);
    }

    #[test]
    fn support_lists_each_zones_support_in_order() {
        let (coords, nodes, sm) = make_poi1_with(3);
        let f = NodeField::from_sub(SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap());
        // A second zone on the same support: the mesh lists it a second time.
        let q = SubNodeField::from_poi1(&sm, vec!["q".into()]).unwrap();
        let mut two = NodeField::empty();
        two.push(f.get(0).unwrap());
        two.push(Handle::new(q));
        let support = two.support();
        assert_eq!(support.len(), 2);
        for (i, zone) in two.iter().enumerate() {
            assert!(support.get(i).unwrap().same_object(&zone.read().support()));
            assert!(support.get(i).unwrap().same_object(&sm));
        }
        // Shared, not rebuilt: no node gained a reference (Node + SubMesh).
        assert_eq!(coords.read().refcount(nodes[0].id()), 2);
    }

    #[test]
    fn debug_and_display() {
        let (_cfg, _nodes, sm) = make_poi1_with(2);
        let f = SubNodeField::from_poi1(&sm, vec!["UX".into(), "UY".into()]).unwrap();
        let d = format!("{:?}", f);
        assert!(d.contains("SubNodeField"));
        assert!(d.contains("UX"));
        let s = format!("{}", f);
        assert!(s.contains("SubNodeField"));
        assert!(s.contains("2 node(s)"));
        assert!(s.contains("2 component(s)"));
        assert!(s.contains("UX, UY"));
    }

    // ── Index ────────────────────────────────────────────────────────────────

    #[test]
    fn index_read_write() {
        let (_cfg, nodes, sm) = make_poi1_with(2);
        let mut f = SubNodeField::from_poi1(&sm, vec!["UX".into(), "UY".into()]).unwrap();
        f[(nodes[0].id(), "UX")] = 7.0;
        f[(nodes[1].id(), "UY")] = -3.0;
        assert_eq!(f[(nodes[0].id(), "UX")], 7.0);
        assert_eq!(f[(nodes[1].id(), "UY")], -3.0);
        assert_eq!(f[(nodes[0].id(), "UY")], 0.0);
    }

    #[test]
    #[should_panic]
    fn index_unknown_node_panics() {
        let (_cfg, _nodes, sm) = make_poi1_with(1);
        let f = SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap();
        let _ = f[(NodeId(999), "T")];
    }

    #[test]
    #[should_panic]
    fn index_unknown_component_panics() {
        let (_cfg, nodes, sm) = make_poi1_with(1);
        let f = SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap();
        let _ = f[(nodes[0].id(), "X")];
    }

    // ── Idiomatic access ────────────────────────────────────────────────────

    #[test]
    fn value_and_set_value() {
        let (_cfg, nodes, sm) = make_poi1_with(2);
        let mut f = SubNodeField::from_poi1(&sm, vec!["UX".into(), "UY".into()]).unwrap();
        f.set_value(nodes[0].id(), "UY", 3.5).unwrap();
        assert_eq!(f.value(nodes[0].id(), "UY").unwrap(), 3.5);
        assert_eq!(f.value(nodes[1].id(), "UX").unwrap(), 0.0);
        assert!(f.value(NodeId(999), "UX").is_err());
        assert!(f.value(nodes[0].id(), "UZ").is_err());
        assert!(f.set_value(NodeId(999), "UX", 1.0).is_err());
        assert!(f.set_value(nodes[0].id(), "UZ", 1.0).is_err());
    }

    #[test]
    fn dump_renders_value_table_and_debug_is_bounded() {
        use crate::dump::{Dump, DumpOptions};
        let (_cfg, nodes, sm) = make_poi1_with(2);
        let mut f = SubNodeField::from_poi1(&sm, vec!["UX".into(), "UY".into()]).unwrap();
        f.set_value(nodes[0].id(), "UX", 1.25).unwrap();

        let dumped = f.render(&DumpOptions::default());
        assert!(
            dumped.contains("UX") && dumped.contains("UY"),
            "headers:\n{dumped}"
        );
        assert!(
            dumped.contains("1.250"),
            "value at default precision:\n{dumped}"
        );
        assert_eq!(
            dumped.lines().count(),
            5,
            "summary + support + header + 2 rows:\n{dumped}"
        );

        // Debug must stay bounded: structure, never the value buffer.
        let dbg = format!("{f:?}");
        assert!(dbg.contains("node_count"), "{dbg}");
        assert!(!dbg.contains("1.25"), "Debug must not leak values: {dbg}");
    }

    // ── NodeField (aggregate) ─────────────────────────────────────────────────

    /// Two TRI3 zones sharing an interface edge (nodes n1, n2).
    fn make_two_zone_mesh() -> (Handle<Coords>, Vec<Node>, Mesh) {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n0 = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let n1 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let n2 = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let n3 = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();
        let mut mesh = Mesh::empty();
        let sm_a = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
            sm.add_cell(&[n0.id(), n1.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        let sm_b = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
            sm.add_cell(&[n1.id(), n3.id(), n2.id()]).unwrap();
            Handle::new(sm)
        };
        mesh.add_sub(sm_a).unwrap();
        mesh.add_sub(sm_b).unwrap();
        (coords, vec![n0, n1, n2, n3], mesh)
    }

    /// One POI1 zone per list of `nodes` indices.
    fn poi1_zones(nodes: &[Node], zones: &[&[usize]]) -> Mesh {
        let mut mesh = Mesh::empty();
        for zone in zones {
            let held: Vec<Node> = zone.iter().map(|&i| nodes[i].clone()).collect();
            mesh.add_sub(Handle::new(SubMesh::poi1_from_nodes(&held).unwrap()))
                .unwrap();
        }
        mesh
    }

    fn nodes_on_a_line(coords: &Handle<Coords>, n: usize) -> Vec<Node> {
        (0..n)
            .map(|i| Node::create_in(coords.clone(), &[i as f64]).unwrap())
            .collect()
    }

    #[test]
    fn node_ids_lists_each_node_once_in_first_seen_order() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let n = nodes_on_a_line(&coords, 4);
        // Zones neither in node order nor disjoint.
        let mesh = poi1_zones(&n, &[&[2, 0], &[0, 1], &[1, 3]]);
        let f = NodeField::new(&mesh, vec!["T".into()]).unwrap();
        let expected: Vec<NodeId> = [2, 0, 1, 3].iter().map(|&i| n[i].id()).collect();
        assert_eq!(f.node_ids(), expected);
        assert_eq!(f.node_count(), 4);
    }

    #[test]
    fn node_ids_of_a_small_field_on_a_large_coords() {
        // Four rows against a thousand nodes: the point set is sized by the
        // largest node held — here the last one of the `Coords`.
        let coords = Handle::new(Coords::new(1).unwrap());
        let n = nodes_on_a_line(&coords, 1000);
        let mesh = poi1_zones(&n, &[&[998, 999], &[999, 3]]);
        let f = NodeField::new(&mesh, vec!["T".into()]).unwrap();
        assert_eq!(f.node_ids(), vec![n[998].id(), n[999].id(), n[3].id()]);
        assert_eq!(f.node_count(), 3);
    }

    #[test]
    fn node_ids_counts_once_a_node_two_zones_of_one_support_hold() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let n = nodes_on_a_line(&coords, 2);
        let support = Handle::new(SubMesh::poi1_from_nodes(&n).unwrap());
        let mut f =
            NodeField::from_sub(SubNodeField::from_poi1(&support, vec!["ux".into()]).unwrap());
        f.add_sub(Handle::new(
            SubNodeField::from_poi1(&support, vec!["uy".into()]).unwrap(),
        ))
        .unwrap();
        assert_eq!(f.node_ids(), vec![n[0].id(), n[1].id()]);
        assert_eq!(f.node_count(), 2);
    }

    #[test]
    fn a_poi1_listing_a_node_twice_is_no_support_but_its_companion_is() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let n = nodes_on_a_line(&coords, 2);
        // [a, a, b]: `b` sits at row 2 but ranks 1 among the distinct nodes.
        let held = [n[0].clone(), n[0].clone(), n[1].clone()];
        let repeated = Handle::new(SubMesh::poi1_from_nodes(&held).unwrap());
        // Taken as a support as it is, the zone is refused, and left unsealed.
        let err = SubNodeField::from_poi1(&repeated, vec!["T".into()]).unwrap_err();
        assert!(
            err.to_string().contains("3 cell(s) but 2 distinct node(s)"),
            "{err}"
        );
        assert!(!repeated.read().is_sealed());

        // A field *on* the zone lands on its POI1 companion, as on any zone:
        // one row per distinct node, `b` at row 1 — the zone stays unsealed.
        let mesh = Mesh::from_zone(repeated.clone());
        let field = NodeField::new(&mesh, vec!["T".into()]).unwrap();
        let zone = field.get(0).unwrap();
        assert!(zone
            .read()
            .support()
            .same_object(&SubMesh::to_poi1(&repeated)));
        assert!(!zone.read().support().same_object(&repeated));
        assert!(!repeated.read().is_sealed());
        zone.write().set_value(n[1].id(), "T", 7.0).unwrap();
        assert_eq!(zone.read().node_count(), 2);
        assert_eq!(zone.read().get(1, 0).unwrap(), 7.0);
    }

    #[test]
    fn nf_new_one_sub_per_submesh() {
        let (_cfg, nodes, mesh) = make_two_zone_mesh();
        let f = NodeField::new(&mesh, vec!["T".into()]).unwrap();
        assert_eq!(f.len(), 2);
        // 4 distinct nodes; interface nodes n1, n2 stored in both subs.
        assert_eq!(f.node_count(), 4);
        assert_eq!(f.get(0).unwrap().read().node_count(), 3);
        assert_eq!(f.get(1).unwrap().read().node_count(), 3);
        // Zero-initialized everywhere.
        assert_eq!(f.value(nodes[1].id(), "T").unwrap(), 0.0);
    }

    #[test]
    fn nf_with_per_zone_components() {
        let (_cfg, nodes, mesh) = make_two_zone_mesh();
        let f = NodeField::with_components_per_submesh(
            &mesh,
            &[vec!["T".into()], vec!["UX".into(), "UY".into()]],
        )
        .unwrap();
        use crate::containers::field::Field;
        assert_eq!(Field::components(&f), vec!["T", "UX", "UY"]);
        // T exists on zone 0 only: defined at n0, absent at n3.
        assert_eq!(f.value(nodes[0].id(), "T").unwrap(), 0.0);
        assert!(f.value(nodes[3].id(), "T").is_err());
        assert_eq!(f.value_opt(nodes[3].id(), "T"), None);
    }

    #[test]
    fn nf_with_rejects_mismatched_length() {
        let (_cfg, _nodes, mesh) = make_two_zone_mesh();
        assert!(NodeField::with_components_per_submesh(&mesh, &[vec!["T".into()]]).is_err());
    }

    #[test]
    fn nf_value_first_sub_wins() {
        let (_cfg, nodes, mesh) = make_two_zone_mesh();
        let f = NodeField::new(&mesh, vec!["T".into()]).unwrap();
        let interface = nodes[1].id();
        // Diverging interface values: reads pick sub 0, check() errors.
        f.get(0)
            .unwrap()
            .write()
            .set_value(interface, "T", 1.0)
            .unwrap();
        f.get(1)
            .unwrap()
            .write()
            .set_value(interface, "T", 2.0)
            .unwrap();
        assert_eq!(f.value(interface, "T").unwrap(), 1.0);
        assert!(f.check().is_err());
        // Re-aligned values: check() passes.
        f.get(1)
            .unwrap()
            .write()
            .set_value(interface, "T", 1.0)
            .unwrap();
        f.check().unwrap();
    }

    #[test]
    fn nf_values_at_preserves_order_and_errors_on_absent() {
        let (_cfg, nodes, mesh) = make_two_zone_mesh();
        let f = NodeField::new(&mesh, vec!["T".into()]).unwrap();
        {
            // n0 and n2 both live in zone 0 (the TRI3 n0-n1-n2).
            let mut z0 = f.get(0).unwrap().write();
            z0.set_value(nodes[0].id(), "T", 10.0).unwrap();
            z0.set_value(nodes[2].id(), "T", 30.0).unwrap();
        }
        // Same order as asked, duplicates kept.
        let ids = [nodes[2].id(), nodes[0].id(), nodes[2].id()];
        assert_eq!(f.values_at(&ids, "T").unwrap(), vec![30.0, 10.0, 30.0]);
        // Empty query → empty result.
        assert_eq!(f.values_at(&[], "T").unwrap(), Vec::<f64>::new());
        // Unknown component → error (mirrors `value`).
        assert!(f.values_at(&[nodes[0].id()], "P").is_err());
    }

    #[test]
    fn check_compares_a_component_between_the_zones_carrying_it() {
        // One node in three zones: A carries `ux`, B `uy`, C both. The first
        // zone holding the node lacks `uy`: B and C are still compared on it.
        let coords = Handle::new(Coords::new(1).unwrap());
        let n = nodes_on_a_line(&coords, 1);
        let zone = |names: &[&str], values: &[f64]| {
            let support = Handle::new(SubMesh::poi1_from_nodes(&n).unwrap());
            let names = names.iter().map(|s| s.to_string()).collect();
            let mut z = SubNodeField::from_poi1(&support, names).unwrap();
            for (c, &v) in values.iter().enumerate() {
                z.set(0, c, v).unwrap();
            }
            Handle::new(z)
        };
        let mut f = NodeField::empty();
        f.add_sub(zone(&["ux"], &[1.0])).unwrap();
        f.add_sub(zone(&["uy"], &[2.0])).unwrap();
        f.add_sub(zone(&["ux", "uy"], &[1.0, 3.0])).unwrap();
        let err = f.check().unwrap_err().to_string();
        assert!(err.contains("component uy: 2 \u{2260} 3"), "{err}");
        // C agreeing with B: coherent.
        f.get(2).unwrap().write().set(0, 1, 2.0).unwrap();
        f.check().unwrap();
        // C disagreeing with A on `ux`.
        f.get(2).unwrap().write().set(0, 0, 5.0).unwrap();
        let err = f.check().unwrap_err().to_string();
        assert!(err.contains("component ux: 1 \u{2260} 5"), "{err}");
    }

    #[test]
    fn nf_check_ok_on_disjoint_components() {
        let (_cfg, _nodes, mesh) = make_two_zone_mesh();
        // Same interface nodes, but disjoint components: no duplicate pair.
        let f =
            NodeField::with_components_per_submesh(&mesh, &[vec!["T".into()], vec!["P".into()]])
                .unwrap();
        f.check().unwrap();
    }

    #[test]
    fn nf_add_is_structural_merge() {
        let (_cfg, _nodes, mesh) = make_two_zone_mesh();
        let a = NodeField::from_submesh(&mesh.get(0).unwrap(), vec!["T".into()]).unwrap();
        let b = NodeField::from_submesh(&mesh.get(1).unwrap(), vec!["P".into()]).unwrap();
        let c = a.union(&b).unwrap();
        assert_eq!(c.len(), 2);
        // Sub-handles are shared, not copied.
        assert!(c.get(0).unwrap().same_object(&a.get(0).unwrap()));
    }

    #[test]
    fn nf_union_with_a_zone_fuses_like_the_union_of_fields() {
        // The operand is a zone rather than a field: same support, `T` on both
        // sides. Equal values fuse, different ones are refused.
        let (_cfg, nodes, sm) = make_poi1_with(1);
        let zone = |names: &[&str], values: &[f64]| {
            let names = names.iter().map(|s| s.to_string()).collect();
            Handle::new(SubNodeField::from_values(&sm, names, values.to_vec()).unwrap())
        };
        let t = zone(&["T"], &[1.0]);
        let mut f = NodeField::empty();
        f.add_sub(t.clone()).unwrap();

        let same = zone(&["T", "q"], &[1.0, 2.0]);
        for u in [
            f.union_sub(&same),
            f.union_sub_first(&same),
            NodeField::union_subs(&t, &same),
        ] {
            let u = u.unwrap();
            assert_eq!(u.len(), 1);
            assert_eq!(u.value(nodes[0].id(), "T").unwrap(), 1.0);
            assert_eq!(u.value(nodes[0].id(), "q").unwrap(), 2.0);
        }

        let other = zone(&["T"], &[5.0]);
        assert!(f.union_sub(&other).is_err());
        assert!(NodeField::union_subs(&t, &other).is_err());
    }

    #[test]
    fn nf_check_push_rejects_mismatched_cfg() {
        let (_cfg, _nodes, mesh) = make_two_zone_mesh();
        let mut f = NodeField::new(&mesh, vec!["T".into()]).unwrap();
        let cfg2 = Handle::new(Coords::new(1).unwrap());
        let n = Node::create_in(cfg2.clone(), &[0.0]).unwrap();
        let sm = {
            let mut sm = SubMesh::new(cfg2, ElementType::POI1);
            sm.add_cell(&[n.id()]).unwrap();
            Handle::new(sm)
        };
        let alien = Handle::new(SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap());
        assert!(f.add_sub(alien).is_err());
    }

    #[test]
    fn nf_from_support_poi1_shares_handle() {
        let (_cfg, _nodes, sm) = make_poi1_with(2);
        let f = NodeField::from_submesh(&sm, vec!["T".into()]).unwrap();
        let support = f.get(0).unwrap().read().support();
        assert!(support.same_object(&sm));
    }

    #[test]
    fn nf_new_rejects_empty_mesh_or_components() {
        let (_cfg, _nodes, mesh) = make_two_zone_mesh();
        assert!(NodeField::new(&Mesh::empty(), vec!["T".into()]).is_err());
        assert!(NodeField::new(&mesh, vec![]).is_err());
        assert!(NodeField::new(&mesh, vec!["T".into(), "T".into()]).is_err());
    }

    // ── Scalars on a component ────────────────────────────────────────────────

    #[test]
    fn component_scalar_ops() {
        let (_cfg, _nodes, sm) = make_poi1_with(2);
        let mut f = SubNodeField::from_poi1(&sm, vec!["UX".into(), "UY".into()]).unwrap();
        f.set(0, 0, 10.0).unwrap();
        f.set(1, 0, 20.0).unwrap();
        let f = f.add_to_component("UX", 5.0).unwrap();
        assert_eq!(f.get(0, 0).unwrap(), 15.0);
        assert_eq!(f.get(1, 0).unwrap(), 25.0);
        assert_eq!(f.get(0, 1).unwrap(), 0.0); // UY unchanged
        let f = f.sub_to_component("UX", 3.0).unwrap();
        assert_eq!(f.get(0, 0).unwrap(), 12.0);
        let f = f.mul_to_component("UX", 2.0).unwrap();
        assert_eq!(f.get(0, 0).unwrap(), 24.0);
        let f = f.div_to_component("UX", 4.0).unwrap();
        assert_eq!(f.get(0, 0).unwrap(), 6.0);
    }

    #[test]
    fn div_to_component_zero_errors() {
        let (_cfg, _nodes, sm) = make_poi1_with(1);
        let f = SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap();
        assert!(f.div_to_component("T", 0.0).is_err());
    }

    #[test]
    fn component_scalar_unknown_component_errors() {
        let (_cfg, _nodes, sm) = make_poi1_with(1);
        let f = SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap();
        assert!(f.add_to_component("X", 1.0).is_err());
        assert!(f.sub_to_component("X", 1.0).is_err());
        assert!(f.mul_to_component("X", 1.0).is_err());
        assert!(f.div_to_component("X", 1.0).is_err());
    }

    // ── Clone ────────────────────────────────────────────────────────────────

    #[test]
    fn clone_is_independent() {
        let (coords, nodes, sm) = make_poi1_with(2);
        let mut f = SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap();
        f.set(0, 0, 42.0).unwrap();
        let g = f.clone();
        // Both fields share the same SubMesh handle, so per-node
        // refcounts in the Coords stay at 2 (Node + SubMesh).
        assert_eq!(coords.read().refcount(nodes[0].id()), 2);
        // Mutation of f does not affect g (values are independent).
        f.set(0, 0, 99.0).unwrap();
        assert_eq!(g.get(0, 0).unwrap(), 42.0);
        drop(g);
        assert_eq!(coords.read().refcount(nodes[0].id()), 2);
    }

    // ── +,-,*,/ operators with f64 ──────────────────────────────────────────

    #[test]
    fn operator_add_f64() {
        let (_cfg, _nodes, sm) = make_poi1_with(2);
        let mut f = SubNodeField::from_poi1(&sm, vec!["UX".into(), "UY".into()]).unwrap();
        f.set(0, 0, 1.0).unwrap();
        f.set(1, 1, 3.0).unwrap();
        let g = &f + 10.0;
        assert_eq!(g.get(0, 0).unwrap(), 11.0);
        assert_eq!(g.get(1, 1).unwrap(), 13.0);
        assert_eq!(g.get(0, 1).unwrap(), 10.0); // 0.0 + 10.0
                                                // f is still usable (reference version was used)
        assert_eq!(f.get(0, 0).unwrap(), 1.0);
    }

    #[test]
    fn operator_sub_mul_div_f64() {
        let (_cfg, _nodes, sm) = make_poi1_with(1);
        let mut f = SubNodeField::from_poi1(&sm, vec!["T".into()]).unwrap();
        f.set(0, 0, 12.0).unwrap();
        assert_eq!((f.clone() - 2.0).get(0, 0).unwrap(), 10.0);
        assert_eq!((f.clone() * 3.0).get(0, 0).unwrap(), 36.0);
        assert_eq!((f * 4.0 / 2.0).get(0, 0).unwrap(), 24.0);
    }

    // ── Support: the field carries no node ──────────────────────────────────

    /// Two triangles sharing an edge, in a one-zone mesh.
    fn two_triangles() -> (Handle<Coords>, Vec<Node>, Handle<SubMesh>) {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
            .iter()
            .map(|p| Node::create_in(coords.clone(), p).unwrap())
            .collect();
        let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
        sm.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
        (coords, n, Handle::new(sm))
    }

    #[test]
    fn a_field_seals_the_companion_not_the_mesh() {
        let (_coords, n, zone) = two_triangles();

        let f = SubNodeField::from_support(&zone, vec!["T".into()]).unwrap();
        assert!(
            !zone.read().is_sealed(),
            "le champ ne scelle pas le maillage donné en argument"
        );
        assert!(f.support().read().is_sealed(), "c'est le compagnon POI1");
        assert_eq!(f.node_count(), 3);

        // A second field on the same zone falls back on the same support.
        let g = SubNodeField::from_support(&zone, vec!["q".into()]).unwrap();
        assert!(Handle::same_object(&f.support(), &g.support()));
        assert!(f.same_support(&g));

        // The identifiers are read in the support, not copied over.
        let support = f.support();
        let support = support.read();
        assert_eq!(f.nodes_with(&support), &[n[0].id(), n[1].id(), n[2].id()]);
    }

    #[test]
    fn growing_the_mesh_moves_later_fields_to_another_support() {
        let (_coords, n, zone) = two_triangles();

        let mut avant = SubNodeField::from_support(&zone, vec!["T".into()]).unwrap();
        avant.set_value(n[0].id(), "T", 20.0).unwrap();

        // The mesh not being sealed, it can still grow.
        zone.write()
            .add_cell(&[n[1].id(), n[3].id(), n[2].id()])
            .unwrap();
        let apres = SubNodeField::from_support(&zone, vec!["T".into()]).unwrap();

        // A fresh support: the two fields no longer match…
        assert!(!avant.same_support(&apres));
        assert_eq!(apres.node_count(), 4);
        assert!((&avant + &apres).is_err());

        // …but the old one is not invalidated: it lives on the old companion.
        assert_eq!(avant.node_count(), 3);
        assert_eq!(avant.value(n[0].id(), "T").unwrap(), 20.0);
        assert!(avant.value(n[3].id(), "T").is_err());
    }
}
