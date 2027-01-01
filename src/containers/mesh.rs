//! Mesh — collection of homogeneous submeshes (one element type per
//! submesh).
//!
//! Hierarchy:
//!
//! - [`SubMesh`] — every cell of a single [`ElementType`]. Stores the
//!   connectivity flat (`Vec<NodeId>`, length `cell_count * nodes_per_cell`).
//!   RAII referencing: `add_cell` increments the node refcounts in the
//!   `Coords`; the `SubMesh`'s `Drop` decrements every referenced
//!   node.
//! - [`Mesh`] — aggregate of SubMeshes attached to the same `Coords`.
//!
//! The POI1 case is deliberately degenerate: a POI1 submesh is exactly a
//! list of nodes.
//!
//! # Example
//!
//! ```
//! use pyrucast::coords::Coords;
//! use pyrucast::atoms::ElementType;
//! use pyrucast::containers::mesh::SubMesh;
//! use pyrucast::atoms::Node;
//! use pyrucast::handle::Handle;
//!
//! let coords = Handle::new(Coords::new(2).unwrap());
//! let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
//! let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
//! let c = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();
//!
//! let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
//! sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
//! assert_eq!(sm.cell_count(), 1);
//!
//! // The SubMesh holds refs on the 3 nodes, in addition to the `Node`s.
//! assert_eq!(coords.read().refcount(a.id()), 2);
//! drop(sm);  // decrements the referenced nodes
//! assert_eq!(coords.read().refcount(a.id()), 1);
//! ```

use crate::aggregate::Aggregate;
use crate::atoms::{Cell, CellIter, ElementType, Node, NodeId, RgbColor};
use crate::containers::field::ABSENT_ROW;
use crate::coords::Coords;
use crate::error::{PyrucastError, Result};
use crate::handle::Handle;
use crate::parallel::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::OnceLock;

// ─── SubMesh ────────────────────────────────────────────────────────────────

/// Submesh: every cell of a single [`ElementType`].
///
/// The connectivity is stored flat; each cell occupies
/// `element_type.nodes_per_cell()` contiguous entries.
///
/// A [`RgbColor`] is attached as the **face colour** used by the
/// visualization layer (`viz` feature); it has no effect on numerics and
/// defaults to a light blue.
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
/// // A homogeneous zone: one element type, one frame, a flat connectivity.
/// // It freezes as soon as a consumer captures it.
/// assert_eq!(sm.element_type(), ElementType::TRI3);
/// assert_eq!(sm.cell_count(), 1);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize)]
pub struct SubMesh {
    element_type: ElementType,
    coords: Handle<Coords>,
    /// Flat connectivity: cell `i` occupies `[i*npc, (i+1)*npc)`.
    connectivity: Vec<NodeId>,
    /// Face colour used by the viz layer.
    face_color: RgbColor,
    /// Once **sealed**, the connectivity is frozen: [`SubMesh::add_cell`] and
    /// [`SubMesh::add_cell_taking`] refuse to run. A submesh is sealed the
    /// first time a non-mesh consumer (finite-element space, field, matrix, …)
    /// captures its handle, so those consumers can never be left referencing
    /// stale cells. The seal is permanent for the object's lifetime.
    sealed: bool,
    /// Lazily-built `NodeId → index` map over the **distinct** nodes of the
    /// connectivity, in first-appearance order. Consumers that need a node
    /// lookup (node fields, …) read it in place while holding their read
    /// guard on this submesh — no copy — so the O(n) build is paid once and
    /// mutualised across every field on this support. Not serialized — it is
    /// derived from `connectivity` and rebuilt on demand after a reload.
    /// Dropped by every connectivity mutation (see `invalidate_caches`), so it
    /// can never go stale.
    #[serde(skip)]
    node_index: OnceLock<HashMap<NodeId, usize>>,
    /// Lazily-built **canonical POI1 companion**: the POI1 zone of this
    /// submesh's distinct nodes, materialised once and shared. Every consumer
    /// that projects this submesh to its nodes ([`SubMesh::to_poi1`]) gets the
    /// *same* handle, so their node fields pair under
    /// [`same_support`](crate::containers::field::SubField::same_support) — a
    /// stiffness block's support, a `restrict` onto this mesh, and a
    /// `divergence`/`flux` output over it all land on one handle and combine
    /// directly. Serialized once built: its content follows from
    /// `connectivity`, but not the object the fields stand on. Dropped by every
    /// connectivity mutation (see `invalidate_caches`): the companion answers
    /// for **one** state of this submesh, and the fields already sitting on it
    /// keep it alive on their own — they stay valid, on that earlier companion.
    #[serde(with = "companion_serde")]
    poi1_companion: OnceLock<Handle<SubMesh>>,
}

/// The POI1 companion travels as an `Option`: the object the zone's fields
/// stand on, when it has been built.
mod companion_serde {
    use super::{Handle, OnceLock, SubMesh};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(
        companion: &OnceLock<Handle<SubMesh>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        companion.get().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<OnceLock<Handle<SubMesh>>, D::Error> {
        let companion: Option<Handle<SubMesh>> = Option::deserialize(d)?;
        Ok(companion.map_or_else(OnceLock::new, OnceLock::from))
    }
}

impl SubMesh {
    /// Create an empty submesh for the given element type, attached to `coords`.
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
    /// // A zone is **homogeneous**: a single element type, a single frame.
    /// let mut z = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// z.add_cell(&[n[0].id(), n[1].id()])?;
    /// assert_eq!(z.cell_count(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn new(coords: Handle<Coords>, element_type: ElementType) -> Self {
        Self {
            element_type,
            coords,
            connectivity: Vec::new(),
            face_color: RgbColor::default(),
            sealed: false,
            node_index: OnceLock::new(),
            poi1_companion: OnceLock::new(),
        }
    }

    /// Build a submesh from a **whole flat connectivity** at once: cell `i`
    /// occupies `connectivity[i*npc..(i+1)*npc]`, so its length must be a
    /// multiple of the element type's node count.
    ///
    /// The buffer is **moved in, not copied**: an operator lays out the
    /// connectivity it is going to produce and hands the vector over, so the
    /// only pass over it is the one that validates and increfs its nodes.
    ///
    /// The bulk twin of [`add_cell`](SubMesh::add_cell), and the seam every
    /// operator that produces a big mesh should sit on. `add_cell` takes the
    /// `Coords` write lock and drops the derived caches **once per cell**;
    /// on a million cells that, not the connectivity itself, is the cost. Here
    /// the nodes are validated and increfed in a single locked pass — one unit
    /// per occurrence, as always — and the caches are simply never built.
    ///
    /// Nothing is increfed unless every id names a live node, so a rejected
    /// call leaves the `Coords` exactly as it was.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// // Two triangles laid down in one go, flat connectivity.
    /// let ids: Vec<_> = n.iter().map(|x| x.id()).collect();
    /// let sm = SubMesh::from_connectivity(
    ///     coords.clone(),
    ///     ElementType::TRI3,
    ///     vec![ids[0], ids[1], ids[2], ids[1], ids[3], ids[2]],
    /// )?;
    /// assert_eq!(sm.cell_count(), 2);
    /// // One unit per occurrence: node 2 serves twice, plus its `Node`.
    /// assert_eq!(coords.read().refcount(ids[2]), 3);
    /// // A length that does not divide evenly by the element type is refused.
    /// assert!(SubMesh::from_connectivity(coords.clone(), ElementType::TRI3, vec![ids[0]]).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn from_connectivity(
        coords: Handle<Coords>,
        element_type: ElementType,
        connectivity: Vec<NodeId>,
    ) -> Result<Self> {
        let npc = element_type.nodes_per_cell();
        if npc == 0 || !connectivity.len().is_multiple_of(npc) {
            return Err(PyrucastError::Message(format!(
                "from_connectivity({element_type}): {} node(s) is not a multiple of {npc}",
                connectivity.len()
            )));
        }
        coords.write().incref_all(&connectivity)?;
        Ok(Self {
            element_type,
            coords,
            connectivity,
            face_color: RgbColor::default(),
            sealed: false,
            node_index: OnceLock::new(),
            poi1_companion: OnceLock::new(),
        })
    }

    /// Wrap a connectivity whose nodes were created **already counted**
    /// ([`Coords::add_counted_nodes`](crate::coords::Coords::add_counted_nodes)):
    /// the units this submesh holds were handed out at creation, so there is
    /// no `incref_all` pass and nothing left to check — the importer built the
    /// ids itself, a whole number of cells of live nodes.
    pub(crate) fn from_counted_connectivity(
        coords: Handle<Coords>,
        element_type: ElementType,
        connectivity: Vec<NodeId>,
    ) -> Self {
        debug_assert!(connectivity
            .len()
            .is_multiple_of(element_type.nodes_per_cell().max(1)));
        Self {
            element_type,
            coords,
            connectivity,
            face_color: RgbColor::default(),
            sealed: false,
            node_index: OnceLock::new(),
            poi1_companion: OnceLock::new(),
        }
    }

    /// Whether this submesh is sealed (connectivity frozen).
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
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// let mesh = Mesh::from_submesh(sm);
    /// assert!(!mesh.get(0)?.read().is_sealed());
    /// // The first consumer other than a mesh seals the zone.
    /// let _fes = FiniteElementSpace::lagrange1(&mesh)?;
    /// assert!(mesh.get(0)?.read().is_sealed());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn is_sealed(&self) -> bool {
        self.sealed
    }

    /// `NodeId → index` map over the **distinct** nodes of the connectivity,
    /// in first-appearance order — on a POI1 support, the row of a
    /// [`SubNodeField`](crate::containers::node_field::SubNodeField), which
    /// refuses a support whose map is shorter than its cells. Built once and
    /// cached; callers keep their read guard on this submesh while using the
    /// returned reference — no copy.
    ///
    /// The map is derived from `connectivity`, and every mutator drops it, so
    /// it can never go stale. (It is queried through a sealed support in
    /// practice — a field's, which can no longer move at all.)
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
    /// // `NodeId → rank`, over the **distinct** nodes, in order of first
    /// // appearance: that is what gives the fields their addressing.
    /// assert_eq!(sm.node_index()[&n[1].id()], 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn node_index(&self) -> &HashMap<NodeId, usize> {
        self.node_index.get_or_init(|| {
            let mut map = HashMap::with_capacity(self.connectivity.len());
            for &nid in &self.connectivity {
                let next = map.len();
                map.entry(nid).or_insert(next);
            }
            map
        })
    }

    /// Refuse a support that cannot number one row per node: not a POI1, or a
    /// POI1 that lists a node twice. A field and a matrix block address a
    /// node through [`node_index`](Self::node_index), which ranks the
    /// **distinct** nodes; on a repeated node that rank parts from the cell
    /// position the rows follow. `who` names the consumer in the message.
    pub(crate) fn check_node_support(&self, who: &str) -> Result<()> {
        if self.element_type != ElementType::POI1 {
            return Err(PyrucastError::Message(format!(
                "{who} requires a POI1 SubMesh, got {}",
                self.element_type
            )));
        }
        let distinct = self.node_index().len();
        if distinct != self.cell_count() {
            return Err(PyrucastError::Message(format!(
                "{who}: the POI1 support lists {} cell(s) but {distinct} distinct \
                 node(s) — it holds one row per node; take the distinct nodes \
                 with `to_poi1`",
                self.cell_count()
            )));
        }
        Ok(())
    }

    /// Drop the caches derived from the connectivity — the `NodeId → index`
    /// map and the POI1 companion. Called by every mutator, right after the
    /// connectivity moves.
    ///
    /// Dropping the companion handle does **not** invalidate the node fields
    /// built on it: they hold it themselves, so it stays alive, sealed, with
    /// its node refcounts. They are simply defined on the companion of the
    /// submesh as it was; the next [`SubMesh::to_poi1`] materialises a fresh
    /// companion for the new state, and
    /// [`restrict`](fn@crate::ops::node_field::restrict) carries a field from
    /// one to the other.
    fn invalidate_caches(&mut self) {
        self.node_index = OnceLock::new();
        self.poi1_companion = OnceLock::new();
    }

    /// Seal `zone`, freezing its connectivity for good: after this,
    /// [`SubMesh::add_cell`] / [`SubMesh::add_cell_taking`] return
    /// [`PyrucastError::MeshSealed`]. Idempotent; returns the same handle
    /// (cloned) for chaining at a constructor's capture site.
    ///
    /// This is the seam every non-mesh consumer goes through when it captures a
    /// [`SubMesh`] handle (finite-element space, node field, matrix support, …):
    /// from that point on the submesh can no longer grow, so the consumer's
    /// cell-indexed view can never go stale. A bare [`Mesh`] holding the
    /// submesh does **not** seal it (a mesh may keep growing until consumed).
    ///
    /// **It takes the handle, not `&mut self`, to choose its lock.** An
    /// already-sealed zone costs only a read lock. A
    /// [`restrict`](fn@crate::ops::node_field::restrict) onto a mesh can land on
    /// the very support a source field already sits on (the shared POI1
    /// companion), so `from_poi1` may seal a support while the caller still
    /// holds a *read* guard on it (a field `view`): a read lock coexists with
    /// that reader, where a write lock would deadlock against it. Taking a
    /// write lock while a **write** guard on the same slot is held is still a
    /// deadlock (the slot lock is not reentrant — see [`crate::handle`]); only
    /// the sealed-read case is relaxed.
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
    /// # let mesh = Mesh::from_submesh(sm);
    /// let zone = mesh.get(0)?;
    /// assert!(!zone.read().is_sealed());
    /// SubMesh::seal(&zone);
    /// assert!(zone.read().is_sealed());
    /// // The connectivity is frozen, for good.
    /// assert!(zone.write().add_cell(&[n[0].id(), n[1].id(), n[2].id()]).is_err());
    /// // Idempotent, and without a write the second time: the read guard below
    /// // coexists, where a write lock would deadlock.
    /// let reader = zone.read();
    /// SubMesh::seal(&zone);
    /// assert!(reader.is_sealed());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn seal(zone: &Handle<SubMesh>) -> Handle<SubMesh> {
        if zone.read().is_sealed() {
            return zone.clone();
        }
        zone.write().mark_sealed();
        zone.clone()
    }

    /// Set the seal flag. Private: sealing goes through [`SubMesh::seal`],
    /// which takes the write lock only while the flag is not set yet.
    fn mark_sealed(&mut self) {
        self.sealed = true;
    }

    /// Face colour used when this submesh is drawn (no numerical effect).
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
    /// # use pyrucast::atoms::RgbColor;
    /// // A display colour, with no numerical effect.
    /// sm.set_face_color(RgbColor::new(220, 60, 60));
    /// assert_eq!(sm.face_color().r, 220);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn face_color(&self) -> RgbColor {
        self.face_color
    }

    /// Replace the face colour used when this submesh is drawn.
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
    /// # use pyrucast::atoms::RgbColor;
    /// let red = RgbColor::new(220, 60, 60);
    /// sm.set_face_color(red);
    /// assert_eq!(sm.face_color(), red);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_face_color(&mut self, color: RgbColor) {
        self.face_color = color;
    }

    /// Add a cell. The length of `nodes` must equal
    /// `element_type.nodes_per_cell()`, and each node must belong to the
    /// `Coords`; each node is increfed. On increment failure
    /// (unknown id), the increfs already performed for this
    /// cell are rolled back.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// // Shortcut of the single-zone case: adds into the one zone.
    /// assert_eq!(mesh.cell_count(), 1);
    /// ```
    pub fn add_cell(&mut self, nodes: &[NodeId]) -> Result<usize> {
        if self.sealed {
            return Err(PyrucastError::MeshSealed);
        }
        let npc = self.element_type.nodes_per_cell();
        if nodes.len() != npc {
            return Err(PyrucastError::Message(format!(
                "add_cell({}): expected {} nodes, got {}",
                self.element_type,
                npc,
                nodes.len()
            )));
        }
        {
            let mut c = self.coords.write();
            for (acquired, &n) in nodes.iter().enumerate() {
                if let Err(e) = c.incref(n) {
                    // Roll back the increfs already done for this cell.
                    for &m in &nodes[..acquired] {
                        let _ = c.decref(m);
                    }
                    return Err(e);
                }
            }
        }
        let idx = self.connectivity.len() / npc;
        self.connectivity.extend_from_slice(nodes);
        // After the `Coords` guard above is released: dropping the previous
        // companion decrefs its nodes, which takes that same lock.
        self.invalidate_caches();
        Ok(idx)
    }

    /// Add a cell whose nodes are **already owned** by the caller (one
    /// refcount unit per node). The SubMesh adopts those units without
    /// increfing further; its `Drop` will decref as usual, which
    /// balances the donation.
    ///
    /// Typical use: a freshly created node (`Coords::add_node`
    /// returns refcount = 1) is handed directly to a POI1 SubMesh which
    /// then becomes its sole owner.
    ///
    /// The caller is responsible for the ownership claim; this method
    /// only checks that the cell length matches the element type and
    /// that the nodes are alive at the moment of the call.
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
    /// // The variant that **takes** ownership instead of acquiring it: for a
    /// // freshly created node, whose counter is already 1.
    /// let id = coords.write().add_node(&[2.0, 2.0])?;
    /// let mut poi = SubMesh::new(coords.clone(), ElementType::POI1);
    /// poi.add_cell_taking(&[id])?;
    /// assert_eq!(poi.cell_count(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn add_cell_taking(&mut self, nodes: &[NodeId]) -> Result<usize> {
        if self.sealed {
            return Err(PyrucastError::MeshSealed);
        }
        let npc = self.element_type.nodes_per_cell();
        if nodes.len() != npc {
            return Err(PyrucastError::Message(format!(
                "add_cell_taking({}): expected {} nodes, got {}",
                self.element_type,
                npc,
                nodes.len()
            )));
        }
        {
            let c = self.coords.read();
            for &n in nodes {
                if !c.contains(n) {
                    return Err(PyrucastError::Message(format!(
                        "add_cell_taking: unknown node {}",
                        n
                    )));
                }
            }
        }
        let idx = self.connectivity.len() / npc;
        self.connectivity.extend_from_slice(nodes);
        self.invalidate_caches();
        Ok(idx)
    }

    /// Deep-copy this submesh into a **fresh, unsealed** one: same element
    /// type, same `Coords`, same connectivity (each referenced node increfed
    /// anew) and same face colour — but never inheriting the seal.
    ///
    /// This is the escape hatch for the seal: once a consumer has frozen a
    /// submesh, `duplicate()` hands back an independent copy you can keep
    /// editing with [`SubMesh::add_cell`]. The two share the same `Coords`
    /// (nodes are not cloned, only their refcounts bumped).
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
    /// // The way out of the seal: an independent copy, never sealed, sharing
    /// // the **same** nodes (only their counters go up).
    /// let zone = SubMesh::seal(&Handle::new(sm));
    /// let mut copy = zone.read().duplicate()?;
    /// assert!(!copy.is_sealed());
    /// copy.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// assert_eq!(copy.cell_count(), 2);
    /// assert_eq!(zone.read().cell_count(), 1); // the original did not move
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn duplicate(&self) -> Result<SubMesh> {
        // One locked pass for the whole connectivity, increfs included.
        let mut copy = SubMesh::from_connectivity(
            self.coords.clone(),
            self.element_type,
            self.connectivity.clone(),
        )?;
        copy.face_color = self.face_color;
        Ok(copy)
    }

    /// Rename this submesh's nodes **in place**, through `map`.
    ///
    /// Every node id that `map` mentions is replaced by its image wherever it
    /// appears in the connectivity; ids absent from the map (and images equal
    /// to their key) are left alone. Returns the number of rewritten slots.
    ///
    /// This is a **renaming**, not an edit of the mesh structure: the element
    /// type, the number of cells and the cell order are untouched, so every
    /// index a caller holds on this submesh (cell numbers, and therefore the
    /// element fields keyed on them) stays valid. That is what makes an
    /// in-place rewrite defensible on a container that otherwise only ever
    /// grows — it is the seam [`merge_nodes(…, in_place = true)`](fn@crate::ops::mesh::merge_nodes)
    /// welds shared meshes through.
    ///
    /// Refcounts follow the rename: each rewritten slot increfs its new node
    /// and decrefs the old one (the connectivity owns one unit per
    /// *occurrence*). Nothing is written unless every incref succeeds, so a
    /// dead or invalid image leaves the submesh exactly as it was. The lazily
    /// built caches ([`node_index`](SubMesh::node_index),
    /// [`to_poi1`](SubMesh::to_poi1)'s companion) are derived from the
    /// connectivity and are therefore dropped.
    ///
    /// Refuses with [`PyrucastError::MeshSealed`] on a **sealed** submesh: a
    /// consumer (finite-element space, field, matrix, contact) has captured it,
    /// and its node numbering must not move under it. Use
    /// [`duplicate`](SubMesh::duplicate) to get an editable copy.
    ///
    /// Node **positions** are never touched — this only rewrites which node a
    /// cell refers to.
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
    /// # use std::collections::HashMap;
    /// // Rewriting **which node** a cell refers to — the positions do not
    /// // move. Refused on a sealed zone: its numbering is held.
    /// let other = Node::create_in(coords.clone(), &[5.0, 5.0])?;
    /// let map = HashMap::from([(n[2].id(), other.id())]);
    /// assert_eq!(sm.remap_nodes(&map)?, 1);
    /// let zone = SubMesh::seal(&Handle::new(sm));
    /// assert!(zone.write().remap_nodes(&map).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn remap_nodes(&mut self, map: &HashMap<NodeId, NodeId>) -> Result<usize> {
        self.remap_with(|old| map.get(&old).copied().unwrap_or(old))
    }

    /// The rename [`merge_nodes`](fn@crate::ops::mesh::merge_nodes) welds
    /// with: the same contract as [`remap_nodes`](SubMesh::remap_nodes), read
    /// off a **dense table** indexed by `NodeId.0` (`table[i] == i` for a node
    /// that stays) instead of a `HashMap`. On a ten-million-cell weld the map
    /// alone is the cost — `NodeId` is already an index into the `Coords`.
    ///
    /// The table must cover the whole `Coords` this submesh sits in; indexing
    /// it is the caller's contract, as it is for
    /// [`Coords::position_alive`](crate::coords::Coords).
    pub(crate) fn remap_nodes_dense(&mut self, table: &[u32]) -> Result<usize> {
        self.remap_with(|old| NodeId(table[old.0 as usize]))
    }

    /// The shared body of the two renames: rewrite every slot whose image
    /// differs from it, moving one refcount unit per rewritten slot.
    ///
    /// One `Coords` lock for the whole submesh, and no list of changes built
    /// on the side: the images are validated first, inside that same lock, so
    /// the increments that follow cannot fail and the run stays
    /// all-or-nothing without a rollback path.
    fn remap_with(&mut self, image: impl Fn(NodeId) -> NodeId) -> Result<usize> {
        if self.sealed {
            return Err(PyrucastError::MeshSealed);
        }

        let mut rewritten = 0;
        {
            let mut c = self.coords.write();
            // Nothing is written until every image is known to exist.
            for &old in &self.connectivity {
                let new = image(old);
                if new != old && !c.contains(new) {
                    return Err(PyrucastError::Message(format!(
                        "remap_nodes: unknown node {}",
                        new.0
                    )));
                }
            }
            for slot in &mut self.connectivity {
                let new = image(*slot);
                if new != *slot {
                    c.incref(new)?;
                    c.decref(*slot)?;
                    *slot = new;
                    rewritten += 1;
                }
            }
        }

        if rewritten > 0 {
            // Both caches are derived from the connectivity that just moved.
            self.invalidate_caches();
        }
        Ok(rewritten)
    }

    /// Element type of the submesh.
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
    /// assert_eq!(sm.element_type(), ElementType::TRI3);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn element_type(&self) -> ElementType {
        self.element_type
    }

    /// Number of cells in the submesh.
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
    /// assert_eq!(sm.cell_count(), 1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn cell_count(&self) -> usize {
        self.connectivity.len() / self.element_type.nodes_per_cell()
    }

    /// Flat connectivity buffer (all cells concatenated): cell `i` occupies
    /// `[i * npc, (i + 1) * npc)`, in pyrucast's (VTK) local node order.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// let ids: Vec<_> = n.iter().map(|x| x.id()).collect();
    /// let sm = SubMesh::from_connectivity(
    ///     coords.clone(), ElementType::TRI3, vec![ids[0], ids[1], ids[2], ids[1], ids[3], ids[2]])?;
    /// // Two triangles, three ids each, back to back.
    /// assert_eq!(sm.connectivity().len(), 6);
    /// assert_eq!(sm.connectivity()[3..], [ids[1], ids[3], ids[2]]);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn connectivity(&self) -> &[NodeId] {
        &self.connectivity
    }

    /// Handle to the owning `Coords` (internal clone).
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
    /// # use pyrucast::handle::Handle as H;
    /// assert!(H::same_object(&sm.coords(), &coords)); // shared, not copied
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn coords(&self) -> Handle<Coords> {
        self.coords.clone()
    }

    /// Where each of these cells lies in `other`, a zone of the same element type
    /// on the same `Coords`: the rank of the same cell — the same nodes in the
    /// same order — or [`ABSENT_ROW`]. A cell `other` lists twice is found at its
    /// first place. Searched in parallel, through a table of the cells of `other`.
    pub(crate) fn cells_in(&self, other: &SubMesh) -> Vec<usize> {
        let npc = self.element_type.nodes_per_cell();
        // From the last cell to the first: the first one stays in the table.
        let table: HashMap<&[NodeId], usize> = other
            .connectivity
            .chunks_exact(npc)
            .enumerate()
            .rev()
            .map(|(i, cell)| (cell, i))
            .collect();
        self.connectivity
            .par_chunks_exact(npc)
            .with_min_len((MIN_PARALLEL_LEN / npc).max(1))
            .map(|cell| table.get(cell).copied().unwrap_or(ABSENT_ROW))
            .collect()
    }

    /// Build a POI1 submesh with **one cell per [`Node`]**, in the given
    /// order. The [`Coords`] is taken from the nodes themselves
    /// (every [`Node`] carries its own — project convention). Errors if
    /// `nodes` is empty (no Coords to attach to), or if they do not all
    /// belong to the same `Coords`.
    ///
    /// Lower-level form when you already hold the ids and the coords:
    /// [`SubMesh::poi1_from_node_ids`]. The canonical, parent-level form is
    /// the operator
    /// [`ops::mesh::poi1_from_nodes`](crate::ops::mesh::poi1_from_nodes()).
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
    /// // A POI1 zone: one cell per node, in the given order. The
    /// // canonical form is the `ops::mesh::poi1_from_nodes` operator.
    /// let poi1 = SubMesh::poi1_from_nodes(&n)?;
    /// assert_eq!(poi1.cell_count(), 3);
    /// assert!(SubMesh::poi1_from_nodes(&[]).is_err()); // no frame to attach to
    /// // Every node must come from the same `Coords`.
    /// let elsewhere = Node::create_in(Handle::new(Coords::new(2)?), &[5.0, 5.0])?;
    /// assert!(SubMesh::poi1_from_nodes(&[n[0].clone(), elsewhere]).is_err());
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn poi1_from_nodes(nodes: &[Node]) -> Result<SubMesh> {
        let coords = nodes
            .first()
            .ok_or_else(|| {
                PyrucastError::Message("SubMesh::poi1_from_nodes: nodes must not be empty".into())
            })?
            .coords();
        let ids = nodes
            .iter()
            .map(|n| n.id_in(&coords))
            .collect::<Result<Vec<NodeId>>>()?;
        SubMesh::poi1_from_node_ids(coords, &ids)
    }

    /// Build a POI1 submesh with **one cell per node id** in `nodes`, in the
    /// given order. Each node is increfed; on failure the partial submesh's
    /// `Drop` rolls back the increfs already done. The caller is responsible
    /// for any de-duplication (see [`SubMesh::to_poi1`] for the deduped
    /// variant) and supplies the owning `coords` explicitly. When you have
    /// [`Node`] objects, prefer [`SubMesh::poi1_from_nodes`].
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
    /// // The low form when one already holds the identifiers and the frame.
    /// let ids: Vec<_> = n.iter().map(|x| x.id()).collect();
    /// let cloud = SubMesh::poi1_from_node_ids(coords.clone(), &ids)?;
    /// assert_eq!(cloud.element_type(), ElementType::POI1);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn poi1_from_node_ids(coords: Handle<Coords>, nodes: &[NodeId]) -> Result<SubMesh> {
        // One POI1 cell per id, so the id list *is* the connectivity — and it
        // costs one lock, not one per node: this is the path every model
        // construction takes through `to_poi1`.
        SubMesh::from_connectivity(coords, ElementType::POI1, nodes.to_vec())
    }

    /// The POI1 companion of `zone`: the POI1 zone of its nodes, each **once**,
    /// in order of first appearance.
    ///
    /// - A POI1 zone that lists each node once **is** its own companion: the
    ///   same handle comes back, so whatever is built on the companion pairs
    ///   with the zone the caller holds.
    /// - Any other zone — a SEG2, a HEX8, or a POI1 that repeats a node — gets
    ///   its companion built once and **cached** on it: every later call
    ///   returns the same handle, until a mutation of `zone` drops the cache
    ///   (see `invalidate_caches`). That companion is sealed: node fields index
    ///   their rows by it.
    ///
    /// Everything that projects a zone to its nodes goes through here, so it
    /// all pairs under
    /// [`same_support`](crate::containers::field::SubField::same_support): a
    /// stiffness block's support, a node field on the zone, a [`restrict`](fn@crate::ops::node_field::restrict)
    /// onto it, a `divergence`/`flux`/`internal_forces` output over it. They
    /// share one handle and combine directly by
    /// the field operators — what lets `solve(K, f) - restrict(g, mesh)` and
    /// `&K * &restrict(f, mesh)` line up.
    ///
    /// **An associated function taking the handle**, not a method: the first
    /// case returns `zone` itself, which `&self` — the content behind the lock —
    /// cannot. [`crate::ops::mesh::to_poi1()`] applies it zone by zone.
    ///
    /// ```
    /// # use pyrucast::atoms::ElementType;
    /// # use pyrucast::containers::mesh::SubMesh;
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(1)?);
    /// # let a = coords.write().add_node(&[0.0])?;
    /// # let b = coords.write().add_node(&[1.0])?;
    /// # let c = coords.write().add_node(&[2.0])?;
    /// // A POI1 zone listing each node once is its own companion.
    /// let points = Handle::new(SubMesh::poi1_from_node_ids(coords.clone(), &[a, b, c])?);
    /// assert!(SubMesh::to_poi1(&points).same_object(&points));
    ///
    /// // One that repeats a node gets a companion of its distinct nodes, cached.
    /// let repeated = Handle::new(SubMesh::poi1_from_node_ids(coords.clone(), &[a, a, b])?);
    /// let distinct = SubMesh::to_poi1(&repeated);
    /// assert!(!distinct.same_object(&repeated));
    /// assert_eq!(distinct.read().connectivity(), &[a, b]);
    /// assert!(SubMesh::to_poi1(&repeated).same_object(&distinct));
    ///
    /// // So does any other zone: the two SEG2 cells a-b and b-c hold a, b, c.
    /// let line = SubMesh::from_connectivity(coords.clone(), ElementType::SEG2, vec![a, b, b, c])?;
    /// let line = Handle::new(line);
    /// let nodes = SubMesh::to_poi1(&line);
    /// assert_eq!(nodes.read().connectivity(), &[a, b, c]);
    /// assert!(SubMesh::to_poi1(&line).same_object(&nodes));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn to_poi1(zone: &Handle<SubMesh>) -> Handle<SubMesh> {
        let sm = zone.read();
        if sm.element_type == ElementType::POI1 && sm.node_index().len() == sm.cell_count() {
            return zone.clone();
        }
        if let Some(h) = sm.poi1_companion.get() {
            return h.clone();
        }
        // De-duplicate in **order of first appearance**. The membership test goes
        // through a hash set, not a linear scan of `seen`: this runs on every
        // zone a model or a field stands on, and a `Vec::contains` would make it quadratic.
        let mut seen: Vec<NodeId> = Vec::with_capacity(sm.connectivity.len());
        let mut known: HashSet<NodeId> = HashSet::with_capacity(sm.connectivity.len());
        for &nid in &sm.connectivity {
            if known.insert(nid) {
                seen.push(nid);
            }
        }
        // Build (write-locks `Coords`) and seal the companion. `zone` is behind
        // our read guard, an object distinct from the companion and from the
        // `Coords`. `seen` is **handed over**, not lent: it is already the
        // companion's connectivity, one POI1 cell per id — whole cells of live
        // nodes, since `zone` holds a reference on each, so nothing can refuse it.
        let handle = Handle::new(
            SubMesh::from_connectivity(sm.coords.clone(), ElementType::POI1, seen)
                .expect("whole POI1 cells of live nodes: the zone holds them"),
        );
        SubMesh::seal(&handle);
        // Memoize. On a race the loser drops its build and everyone reads the
        // winner's companion. Mutating `zone` later drops the cached one, so
        // what is cached always answers for the current connectivity.
        let _ = sm.poi1_companion.set(handle);
        sm.poi1_companion
            .get()
            .expect("populated on this path")
            .clone()
    }

    /// Visualize this submesh.
    ///
    /// - `view = None` ⇒ [`crate::viz::View::default`] (isometric).
    /// - `save = None` ⇒ open an interactive window (requires feature
    ///   `viz-interactive`).
    /// - `save = Some(path)` ⇒ write an image file; the format is inferred
    ///   from the extension (`.png`, `.svg`, or `.svgz` for the same SVG
    ///   gzipped — around a tenth of the bytes on disk).
    ///
    /// Every supported element type is rendered: POI1 as dots, SEG2 as
    /// segments, TRI3 / QUA4 as filled polygons, and TET4 / HEX8 as their
    /// outer skin (boundary faces) under the painter's algorithm.
    #[cfg(feature = "viz")]
    pub fn plot(&self, view: crate::viz::View, save: Option<&std::path::Path>) -> Result<()> {
        self.plot_styled(view, save, crate::viz::MeshStyle::default(), None)
    }

    /// Like [`SubMesh::plot`] but choosing the [`crate::viz::MeshStyle`]:
    /// `Surface` (opaque skin) or `Wireframe` (all edges, see-through).
    /// `title`, if given, names the interactive window and is drawn as a
    /// caption at the bottom of a saved PNG/SVG.
    #[cfg(feature = "viz")]
    pub fn plot_styled(
        &self,
        view: crate::viz::View,
        save: Option<&std::path::Path>,
        style: crate::viz::MeshStyle,
        title: Option<&str>,
    ) -> Result<()> {
        crate::viz::render_submesh_styled(self, view, save, style, title)
    }
}

impl Drop for SubMesh {
    fn drop(&mut self) {
        // One lock acquisition for all decrefs.
        let mut c = self.coords.write();
        for &n in &self.connectivity {
            let _ = c.decref(n);
        }
    }
}

impl fmt::Debug for SubMesh {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Bounded structure only — the per-cell connectivity lives in `dump()`.
        f.debug_struct("SubMesh")
            .field("element_type", &self.element_type)
            .field("coords", &self.coords)
            .field("cell_count", &self.cell_count())
            .field("face_color", &self.face_color)
            .field("sealed", &self.sealed)
            .finish()
    }
}

impl fmt::Display for SubMesh {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SubMesh<{}>: {} cell(s)",
            self.element_type,
            self.cell_count()
        )
    }
}

impl crate::dump::Dump for SubMesh {
    fn render(&self, opts: &crate::dump::DumpOptions) -> String {
        use crate::dump::table;
        let npc = self.element_type.nodes_per_cell();
        let mut headers = vec!["cell".to_string()];
        headers.extend((0..npc).map(|i| format!("n{i}")));
        let rows: Vec<Vec<String>> = if npc > 0 {
            self.connectivity
                .chunks(npc)
                .enumerate()
                .map(|(i, chunk)| {
                    let mut row = vec![i.to_string()];
                    row.extend(chunk.iter().map(|nid| nid.to_string()));
                    row
                })
                .collect()
        } else {
            Vec::new()
        };
        // The metadata `Display` does not say, before the content: without it
        // the "content" level would tell **less** than the "structure" level
        // (`CONVENTIONS.md` § "Three display levels"). `sealed` in
        // particular explains why an `add_cell` will fail.
        format!(
            "{self}\n  coords: {}, face_color: {:?}, sealed: {}\n{}",
            self.coords,
            self.face_color,
            self.sealed,
            table(&headers, &rows, opts)
        )
    }
}

// ─── Mesh ───────────────────────────────────────────────────────────────────

/// Mesh: aggregate of submeshes, all on the **same** `Coords`. Each submesh
/// carries its own `Handle<Coords>` and the mesh holds none of its own: it
/// reads it off its first submesh, and refuses a submesh from another
/// `Coords` ("mismatched Coords").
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
/// # let whole = Mesh::from_submesh(sm);
/// // The aggregate of zones: each homogeneous, the whole not being so. That
/// // is what lets a mesh mix triangles and quadrangles without anything
/// // downstream having to care.
/// assert_eq!(whole.len(), 1);
/// assert_eq!(whole.cell_count(), 1);
/// assert_eq!(whole.element_types()?, vec![ElementType::TRI3]);
/// # Ok::<(), pyrucast::PyrucastError>(())
/// ```
#[derive(Serialize, Deserialize, Default)]
pub struct Mesh {
    subs: Vec<Handle<SubMesh>>,
}

crate::impl_aggregate!(Mesh, SubMesh, submesh, "submesh(es)", {
    fn display_extra(&self) -> Option<String> {
        Some(format!(", {} cell(s) total", self.cell_count()))
    }
    fn check_push(&self, h: &Handle<SubMesh>) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        crate::coords::ensure_same_coords(&self.coords()?, &h.read().coords())
    }
});

crate::impl_aggregate_dump!(Mesh);

// ─── Building POI1 point meshes by union ─────────────────────────────────────
//
// `node.union(node)` and (unitary POI1) `mesh.union_node(node)` both yield a
// fresh unitary POI1 `Mesh` — a points mesh grown one node at a time. Exposed
// to Python as `node | node` and `mesh | node` (the same `|` as the
// aggregates' union). See also [`SubMesh::poi1_from_nodes`].

impl Node {
    /// `node.union(other)` → a unitary POI1 [`Mesh`] over both nodes.
    /// Python: `node | node`.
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
    /// # let whole = Mesh::from_submesh(sm);
    /// // The same `|` as the aggregates', applied to two nodes: a one-zone
    /// // POI1 mesh, which one then grows node by node.
    /// let two = n[0].union(&n[1])?;
    /// assert_eq!(two.cell_count(), 2);
    /// assert_eq!(two.element_types()?, vec![ElementType::POI1]);
    /// assert_eq!(two.union_node(&n[2])?.cell_count(), 3);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn union(&self, other: &Node) -> Result<Mesh> {
        let sm = SubMesh::poi1_from_nodes(&[self.clone(), other.clone()])?;
        Ok(Mesh::from_submesh(sm))
    }
}

impl Mesh {
    /// `mesh.union_node(node)` → a unitary POI1 [`Mesh`] holding this mesh's
    /// points plus `node`. Errors unless `self` is **unitary and POI1**
    /// (exactly one POI1 submesh), and unless `node` belongs to the mesh's
    /// `Coords`. Python: `mesh | node`.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// // The left operand must be a **one-zone POI1 mesh**: this is a union
    /// // of points, not the addition of a point to an arbitrary mesh.
    /// let poi1 = pyrucast::ops::mesh::poi1_from_nodes(&[n[0].clone()]).unwrap();
    /// let two_points = poi1.union_node(&n[1]).unwrap();
    /// assert_eq!(two_points.cell_count(), 2);
    /// ```
    pub fn union_node(&self, node: &Node) -> Result<Mesh> {
        let sub = self.unit()?;
        let (et, coords, mut ids) = {
            let s = sub.read();
            (s.element_type(), s.coords(), s.connectivity().to_vec())
        };
        if et != ElementType::POI1 {
            return Err(PyrucastError::Message(
                "Mesh | Node: expected a unitary POI1 mesh".into(),
            ));
        }
        ids.push(node.id_in(&coords)?);
        Ok(Mesh::from_submesh(SubMesh::poi1_from_node_ids(
            coords, &ids,
        )?))
    }
}

impl Mesh {
    /// Total cells in the mesh (sum across submeshes).
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// assert_eq!(mesh.cell_count(), 1); // all zones together
    /// ```
    pub fn cell_count(&self) -> usize {
        let mut total = 0usize;
        for sm in self {
            total += sm.read().cell_count();
        }
        total
    }

    /// Handle to the `Coords` of the first submesh.
    ///
    /// Returns an error if the mesh has no submeshes.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # use pyrucast::handle::Handle as H;
    /// // The mesh does not carry the `Coords`: it finds it through its zones.
    /// assert!(H::same_object(&mesh.coords().unwrap(), &coords));
    /// ```
    pub fn coords(&self) -> Result<Handle<Coords>> {
        let sm = self
            .items()
            .first()
            .ok_or_else(|| PyrucastError::Message("coords: mesh has no submeshes".into()))?;
        Ok(sm.read().coords())
    }

    /// Refuse a mesh listing one zone twice, for an operator `op` that finds
    /// the boundary by counting the cells around each edge or facet: a zone
    /// given twice puts every edge under two cells, and the boundary would come
    /// out empty without a word. Zones are compared by identity.
    pub(crate) fn check_zones_once(&self, op: &str) -> Result<()> {
        match crate::aggregate::repeated_sub(self) {
            Some((first, i)) => Err(PyrucastError::Message(format!(
                "{op}: zones {first} and {i} are the same zone — each of its cells \
                 would count twice and nothing would be left on the boundary; take \
                 each zone once with `mesh.deduplicate()`"
            ))),
            None => Ok(()),
        }
    }

    /// Create a mesh wrapping a single `SubMesh`. Config-free at the Mesh
    /// level: the submesh already carries its `Coords` (a Mesh is a
    /// pure aggregate of submeshes). The submesh is moved into a new handle.
    ///
    /// ```
    /// # use pyrucast::atoms::ElementType;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # use pyrucast::aggregate::Aggregate;
    /// // The shortcut of the single-zone case.
    /// let mesh = Mesh::from_submesh(SubMesh::new(coords, ElementType::TRI3));
    /// assert_eq!(mesh.len(), 1);
    /// ```
    pub fn from_submesh(sub: SubMesh) -> Self {
        Self::from_zone(Handle::new(sub))
    }

    /// The mesh of the single zone `zone`: the handle is shared, nothing is
    /// copied. [`Mesh::from_submesh`] takes a zone of its own instead.
    ///
    /// ```
    /// # use pyrucast::atoms::ElementType;
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # use pyrucast::aggregate::Aggregate;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// let zone = Handle::new(SubMesh::new(coords, ElementType::TRI3));
    /// let mesh = Mesh::from_zone(zone.clone());
    /// assert!(mesh.get(0).unwrap().same_object(&zone));
    /// ```
    pub fn from_zone(zone: Handle<SubMesh>) -> Self {
        Self { subs: vec![zone] }
    }

    /// The mesh of `zones`: the handles are shared, nothing is copied. The
    /// zones come from one valid mesh, so they go together.
    pub(crate) fn from_zones(zones: Vec<Handle<SubMesh>>) -> Self {
        Self { subs: zones }
    }

    /// Deep-copy the whole mesh: every submesh is [`SubMesh::duplicate`]d
    /// into a fresh, unsealed submesh under a new handle. The copy is fully
    /// editable even when the source's submeshes have been sealed by their
    /// consumers; nodes are shared (same `Coords`), only their refcounts grow.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # use pyrucast::containers::finite_element_space::FiniteElementSpace;
    /// FiniteElementSpace::lagrange1(&mesh).unwrap(); // seals the zone
    /// let mut copy = mesh.duplicate().unwrap(); // fresh, editable
    /// copy.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// assert_eq!(copy.cell_count(), 2);
    /// ```
    pub fn duplicate(&self) -> Result<Mesh> {
        let mut copy = Self::default();
        for sm in self {
            let dup = sm.read().duplicate()?;
            copy.subs.push(Handle::new(dup));
        }
        Ok(copy)
    }

    /// Paint **every** submesh with the same face colour, and hand the mesh
    /// back so the call chains — `mesh::circle(…)?.set_face_color(red)`.
    ///
    /// What comes back holds the very **same** zones (the same handles), not
    /// copies of them: it *is* this mesh, and the two are interchangeable.
    /// The colour is viz metadata — [`SubMesh::set_face_color`] on each zone —
    /// so a **sealed** mesh takes it without complaint; the seal freezes the
    /// connectivity, not the way it is drawn.
    ///
    /// ```
    /// # use pyrucast::aggregate::Aggregate;
    /// # use pyrucast::atoms::{ElementType, Node, RgbColor};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// # let seg = { let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
    /// #     sm.add_cell(&[n[0].id(), n[1].id()]).unwrap(); Handle::new(sm) };
    /// # mesh.add_sub(seg).unwrap();
    /// // One colour for every zone, without a loop — and the mesh comes back,
    /// // to chain on.
    /// let red = RgbColor::new(220, 60, 60);
    /// assert_eq!(mesh.set_face_color(red).cell_count(), 2);
    /// assert!(mesh.iter().all(|z| z.read().face_color() == red));
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn set_face_color(&self, color: RgbColor) -> Mesh {
        let mut same = Self::default();
        for sub in self {
            sub.write().set_face_color(color);
            same.subs.push(sub.clone());
        }
        same
    }

    /// Add a cell directly when the mesh has exactly one submesh.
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
    /// # let whole = Mesh::from_submesh(sm);
    /// // The shortcut of the **single-zone** case: it adds into the one zone,
    /// // and refuses as soon as there are several — the ambiguity would be
    /// // silent.
    /// let mut m = whole;
    /// m.add_cell(&[n[0].id(), n[1].id(), n[2].id()])?;
    /// assert_eq!(m.cell_count(), 2);
    /// # Ok::<(), pyrucast::PyrucastError>(())
    /// ```
    pub fn add_cell(&mut self, nodes: &[NodeId]) -> Result<usize> {
        if self.len() != 1 {
            return Err(PyrucastError::Message(
                "add_cell: mesh must have exactly one submesh".into(),
            ));
        }
        self.subs[0].write().add_cell(nodes)
    }

    /// Element type of each submesh, in order.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// assert_eq!(mesh.element_types().unwrap(), vec![ElementType::TRI3]);
    /// ```
    pub fn element_types(&self) -> Result<Vec<ElementType>> {
        self.iter().map(|sm| Ok(sm.read().element_type())).collect()
    }

    /// Cell count of each submesh, in order.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// assert_eq!(mesh.cell_counts().unwrap(), vec![1]); // one entry per zone
    /// ```
    pub fn cell_counts(&self) -> Result<Vec<usize>> {
        self.iter().map(|sm| Ok(sm.read().cell_count())).collect()
    }

    /// The mesh node closest (Euclidean distance) to `point`.
    ///
    /// `point` must have the mesh `Coords` spatial dimension. Only nodes
    /// actually referenced by a cell are considered; ties are broken by the
    /// smaller `NodeId`, so the result does not depend on iteration order.
    ///
    /// The natural way to pick a node to pin a boundary condition on, or to
    /// read a result at, when you know roughly *where* it is but not its id.
    ///
    /// Errors if the mesh has no submeshes, references no nodes, or if
    /// `point`'s length does not match the coordinate dimension.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// // The node nearest to an arbitrary point, Euclidean distance.
    /// let nearest = mesh.nearest_node(&[0.9, 0.1]).unwrap();
    /// assert_eq!(nearest.position().unwrap(), vec![1.0, 0.0]);
    /// ```
    pub fn nearest_node(&self, point: &[f64]) -> Result<Node> {
        let coords_handle = self.coords()?;

        // Gather the unique node ids the mesh references, across all submeshes.
        let mut seen: HashSet<NodeId> = HashSet::new();
        for sm in self {
            let s = sm.read();
            for &nid in s.connectivity() {
                seen.insert(nid);
            }
        }

        let best = {
            let c = coords_handle.read();
            if point.len() != c.dim() as usize {
                return Err(PyrucastError::Message(format!(
                    "nearest_node: point has {} coordinates, mesh is {}-D",
                    point.len(),
                    c.dim()
                )));
            }
            let mut best: Option<(NodeId, f64)> = None;
            for &nid in &seen {
                let x = c.position(nid)?;
                let d2: f64 = x.iter().zip(point).map(|(a, b)| (a - b) * (a - b)).sum();
                // Strictly-less keeps the first (smallest id) on a tie, but `seen`
                // is a set with no stable order, so compare ids explicitly.
                match best {
                    Some((bid, bd2)) if bd2 < d2 || (bd2 == d2 && bid.0 <= nid.0) => {}
                    _ => best = Some((nid, d2)),
                }
            }
            best
        };

        let (nid, _) = best.ok_or_else(|| {
            PyrucastError::Message("nearest_node: mesh references no nodes".into())
        })?;
        Node::acquire(coords_handle, nid)
    }

    /// Node at position `node_idx` in cell `cell_idx` of submesh `submesh_idx`.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// let a = mesh.node(0, 0, 0).unwrap(); // zone 0, cell 0, node 0
    /// assert_eq!(a.position().unwrap(), vec![0.0, 0.0]);
    /// ```
    pub fn node(&self, submesh_idx: usize, cell_idx: usize, node_idx: usize) -> Result<Node> {
        let sm = self.get(submesh_idx)?;
        let (nid, coords) = {
            let s = sm.read();
            let npc = s.element_type.nodes_per_cell();
            let n = s.cell_count();
            if cell_idx >= n {
                return Err(PyrucastError::Message(format!(
                    "node: cell index {} ≥ cell_count {}",
                    cell_idx, n
                )));
            }
            let nid = s
                .connectivity()
                .get(cell_idx * npc + node_idx)
                .copied()
                .ok_or_else(|| {
                    PyrucastError::Message(format!(
                        "node: node index {} ≥ nodes_per_cell {}",
                        node_idx, npc
                    ))
                })?;
            (nid, s.coords())
        };
        Node::acquire(coords, nid)
    }

    /// Return a `Cell` view on cell `cell_idx` of submesh `submesh_idx`.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// let c = mesh.cell(0, 0).unwrap();
    /// assert_eq!(c.nodes_per_cell(), 3);
    /// ```
    pub fn cell(&self, submesh_idx: usize, cell_idx: usize) -> Result<Cell> {
        let sm = self.get(submesh_idx)?;
        Cell::new(sm, cell_idx)
    }

    /// Iterator over every cell of submesh `submesh_idx`.
    ///
    /// ```
    /// # use pyrucast::atoms::{ElementType, Node};
    /// # use pyrucast::containers::mesh::{Mesh, SubMesh};
    /// # use pyrucast::coords::Coords;
    /// # use pyrucast::handle::Handle;
    /// # let coords = Handle::new(Coords::new(2).unwrap());
    /// # let n: Vec<Node> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    /// #     .iter().map(|p| Node::create_in(coords.clone(), p).unwrap()).collect();
    /// # let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
    /// # mesh.add_cell(&[n[0].id(), n[1].id(), n[2].id()]).unwrap();
    /// assert_eq!(mesh.cells(0).unwrap().count(), 1);
    /// ```
    pub fn cells(&self, submesh_idx: usize) -> Result<CellIter> {
        let sm = self.get(submesh_idx)?;
        let end = sm.read().cell_count();
        Ok(CellIter::new(sm, end))
    }

    /// Visualize this mesh — every submesh is drawn, each in its own
    /// [`SubMesh::face_color`]. See [`SubMesh::plot`] for the meaning of
    /// `view` and `save` and the supported element types.
    #[cfg(feature = "viz")]
    pub fn plot(&self, view: crate::viz::View, save: Option<&std::path::Path>) -> Result<()> {
        self.plot_styled(view, save, crate::viz::MeshStyle::default(), None)
    }

    /// Like [`Mesh::plot`] but choosing the [`crate::viz::MeshStyle`]:
    /// `Surface` (opaque skin) or `Wireframe` (all edges, see-through).
    /// Each submesh is drawn in its own `face_color`. `title`, if given,
    /// names the interactive window and is drawn as a caption at the bottom
    /// of a saved PNG/SVG.
    #[cfg(feature = "viz")]
    pub fn plot_styled(
        &self,
        view: crate::viz::View,
        save: Option<&std::path::Path>,
        style: crate::viz::MeshStyle,
        title: Option<&str>,
    ) -> Result<()> {
        crate::viz::render_mesh_styled(self, view, save, style, title)
    }

    /// Visualize this mesh coloured by a field component — a
    /// [`crate::containers::node_field::NodeField`] **or** an
    /// [`crate::containers::element_field::ElementField`], uniformly via
    /// [`crate::viz::FieldArg`].
    ///
    /// Per-cell colour comes from the cell's nodal values (read directly
    /// for a node field; fitted per element from the Gauss values for an
    /// element field — inter-element discontinuities stay visible).
    /// `component = None` selects the field's first component.
    ///
    /// The interactive window draws a clickable button at the top
    /// showing the current component and value range; clicking it (or
    /// pressing `Tab`) cycles through the field's components. A colorbar
    /// is drawn on the right edge; `scale` pins its bounds (default:
    /// the data's own min/max).
    ///
    /// Errors when a node field stands on another `Coords` than the mesh
    /// ("mismatched Coords"), or when no zone of an element field lives on
    /// one of its submeshes.
    ///
    /// For a single submesh, use
    /// [`crate::viz::render_submesh_with_field`] with the submesh handle.
    // Eight orthogonal rendering options, all optional at the Python layer:
    // grouping them into a struct would only move the argument list.
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "viz")]
    pub fn plot_with_field(
        &self,
        view: crate::viz::View,
        save: Option<&std::path::Path>,
        field: crate::viz::FieldArg<'_>,
        component: Option<&str>,
        scale: crate::viz::ColorScale,
        smooth: usize,
        title: Option<&str>,
    ) -> Result<()> {
        crate::viz::render_mesh_with_field(self, field, component, scale, smooth, view, save, title)
    }
}

// ─── Unit tests ─────────────────────────────────────────────────────────────

// ─── Archive ────────────────────────────────────────────────────────────────

impl crate::archive::Archivable for SubMesh {
    const TAG: &'static str = "SubMesh";

    /// Re-increment the nodes this submesh uses.
    ///
    /// `Drop` decrements them, so without this the counts would go negative the
    /// day the reloaded mesh dies. The owning `Coords` has already been decoded
    /// and zeroed — that is what the post-order is for.
    fn on_load(&mut self) {
        let mut coords = self.coords.write();
        for &n in &self.connectivity {
            let _ = coords.incref(n);
        }
    }
}

impl crate::archive::Archivable for Mesh {
    const TAG: &'static str = "Mesh";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::Handle;

    #[test]
    fn submesh_poi1_is_node_list() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
        sm.add_cell(&[a.id()]).unwrap();
        sm.add_cell(&[b.id()]).unwrap();
        assert_eq!(sm.cell_count(), 2);
        assert_eq!(sm.connectivity()[0], a.id());
        assert_eq!(sm.connectivity()[1], b.id());
    }

    #[test]
    fn poi1_from_nodes_derives_config_and_builds() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();

        // Node-based form: Coords is taken from the nodes themselves.
        let sm = SubMesh::poi1_from_nodes(&[a.clone(), b.clone()]).unwrap();
        assert_eq!(sm.element_type(), ElementType::POI1);
        assert_eq!(sm.cell_count(), 2);
        assert_eq!(sm.connectivity(), &[a.id(), b.id()]);
        // Matches the id-based form on the same nodes.
        let sm2 = SubMesh::poi1_from_node_ids(coords.clone(), &[a.id(), b.id()]).unwrap();
        assert_eq!(sm.connectivity(), sm2.connectivity());
    }

    #[test]
    fn poi1_from_nodes_empty_is_error() {
        assert!(SubMesh::poi1_from_nodes(&[]).is_err());
    }

    #[test]
    fn submesh_tri3_increfs_and_drop_decrefs() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
        sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        // SubMesh increfed each of the 3 nodes, in addition to the Nodes.
        {
            let cf = coords.read();
            assert_eq!(cf.refcount(a.id()), 2);
            assert_eq!(cf.refcount(b.id()), 2);
            assert_eq!(cf.refcount(c.id()), 2);
        }
        drop(sm);
        {
            let cf = coords.read();
            assert_eq!(cf.refcount(a.id()), 1);
            assert_eq!(cf.refcount(b.id()), 1);
            assert_eq!(cf.refcount(c.id()), 1);
        }
    }

    #[test]
    fn node_index_maps_distinct_nodes_in_first_appearance_order() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();
        let d = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();

        // Two QUA4 cells sharing the edge (b, c): b and c appear twice.
        let mut sm = SubMesh::new(coords.clone(), ElementType::QUA4);
        sm.add_cell(&[a.id(), b.id(), c.id(), d.id()]).unwrap();
        let e = Node::create_in(coords.clone(), &[2.0, 0.0]).unwrap();
        let f = Node::create_in(coords.clone(), &[2.0, 1.0]).unwrap();
        sm.add_cell(&[b.id(), e.id(), f.id(), c.id()]).unwrap();

        let map = sm.node_index();
        // Distinct nodes, indexed by first appearance in the connectivity.
        assert_eq!(map.len(), 6);
        assert_eq!(map[&a.id()], 0);
        assert_eq!(map[&b.id()], 1);
        assert_eq!(map[&c.id()], 2);
        assert_eq!(map[&d.id()], 3);
        assert_eq!(map[&e.id()], 4);
        assert_eq!(map[&f.id()], 5);
        // Cached: a second call returns the same populated map.
        assert_eq!(sm.node_index().len(), 6);
    }

    #[test]
    fn sealed_submesh_refuses_add_cell() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
        sm.add_cell(&[a.id()]).unwrap();
        assert!(!sm.is_sealed());
        sm.mark_sealed();
        assert!(sm.is_sealed());
        // On a sealed submesh, both mutating paths fail with MeshSealed.
        assert!(matches!(
            sm.add_cell(&[b.id()]).unwrap_err(),
            PyrucastError::MeshSealed
        ));
        assert!(matches!(
            sm.add_cell_taking(&[b.id()]).unwrap_err(),
            PyrucastError::MeshSealed
        ));
        assert_eq!(sm.cell_count(), 1);
        // The refused cell left no lingering incref on b.
        assert_eq!(coords.read().refcount(b.id()), 1);
    }

    #[test]
    fn seal_via_handle_and_is_idempotent() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let h = Handle::new({
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[a.id()]).unwrap();
            sm
        });
        SubMesh::seal(&h);
        SubMesh::seal(&h); // idempotent
        assert!(h.read().is_sealed());
        assert!(matches!(
            h.write().add_cell(&[a.id()]).unwrap_err(),
            PyrucastError::MeshSealed
        ));
    }

    #[test]
    fn duplicate_is_unsealed_and_reincrefs() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
        sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        sm.mark_sealed();

        let mut copy = sm.duplicate().unwrap();
        // Copy carries the same connectivity but is not sealed.
        assert!(!copy.is_sealed());
        assert_eq!(copy.connectivity(), sm.connectivity());
        // Each node is now referenced by the original AND the copy (+ Node).
        {
            let cf = coords.read();
            assert_eq!(cf.refcount(a.id()), 3);
        }
        // The copy is editable even though the source is frozen.
        let d = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();
        copy.add_cell(&[a.id(), b.id(), d.id()]).unwrap();
        assert_eq!(copy.cell_count(), 2);
        assert_eq!(sm.cell_count(), 1);
    }

    #[test]
    fn remap_nodes_rewrites_connectivity_and_moves_refcounts() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();
        let b2 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
        sm.add_cell(&[a.id(), b2.id(), c.id()]).unwrap();
        sm.add_cell(&[b2.id(), c.id(), a.id()]).unwrap();

        // b2 appears twice in the connectivity: two units, plus its Node.
        assert_eq!(coords.read().refcount(b2.id()), 3);
        assert_eq!(coords.read().refcount(b.id()), 1);

        let map = HashMap::from([(b2.id(), b.id()), (a.id(), a.id())]);
        assert_eq!(sm.remap_nodes(&map).unwrap(), 2, "two slots rewritten");

        assert_eq!(sm.cell_count(), 2, "renaming never changes the cells");
        assert_eq!(sm.connectivity()[1], b.id());
        assert_eq!(sm.connectivity()[3], b.id());
        // The two units moved from b2 to b; the identity entry moved nothing.
        assert_eq!(coords.read().refcount(b2.id()), 1);
        assert_eq!(coords.read().refcount(b.id()), 3);

        // Re-applying the same map is a no-op (idempotent by construction).
        assert_eq!(sm.remap_nodes(&map).unwrap(), 0);
    }

    #[test]
    fn remap_nodes_drops_the_derived_caches() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let b2 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
        sm.add_cell(&[a.id(), b2.id()]).unwrap();
        // Populate the node_index cache before the rename.
        assert!(sm.node_index().contains_key(&b2.id()));

        sm.remap_nodes(&HashMap::from([(b2.id(), b.id())])).unwrap();
        let index = sm.node_index();
        assert!(
            index.contains_key(&b.id()),
            "cache rebuilt on the new nodes"
        );
        assert!(!index.contains_key(&b2.id()));
    }

    #[test]
    fn remap_nodes_refuses_a_sealed_submesh() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let b2 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::SEG2);
        sm.add_cell(&[a.id(), b2.id()]).unwrap();
        sm.mark_sealed();

        assert!(matches!(
            sm.remap_nodes(&HashMap::from([(b2.id(), b.id())]))
                .unwrap_err(),
            PyrucastError::MeshSealed
        ));
        assert_eq!(sm.connectivity()[1], b2.id(), "left untouched");
    }

    #[test]
    fn mesh_duplicate_yields_editable_copy() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
        sm.add_cell(&[a.id()]).unwrap();
        sm.mark_sealed();
        let mesh = Mesh::from_submesh(sm);

        let mut copy = mesh.duplicate().unwrap();
        assert_eq!(copy.cell_count(), 1);
        // A fresh submesh handle: editable.
        copy.add_cell(&[b.id()]).unwrap();
        assert_eq!(copy.cell_count(), 2);
    }

    #[test]
    fn submesh_add_cell_invalid_arity() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
        let err = sm.add_cell(&[a.id()]).unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
        // No increment should have survived the failure.
        assert_eq!(coords.read().refcount(a.id()), 1);
    }

    #[test]
    fn submesh_add_cell_unknown_node_rollback() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let ghost = NodeId(2); // no node carries this id

        let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
        // a, b, then an unknown id → add_cell fails after increfing a and b.
        // The rollback must undo those increfs.
        let err = sm.add_cell(&[a.id(), b.id(), ghost]).unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
        {
            let cf = coords.read();
            assert_eq!(cf.refcount(a.id()), 1, "a must be rolled back");
            assert_eq!(cf.refcount(b.id()), 1, "b must be rolled back");
        }
        assert_eq!(sm.cell_count(), 0);
    }

    #[test]
    fn from_connectivity_refuses_an_unknown_node_without_increfing_anything() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0]).unwrap();
        let ghost = NodeId(2); // no node carries this id

        let err = SubMesh::from_connectivity(
            coords.clone(),
            ElementType::TRI3,
            vec![a.id(), b.id(), ghost],
        )
        .unwrap_err();
        assert!(matches!(err, PyrucastError::Message(_)));
        // Validation comes first: nothing was increfed on the way out.
        let cf = coords.read();
        assert_eq!((cf.refcount(a.id()), cf.refcount(b.id())), (1, 1));
    }

    #[test]
    fn mesh_aggregates_submeshes_same_config() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let cc = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();

        let sm_pts = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::POI1);
            sm.add_cell(&[a.id()]).unwrap();
            sm.add_cell(&[b.id()]).unwrap();
            Handle::new(sm)
        };
        let sm_tri = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
            sm.add_cell(&[a.id(), b.id(), cc.id()]).unwrap();
            Handle::new(sm)
        };

        let mut mesh = Mesh::empty();
        mesh.add_sub(sm_pts).unwrap();
        mesh.add_sub(sm_tri).unwrap();
        assert_eq!(mesh.len(), 2);
        assert_eq!(mesh.cell_count(), 3); // 2 points + 1 triangle
    }

    #[test]
    fn mesh_element_types_and_cell_counts() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();

        let mut m = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        m.add_cell(&[a.id()]).unwrap();
        m.add_cell(&[b.id()]).unwrap();
        let sm_tri = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
            sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
            Handle::new(sm)
        };
        m.add_sub(sm_tri).unwrap();

        assert_eq!(
            m.element_types().unwrap(),
            vec![ElementType::POI1, ElementType::TRI3]
        );
        assert_eq!(m.cell_counts().unwrap(), vec![2, 1]);
    }

    #[test]
    fn mesh_index_and_iter_sugar() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();

        let mut m = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        m.add_cell(&[a.id()]).unwrap();
        let sm_tri = {
            let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
            sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
            Handle::new(sm)
        };
        m.add_sub(sm_tri).unwrap();

        let et0 = m[0].read().element_type();
        let et1 = m[1].read().element_type();
        assert_eq!(et0, ElementType::POI1);
        assert_eq!(et1, ElementType::TRI3);

        let types: Vec<ElementType> = (&m).into_iter().map(|h| h.read().element_type()).collect();
        assert_eq!(types, vec![ElementType::POI1, ElementType::TRI3]);
    }

    #[test]
    fn mesh_node_access_by_indices() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();

        let mut m = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
        m.add_cell(&[a.id(), b.id(), c.id()]).unwrap();

        let n = m.node(0, 0, 0).unwrap();
        assert_eq!(n.id(), a.id()); // node 0 of element 0 = a
        assert!(m.node(1, 0, 0).is_err()); // submesh out of bounds
        assert!(m.node(0, 1, 0).is_err()); // cell out of bounds
        assert!(m.node(0, 0, 3).is_err()); // node out of bounds (TRI3: indices 0..2)
    }

    #[test]
    fn mesh_merge_combines_submeshes() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();

        let mut m1 = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::POI1));
        m1.add_cell(&[a.id()]).unwrap();
        m1.add_cell(&[b.id()]).unwrap();

        let mut m2 = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
        m2.add_cell(&[a.id(), b.id(), c.id()]).unwrap();

        let merged = m1.union(&m2).unwrap();
        assert_eq!(merged.len(), 2);
        assert_eq!(merged.cell_count(), 3); // 2 POI1 + 1 TRI3
    }

    #[test]
    fn debug_and_display_submesh_and_mesh() {
        let coords = Handle::new(Coords::new(1).unwrap());
        let sm = SubMesh::new(coords.clone(), ElementType::SEG2);
        let d = format!("{:?}", sm);
        let s = format!("{}", sm);
        assert!(d.contains("SubMesh"));
        assert!(s.contains("SEG2"));

        let mesh = Mesh::empty();
        assert!(format!("{:?}", mesh).contains("Mesh"));
        assert!(format!("{}", mesh).contains("submesh"));
    }

    #[test]
    fn aggregate_union_sub_and_sub_union_sub() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let s1 = Handle::new(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
        let s2 = Handle::new(SubMesh::poi1_from_nodes(std::slice::from_ref(&b)).unwrap());

        // sub | sub → Mesh
        let m = Mesh::union_subs(&s1, &s2).unwrap();
        assert_eq!(m.len(), 2);

        // aggregate | sub → Mesh
        let s3 = Handle::new(SubMesh::poi1_from_nodes(std::slice::from_ref(&a)).unwrap());
        let m2 = m.union_sub(&s3).unwrap();
        assert_eq!(m2.len(), 3);
    }

    #[test]
    fn node_union_node_and_mesh_union_node() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[2.0, 0.0]).unwrap();

        let m = a.union(&b).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m.unit().unwrap().read().cell_count(), 2);

        let m2 = m.union_node(&c).unwrap();
        assert_eq!(m2.unit().unwrap().read().cell_count(), 3);
    }

    #[test]
    fn mesh_union_node_rejects_non_unitary_poi1() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.5, 1.0]).unwrap();
        let mut tri = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
        tri.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        // Non-POI1 → error.
        assert!(tri.union_node(&a).is_err());
    }

    #[test]
    fn node_unions_refuse_a_node_from_another_coords() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        // Id 0 in its own Coords: the very id `a` carries here.
        let elsewhere = Node::create_in(Handle::new(Coords::new(2).unwrap()), &[5.0, 5.0]).unwrap();
        assert_eq!(elsewhere.id(), a.id());

        assert!(a.union(&elsewhere).is_err());
        let pair = a.union(&b).unwrap();
        assert!(pair.union_node(&elsewhere).is_err());
        // Refused before anything is counted: `a` holds its Node and `pair`.
        assert_eq!(coords.read().refcount(a.id()), 2);
    }

    #[test]
    fn to_poi1_caches_companion_even_unsealed() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
        sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        let h = Handle::new(sm);

        // Unsealed, and still memoized: the companion answers for the current
        // connectivity, and a mutation drops it.
        let u1 = SubMesh::to_poi1(&h);
        let u2 = SubMesh::to_poi1(&h);
        assert!(
            u1.same_object(&u2),
            "companion memoized on an unsealed submesh"
        );
        assert!(
            !h.read().is_sealed(),
            "asking for the companion does not seal"
        );
        assert!(u1.read().is_sealed(), "the companion itself is sealed");
        assert_eq!(u1.read().element_type(), ElementType::POI1);
        assert_eq!(u1.read().cell_count(), 3); // three distinct nodes

        // Sealing changes nothing: same slot.
        SubMesh::seal(&h);
        assert!(SubMesh::to_poi1(&h).same_object(&u1));
    }

    #[test]
    fn growing_a_submesh_drops_its_poi1_companion() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let d = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();

        let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
        sm.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        let h = Handle::new(sm);

        let before = SubMesh::to_poi1(&h);
        assert_eq!(before.read().cell_count(), 3);

        // One more cell ⇒ other distinct nodes, so a different companion.
        h.write().add_cell(&[b.id(), d.id(), c.id()]).unwrap();
        let after = SubMesh::to_poi1(&h);
        assert!(
            !before.same_object(&after),
            "the stale companion was dropped"
        );
        assert_eq!(after.read().cell_count(), 4);
        // The old one is untouched — whoever holds it (a field) still reads
        // the three nodes it was built on.
        assert_eq!(before.read().cell_count(), 3);
        // And its node_index went with it.
        assert_eq!(h.read().node_index()[&d.id()], 3);
    }
}

#[cfg(test)]
mod nearest_node_tests {
    use super::*;
    use crate::atoms::ElementType;
    use crate::atoms::Node;
    use crate::containers::mesh::SubMesh;
    use crate::coords::Coords;
    use crate::handle::Handle;

    #[test]
    fn nearest_on_grid() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let n00 = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let n10 = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let n11 = Node::create_in(coords.clone(), &[1.0, 1.0]).unwrap();
        let mut sm = SubMesh::new(coords.clone(), ElementType::TRI3);
        sm.add_cell(&[n00.id(), n10.id(), n11.id()]).unwrap();
        let mesh = Mesh::from_submesh(sm);

        // Closest to a point just past the far corner is n11.
        let found = mesh.nearest_node(&[0.9, 0.9]).unwrap();
        assert_eq!(found.id(), n11.id());

        // Closest to the origin is n00.
        let found = mesh.nearest_node(&[-0.2, 0.1]).unwrap();
        assert_eq!(found.id(), n00.id());
    }

    #[test]
    fn set_face_color_paints_every_zone_even_sealed() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let c = Node::create_in(coords.clone(), &[0.0, 1.0]).unwrap();
        let mut mesh = Mesh::from_submesh(SubMesh::new(coords.clone(), ElementType::TRI3));
        mesh.add_cell(&[a.id(), b.id(), c.id()]).unwrap();
        let seg = {
            let mut sm = SubMesh::new(coords, ElementType::SEG2);
            sm.add_cell(&[a.id(), b.id()]).unwrap();
            sm.set_face_color(RgbColor::new(1, 2, 3));
            Handle::new(sm)
        };
        mesh.add_sub(seg).unwrap();
        // The seal freezes the connectivity, not the way it is drawn.
        crate::containers::finite_element_space::FiniteElementSpace::lagrange1(&mesh).unwrap();
        assert!(mesh.get(0).unwrap().read().is_sealed());

        let red = RgbColor::new(220, 60, 60);
        let back = mesh.set_face_color(red);

        assert_eq!(back.len(), 2);
        for i in 0..2 {
            // The same zones, not copies: the mesh returned is this one.
            assert!(back.get(i).unwrap().same_object(&mesh.get(i).unwrap()));
            assert_eq!(mesh.get(i).unwrap().read().face_color(), red);
        }
    }

    #[test]
    fn dimension_mismatch_errors() {
        let coords = Handle::new(Coords::new(2).unwrap());
        let a = Node::create_in(coords.clone(), &[0.0, 0.0]).unwrap();
        let b = Node::create_in(coords.clone(), &[1.0, 0.0]).unwrap();
        let mut sm = SubMesh::new(coords, ElementType::SEG2);
        sm.add_cell(&[a.id(), b.id()]).unwrap();
        let mesh = Mesh::from_submesh(sm);
        assert!(mesh.nearest_node(&[0.0, 0.0, 0.0]).is_err());
    }
}
